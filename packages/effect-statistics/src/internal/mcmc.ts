/**
 * Sampling kernels for MCMC: standard normals, and Pólya-Gamma draws by
 * Devroye's alternating-series method (Polson, Scott and Windle, 2013), as
 * the BayesLogit package implements it.
 *
 * @internal
 */

import { standardNormal, type Uniform as Source } from "./sampling.ts";
import * as Option from "effect/Option";
import * as Linalg from "./linalg.ts";
import * as Special from "./special.ts";

export const normal = standardNormal;

/** One standard exponential draw. */
const exponential = (source: Source): number => -Math.log(1 - source.nextDouble());

const TRUNC = 0.64;

/** The `n`th term of the alternating series for the PG(1, 0) density, at `x`. */
const term = (n: number, x: number): number => {
  const k = (n + 0.5) * Math.PI;
  if (x > TRUNC) return k * Math.exp(-0.5 * k * k * x);
  if (x <= 0) return 0;
  return Math.exp(
    -1.5 * (Math.log(0.5 * Math.PI) + Math.log(x)) + Math.log(k) - (2 * (n + 0.5) ** 2) / x,
  );
};

/** The probability of proposing from the exponential tail rather than the inverse Gaussian. */
const exponentialMass = (z: number): number => {
  const fz = 0.125 * Math.PI * Math.PI + 0.5 * z * z;
  const b = Math.sqrt(1 / TRUNC) * (TRUNC * z - 1);
  const a = -Math.sqrt(1 / TRUNC) * (TRUNC * z + 1);
  const x0 = Math.log(fz) + fz * TRUNC;
  const xb = x0 - z + Math.log(Special.normalCdf(b));
  const xa = x0 + z + Math.log(Special.normalCdf(a));
  return 1 / (1 + (4 / Math.PI) * (Math.exp(xb) + Math.exp(xa)));
};

/** An inverse Gaussian draw with mean `1/z` and shape 1, truncated to `(0, TRUNC)`. */
const truncatedInverseGaussian = (source: Source, z: number): number => {
  const mu = 1 / z;
  if (mu > TRUNC) {
    for (;;) {
      let e1 = exponential(source);
      let e2 = exponential(source);
      while (e1 * e1 > (2 * e2) / TRUNC) {
        e1 = exponential(source);
        e2 = exponential(source);
      }
      const x = TRUNC / ((1 + TRUNC * e1) * (1 + TRUNC * e1));
      if (source.nextDouble() <= Math.exp(-0.5 * z * z * x)) return x;
    }
  }
  for (;;) {
    const y = normal(source) ** 2;
    const candidate = mu + 0.5 * mu * mu * y - 0.5 * mu * Math.sqrt(4 * mu * y + (mu * y) ** 2);
    const x = source.nextDouble() > mu / (mu + candidate) ? (mu * mu) / candidate : candidate;
    if (x < TRUNC) return x;
  }
};

/** One PG(1, z) draw. */
// fallow-ignore-next-line complexity -- Devroye's alternating-series acceptance, kept step for step
const polyaGammaOne = (source: Source, zIn: number): number => {
  const z = Math.abs(zIn) * 0.5;
  const fz = 0.125 * Math.PI * Math.PI + 0.5 * z * z;
  const mass = exponentialMass(z);
  for (;;) {
    const x =
      source.nextDouble() < mass
        ? TRUNC + exponential(source) / fz
        : truncatedInverseGaussian(source, z);
    let s = term(0, x);
    const y = source.nextDouble() * s;
    for (let n = 1; ; n++) {
      if (n % 2 === 1) {
        s -= term(n, x);
        if (y <= s) return 0.25 * x;
      } else {
        s += term(n, x);
        if (y > s) break;
      }
    }
  }
};

/** One PG(b, z) draw for a positive integer `b`, as a sum of `b` PG(1, z) draws. */
export const polyaGamma = (source: Source, b: number, z: number): number => {
  let s = 0;
  for (let k = 0; k < b; k++) s += polyaGammaOne(source, z);
  return s;
};

/** A grouping factor with random intercepts, placed after the coefficients in `θ`. */
export interface Intercepts {
  readonly index: Int32Array;
  readonly levels: number;
  readonly start: number;
}

/** A logistic model for Pólya-Gamma Gibbs sampling. */
export interface Logistic {
  /** `n × p`, row-major. */
  readonly x: Float64Array;
  readonly n: number;
  readonly p: number;
  readonly trials: Int32Array;
  /** `yᵢ − nᵢ/2`. */
  readonly kappa: Float64Array;
  readonly factors: ReadonlyArray<Intercepts>;
  /** The coefficients' prior precisions. */
  readonly priorPrecision: Float64Array;
  /** The exponential prior's rate on each group standard deviation. */
  readonly rate: number;
  /** Coefficients plus every level's intercept. */
  readonly m: number;
}

/** One slice-sampling update of coordinate `j` (Neal, 2003: stepping out, then shrinkage). */
// fallow-ignore-next-line complexity -- Neal's stepping-out and shrinkage, kept step for step
export const sliceStep = (
  logDensity: (x: Float64Array) => number,
  x: Float64Array,
  lp: number,
  j: number,
  width: number,
  source: Source,
): number => {
  const level = lp - exponential(source);
  const x0 = x[j] ?? 0;
  let left = x0 - width * source.nextDouble();
  let right = left + width;
  const at = (v: number) => {
    x[j] = v;
    return logDensity(x);
  };
  for (let k = 0; k < 50 && at(left) > level; k++) left -= width;
  for (let k = 0; k < 50 && at(right) > level; k++) right += width;
  for (;;) {
    const candidate = left + (right - left) * source.nextDouble();
    const lc = at(candidate);
    if (lc > level) return lc;
    if (candidate < x0) left = candidate;
    else right = candidate;
    if (right - left < 1e-14 * Math.max(1, Math.abs(x0))) return at(x0);
  }
};

/** Slice-samples `σ` given its effects' sum of squares, under an Exponential(rate) prior, on the log scale. */
const sigmaStep = (
  source: Source,
  sigma: number,
  levels: number,
  squares: number,
  rate: number,
) => {
  const logDensity = (x: Float64Array) => {
    const t = x[0]!;
    return -levels * t - squares / (2 * Math.exp(2 * t)) - rate * Math.exp(t) + t;
  };
  const x = Float64Array.of(Math.log(sigma));
  sliceStep(logDensity, x, logDensity(x), 0, 1, source);
  return Math.exp(x[0]!);
};

/**
 * One Gibbs sweep: the latent Pólya-Gamma variables, then `θ` jointly from
 * its Gaussian conditional, then each group's `σ`. Updates `theta` and
 * `sigma` in place.
 */
// fallow-ignore-next-line complexity -- the sweep's sparse accumulation, kept as plain loops
export const logisticSweep = (
  model: Logistic,
  source: Source,
  theta: Float64Array,
  sigma: Float64Array,
): void => {
  const { factors, m, n, p, x } = model;
  const precision = new Float64Array(m * m);
  const rhs = new Float64Array(m);
  for (let j = 0; j < p; j++) precision[j * m + j] = model.priorPrecision[j]!;
  for (let k = 0; k < factors.length; k++) {
    const f = factors[k]!;
    const tau = 1 / (sigma[k]! * sigma[k]!);
    for (let l = 0; l < f.levels; l++) precision[(f.start + l) * m + f.start + l] = tau;
  }
  const width = p + factors.length;
  const columns = new Int32Array(width);
  const values = new Float64Array(width);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < p; j++) {
      columns[j] = j;
      values[j] = x[i * p + j]!;
    }
    let used = p;
    for (const f of factors) {
      const level = f.index[i]!;
      if (level < 0) continue;
      columns[used] = f.start + level;
      values[used++] = 1;
    }
    let eta = 0;
    for (let a = 0; a < used; a++) eta += values[a]! * theta[columns[a]!]!;
    const omega = polyaGamma(source, model.trials[i]!, eta);
    for (let a = 0; a < used; a++) {
      const ca = columns[a]!;
      rhs[ca]! += values[a]! * model.kappa[i]!;
      for (let b = 0; b < used; b++)
        precision[ca * m + columns[b]!]! += omega * values[a]! * values[b]!;
    }
  }
  const factor = Linalg.cholesky(precision, m);
  if (Option.isSome(factor)) {
    const l = factor.value;
    const mean = Linalg.backSubstituteTransposed(l, m, Linalg.forwardSubstitute(l, m, rhs));
    const z = new Float64Array(m);
    for (let j = 0; j < m; j++) z[j] = normal(source);
    Linalg.backSubstituteTransposed(l, m, z);
    for (let j = 0; j < m; j++) theta[j] = mean[j]! + z[j]!;
  }
  for (let k = 0; k < factors.length; k++) {
    const f = factors[k]!;
    let squares = 0;
    for (let l = 0; l < f.levels; l++) squares += theta[f.start + l]! ** 2;
    sigma[k] = sigmaStep(source, sigma[k]!, f.levels, squares, model.rate);
  }
};
