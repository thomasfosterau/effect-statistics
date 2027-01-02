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
const term = (count: number, value: number): number => {
  const product = (count + 0.5) * Math.PI;
  if (value > TRUNC) return product * Math.exp(-0.5 * product * product * value);
  if (value <= 0) return 0;
  return Math.exp(
    -1.5 * (Math.log(0.5 * Math.PI) + Math.log(value)) +
      Math.log(product) -
      (2 * (count + 0.5) ** 2) / value,
  );
};

/** The probability of proposing from the exponential tail rather than the inverse Gaussian. */
const exponentialMass = (standard: number): number => {
  const fz = 0.125 * Math.PI * Math.PI + 0.5 * standard * standard;
  const firstProduct = Math.sqrt(1 / TRUNC) * (TRUNC * standard - 1);
  const secondProduct = -Math.sqrt(1 / TRUNC) * (TRUNC * standard + 1);
  const x0 = Math.log(fz) + fz * TRUNC;
  const xb = x0 - standard + Math.log(Special.normalCdf(firstProduct));
  const xa = x0 + standard + Math.log(Special.normalCdf(secondProduct));
  return 1 / (1 + (4 / Math.PI) * (Math.exp(xb) + Math.exp(xa)));
};

/** An inverse Gaussian draw with mean `1/z` and shape 1, truncated to `(0, TRUNC)`. */
const truncatedInverseGaussian = (source: Source, standard: number): number => {
  const mu = 1 / standard;
  if (mu > TRUNC) {
    for (;;) {
      let e1 = exponential(source);
      let e2 = exponential(source);
      while (e1 * e1 > (2 * e2) / TRUNC) {
        e1 = exponential(source);
        e2 = exponential(source);
      }
      const quotient = TRUNC / ((1 + TRUNC * e1) * (1 + TRUNC * e1));
      if (source.nextDouble() <= Math.exp(-0.5 * standard * standard * quotient)) return quotient;
    }
  }
  for (;;) {
    const power = normal(source) ** 2;
    const candidate =
      mu + 0.5 * mu * mu * power - 0.5 * mu * Math.sqrt(4 * mu * power + (mu * power) ** 2);
    const quotient =
      source.nextDouble() > mu / (mu + candidate) ? (mu * mu) / candidate : candidate;
    if (quotient < TRUNC) return quotient;
  }
};

/** One PG(1, z) draw. */
// fallow-ignore-next-line complexity -- Devroye's alternating-series acceptance, kept step for step
const polyaGammaOne = (source: Source, zIn: number): number => {
  const product = Math.abs(zIn) * 0.5;
  const fz = 0.125 * Math.PI * Math.PI + 0.5 * product * product;
  const mass = exponentialMass(product);
  for (;;) {
    const sum =
      source.nextDouble() < mass
        ? TRUNC + exponential(source) / fz
        : truncatedInverseGaussian(source, product);
    let termValue = term(0, sum);
    const response = source.nextDouble() * termValue;
    for (let count = 1; ; count++) {
      if (count % 2 === 1) {
        termValue -= term(count, sum);
        if (response <= termValue) return 0.25 * sum;
      } else {
        termValue += term(count, sum);
        if (response > termValue) break;
      }
    }
  }
};

/** One PG(b, z) draw for a positive integer `bound`, as a sum of `bound` PG(1, z) draws. */
export const polyaGamma = (source: Source, bound: number, standard: number): number => {
  let scale = 0;
  for (let inner = 0; inner < bound; inner++) scale += polyaGammaOne(source, standard);
  return scale;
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
  /** Subtracted from each linear predictor: 0 unless the model is one category of a multinomial. */
  readonly offset: Float64Array;
  readonly factors: ReadonlyArray<Intercepts>;
  /** The coefficients' prior precisions. */
  readonly priorPrecision: Float64Array;
  /** The exponential prior's rate on each group standard deviation. */
  readonly rate: number;
  /** Coefficients plus every level's intercept. */
  readonly m: number;
}

/** One slice-sampling update of coordinate `column` (Neal, 2003: stepping out, then shrinkage). */
// fallow-ignore-next-line complexity -- Neal's stepping-out and shrinkage, kept step for step
export const sliceStep = (
  logDensity: (x: Float64Array) => number,
  position: Float64Array,
  lp: number,
  column: number,
  width: number,
  source: Source,
): number => {
  const level = lp - exponential(source);
  const x0 = position[column] ?? 0;
  let left = x0 - width * source.nextDouble();
  let right = left + width;
  const at = (variance: number) => {
    position[column] = variance;
    return logDensity(position);
  };
  for (let inner = 0; inner < 50 && at(left) > level; inner++) left -= width;
  for (let inner = 0; inner < 50 && at(right) > level; inner++) right += width;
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
  const logDensity = (values: Float64Array) => {
    const time = values[0]!;
    return -levels * time - squares / (2 * Math.exp(2 * time)) - rate * Math.exp(time) + time;
  };
  const position = Float64Array.of(Math.log(sigma));
  sliceStep(logDensity, position, logDensity(position), 0, 1, source);
  return Math.exp(position[0]!);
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
  const { factors, m: size, n: count, p: momentum, x: position } = model;
  const precision = new Float64Array(size * size);
  const rhs = new Float64Array(size);
  for (let column = 0; column < momentum; column++)
    precision[column * size + column] = model.priorPrecision[column]!;
  for (let inner = 0; inner < factors.length; inner++) {
    const intercepts = factors[inner]!;
    const tau = 1 / (sigma[inner]! * sigma[inner]!);
    for (let level = 0; level < intercepts.levels; level++)
      precision[(intercepts.start + level) * size + intercepts.start + level] = tau;
  }
  const width = momentum + factors.length;
  const columns = new Int32Array(width);
  const values = new Float64Array(width);
  for (let row = 0; row < count; row++) {
    for (let column = 0; column < momentum; column++) {
      columns[column] = column;
      values[column] = position[row * momentum + column]!;
    }
    let used = momentum;
    for (const intercepts of factors) {
      const level = intercepts.index[row]!;
      if (level < 0) continue;
      columns[used] = intercepts.start + level;
      values[used++] = 1;
    }
    let eta = 0;
    for (let index = 0; index < used; index++) eta += values[index]! * theta[columns[index]!]!;
    const offset = model.offset[row]!;
    const omega = polyaGamma(source, model.trials[row]!, eta - offset);
    const target = model.kappa[row]! + omega * offset;
    for (let index = 0; index < used; index++) {
      const ca = columns[index]!;
      rhs[ca]! += values[index]! * target;
      for (let other = 0; other < used; other++)
        precision[ca * size + columns[other]!]! += omega * values[index]! * values[other]!;
    }
  }
  const factor = Linalg.cholesky(precision, size);
  if (Option.isSome(factor)) {
    const value = factor.value;
    const mean = Linalg.backSubstituteTransposed(
      value,
      size,
      Linalg.forwardSubstitute(value, size, rhs),
    );
    const standard = new Float64Array(size);
    for (let column = 0; column < size; column++) standard[column] = normal(source);
    Linalg.backSubstituteTransposed(value, size, standard);
    for (let column = 0; column < size; column++) theta[column] = mean[column]! + standard[column]!;
  }
  for (let inner = 0; inner < factors.length; inner++) {
    const intercepts = factors[inner]!;
    let squares = 0;
    for (let level = 0; level < intercepts.levels; level++)
      squares += theta[intercepts.start + level]! ** 2;
    sigma[inner] = sigmaStep(source, sigma[inner]!, intercepts.levels, squares, model.rate);
  }
};

/** One category's state in a multinomial chain. */
export interface CategoryState {
  /** Its model, whose `offset` the sweep overwrites, so each chain needs its own. */
  readonly model: Logistic;
  readonly theta: Float64Array;
  readonly sigma: Float64Array;
  /** Its linear predictor for each observation, kept current by the sweep. */
  readonly eta: Float64Array;
}

/** Writes `X·β` plus the intercepts at `theta` into `eta`. */
const predictInto = (model: Logistic, theta: Float64Array, eta: Float64Array): void => {
  const { factors, n: count, p: columns, x: design } = model;
  for (let row = 0; row < count; row++) {
    let sum = 0;
    for (let column = 0; column < columns; column++)
      sum += design[row * columns + column]! * theta[column]!;
    for (const intercepts of factors) {
      const level = intercepts.index[row]!;
      if (level >= 0) sum += theta[intercepts.start + level]!;
    }
    eta[row] = sum;
  }
};

/** Writes `log Σₖ≠ⱼ exp(ηₖ)` over the categories other than `state`, the reference's `η = 0` included. */
const offsetFromOthers = (states: ReadonlyArray<CategoryState>, state: CategoryState): void => {
  const { offset } = state.model;
  for (let row = 0; row < offset.length; row++) {
    let largest = 0;
    for (const other of states) if (other !== state) largest = Math.max(largest, other.eta[row]!);
    let sum = Math.exp(-largest);
    for (const other of states) if (other !== state) sum += Math.exp(other.eta[row]! - largest);
    offset[row] = largest + Math.log(sum);
  }
};

/**
 * One Gibbs sweep of a multinomial logit whose reference category has a
 * linear predictor of 0. Given the others, category `j` is a logistic model
 * with offset `log Σₖ≠ⱼ exp(ηₖ)` (Holmes and Held, 2006), so each category in
 * turn takes a `logisticSweep`.
 */
export const multinomialSweep = (states: ReadonlyArray<CategoryState>, source: Source): void => {
  for (const state of states) {
    const { eta, model, sigma, theta } = state;
    offsetFromOthers(states, state);
    logisticSweep(model, source, theta, sigma);
    predictInto(model, theta, eta);
  }
};
