/**
 * Sequential Monte Carlo kernels: systematic resampling, likelihood-tempered
 * SMC with adaptive temperatures and random-walk moves (Ching and Chen,
 * 2007; as PyMC's `sample_smc` runs it), and the bootstrap particle filter
 * with adaptive resampling (Doucet and Johansen, 2009).
 *
 * @internal
 */

import * as Option from "effect/Option";
import * as Linalg from "./linalg.ts";
import { standardNormal, type Uniform as Source } from "./sampling.ts";

/** Normalises log weights in place to weights summing to 1; returns `log Σ exp(logw)`. */
const normalise = (logw: Float64Array, w: Float64Array): number => {
  let max = Number.NEGATIVE_INFINITY;
  for (let i = 0; i < logw.length; i++) if (logw[i]! > max) max = logw[i]!;
  if (max === Number.NEGATIVE_INFINITY) {
    w.fill(1 / w.length);
    return Number.NEGATIVE_INFINITY;
  }
  let total = 0;
  for (let i = 0; i < logw.length; i++) {
    w[i] = Math.exp(logw[i]! - max);
    total += w[i]!;
  }
  for (let i = 0; i < w.length; i++) w[i] = w[i]! / total;
  return max + Math.log(total);
};

/** Kish's effective sample size of normalised weights. */
const effectiveSize = (w: Float64Array): number => {
  let s = 0;
  for (let i = 0; i < w.length; i++) s += w[i]! * w[i]!;
  return 1 / s;
};

/** Systematic resampling: `index[i]` is the particle that copy `i` comes from. */
const systematic = (w: Float64Array, source: Source, index: Int32Array): void => {
  const n = index.length;
  const u = source.nextDouble() / n;
  let cumulative = w[0]!;
  let j = 0;
  for (let i = 0; i < n; i++) {
    const target = u + i / n;
    while (target > cumulative && j < w.length - 1) cumulative += w[++j]!;
    index[i] = j;
  }
};

/** Copies rows `index[i]` of `from` (each `d` wide) into row `i` of `to`. */
const gatherRows = (from: Float64Array, index: Int32Array, d: number, to: Float64Array): void => {
  for (let i = 0; i < index.length; i++)
    to.set(from.subarray(index[i]! * d, index[i]! * d + d), i * d);
};

export interface TemperedModel {
  readonly d: number;
  readonly logPrior: (x: Float64Array) => number;
  readonly logLikelihood: (x: Float64Array) => number;
  readonly samplePrior: (source: Source, out: Float64Array) => void;
}

export interface TemperedSettings {
  readonly particles: number;
  readonly threshold: number;
  readonly maxSteps: number;
  readonly correlation: number;
}

export interface Tempered {
  readonly particles: Float64Array;
  readonly logEvidence: number;
  readonly temperatures: ReadonlyArray<number>;
  readonly acceptance: ReadonlyArray<number>;
}

/** The next temperature: the largest in `(beta, 1]` whose incremental weights keep `threshold·n` effective particles. */
const nextTemperature = (
  loglik: Float64Array,
  beta: number,
  threshold: number,
  logw: Float64Array,
  w: Float64Array,
): number => {
  const n = loglik.length;
  const ess = (b: number) => {
    for (let i = 0; i < n; i++) logw[i] = (b - beta) * loglik[i]!;
    normalise(logw, w);
    return effectiveSize(w);
  };
  if (ess(1) >= threshold * n) return 1;
  let lo = beta;
  let hi = 1;
  for (let k = 0; k < 60; k++) {
    const mid = 0.5 * (lo + hi);
    if (ess(mid) >= threshold * n) lo = mid;
    else hi = mid;
  }
  return Math.max(lo, beta + 1e-12);
};

/** The particles' covariance, plus a ridge, as a lower Cholesky factor (or a scaled identity if it fails). */
const proposalFactor = (x: Float64Array, n: number, d: number): Float64Array => {
  const mean = new Float64Array(d);
  for (let i = 0; i < n; i++) for (let j = 0; j < d; j++) mean[j] = mean[j]! + x[i * d + j]! / n;
  const cov = new Float64Array(d * d);
  for (let i = 0; i < n; i++)
    for (let a = 0; a < d; a++) {
      const da = x[i * d + a]! - mean[a]!;
      for (let b = 0; b <= a; b++)
        cov[a * d + b] = cov[a * d + b]! + (da * (x[i * d + b]! - mean[b]!)) / (n - 1);
    }
  for (let a = 0; a < d; a++) {
    cov[a * d + a] = cov[a * d + a]! + 1e-10;
    for (let b = 0; b < a; b++) cov[b * d + a] = cov[a * d + b]!;
  }
  return Option.getOrElse(Linalg.cholesky(cov, d), () =>
    Float64Array.from({ length: d * d }, (_, k) => (Math.floor(k / d) === k % d ? 1 : 0)),
  );
};

/**
 * Tempers from the prior (`β = 0`) to the posterior (`β = 1`): each stage
 * picks the next `β` by bisection on the effective sample size, reweights,
 * resamples systematically and moves every particle by random-walk
 * Metropolis on the tempered target, with the particles' covariance as the
 * proposal's shape.
 */
// fallow-ignore-next-line complexity -- one tempering stage: reweight, resample, move
export const tempered = (
  model: TemperedModel,
  settings: TemperedSettings,
  source: Source,
): Tempered => {
  const { d } = model;
  const n = settings.particles;
  let x = new Float64Array(n * d);
  let spare = new Float64Array(n * d);
  let prior = new Float64Array(n);
  let loglik = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const row = x.subarray(i * d, i * d + d);
    model.samplePrior(source, row);
    prior[i] = model.logPrior(row);
    loglik[i] = model.logLikelihood(row);
  }
  const logw = new Float64Array(n);
  const w = new Float64Array(n);
  const index = new Int32Array(n);
  const proposal = new Float64Array(d);
  const z = new Float64Array(d);
  const temperatures = [0];
  const acceptance: Array<number> = [];
  let beta = 0;
  let logEvidence = 0;
  let scale = 2.38 / Math.sqrt(d);
  let steps = settings.maxSteps;
  while (beta < 1) {
    const next = nextTemperature(loglik, beta, settings.threshold, logw, w);
    for (let i = 0; i < n; i++) logw[i] = (next - beta) * loglik[i]!;
    logEvidence += normalise(logw, w) - Math.log(n);
    beta = next;
    temperatures.push(beta);
    systematic(w, source, index);
    gatherRows(x, index, d, spare);
    [x, spare] = [spare, x];
    prior = Float64Array.from(index, (j) => prior[j]!);
    loglik = Float64Array.from(index, (j) => loglik[j]!);
    const factor = proposalFactor(x, n, d);
    let accepted = 0;
    for (let step = 0; step < steps; step++)
      for (let i = 0; i < n; i++) {
        for (let k = 0; k < d; k++) z[k] = standardNormal(source);
        for (let a = 0; a < d; a++) {
          let v = 0;
          for (let b = 0; b <= a; b++) v += factor[a * d + b]! * z[b]!;
          proposal[a] = x[i * d + a]! + scale * v;
        }
        const lp = model.logPrior(proposal);
        const ll = Number.isFinite(lp) ? model.logLikelihood(proposal) : Number.NEGATIVE_INFINITY;
        const logRatio = lp + beta * ll - (prior[i]! + beta * loglik[i]!);
        if (Math.log(source.nextDouble()) < logRatio) {
          x.set(proposal, i * d);
          prior[i] = lp;
          loglik[i] = ll;
          accepted++;
        }
      }
    const rate = accepted / (n * steps);
    acceptance.push(rate);
    scale *= Math.exp(rate - 0.234);
    // Enough steps that a particle has moved with probability `correlation`.
    steps = Math.min(
      settings.maxSteps,
      Math.max(
        2,
        Math.ceil(Math.log(1 - settings.correlation) / Math.log(1 - Math.min(rate, 0.99))),
      ),
    );
  }
  return { particles: x, logEvidence, temperatures, acceptance };
};

export interface StateModel {
  readonly d: number;
  readonly initial: (source: Source, out: Float64Array) => void;
  readonly transition: (from: Float64Array, to: Float64Array, step: number, source: Source) => void;
  readonly logObservation: (state: Float64Array, step: number) => number;
}

export interface Filter {
  readonly logLikelihood: number;
  readonly mean: Float64Array;
  readonly variance: Float64Array;
  readonly effectiveSize: Float64Array;
  readonly particles: Float64Array;
  readonly weights: Float64Array;
}

/**
 * The bootstrap particle filter: propagate every particle through the
 * transition, weight by the observation density, and resample
 * systematically when the effective sample size falls below
 * `threshold · n`.
 */
// fallow-ignore-next-line complexity -- one filtering step with its summaries
export const particleFilter = (
  model: StateModel,
  steps: number,
  n: number,
  threshold: number,
  source: Source,
): Filter => {
  const { d } = model;
  let x = new Float64Array(n * d);
  let spare = new Float64Array(n * d);
  for (let i = 0; i < n; i++) model.initial(source, x.subarray(i * d, i * d + d));
  const logw = new Float64Array(n).fill(-Math.log(n));
  const w = new Float64Array(n).fill(1 / n);
  const index = new Int32Array(n);
  const mean = new Float64Array(steps * d);
  const variance = new Float64Array(steps * d);
  const ess = new Float64Array(steps);
  let logLikelihood = 0;
  for (let t = 0; t < steps; t++) {
    if (t > 0) {
      for (let i = 0; i < n; i++)
        model.transition(x.subarray(i * d, i * d + d), spare.subarray(i * d, i * d + d), t, source);
      [x, spare] = [spare, x];
    }
    for (let i = 0; i < n; i++)
      logw[i] = Math.log(w[i]!) + model.logObservation(x.subarray(i * d, i * d + d), t);
    logLikelihood += normalise(logw, w);
    for (let j = 0; j < d; j++) {
      let m = 0;
      for (let i = 0; i < n; i++) m += w[i]! * x[i * d + j]!;
      let v = 0;
      for (let i = 0; i < n; i++) v += w[i]! * (x[i * d + j]! - m) ** 2;
      mean[t * d + j] = m;
      variance[t * d + j] = v;
    }
    ess[t] = effectiveSize(w);
    if (ess[t]! < threshold * n && t < steps - 1) {
      systematic(w, source, index);
      gatherRows(x, index, d, spare);
      [x, spare] = [spare, x];
      w.fill(1 / n);
    }
  }
  return { logLikelihood, mean, variance, effectiveSize: ess, particles: x, weights: w };
};
