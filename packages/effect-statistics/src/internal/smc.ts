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
const normalise = (logw: Float64Array, weights: Float64Array): number => {
  let max = Number.NEGATIVE_INFINITY;
  for (let row = 0; row < logw.length; row++) if (logw[row]! > max) max = logw[row]!;
  if (max === Number.NEGATIVE_INFINITY) {
    weights.fill(1 / weights.length);
    return Number.NEGATIVE_INFINITY;
  }
  let total = 0;
  for (let row = 0; row < logw.length; row++) {
    weights[row] = Math.exp(logw[row]! - max);
    total += weights[row]!;
  }
  for (let row = 0; row < weights.length; row++) weights[row] = weights[row]! / total;
  return max + Math.log(total);
};

/** Kish's effective sample size of normalised weights. */
const effectiveSize = (weights: Float64Array): number => {
  let scale = 0;
  for (let row = 0; row < weights.length; row++) scale += weights[row]! * weights[row]!;
  return 1 / scale;
};

/** Systematic resampling: `index[i]` is the particle that copy `i` comes from. */
const systematic = (weights: Float64Array, source: Source, index: Int32Array): void => {
  const count = index.length;
  const quotient = source.nextDouble() / count;
  let cumulative = weights[0]!;
  let column = 0;
  for (let row = 0; row < count; row++) {
    const target = quotient + row / count;
    while (target > cumulative && column < weights.length - 1) cumulative += weights[++column]!;
    index[row] = column;
  }
};

/** Copies rows `index[i]` of `from` (each `dimensions` wide) into row `i` of `to`. */
const gatherRows = (
  from: Float64Array,
  index: Int32Array,
  dimensions: number,
  to: Float64Array,
): void => {
  for (let row = 0; row < index.length; row++)
    to.set(
      from.subarray(index[row]! * dimensions, index[row]! * dimensions + dimensions),
      row * dimensions,
    );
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
  weights: Float64Array,
): number => {
  const count = loglik.length;
  const ess = (bound: number) => {
    for (let row = 0; row < count; row++) logw[row] = (bound - beta) * loglik[row]!;
    normalise(logw, weights);
    return effectiveSize(weights);
  };
  if (ess(1) >= threshold * count) return 1;
  let lo = beta;
  let hi = 1;
  for (let inner = 0; inner < 60; inner++) {
    const mid = 0.5 * (lo + hi);
    if (ess(mid) >= threshold * count) lo = mid;
    else hi = mid;
  }
  return Math.max(lo, beta + 1e-12);
};

/** The particles' covariance, plus a ridge, as a lower Cholesky factor (or a scaled identity if it fails). */
const proposalFactor = (
  position: Float64Array,
  count: number,
  dimensions: number,
): Float64Array => {
  const mean = new Float64Array(dimensions);
  for (let row = 0; row < count; row++)
    for (let column = 0; column < dimensions; column++)
      mean[column] = mean[column]! + position[row * dimensions + column]! / count;
  const cov = new Float64Array(dimensions * dimensions);
  for (let row = 0; row < count; row++)
    for (let index = 0; index < dimensions; index++) {
      const da = position[row * dimensions + index]! - mean[index]!;
      for (let other = 0; other <= index; other++)
        cov[index * dimensions + other] =
          cov[index * dimensions + other]! +
          (da * (position[row * dimensions + other]! - mean[other]!)) / (count - 1);
    }
  for (let index = 0; index < dimensions; index++) {
    cov[index * dimensions + index] = cov[index * dimensions + index]! + 1e-10;
    for (let other = 0; other < index; other++)
      cov[other * dimensions + index] = cov[index * dimensions + other]!;
  }
  return Option.getOrElse(Linalg.cholesky(cov, dimensions), () =>
    Float64Array.from({ length: dimensions * dimensions }, (_, index) =>
      Math.floor(index / dimensions) === index % dimensions ? 1 : 0,
    ),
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
  const { d: dimensions } = model;
  const particles = settings.particles;
  let position = new Float64Array(particles * dimensions);
  let spare = new Float64Array(particles * dimensions);
  let prior = new Float64Array(particles);
  let loglik = new Float64Array(particles);
  for (let itemIndex = 0; itemIndex < particles; itemIndex++) {
    const row = position.subarray(itemIndex * dimensions, itemIndex * dimensions + dimensions);
    model.samplePrior(source, row);
    prior[itemIndex] = model.logPrior(row);
    loglik[itemIndex] = model.logLikelihood(row);
  }
  const logw = new Float64Array(particles);
  const weights = new Float64Array(particles);
  const index = new Int32Array(particles);
  const proposal = new Float64Array(dimensions);
  const standard = new Float64Array(dimensions);
  const temperatures = [0];
  const acceptance: Array<number> = [];
  let beta = 0;
  let logEvidence = 0;
  let scale = 2.38 / Math.sqrt(dimensions);
  let steps = settings.maxSteps;
  while (beta < 1) {
    const next = nextTemperature(loglik, beta, settings.threshold, logw, weights);
    for (let row = 0; row < particles; row++) logw[row] = (next - beta) * loglik[row]!;
    logEvidence += normalise(logw, weights) - Math.log(particles);
    beta = next;
    temperatures.push(beta);
    systematic(weights, source, index);
    gatherRows(position, index, dimensions, spare);
    [position, spare] = [spare, position];
    prior = Float64Array.from(index, (innerIndex) => prior[innerIndex]!);
    loglik = Float64Array.from(index, (innerIndex) => loglik[innerIndex]!);
    const factor = proposalFactor(position, particles, dimensions);
    let accepted = 0;
    for (let step = 0; step < steps; step++)
      for (let row = 0; row < particles; row++) {
        for (let inner = 0; inner < dimensions; inner++) standard[inner] = standardNormal(source);
        for (let value = 0; value < dimensions; value++) {
          let variance = 0;
          for (let other = 0; other <= value; other++)
            variance += factor[value * dimensions + other]! * standard[other]!;
          proposal[value] = position[row * dimensions + value]! + scale * variance;
        }
        const lp = model.logPrior(proposal);
        const ll = Number.isFinite(lp) ? model.logLikelihood(proposal) : Number.NEGATIVE_INFINITY;
        const logRatio = lp + beta * ll - (prior[row]! + beta * loglik[row]!);
        if (Math.log(source.nextDouble()) < logRatio) {
          position.set(proposal, row * dimensions);
          prior[row] = lp;
          loglik[row] = ll;
          accepted++;
        }
      }
    const rate = accepted / (particles * steps);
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
  return { particles: position, logEvidence, temperatures, acceptance };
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
  count: number,
  threshold: number,
  source: Source,
): Filter => {
  const { d: dimensions } = model;
  let position = new Float64Array(count * dimensions);
  let spare = new Float64Array(count * dimensions);
  for (let row = 0; row < count; row++)
    model.initial(source, position.subarray(row * dimensions, row * dimensions + dimensions));
  const logw = new Float64Array(count).fill(-Math.log(count));
  const fillResult = new Float64Array(count).fill(1 / count);
  const index = new Int32Array(count);
  const mean = new Float64Array(steps * dimensions);
  const variance = new Float64Array(steps * dimensions);
  const ess = new Float64Array(steps);
  let logLikelihood = 0;
  for (let step = 0; step < steps; step++) {
    if (step > 0) {
      for (let row = 0; row < count; row++)
        model.transition(
          position.subarray(row * dimensions, row * dimensions + dimensions),
          spare.subarray(row * dimensions, row * dimensions + dimensions),
          step,
          source,
        );
      [position, spare] = [spare, position];
    }
    for (let row = 0; row < count; row++)
      logw[row] =
        Math.log(fillResult[row]!) +
        model.logObservation(
          position.subarray(row * dimensions, row * dimensions + dimensions),
          step,
        );
    logLikelihood += normalise(logw, fillResult);
    for (let column = 0; column < dimensions; column++) {
      let size = 0;
      for (let row = 0; row < count; row++)
        size += fillResult[row]! * position[row * dimensions + column]!;
      let value = 0;
      for (let row = 0; row < count; row++)
        value += fillResult[row]! * (position[row * dimensions + column]! - size) ** 2;
      mean[step * dimensions + column] = size;
      variance[step * dimensions + column] = value;
    }
    ess[step] = effectiveSize(fillResult);
    if (ess[step]! < threshold * count && step < steps - 1) {
      systematic(fillResult, source, index);
      gatherRows(position, index, dimensions, spare);
      [position, spare] = [spare, position];
      fillResult.fill(1 / count);
    }
  }
  return {
    logLikelihood,
    mean,
    variance,
    effectiveSize: ess,
    particles: position,
    weights: fillResult,
  };
};
