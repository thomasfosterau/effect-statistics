/**
 * Sequential Monte Carlo: populations of weighted particles. Tempered SMC
 * moves a population from the prior to the posterior, handling multimodal
 * posteriors and estimating the model evidence; the particle filter tracks
 * the state of a non-linear or non-Gaussian state-space model, which
 * `StateSpace`'s Kalman filter cannot.
 *
 * @since 0.3.0
 */
import type { Source } from "./Distribution.ts";
import * as Draws from "./Draws.ts";
import * as Kernel from "./internal/smc.ts";

/**
 * A Bayesian model as SMC needs it: the prior's log density and a way to
 * draw from it, and the log likelihood, on the same coordinates.
 *
 * @category models
 * @since 0.3.0
 */
export interface TemperedModel {
  readonly logPrior: (x: Float64Array) => number;
  readonly logLikelihood: (x: Float64Array) => number;
  /** Writes one prior draw into `out`. */
  readonly samplePrior: (source: Source, out: Float64Array) => void;
}

/**
 * Options for `tempered`.
 *
 * @category models
 * @since 0.3.0
 */
export interface TemperedOptions {
  /** The parameters' names, one per coordinate. */
  readonly parameters: ReadonlyArray<string>;
  readonly source: Source;
  /** Default 2000. */
  readonly particles?: number;
  /** The share of effective particles each temperature step keeps. Default 0.5. */
  readonly threshold?: number;
  /** The most Metropolis sweeps per stage. Default 25. */
  readonly maxSteps?: number;
}

/**
 * The tempered population: the final particles as draws (one chain), the
 * log evidence `log p(y)` estimate, and each stage's temperature and
 * Metropolis acceptance rate.
 *
 * @category models
 * @since 0.3.0
 */
export interface Tempered {
  readonly draws: Draws.Draws;
  readonly logEvidence: number;
  readonly temperatures: ReadonlyArray<number>;
  readonly acceptance: ReadonlyArray<number>;
}

/**
 * Sequential Monte Carlo with likelihood tempering (Ching and Chen, 2007;
 * Del Moral, Doucet and Jasra, 2006), as PyMC's `sample_smc` runs it: from
 * prior draws, raise the likelihood's power step by step, each step as large
 * as keeps half the particles effective; reweight, resample, and move each
 * particle by random-walk Metropolis shaped by the population's covariance,
 * for as many sweeps as decorrelate it. The product of the steps' average
 * weights estimates the evidence, for comparing models.
 *
 * @example
 * ```ts
 * import * as Random from "@thomasfosterau/effect-ext/Random"
 * import * as Distribution from "@thomasfosterau/effect-statistics/Distribution"
 * import * as Smc from "@thomasfosterau/effect-statistics/Smc"
 *
 * // A normal mean with a N(0, 10²) prior, from three observations.
 * const prior = Distribution.normal(0, 10)
 * const ys = [1.2, 0.4, 2.2]
 * const run = Smc.tempered(
 *   {
 *     logPrior: (x) => prior.logDensity(x[0] ?? 0),
 *     logLikelihood: (x) => ys.reduce((s, y) => s + Distribution.normal(x[0] ?? 0, 1).logDensity(y), 0),
 *     samplePrior: (source, out) => {
 *       out[0] = prior.sample(source)
 *     },
 *   },
 *   { parameters: ["mu"], source: Random.philox(3) },
 * )
 * run.logEvidence
 * ```
 *
 * @category samplers
 * @since 0.3.0
 */
export const tempered = (model: TemperedModel, options: TemperedOptions): Tempered => {
  const length = options.parameters.length;
  const particles = options.particles ?? 2000;
  const run = Kernel.tempered(
    { d: length, ...model },
    {
      particles,
      threshold: options.threshold ?? 0.5,
      maxSteps: options.maxSteps ?? 25,
      correlation: 0.9,
    },
    options.source,
  );
  return {
    draws: Draws.make(1, particles, options.parameters, run.particles),
    logEvidence: run.logEvidence,
    temperatures: run.temperatures,
    acceptance: run.acceptance,
  };
};

/**
 * A state-space model for the particle filter: any initial distribution and
 * transition to draw from, and any observation density to evaluate.
 *
 * @category models
 * @since 0.3.0
 */
export interface StateModel {
  /** The state's dimension. */
  readonly dimension: number;
  /** Writes a draw of the state at step 0 into `out`. */
  readonly initial: (source: Source, out: Float64Array) => void;
  /** Writes a draw of the state at `step` into `to`, given the state `from` at `step − 1`. */
  readonly transition: (from: Float64Array, to: Float64Array, step: number, source: Source) => void;
  /** `log p(yₜ | state)` for the observations at `step` (0 when there are none). */
  readonly logObservation: (state: Float64Array, step: number) => number;
}

/**
 * Options for `particleFilter`.
 *
 * @category models
 * @since 0.3.0
 */
export interface FilterOptions {
  readonly source: Source;
  /** Default 1000. */
  readonly particles?: number;
  /** Resample when the effective sample size falls below this share. Default 0.5. */
  readonly threshold?: number;
}

/**
 * The filter's output: the log-likelihood estimate (unbiased on the natural
 * scale), the filtered mean and variance of each state at each step
 * (`mean[t * dimension + i]`), each step's effective sample size, and the
 * final weighted particles.
 *
 * @category models
 * @since 0.3.0
 */
export interface Filter {
  readonly logLikelihood: number;
  readonly mean: Float64Array;
  readonly variance: Float64Array;
  readonly effectiveSize: Float64Array;
  readonly particles: Float64Array;
  readonly weights: Float64Array;
}

/**
 * The bootstrap particle filter (Gordon, Salmond and Smith, 1993) with
 * systematic resampling whenever the effective sample size falls below
 * `threshold` of the particles. Its log-likelihood estimate is what
 * particle-marginal Metropolis–Hastings needs to fit the model's parameters.
 *
 * @example
 * ```ts
 * import * as Random from "@thomasfosterau/effect-ext/Random"
 * import * as Distribution from "@thomasfosterau/effect-statistics/Distribution"
 * import * as Smc from "@thomasfosterau/effect-statistics/Smc"
 *
 * // A random walk seen through Poisson counts.
 * const counts = [3, 5, 4, 9, 12]
 * const filter = Smc.particleFilter(
 *   {
 *     dimension: 1,
 *     initial: (source, out) => {
 *       out[0] = Distribution.normal(1, 1).sample(source)
 *     },
 *     transition: (from, to, _step, source) => {
 *       to[0] = (from[0] ?? 0) + Distribution.normal(0, 0.3).sample(source)
 *     },
 *     logObservation: (state, step) =>
 *       Distribution.poisson(Math.exp(state[0] ?? 0)).logDensity(counts[step] ?? 0),
 *   },
 *   counts.length,
 *   { source: Random.philox(4) },
 * )
 * filter.mean // the filtered log rate at each step
 * ```
 *
 * @category filtering
 * @since 0.3.0
 */
export const particleFilter = (model: StateModel, steps: number, options: FilterOptions): Filter =>
  Kernel.particleFilter(
    { d: model.dimension, ...model },
    steps,
    options.particles ?? 1000,
    options.threshold ?? 0.5,
    options.source,
  );
