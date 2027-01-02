/**
 * Linear Gaussian state-space models: the Kalman filter, the fixed-interval
 * smoother, forecasts and maximum-likelihood fitting. Observations are
 * scalars, each with its own loading, variance and offset, so a step can
 * have several (polls on the same day) or none (a missing value).
 *
 * @example
 * ```ts
 * import * as StateSpace from "@thomasfosterau/effect-statistics/StateSpace"
 *
 * // A voting-intention level, with the second pollster's house effect.
 * const model = StateSpace.localLevel({
 *   levelVariance: 0.2,
 *   initialMean: 40,
 *   initialVariance: 25,
 *   houses: 2,
 *   houseVariance: 4,
 * })
 * const polls = [
 *   StateSpace.poll(model, { step: 0, value: 41, variance: 2, house: 0 }),
 *   StateSpace.poll(model, { step: 3, value: 44, variance: 2, house: 1 }),
 *   StateSpace.poll(model, { step: 3, value: 41.5, variance: 1.5, house: 0 }),
 * ]
 * const { smoothed } = StateSpace.smooth(model, 7, polls)
 * StateSpace.series(smoothed, 0).mean // the level on each of 7 days
 * ```
 *
 * @since 0.2.0
 */
import * as Array from "effect/Array";
import * as Order from "effect/Order";
import * as Result from "effect/Result";
import * as Kernel from "./internal/stateSpace.ts";
import * as Linalg from "./Linalg.ts";
import * as Optimise from "./Optimise.ts";

/**
 * `αₜ₊₁ = T αₜ + c + ηₜ` with `ηₜ ~ N(0, Q)`, starting from
 * `α₀ ~ N(initialMean, initialCovariance)`.
 *
 * @category models
 * @since 0.2.0
 */
export interface Model {
  /** `T`, m × m. */
  readonly transition: Linalg.Matrix;
  /** `Q`, m × m: the state noise's covariance. */
  readonly stateCovariance: Linalg.Matrix;
  /** `c`. Default zero. */
  readonly stateIntercept?: ArrayLike<number>;
  readonly initialMean: ArrayLike<number>;
  readonly initialCovariance: Linalg.Matrix;
}

/**
 * One scalar observation `y = z · αₜ + d + ε`, `ε ~ N(0, variance)`, at step
 * `step`. A `NaN` value is missing and skipped.
 *
 * @category models
 * @since 0.2.0
 */
export interface Observation {
  readonly step: number;
  /** `z`, one entry per state. */
  readonly loading: ArrayLike<number>;
  readonly value: number;
  readonly variance: number;
  /** `d`. Default 0. */
  readonly offset?: number;
}

/**
 * Gaussian state estimates at successive steps: `mean[t * m + i]` and
 * `covariance[t * m * m + i * m + j]`.
 *
 * @category models
 * @since 0.2.0
 */
export interface States {
  readonly steps: number;
  readonly dimension: number;
  readonly mean: Float64Array;
  readonly covariance: Float64Array;
}

/**
 * The filter's output: `predicted` before each step's observations (with one
 * more step, the forecast for the step after the last), `filtered` after them.
 *
 * @category models
 * @since 0.2.0
 */
export interface Filtered {
  readonly predicted: States;
  readonly filtered: States;
  readonly logLikelihood: number;
}

/**
 * The filter's output plus the smoothed states, given every observation.
 *
 * @category models
 * @since 0.2.0
 */
export interface Smoothed extends Filtered {
  readonly smoothed: States;
}

const fail = (reason: string): never => {
  throw new Linalg.DimensionError({ operation: "StateSpace", reason });
};

const square = (name: string, matrix: Linalg.Matrix, size: number): Float64Array => {
  if (matrix.rows !== size || matrix.cols !== size) fail(`${name} must be ${size} × ${size}`);
  return matrix.data;
};

const vector = (name: string, size: number, values?: ArrayLike<number>): Float64Array => {
  if (values !== undefined && values.length !== size) fail(`${name} must have ${size} entries`);
  return Float64Array.from({ length: size }, (_, row) => values?.[row] ?? 0);
};

const compile = (model: Model): Kernel.Model => {
  const rows = model.transition.rows;
  return {
    m: rows,
    transition: square("transition", model.transition, rows),
    intercept: vector("stateIntercept", rows, model.stateIntercept),
    covariance: square("stateCovariance", model.stateCovariance, rows),
    initialMean: vector("initialMean", rows, model.initialMean),
    initialCovariance: square("initialCovariance", model.initialCovariance, rows),
  };
};

const byStep = Order.mapInput(Order.Number, (observation: Observation) => observation.step);

const compileObservations = (
  size: number,
  steps: number,
  observations: ReadonlyArray<Observation>,
): Kernel.Observations => {
  const sorted = Array.sort(observations, byStep);
  const count = sorted.length;
  const loading = new Float64Array(count * size);
  Array.forEach(sorted, (observation, index) => {
    if (!Number.isInteger(observation.step) || observation.step < 0 || observation.step >= steps) {
      fail(`observation step ${observation.step} outside [0, ${steps})`);
    }
    if (observation.loading.length !== size)
      fail(`an observation's loading must have ${size} entries`);
    loading.set(globalThis.Array.from(observation.loading), index * size);
  });
  return {
    count,
    step: Int32Array.from(sorted, (observation) => observation.step),
    loading,
    value: Float64Array.from(sorted, (observation) => observation.value),
    variance: Float64Array.from(sorted, (observation) => observation.variance),
    offset: Float64Array.from(sorted, (observation) => observation.offset ?? 0),
  };
};

const states = (
  steps: number,
  dimension: number,
  mean: Float64Array,
  covariance: Float64Array,
) => ({
  steps,
  dimension,
  mean,
  covariance,
});

const run = (model: Model, steps: number, observations: ReadonlyArray<Observation>) => {
  const compiled = compile(model);
  const obs = compileObservations(compiled.m, steps, observations);
  return { compiled, obs, kernel: Kernel.filter(compiled, steps, obs) };
};

const toFiltered = (filtered: Kernel.Filtered): Filtered => ({
  predicted: states(
    filtered.steps + 1,
    filtered.m,
    filtered.predictedMean,
    filtered.predictedCovariance,
  ),
  filtered: states(filtered.steps, filtered.m, filtered.filteredMean, filtered.filteredCovariance),
  logLikelihood: filtered.logLikelihood,
});

/**
 * Runs the Kalman filter over `steps` steps, processing each observation on
 * its own (the univariate treatment), and returns the predicted and filtered
 * states with the log-likelihood. Throws a `DimensionError` when a matrix or
 * an observation does not fit the model, or a step is out of range.
 *
 * @example
 * ```ts
 * import * as StateSpace from "@thomasfosterau/effect-statistics/StateSpace"
 *
 * const model = StateSpace.localLevel({ levelVariance: 1, initialMean: 0, initialVariance: 100 })
 * const observations = [3, 4, Number.NaN, 6].map((value, step) =>
 *   StateSpace.poll(model, { step, value, variance: 2 }),
 * )
 * StateSpace.filter(model, 4, observations).logLikelihood
 * ```
 *
 * @category filtering
 * @since 0.2.0
 */
export const filter = (
  model: Model,
  steps: number,
  observations: ReadonlyArray<Observation>,
): Filtered => toFiltered(run(model, steps, observations).kernel);

/**
 * The filter, then the fixed-interval smoother (Durbin and Koopman's
 * backward recursion, which inverts no matrix): each step's state given
 * every observation, before and after it.
 *
 * @example
 * ```ts
 * import * as StateSpace from "@thomasfosterau/effect-statistics/StateSpace"
 *
 * const model = StateSpace.localLevel({ levelVariance: 1, initialMean: 0, initialVariance: 100 })
 * const observations = [3, 4, Number.NaN, 6].map((value, step) =>
 *   StateSpace.poll(model, { step, value, variance: 2 }),
 * )
 * StateSpace.series(StateSpace.smooth(model, 4, observations).smoothed, 0).mean // step 2 is interpolated
 * ```
 *
 * @category filtering
 * @since 0.2.0
 */
export const smooth = (
  model: Model,
  steps: number,
  observations: ReadonlyArray<Observation>,
): Smoothed => {
  const { compiled, kernel, obs } = run(model, steps, observations);
  const smoothed = Kernel.smooth(compiled, obs, kernel);
  return {
    ...toFiltered(kernel),
    smoothed: states(steps, compiled.m, smoothed.mean, smoothed.covariance),
  };
};

/**
 * The states `horizon` steps on from the filter's last prediction: the first
 * is `filtered.predicted`'s last step, the forecast for the step after the
 * data.
 *
 * @example
 * ```ts
 * import * as StateSpace from "@thomasfosterau/effect-statistics/StateSpace"
 *
 * const model = StateSpace.localLevel({ levelVariance: 1, initialMean: 0, initialVariance: 100 })
 * const filtered = StateSpace.filter(model, 2, [
 *   StateSpace.poll(model, { step: 0, value: 3, variance: 2 }),
 *   StateSpace.poll(model, { step: 1, value: 4, variance: 2 }),
 * ])
 * StateSpace.series(StateSpace.forecast(model, filtered, 5), 0).standardDeviation // widening
 * ```
 *
 * @category filtering
 * @since 0.2.0
 */
export const forecast = (model: Model, filtered: Filtered, horizon: number): States => {
  const compiled = compile(model);
  const { m: size } = compiled;
  const { predicted } = filtered;
  const last = predicted.steps - 1;
  const mean = new Float64Array(horizon * size);
  const covariance = new Float64Array(horizon * size * size);
  if (horizon > 0) {
    mean.set(predicted.mean.subarray(last * size, (last + 1) * size));
    covariance.set(predicted.covariance.subarray(last * size * size, (last + 1) * size * size));
  }
  const propagated = Kernel.filter(
    {
      ...compiled,
      initialMean: mean.slice(0, size),
      initialCovariance: covariance.slice(0, size * size),
    },
    Math.max(0, horizon - 1),
    compileObservations(size, 0, []),
  );
  mean.set(propagated.predictedMean.subarray(0, horizon * size));
  covariance.set(propagated.predictedCovariance.subarray(0, horizon * size * size));
  return states(horizon, size, mean, covariance);
};

/**
 * One state component over time.
 *
 * @category models
 * @since 0.2.0
 */
export interface Series {
  readonly mean: Float64Array;
  readonly standardDeviation: Float64Array;
}

/**
 * State component `row`'s mean and standard deviation at every step.
 *
 * @example
 * ```ts
 * import * as StateSpace from "@thomasfosterau/effect-statistics/StateSpace"
 *
 * const model = StateSpace.localLevel({ levelVariance: 1, initialMean: 0, initialVariance: 100 })
 * const { filtered } = StateSpace.filter(model, 1, [StateSpace.poll(model, { step: 0, value: 3, variance: 2 })])
 * StateSpace.series(filtered, 0) // { mean: [≈2.94], standardDeviation: [≈1.40] }
 * ```
 *
 * @category accessors
 * @since 0.2.0
 */
export const series = (estimates: States, row: number): Series => {
  const dimension = estimates.dimension;
  return {
    mean: Float64Array.from(
      { length: estimates.steps },
      (_, index) => estimates.mean[index * dimension + row] ?? 0,
    ),
    standardDeviation: Float64Array.from({ length: estimates.steps }, (_, index) =>
      Math.sqrt(
        Math.max(
          0,
          estimates.covariance[index * dimension * dimension + row * dimension + row] ?? 0,
        ),
      ),
    ),
  };
};

/**
 * Options for `localLevel`.
 *
 * @category constructors
 * @since 0.2.0
 */
export interface LocalLevelOptions {
  /** The level's random-walk variance per step. */
  readonly levelVariance: number;
  readonly initialMean: number;
  readonly initialVariance: number;
  /** A drift added to the level each step. Default 0. */
  readonly drift?: number;
  /** Pollsters (or other sources) with a constant house effect. Default 0. */
  readonly houses?: number;
  /** The prior variance of each house effect, around zero. */
  readonly houseVariance?: number;
}

/**
 * A random-walk level plus a constant effect per house: the state is
 * `[level, house₀, house₁, …]`. Use `poll` to observe it.
 *
 * @example
 * ```ts
 * import * as StateSpace from "@thomasfosterau/effect-statistics/StateSpace"
 *
 * StateSpace.localLevel({ levelVariance: 0.1, initialMean: 35, initialVariance: 25, houses: 3, houseVariance: 4 })
 *   .transition.rows // 4
 * ```
 *
 * @category constructors
 * @since 0.2.0
 */
export const localLevel = (options: LocalLevelOptions): Model => {
  const houses = options.houses ?? 0;
  const sum = 1 + houses;
  const noise = new Float64Array(sum);
  noise[0] = options.levelVariance;
  const prior = new Float64Array(sum).fill(options.houseVariance ?? 0);
  prior[0] = options.initialVariance;
  const intercept = new Float64Array(sum);
  intercept[0] = options.drift ?? 0;
  const initialMean = new Float64Array(sum);
  initialMean[0] = options.initialMean;
  return {
    transition: Linalg.identity(sum),
    stateCovariance: Linalg.diagonal(noise),
    stateIntercept: intercept,
    initialMean,
    initialCovariance: Linalg.diagonal(prior),
  };
};

/**
 * A poll of a `localLevel` model: the level plus the house's effect, when
 * there is a house.
 *
 * @category constructors
 * @since 0.2.0
 */
export interface Poll {
  readonly step: number;
  readonly value: number;
  /** The poll's sampling variance, such as `p (1 − p) / n` on the share's scale. */
  readonly variance: number;
  readonly house?: number;
}

/**
 * An observation of a `localLevel` model's level, through `reading.house`'s
 * effect when given.
 *
 * @example
 * ```ts
 * import * as StateSpace from "@thomasfosterau/effect-statistics/StateSpace"
 *
 * const model = StateSpace.localLevel({ levelVariance: 0.1, initialMean: 35, initialVariance: 25, houses: 2, houseVariance: 4 })
 * StateSpace.poll(model, { step: 4, value: 37, variance: 1.8, house: 1 }).loading // [1, 0, 1]
 * ```
 *
 * @category constructors
 * @since 0.2.0
 */
export const poll = (model: Model, reading: Poll): Observation => {
  const loading = new Float64Array(model.transition.rows);
  loading[0] = 1;
  if (reading.house !== undefined) {
    if (reading.house < 0 || reading.house + 1 >= loading.length) fail(`no house ${reading.house}`);
    loading[reading.house + 1] = 1;
  }
  return { step: reading.step, loading, value: reading.value, variance: reading.variance };
};

/**
 * A maximum-likelihood fit: the parameters, the model they build, and the
 * filter's output at them.
 *
 * @category fitting
 * @since 0.2.0
 */
export interface Fit extends Filtered {
  readonly parameters: Float64Array;
  readonly model: Model;
}

/**
 * Fits a model's free parameters by maximum likelihood: `build` makes a
 * model from an unconstrained vector (take logs of variances), and L-BFGS
 * minimises the negative log-likelihood with central-difference gradients.
 *
 * @example
 * ```ts
 * import { Result } from "effect"
 * import * as StateSpace from "@thomasfosterau/effect-statistics/StateSpace"
 *
 * const values = [41, 42.5, 40.8, 43, 44.1, 43.2, 45, 44.4]
 * const fitted = StateSpace.fit(
 *   ([logLevel = 0, logNoise = 0]) => {
 *     const model = StateSpace.localLevel({ levelVariance: Math.exp(logLevel), initialMean: 40, initialVariance: 100 })
 *     return { model, observations: values.map((value, step) => StateSpace.poll(model, { step, value, variance: Math.exp(logNoise) })) }
 *   },
 *   values.length,
 *   [0, 0],
 * )
 * Result.map(fitted, (f) => globalThis.Array.from(f.parameters, Math.exp)) // the two variances
 * ```
 *
 * @category fitting
 * @since 0.2.0
 */
export const fit = (
  build: (parameters: Float64Array) => {
    readonly model: Model;
    readonly observations: ReadonlyArray<Observation>;
  },
  steps: number,
  start: ArrayLike<number>,
  options: Optimise.GradientOptions = {},
): Result.Result<Fit, Optimise.NotConvergedError> => {
  const negative = (design: Float64Array) => {
    const { model, observations } = build(design);
    const ll = run(model, steps, observations).kernel.logLikelihood;
    return Number.isFinite(ll) ? -ll : Number.POSITIVE_INFINITY;
  };
  return Result.map(
    Optimise.lbfgs(
      (design, gradient) => {
        gradient.set(Optimise.numericalGradient(negative, design));
        return negative(design);
      },
      start,
      options,
    ),
    (minimum) => {
      const { model, observations } = build(minimum.x);
      return { ...filter(model, steps, observations), parameters: minimum.x, model };
    },
  );
};
