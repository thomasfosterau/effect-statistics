/**
 * Exponential smoothing state-space models with additive errors (ETS(A,·,·)):
 * simple, Holt's linear and damped trends, and additive seasonality, fitted
 * by maximum likelihood with the initial states, as statsmodels' `ETSModel`.
 *
 * @example
 * ```ts
 * import { Result } from "effect"
 * import * as Ets from "@thomasfosterau/effect-statistics/Ets"
 *
 * const sales = [200, 202, 205, 204, 208, 212, 211, 215, 219, 221, 224, 223, 228, 231]
 * const fitted = Result.getOrThrow(Ets.fit(sales, { trend: "additive", damped: true }))
 * Ets.forecast(fitted, 3).mean
 * ```
 *
 * @since 0.3.0
 */
import * as Result from "effect/Result";
import * as Kernel from "./internal/ets.ts";
import * as Fitting from "./internal/fitting.ts";
import * as Optimise from "./Optimise.ts";

/**
 * Which components the model has. Errors are additive.
 *
 * @category models
 * @since 0.3.0
 */
export interface Options {
  /** Default `"none"`. */
  readonly trend?: "none" | "additive";
  /** Damp the trend by `φ ∈ [0.8, 0.98]`. Default `false`. */
  readonly damped?: boolean;
  /** Default `"none"`. */
  readonly seasonal?: "none" | "additive";
  /** The season's length, needed with a seasonal component. */
  readonly period?: number;
  /** Stopping rules for the likelihood search. */
  readonly optimiser?: Optimise.GradientOptions;
}

/**
 * The smoothing parameters. `beta` is at most `alpha` and `gamma` at most
 * `1 − alpha`, as statsmodels bounds them; unused ones are `0` (`phi` is
 * `1` without damping).
 *
 * @category models
 * @since 0.3.0
 */
export interface Smoothing {
  readonly alpha: number;
  readonly beta: number;
  readonly gamma: number;
  readonly phi: number;
}

/**
 * Level, trend and seasonal states. `seasonal` is oldest first: the
 * initial states' first entry is the one used at the first observation,
 * and is fixed at `0` to identify the level.
 *
 * @category models
 * @since 0.3.0
 */
export interface States {
  readonly level: number;
  readonly trend: number;
  readonly seasonal: Float64Array;
}

/**
 * A fitted model.
 *
 * @category models
 * @since 0.3.0
 */
export interface Fit {
  readonly smoothing: Smoothing;
  readonly initial: States;
  /** The states after the last observation. */
  readonly final: States;
  /** One-step errors. */
  readonly residuals: Float64Array;
  /** The mean squared one-step error: the error variance's maximum-likelihood estimate. */
  readonly sigma2: number;
  readonly logLikelihood: number;
  /** Counts every initial seasonal and the variance, as statsmodels does. */
  readonly aic: number;
  readonly options: Options;
}

/**
 * Point forecasts and their variances.
 *
 * @category models
 * @since 0.3.0
 */
export interface Forecast {
  readonly mean: Float64Array;
  readonly variance: Float64Array;
}

const LOW = 1e-4;
const HIGH = 1 - 1e-4;
const logistic = (value: number) => 1 / (1 + Math.exp(-value));
const logit = (parameters: number) => Math.log(parameters / (1 - parameters));
const bounded = (value: number, low: number, high: number) => low + (high - low) * logistic(value);
const unbounded = (value: number, low: number, high: number) => logit((value - low) / (high - low));

interface Layout {
  readonly spec: Kernel.Spec;
  /** Search offsets; `-1` when absent. */
  readonly beta: number;
  readonly gamma: number;
  readonly phi: number;
  readonly level: number;
  readonly size: number;
}

const layout = (options: Options): Layout => {
  const trend = options.trend === "additive";
  const damped = trend && options.damped === true;
  const period = options.seasonal === "additive" ? (options.period ?? 0) : 0;
  if (options.seasonal === "additive" && !(Number.isInteger(period) && period >= 2))
    throw new RangeError("Ets: a seasonal model needs an integer period of at least 2");
  let next = 1;
  const take = (present: boolean) => (present ? next++ : -1);
  const beta = take(trend);
  const gamma = take(period > 0);
  const phi = take(damped);
  const level = next;
  return {
    spec: { trend, damped, period },
    beta,
    gamma,
    phi,
    level,
    size: level + 1 + (trend ? 1 : 0) + Math.max(0, period - 1),
  };
};

interface Decoded {
  readonly smoothing: Smoothing;
  readonly initial: States;
}

const decode = (item: Layout, design: ArrayLike<number>): Decoded => {
  const at = (row: number) => design[row] ?? 0;
  const alpha = bounded(at(0), LOW, HIGH);
  const period = item.spec.period;
  const first = item.level + (item.spec.trend ? 2 : 1);
  const seasonal = Float64Array.from({ length: period }, (_, row) =>
    row === 0 ? 0 : at(first + row - 1),
  );
  return {
    smoothing: {
      alpha,
      beta: item.beta < 0 ? 0 : alpha * bounded(at(item.beta), LOW, HIGH),
      gamma: item.gamma < 0 ? 0 : (1 - alpha) * bounded(at(item.gamma), LOW, HIGH),
      phi: item.phi < 0 ? 1 : bounded(at(item.phi), 0.8, 0.98),
    },
    initial: { level: at(item.level), trend: item.spec.trend ? at(item.level + 1) : 0, seasonal },
  };
};

const mean = (responses: ArrayLike<number>, from: number, to: number) =>
  Array.from({ length: to - from }, (_, row) => responses[from + row] ?? 0).reduce(
    (total, value) => total + value,
    0,
  ) /
  (to - from);

/** A starting slope: the change between the first two seasons' means, or the first step. */
const startingTrend = (responses: Float64Array, size: number, base: number) =>
  size > 0 && responses.length >= 2 * size
    ? (mean(responses, size, 2 * size) - base) / size
    : (responses[1] ?? 0) - (responses[0] ?? 0);

/** Starting values: smoothing as statsmodels' defaults, states from the first season or two. */
const start = (item: Layout, responses: Float64Array): Float64Array => {
  const design = new Float64Array(item.size);
  const period = item.spec.period;
  design[0] = unbounded(0.1, LOW, HIGH);
  if (item.beta >= 0) design[item.beta] = unbounded(0.1, LOW, HIGH);
  if (item.gamma >= 0) design[item.gamma] = unbounded(0.01 / 0.9, LOW, HIGH);
  if (item.phi >= 0) design[item.phi] = unbounded(0.95, 0.8, 0.98);
  const span = period > 0 ? period : Math.min(10, responses.length);
  const base = mean(responses, 0, span);
  const seasonal = Float64Array.from({ length: period }, (_, row) => (responses[row] ?? 0) - base);
  design[item.level] = base + (seasonal[0] ?? 0);
  if (item.spec.trend) design[item.level + 1] = startingTrend(responses, period, base);
  design.set(
    seasonal.subarray(1).map((scale) => scale - (seasonal[0] ?? 0)),
    item.level + (item.spec.trend ? 2 : 1),
  );
  return design;
};

/**
 * Fits the model by maximum likelihood, estimating the initial states
 * along with the smoothing parameters.
 *
 * @example
 * ```ts
 * import { Result } from "effect"
 * import * as Ets from "@thomasfosterau/effect-statistics/Ets"
 *
 * const flow = [1120, 1160, 963, 1210, 1160, 1160, 813, 1230, 1370, 1140, 995, 935, 1110, 994, 1020]
 * Result.map(Ets.fit(flow), (f) => f.smoothing.alpha)
 * ```
 *
 * @category fitting
 * @since 0.3.0
 */
export const fit = (
  responses: ArrayLike<number>,
  options: Options = {},
): Result.Result<Fit, Optimise.NotConvergedError> => {
  const series = Float64Array.from(responses);
  const count = series.length;
  const layoutResult = layout(options);
  const errors = new Float64Array(count);
  const negative = (design: Float64Array) => {
    const { initial, smoothing } = decode(layoutResult, design);
    Kernel.filter(layoutResult.spec, smoothing, initial, series, errors);
    const sse = errors.reduce((total, error) => total + error * error, 0);
    const value = (count / 2) * Math.log(sse / count);
    return Number.isFinite(value) ? value : Number.POSITIVE_INFINITY;
  };
  return Result.map(
    Fitting.minimise(negative, start(layoutResult, series), {
      gradientTolerance: 1e-6,
      maxIterations: 5000,
      ...options.optimiser,
    }),
    (design) => evaluate(series, decode(layoutResult, design), options),
  );
};

/**
 * The model at given smoothing parameters and initial states, without
 * fitting: its errors, likelihood and final states, ready to forecast.
 * Missing components' parameters are ignored.
 *
 * @example
 * ```ts
 * import * as Ets from "@thomasfosterau/effect-statistics/Ets"
 *
 * const y = [10, 12, 11, 13, 12, 14]
 * const model = Ets.evaluate(y, {
 *   smoothing: { alpha: 0.3, beta: 0, gamma: 0, phi: 1 },
 *   initial: { level: 10, trend: 0, seasonal: new Float64Array(0) },
 * })
 * model.logLikelihood
 * ```
 *
 * @category fitting
 * @since 0.3.0
 */
export const evaluate = (
  responses: ArrayLike<number>,
  parameters: { readonly smoothing: Smoothing; readonly initial: States },
  options: Options = {},
): Fit => {
  const { beta, gamma, phi, spec } = layout(options);
  const total = responses.length;
  const { initial } = parameters;
  if (initial.seasonal.length !== spec.period)
    throw new RangeError(`Ets.evaluate: needs ${spec.period} initial seasonals`);
  const smoothing: Smoothing = {
    alpha: parameters.smoothing.alpha,
    beta: beta < 0 ? 0 : parameters.smoothing.beta,
    gamma: gamma < 0 ? 0 : parameters.smoothing.gamma,
    phi: phi < 0 ? 1 : parameters.smoothing.phi,
  };
  const residuals = new Float64Array(total);
  const final = Kernel.filter(spec, smoothing, initial, responses, residuals);
  const sigma2 = residuals.reduce((result, residual) => result + residual * residual, 0) / total;
  const logLikelihood = (-total / 2) * (Math.log(2 * Math.PI * sigma2) + 1);
  const count = 1 + (beta >= 0 ? 1 : 0) + (gamma >= 0 ? 1 : 0) + (phi >= 0 ? 1 : 0);
  const states = 1 + (spec.trend ? 1 : 0) + spec.period;
  return {
    smoothing,
    initial,
    final,
    residuals,
    sigma2,
    logLikelihood,
    aic: -2 * logLikelihood + 2 * (count + states + 1),
    options,
  };
};

/**
 * Forecasts `horizon` steps ahead, with the variances of the forecast
 * errors (Hyndman et al., 2008, class 1).
 *
 * @example
 * ```ts
 * import { Result } from "effect"
 * import * as Ets from "@thomasfosterau/effect-statistics/Ets"
 *
 * const y = [10, 12, 11, 13, 12, 14, 13, 15, 14, 16, 15, 17]
 * const fitted = Result.getOrThrow(Ets.fit(y, { trend: "additive" }))
 * Ets.forecast(fitted, 4).variance // growing with the horizon
 * ```
 *
 * @category forecasting
 * @since 0.3.0
 */
export const forecast = (fitted: Fit, horizon: number): Forecast => {
  const { spec } = layout(fitted.options);
  const out = Kernel.forecast(spec, fitted.smoothing, fitted.final, horizon);
  return {
    mean: out.mean,
    variance: out.variance.map((varianceEntry) => varianceEntry * fitted.sigma2),
  };
};
