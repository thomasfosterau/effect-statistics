/**
 * ARIMA models fitted by exact maximum likelihood, as R's `arima`: seasonal
 * orders, differencing handled in the state (a diffuse prior on the
 * differencing states), regressors with an intercept when nothing is
 * differenced, and forecasts with their standard errors.
 *
 * @example
 * ```ts
 * import { Result } from "effect"
 * import * as Arima from "@thomasfosterau/effect-statistics/Arima"
 *
 * const y = [2.4, 2.4, 2.4, 2.2, 2.1, 1.5, 2.3, 2.3, 2.5, 2.0, 1.9, 1.7, 2.2, 1.8, 3.2, 3.2, 2.7, 2.2, 2.2, 1.9]
 * const fitted = Result.getOrThrow(Arima.fit(y, { order: [1, 0, 0] }))
 * fitted.names // ["ar1", "intercept"]
 * Arima.forecast(fitted, 3).mean // the next three values
 * ```
 *
 * @since 0.3.0
 */
import * as Result from "effect/Result";
import * as Kernel from "./internal/arima.ts";
import * as Fitting from "./internal/fitting.ts";
import * as Linalg from "./Linalg.ts";
import * as Optimise from "./Optimise.ts";

/**
 * A model's orders. `order` is `[p, d, q]`; `seasonal.order` is `[P, D, Q]`
 * at lag `seasonal.period`.
 *
 * @category models
 * @since 0.3.0
 */
export interface Options {
  readonly order: readonly [p: number, d: number, q: number];
  readonly seasonal?: {
    readonly order: readonly [p: number, d: number, q: number];
    readonly period: number;
  };
  /** Regressors, one array per column, each as long as the series. */
  readonly xreg?: ReadonlyArray<ArrayLike<number>>;
  /** Whether to estimate a mean. Default: when the model differences nothing. */
  readonly includeMean?: boolean;
  /** Stopping rules for the likelihood search. */
  readonly optimiser?: Optimise.GradientOptions;
}

/**
 * A fitted model. `coefficients` follows R's order and names: `ar1…`,
 * `ma1…`, `sar1…`, `sma1…`, `intercept`, then `xreg1…`.
 *
 * @category models
 * @since 0.3.0
 */
export interface Fit {
  readonly names: ReadonlyArray<string>;
  readonly coefficients: Float64Array;
  /** The inverse of the observed information. */
  readonly covariance: Linalg.Matrix;
  readonly standardErrors: Float64Array;
  /** The innovation variance's maximum-likelihood estimate. */
  readonly sigma2: number;
  readonly logLikelihood: number;
  readonly aic: number;
  /** Standardised one-step innovations (`NaN` where the series is missing), as R's `residuals`. */
  readonly residuals: Float64Array;
  /** The observations the likelihood used: those present, less one per differencing lag. */
  readonly observations: number;
  readonly series: Float64Array;
  readonly options: Options;
}

/**
 * Point forecasts and their standard errors.
 *
 * @category models
 * @since 0.3.0
 */
export interface Forecast {
  readonly mean: Float64Array;
  readonly standardError: Float64Array;
}

interface Layout {
  readonly p: number;
  readonly q: number;
  readonly sp: number;
  readonly sq: number;
  readonly period: number;
  readonly delta: Float64Array;
  readonly regressors: ReadonlyArray<ArrayLike<number>>;
  readonly names: ReadonlyArray<string>;
}

const nonNegativeInteger = (count: number) => Number.isInteger(count) && count >= 0;

const NONE = { order: [0, 0, 0], period: 1 } as const;

const validate = (count: number, options: Options): void => {
  const seasonal = options.seasonal ?? NONE;
  const orders = [...options.order, ...seasonal.order];
  if (
    !orders.every(nonNegativeInteger) ||
    !(seasonal.period >= 1 && nonNegativeInteger(seasonal.period))
  )
    throw new RangeError("Arima: orders must be non-negative integers and the period positive");
  if (!(options.xreg ?? []).every((coefficients) => coefficients.length === count))
    throw new RangeError("Arima: each regressor must be as long as the series");
};

/** `prefix1`, `prefix2`, … for `count` coefficients. */
const label = (prefix: string, count: number): Array<string> =>
  Array.from({ length: count }, (_, row) => `${prefix}${row + 1}`);

const layout = (count: number, options: Options): Layout => {
  validate(count, options);
  const [parameters, dimensions, position] = options.order;
  const [sp, sd, sq] = options.seasonal?.order ?? [0, 0, 0];
  const period = options.seasonal?.period ?? 1;
  const xreg = options.xreg ?? [];
  const mean = options.includeMean ?? dimensions + sd === 0;
  const regressors = mean ? [Float64Array.from({ length: count }, () => 1), ...xreg] : xreg;
  return {
    p: parameters,
    q: position,
    sp,
    sq,
    period,
    delta: Kernel.differencing(dimensions, sd, period),
    regressors,
    names: [
      ...label("ar", parameters),
      ...label("ma", position),
      ...label("sar", sp),
      ...label("sma", sq),
      ...(mean ? ["intercept"] : []),
      ...label("xreg", xreg.length),
    ],
  };
};

const arma = (item: Layout, theta: ArrayLike<number>) => {
  const at = (from: number, count: number) =>
    Float64Array.from({ length: count }, (_, row) => theta[from + row] ?? 0);
  return {
    phi: Kernel.expandAr(at(0, item.p), at(item.p + item.q, item.sp), item.period),
    theta: Kernel.expandMa(at(item.p, item.q), at(item.p + item.q + item.sp, item.sq), item.period),
  };
};

const regressed = (
  item: Layout,
  responses: Float64Array,
  theta: ArrayLike<number>,
): Float64Array => {
  const sum = item.p + item.q + item.sp + item.sq;
  return responses.map((value, index) =>
    item.regressors.reduce(
      (total, regressor, column) => total - (theta[sum + column] ?? 0) * (regressor[index] ?? 0),
      value,
    ),
  );
};

const evaluate = (item: Layout, responses: Float64Array, theta: ArrayLike<number>) => {
  const { phi, theta: ma } = arma(item, theta);
  const model = Kernel.model(phi, ma, item.delta);
  return { model, like: Kernel.likelihood(model, regressed(item, responses, theta)) };
};

/** The concentrated objective `½ log(ssq / ν) + ½ Σ log Fₜ / ν`, as R's `armafn`. */
const objective = (item: Layout, responses: Float64Array) => (theta: ArrayLike<number>) => {
  const { like } = evaluate(item, responses, theta);
  const value = 0.5 * Math.log(like.ssq / like.nu) + (0.5 * like.sumlog) / like.nu;
  return Number.isFinite(value) ? value : Number.POSITIVE_INFINITY;
};

/** Natural parameters from the search's: each AR block through `tanh` and Durbin–Levinson. */
const natural = (item: Layout, raw: ArrayLike<number>): Float64Array => {
  const out = Float64Array.from(raw);
  out.set(Kernel.stationary(Float64Array.from({ length: item.p }, (_, row) => raw[row] ?? 0)), 0);
  const sum = item.p + item.q;
  out.set(
    Kernel.stationary(Float64Array.from({ length: item.sp }, (_, row) => raw[sum + row] ?? 0)),
    sum,
  );
  return out;
};

/** Least-squares starting values for the regression coefficients, on the differenced series. */
const startingRegression = (item: Layout, responses: Float64Array): Float64Array => {
  const length = item.regressors.length;
  if (length === 0) return new Float64Array(0);
  const difference = (values: ArrayLike<number>) =>
    Float64Array.from({ length: responses.length - item.delta.length }, (_, row) => {
      const sum = row + item.delta.length;
      return item.delta.reduce(
        (total, deltaEntry, index) => total - deltaEntry * (values[sum - index - 1] ?? 0),
        values[sum] ?? 0,
      );
    });
  const target = difference(responses);
  const columns = item.regressors.map(difference);
  const keep = Array.from({ length: target.length }, (_, row) => row).filter(
    (row) =>
      Number.isFinite(target[row]) && columns.every((column) => Number.isFinite(column[row])),
  );
  const design = Linalg.make(
    keep.length,
    length,
    Float64Array.from(
      { length: keep.length * length },
      (_, index) => columns[index % length]?.[keep[Math.floor(index / length)] ?? 0] ?? 0,
    ),
  );
  return Result.match(
    Linalg.leastSquares(
      design,
      keep.map((row) => target[row] ?? 0),
    ),
    {
      onSuccess: (fit) => Float64Array.from(fit.solution),
      onFailure: () => new Float64Array(length),
    },
  );
};

/**
 * Fits an ARIMA model by exact maximum likelihood. The AR polynomials are
 * kept stationary during the search; standard errors come from the
 * numerical Hessian at the optimum.
 *
 * @example
 * ```ts
 * import { Result } from "effect"
 * import * as Arima from "@thomasfosterau/effect-statistics/Arima"
 *
 * const y = Array.from({ length: 60 }, (_, t) => 100 + 2 * t + 5 * Math.sin(t / 3))
 * const fitted = Arima.fit(y, { order: [1, 1, 0] })
 * Result.map(fitted, (f) => f.sigma2)
 * ```
 *
 * @category fitting
 * @since 0.3.0
 */
export const fit = (
  responses: ArrayLike<number>,
  options: Options,
): Result.Result<Fit, Optimise.NotConvergedError> => {
  const series = Float64Array.from(responses);
  const layoutResult = layout(series.length, options);
  const arms = layoutResult.p + layoutResult.q + layoutResult.sp + layoutResult.sq;
  const transform = objective(layoutResult, series);
  const search = (raw: Float64Array) => transform(natural(layoutResult, raw));
  const start = new Float64Array(arms + layoutResult.regressors.length);
  start.set(startingRegression(layoutResult, series), arms);
  return Result.map(Fitting.minimise(search, start, options.optimiser ?? {}), (design) =>
    summarise(layoutResult, series, natural(layoutResult, design), options),
  );
};

const summarise = (
  item: Layout,
  series: Float64Array,
  coefficients: Float64Array,
  options: Options,
): Fit => {
  const { like } = evaluate(item, series, coefficients);
  const observations = series.filter(Number.isFinite).length - item.delta.length;
  const value = 0.5 * Math.log(like.ssq / like.nu) + (0.5 * like.sumlog) / like.nu;
  const hessian = Optimise.numericalHessian(objective(item, series), coefficients);
  const covariance = Result.getOrElse(
    Linalg.inverse(
      Linalg.make(
        hessian.rows,
        hessian.cols,
        hessian.data.map((h) => h * observations),
      ),
    ),
    () =>
      Linalg.make(
        hessian.rows,
        hessian.cols,
        new Float64Array(hessian.data.length).fill(Number.NaN),
      ),
  );
  const minus2ll = 2 * observations * value + observations + observations * Math.log(2 * Math.PI);
  return {
    names: item.names,
    coefficients,
    covariance,
    standardErrors: Float64Array.from({ length: coefficients.length }, (_, row) =>
      Math.sqrt(Linalg.get(covariance, row, row)),
    ),
    sigma2: like.ssq / observations,
    logLikelihood: -0.5 * minus2ll,
    aic: minus2ll + 2 * coefficients.length + 2,
    residuals: like.residuals,
    observations,
    series,
    options,
  };
};

/**
 * Forecasts `horizon` steps past the end of the series, as R's
 * `predict.Arima`. A model with regressors needs their future values,
 * one array per column, each `horizon` long.
 *
 * @example
 * ```ts
 * import { Result } from "effect"
 * import * as Arima from "@thomasfosterau/effect-statistics/Arima"
 *
 * const y = [5.1, 5.4, 5.0, 5.6, 5.9, 5.5, 6.0, 6.3, 6.1, 6.6, 6.9, 6.7]
 * const fitted = Result.getOrThrow(Arima.fit(y, { order: [0, 1, 1] }))
 * Arima.forecast(fitted, 4).standardError // widening with the horizon
 * ```
 *
 * @category forecasting
 * @since 0.3.0
 */
export const forecast = (
  fitted: Fit,
  horizon: number,
  xreg: ReadonlyArray<ArrayLike<number>> = [],
): Forecast => {
  const layoutResult = layout(fitted.series.length, fitted.options);
  const { model } = evaluate(layoutResult, fitted.series, fitted.coefficients);
  const ahead = Kernel.forecast(model, horizon);
  const sum = layoutResult.p + layoutResult.q + layoutResult.sp + layoutResult.sq;
  const future =
    layoutResult.regressors.length > xreg.length
      ? [Float64Array.from({ length: horizon }, () => 1), ...xreg]
      : xreg;
  if (
    future.length !== layoutResult.regressors.length ||
    future.some((coefficients) => coefficients.length < horizon)
  )
    throw new RangeError("Arima.forecast: give each regressor's future values");
  return {
    mean: ahead.mean.map((meanEntry, h) =>
      future.reduce(
        (total, coefficients, index) =>
          total + (fitted.coefficients[sum + index] ?? 0) * (coefficients[h] ?? 0),
        meanEntry,
      ),
    ),
    standardError: ahead.variance.map((varianceEntry) => Math.sqrt(varianceEntry * fitted.sigma2)),
  };
};
