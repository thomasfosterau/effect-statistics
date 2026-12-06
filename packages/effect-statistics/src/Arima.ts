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

const nonNegativeInteger = (n: number) => Number.isInteger(n) && n >= 0;

const NONE = { order: [0, 0, 0], period: 1 } as const;

const validate = (n: number, options: Options): void => {
  const seasonal = options.seasonal ?? NONE;
  const orders = [...options.order, ...seasonal.order];
  if (
    !orders.every(nonNegativeInteger) ||
    !(seasonal.period >= 1 && nonNegativeInteger(seasonal.period))
  )
    throw new RangeError("Arima: orders must be non-negative integers and the period positive");
  if (!(options.xreg ?? []).every((c) => c.length === n))
    throw new RangeError("Arima: each regressor must be as long as the series");
};

const layout = (n: number, options: Options): Layout => {
  validate(n, options);
  const [p, d, q] = options.order;
  const [sp, sd, sq] = options.seasonal?.order ?? [0, 0, 0];
  const period = options.seasonal?.period ?? 1;
  const xreg = options.xreg ?? [];
  const mean = options.includeMean ?? d + sd === 0;
  const regressors = mean ? [Float64Array.from({ length: n }, () => 1), ...xreg] : xreg;
  const label = (prefix: string, k: number) =>
    Array.from({ length: k }, (_, i) => `${prefix}${i + 1}`);
  return {
    p,
    q,
    sp,
    sq,
    period,
    delta: Kernel.differencing(d, sd, period),
    regressors,
    names: [
      ...label("ar", p),
      ...label("ma", q),
      ...label("sar", sp),
      ...label("sma", sq),
      ...(mean ? ["intercept"] : []),
      ...label("xreg", xreg.length),
    ],
  };
};

const arma = (l: Layout, theta: ArrayLike<number>) => {
  const at = (from: number, k: number) =>
    Float64Array.from({ length: k }, (_, i) => theta[from + i] ?? 0);
  return {
    phi: Kernel.expandAr(at(0, l.p), at(l.p + l.q, l.sp), l.period),
    theta: Kernel.expandMa(at(l.p, l.q), at(l.p + l.q + l.sp, l.sq), l.period),
  };
};

const regressed = (l: Layout, y: Float64Array, theta: ArrayLike<number>): Float64Array => {
  const k = l.p + l.q + l.sp + l.sq;
  return y.map((v, t) =>
    l.regressors.reduce((s, c, j) => s - (theta[k + j] ?? 0) * (c[t] ?? 0), v),
  );
};

const evaluate = (l: Layout, y: Float64Array, theta: ArrayLike<number>) => {
  const { phi, theta: ma } = arma(l, theta);
  const model = Kernel.model(phi, ma, l.delta);
  return { model, like: Kernel.likelihood(model, regressed(l, y, theta)) };
};

/** The concentrated objective `½ log(ssq / ν) + ½ Σ log Fₜ / ν`, as R's `armafn`. */
const objective = (l: Layout, y: Float64Array) => (theta: ArrayLike<number>) => {
  const { like } = evaluate(l, y, theta);
  const value = 0.5 * Math.log(like.ssq / like.nu) + (0.5 * like.sumlog) / like.nu;
  return Number.isFinite(value) ? value : Number.POSITIVE_INFINITY;
};

/** Natural parameters from the search's: each AR block through `tanh` and Durbin–Levinson. */
const natural = (l: Layout, raw: ArrayLike<number>): Float64Array => {
  const out = Float64Array.from(raw);
  out.set(Kernel.stationary(Float64Array.from({ length: l.p }, (_, i) => raw[i] ?? 0)), 0);
  const s = l.p + l.q;
  out.set(Kernel.stationary(Float64Array.from({ length: l.sp }, (_, i) => raw[s + i] ?? 0)), s);
  return out;
};

/** Least-squares starting values for the regression coefficients, on the differenced series. */
const startingRegression = (l: Layout, y: Float64Array): Float64Array => {
  const k = l.regressors.length;
  if (k === 0) return new Float64Array(0);
  const difference = (x: ArrayLike<number>) =>
    Float64Array.from({ length: y.length - l.delta.length }, (_, i) => {
      const t = i + l.delta.length;
      return l.delta.reduce((s, c, j) => s - c * (x[t - j - 1] ?? 0), x[t] ?? 0);
    });
  const rows = difference(y).length;
  const columns = l.regressors.map(difference);
  const keep = Array.from({ length: rows }, (_, i) => i).filter(
    (i) => Number.isFinite(difference(y)[i]) && columns.every((c) => Number.isFinite(c[i])),
  );
  const design = Linalg.make(
    keep.length,
    k,
    Float64Array.from(
      { length: keep.length * k },
      (_, e) => columns[e % k]?.[keep[Math.floor(e / k)] ?? 0] ?? 0,
    ),
  );
  const target = difference(y);
  return Result.match(
    Linalg.leastSquares(
      design,
      keep.map((i) => target[i] ?? 0),
    ),
    { onSuccess: (fit) => Float64Array.from(fit.solution), onFailure: () => new Float64Array(k) },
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
  y: ArrayLike<number>,
  options: Options,
): Result.Result<Fit, Optimise.NotConvergedError> => {
  const series = Float64Array.from(y);
  const l = layout(series.length, options);
  const arms = l.p + l.q + l.sp + l.sq;
  const f = objective(l, series);
  const search = (raw: Float64Array) => f(natural(l, raw));
  const start = new Float64Array(arms + l.regressors.length);
  start.set(startingRegression(l, series), arms);
  return Result.map(Fitting.minimise(search, start, options.optimiser ?? {}), (x) =>
    summarise(l, series, natural(l, x), options),
  );
};

const summarise = (
  l: Layout,
  series: Float64Array,
  coefficients: Float64Array,
  options: Options,
): Fit => {
  const { like } = evaluate(l, series, coefficients);
  const observations = series.filter(Number.isFinite).length - l.delta.length;
  const value = 0.5 * Math.log(like.ssq / like.nu) + (0.5 * like.sumlog) / like.nu;
  const hessian = Optimise.numericalHessian(objective(l, series), coefficients);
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
    names: l.names,
    coefficients,
    covariance,
    standardErrors: Float64Array.from({ length: coefficients.length }, (_, i) =>
      Math.sqrt(Linalg.get(covariance, i, i)),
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
  const l = layout(fitted.series.length, fitted.options);
  const { model } = evaluate(l, fitted.series, fitted.coefficients);
  const ahead = Kernel.forecast(model, horizon);
  const k = l.p + l.q + l.sp + l.sq;
  const future =
    l.regressors.length > xreg.length
      ? [Float64Array.from({ length: horizon }, () => 1), ...xreg]
      : xreg;
  if (future.length !== l.regressors.length || future.some((c) => c.length < horizon))
    throw new RangeError("Arima.forecast: give each regressor's future values");
  return {
    mean: ahead.mean.map((m, h) =>
      future.reduce((s, c, j) => s + (fitted.coefficients[k + j] ?? 0) * (c[h] ?? 0), m),
    ),
    standardError: ahead.variance.map((v) => Math.sqrt(v * fitted.sigma2)),
  };
};
