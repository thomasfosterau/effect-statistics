/**
 * Vector autoregressions with an intercept, fitted by least squares as
 * statsmodels' `VAR`: coefficients and their standard errors, the residual
 * covariance, information criteria and lag selection, forecasts with their
 * error covariance, and impulse responses.
 *
 * @example
 * ```ts
 * import { Option } from "effect"
 * import * as Var from "@thomasfosterau/effect-statistics/Var"
 *
 * const rows = Array.from({ length: 40 }, (_, t) => [Math.sin(t / 3), Math.cos(t / 4) + 0.1 * Math.sin(t)])
 * const fitted = Option.getOrThrow(Var.fit(rows, 1))
 * Var.forecast(fitted, 3) // three rows of two
 * ```
 *
 * @since 0.3.0
 */
import * as Option from "effect/Option";
import * as Kernel from "./internal/var.ts";
import * as Linalg from "./Linalg.ts";

/**
 * A fitted VAR(p).
 *
 * @category models
 * @since 0.3.0
 */
export interface Fit {
  /** Variables. */
  readonly k: number;
  readonly lags: number;
  /** The rows the regression used: the series less the first `lags` (more when selecting orders). */
  readonly observations: number;
  readonly intercept: Float64Array;
  /** `Aₗ` for `l = 1 … lags`: row `i` is equation `i`. */
  readonly coefficients: ReadonlyArray<Linalg.Matrix>;
  /** `(1 + k·lags) × k`, in the regression's layout: the intercepts, then lag 1's coefficient on each variable, and so on; column `j` is equation `j`. */
  readonly standardErrors: Linalg.Matrix;
  /** Residual covariance with the degrees-of-freedom correction `nobs − (1 + k·lags)`. */
  readonly sigma: Linalg.Matrix;
  /** Residual covariance divided by `nobs`. */
  readonly sigmaMle: Linalg.Matrix;
  /** `nobs × k`. */
  readonly residuals: Linalg.Matrix;
  readonly logLikelihood: number;
  readonly aic: number;
  readonly bic: number;
  readonly hqic: number;
  /** Final prediction error. */
  readonly fpe: number;
  readonly series: Linalg.Matrix;
  readonly estimate: Kernel.Estimate;
}

const flatten = (rows: ReadonlyArray<ArrayLike<number>>) => {
  const length = rows[0]?.length ?? 0;
  if (length === 0 || rows.some((row) => row.length !== length))
    throw new RangeError("Var: rows must share one positive length");
  return Linalg.fromRows(rows);
};

const summarise = (series: Linalg.Matrix, estimate: Kernel.Estimate): Fit => {
  const { k: count, nobs, p: parameters } = estimate;
  const sum = 1 + count * parameters;
  const dfResid = nobs - sum;
  const ld = Kernel.logDeterminant(estimate.sigmaMle, count);
  const free = parameters * count * count + count;
  const sigma = estimate.sigmaMle.map((sigmaMleEntry) => (sigmaMleEntry * nobs) / dfResid);
  return {
    k: count,
    lags: parameters,
    observations: nobs,
    intercept: estimate.b.slice(0, count),
    coefficients: Array.from({ length: parameters }, (_, index) =>
      Linalg.make(count, count, Kernel.lagMatrix(estimate, index + 1)),
    ),
    standardErrors: Linalg.make(
      sum,
      count,
      Float64Array.from({ length: sum * count }, (_, row) => {
        const whole = Math.floor(row / count);
        const remainder = row % count;
        return Math.sqrt(
          (sigma[remainder * count + remainder] ?? 0) *
            (estimate.zzInverse[whole * sum + whole] ?? 0),
        );
      }),
    ),
    sigma: Linalg.make(count, count, sigma),
    sigmaMle: Linalg.make(count, count, estimate.sigmaMle),
    residuals: Linalg.make(nobs, count, estimate.residuals),
    logLikelihood: -((count * nobs) / 2) * (1 + Math.log(2 * Math.PI)) - (nobs / 2) * ld,
    aic: ld + (2 / nobs) * free,
    bic: ld + (Math.log(nobs) / nobs) * free,
    hqic: ld + ((2 * Math.log(Math.log(nobs))) / nobs) * free,
    fpe: ((nobs + sum) / dfResid) ** count * Math.exp(ld),
    series,
    estimate,
  };
};

/**
 * Fits a VAR(`lags`) with an intercept to rows of observations, one value
 * per variable. `None` when the regressors are collinear.
 *
 * @example
 * ```ts
 * import { Option } from "effect"
 * import * as Var from "@thomasfosterau/effect-statistics/Var"
 *
 * const rows = Array.from({ length: 30 }, (_, t) => [Math.sin(t), Math.sin(t + 1) + 0.2 * Math.cos(2 * t)])
 * Option.map(Var.fit(rows, 2), (f) => f.aic)
 * ```
 *
 * @category fitting
 * @since 0.3.0
 */
export const fit = (rows: ReadonlyArray<ArrayLike<number>>, lags: number): Option.Option<Fit> => {
  const series = flatten(rows);
  if (!(Number.isInteger(lags) && lags >= 1))
    throw new RangeError("Var.fit: lags must be a positive integer");
  return Option.map(Kernel.estimate(series.data, series.rows, series.cols, lags, 0), (estimate) =>
    summarise(series, estimate),
  );
};

/**
 * The lag order each criterion chooses among `0 … maxLags`, every fit on
 * the same sample (the rows after the first `maxLags`), as statsmodels'
 * `select_order`.
 *
 * @category models
 * @since 0.3.0
 */
export interface Selection {
  readonly aic: number;
  readonly bic: number;
  readonly hqic: number;
  readonly fpe: number;
}

/**
 * Chooses a lag order by information criteria.
 *
 * @example
 * ```ts
 * import * as Var from "@thomasfosterau/effect-statistics/Var"
 *
 * const rows = Array.from({ length: 60 }, (_, t) => [Math.sin(t / 2), Math.cos(t / 5)])
 * Var.selectOrder(rows, 4).bic
 * ```
 *
 * @category fitting
 * @since 0.3.0
 */
export const selectOrder = (rows: ReadonlyArray<ArrayLike<number>>, maxLags: number): Selection => {
  const series = flatten(rows);
  const scores = Array.from({ length: maxLags + 1 }, (_, index) =>
    Option.match(Kernel.estimate(series.data, series.rows, series.cols, index, maxLags - index), {
      onNone: () => ({ aic: Infinity, bic: Infinity, hqic: Infinity, fpe: Infinity }),
      onSome: (estimate) => summarise(series, estimate),
    }),
  );
  const best = (key: keyof Selection) =>
    scores.reduce(
      (total, score, index) => (score[key] < (scores[total]?.[key] ?? Infinity) ? index : total),
      0,
    );
  return { aic: best("aic"), bic: best("bic"), hqic: best("hqic"), fpe: best("fpe") };
};

/**
 * Point forecasts for `horizon` steps past the end of the series, one row
 * per step.
 *
 * @example
 * ```ts
 * import { Option } from "effect"
 * import * as Var from "@thomasfosterau/effect-statistics/Var"
 *
 * const rows = Array.from({ length: 30 }, (_, t) => [Math.sin(t / 2), Math.cos(t / 3)])
 * Option.map(Var.fit(rows, 1), (f) => Var.forecast(f, 2))
 * ```
 *
 * @category forecasting
 * @since 0.3.0
 */
export const forecast = (fitted: Fit, horizon: number): Linalg.Matrix =>
  Linalg.make(horizon, fitted.k, Kernel.forecast(fitted.estimate, fitted.series.data, horizon));

/**
 * The forecast errors' covariance at each step `1 … horizon`, from the
 * degrees-of-freedom-corrected `sigma` (parameter uncertainty ignored).
 *
 * @example
 * ```ts
 * import { Option } from "effect"
 * import * as Var from "@thomasfosterau/effect-statistics/Var"
 *
 * const rows = Array.from({ length: 30 }, (_, t) => [Math.sin(t / 2), Math.cos(t / 3)])
 * Option.map(Var.fit(rows, 1), (f) => Var.forecastCovariance(f, 3))
 * ```
 *
 * @category forecasting
 * @since 0.3.0
 */
export const forecastCovariance = (fitted: Fit, horizon: number): Array<Linalg.Matrix> =>
  Kernel.forecastCovariance(
    Kernel.movingAverage(fitted.estimate, horizon),
    fitted.sigma.data,
    fitted.k,
    horizon,
  ).map((coefficients) => Linalg.make(fitted.k, fitted.k, coefficients));

/**
 * Impulse responses `Φ₀ … Φₕ`: entry `(i, j)` of `Φₕ` is variable `i`'s
 * response `h` steps after a unit shock to variable `j`. With
 * `orthogonal`, the shocks are one standard deviation of the Cholesky
 * factor of `sigma`, in the variables' order.
 *
 * @example
 * ```ts
 * import { Option } from "effect"
 * import * as Var from "@thomasfosterau/effect-statistics/Var"
 *
 * const rows = Array.from({ length: 30 }, (_, t) => [Math.sin(t / 2), Math.cos(t / 3)])
 * Option.map(Var.fit(rows, 1), (f) => Var.impulseResponse(f, 5, { orthogonal: true }))
 * ```
 *
 * @category analysis
 * @since 0.3.0
 */
export const impulseResponse = (
  fitted: Fit,
  horizon: number,
  options: { readonly orthogonal?: boolean } = {},
): Array<Linalg.Matrix> => {
  const phi = Kernel.movingAverage(fitted.estimate, horizon);
  const fittedK = fitted.k;
  const shaped = options.orthogonal
    ? Option.getOrElse(
        Option.map(Option.getSuccess(Linalg.cholesky(fitted.sigma)), (cholesky) =>
          Kernel.orthogonalise(phi, cholesky.lower.data, fittedK),
        ),
        () => phi.map((frequencies) => frequencies.map(() => Number.NaN)),
      )
    : phi;
  return shaped.map((frequencies) => Linalg.make(fittedK, fittedK, frequencies));
};
