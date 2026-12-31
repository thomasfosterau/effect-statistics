/**
 * Penalised least squares: ridge, the lasso and the elastic net, by
 * coordinate descent, and the regularisation path. The objective is
 * scikit-learn's,
 *
 *   (1/2n)·|y − b − X·w|² + α·(ρ·|w|₁ + (1 − ρ)/2·|w|²),
 *
 * with an unpenalised intercept `b` (the columns and response are centred, so
 * leave a column of ones out of the design: it is fitted as zero)
 * and `ρ` the `l1Ratio`: 1 is the lasso, 0 is ridge.
 *
 * @example
 * ```ts
 * import * as Linalg from "@thomasfosterau/effect-statistics/Linalg"
 * import * as Penalised from "@thomasfosterau/effect-statistics/Penalised"
 *
 * const x = Linalg.fromRows([[1, 0.2], [2, 0.1], [3, 0.4], [4, 0.3], [5, 0.2]])
 * Penalised.elasticNet(x, [1.1, 2.0, 3.2, 3.9, 5.1], { alpha: 0.1, l1Ratio: 1 })
 * ```
 *
 * @since 0.3.0
 */
import * as Array from "effect/Array";
import * as Result from "effect/Result";
import * as Kernel from "./internal/penalised.ts";
import * as Linalg from "./Linalg.ts";
import { NotConvergedError } from "./Optimise.ts";

/**
 * A penalised fit: the intercept and the coefficients of the design's
 * columns, on the original scale.
 *
 * @category models
 * @since 0.3.0
 */
export interface Penalised {
  readonly alpha: number;
  readonly l1Ratio: number;
  readonly intercept: number;
  readonly coefficients: Float64Array;
  /** Coordinate-descent sweeps (0 for ridge's closed form). */
  readonly sweeps: number;
}

/**
 * Options for `elasticNet`.
 *
 * @category models
 * @since 0.3.0
 */
export interface ElasticNetOptions {
  /** The penalty's weight α. */
  readonly alpha: number;
  /** ρ in [0, 1]: 1 is the lasso. Default 0.5. */
  readonly l1Ratio?: number;
  /** Fit an unpenalised intercept. Default true. */
  readonly intercept?: boolean;
  /** Scale each column to unit variance before fitting, as glmnet does. Default false. */
  readonly standardize?: boolean;
  /** Stop when no coefficient (times its column's scale) moves more than this. Default 1e-10. */
  readonly tolerance?: number;
  /** Default 10,000. */
  readonly maxSweeps?: number;
}

interface Prepared {
  readonly x: Float64Array;
  readonly n: number;
  readonly p: number;
  readonly yc: Float64Array;
  readonly xMeans: Float64Array;
  readonly yMean: number;
  readonly scales: Float64Array;
}

const prepare = (
  design: Linalg.Matrix,
  responses: ArrayLike<number>,
  intercept: boolean,
  standardize: boolean,
): Prepared => {
  const { cols, rows } = design;
  const column = (innerIndex: number) =>
    Array.makeBy(rows, (row) => design.data[row * cols + innerIndex] ?? 0);
  const mean = (xs: ReadonlyArray<number>) =>
    intercept ? Array.reduce(xs, 0, (total, value) => total + value) / xs.length : 0;
  const xMeans = Float64Array.from({ length: cols }, (_, innerIndex) => mean(column(innerIndex)));
  const scales = Float64Array.from({ length: cols }, (_, innerIndex) => {
    if (!standardize) return 1;
    const xMean = xMeans[innerIndex] ?? 0;
    const sd = Math.sqrt(
      Array.reduce(column(innerIndex), 0, (total, value) => total + (value - xMean) ** 2) / rows,
    );
    return sd > 0 ? sd : 1;
  });
  const yMean = mean(globalThis.Array.from(responses));
  return {
    x: Float64Array.from(
      design.data,
      (index, count) => (index - (xMeans[count % cols] ?? 0)) / (scales[count % cols] ?? 1),
    ),
    n: rows,
    p: cols,
    yc: Float64Array.from(responses, (index) => index - yMean),
    xMeans,
    yMean,
    scales,
  };
};

const finish = (
  prepared: Prepared,
  weights: Float64Array,
  alpha: number,
  l1Ratio: number,
  sweeps: number,
): Penalised => {
  const coefficients = Float64Array.from(
    weights,
    (index, innerIndex) => index / (prepared.scales[innerIndex] ?? 1),
  );
  return {
    alpha,
    l1Ratio,
    intercept:
      prepared.yMean -
      Array.reduce(
        globalThis.Array.from(coefficients),
        0,
        (total, code, index) => total + code * (prepared.xMeans[index] ?? 0),
      ),
    coefficients,
    sweeps,
  };
};

const descend = (
  prepared: Prepared,
  weights: Float64Array,
  alpha: number,
  l1Ratio: number,
  options: { readonly tolerance?: number; readonly maxSweeps?: number },
): Result.Result<Penalised, NotConvergedError> => {
  const { n: count, p: parameters, x: design, yc } = prepared;
  const residuals = Float64Array.from(yc);
  Array.forEach(
    Array.makeBy(count, (row) => row),
    (row) => {
      residuals[row] = Array.reduce(
        globalThis.Array.from(weights),
        residuals[row] ?? 0,
        (total, wj, index) => total - (design[row * parameters + index] ?? 0) * wj,
      );
    },
  );
  const sweeps = Kernel.coordinateDescent(
    design,
    count,
    parameters,
    weights,
    residuals,
    alpha,
    l1Ratio,
    options.tolerance ?? 1e-10,
    options.maxSweeps ?? 10_000,
  );
  return sweeps < 0
    ? Result.fail(
        new NotConvergedError({
          method: "Penalised.elasticNet",
          reason: "maxIterations",
          iterations: options.maxSweeps ?? 10_000,
          value: alpha,
        }),
      )
    : Result.succeed(finish(prepared, weights, alpha, l1Ratio, sweeps));
};

/**
 * The elastic net by cyclic coordinate descent, as scikit-learn's
 * `ElasticNet` (or `Lasso` with `l1Ratio: 1`). Fails with a
 * `NotConvergedError` after `maxSweeps` sweeps.
 *
 * @example
 * ```ts
 * import * as Linalg from "@thomasfosterau/effect-statistics/Linalg"
 * import * as Penalised from "@thomasfosterau/effect-statistics/Penalised"
 *
 * const x = Linalg.fromRows([[1, 3], [2, 1], [3, 4], [4, 1], [5, 5]])
 * // A large enough α zeroes every coefficient.
 * Penalised.elasticNet(x, [1, 2, 3, 4, 5], { alpha: 10, l1Ratio: 1 })
 * ```
 *
 * @category fitting
 * @since 0.3.0
 */
export const elasticNet = (
  design: Linalg.Matrix,
  responses: ArrayLike<number>,
  options: ElasticNetOptions,
): Result.Result<Penalised, NotConvergedError> => {
  const prepared = prepare(
    design,
    responses,
    options.intercept ?? true,
    options.standardize ?? false,
  );
  return descend(
    prepared,
    new Float64Array(design.cols),
    options.alpha,
    options.l1Ratio ?? 0.5,
    options,
  );
};

/**
 * Ridge regression in closed form, `(XᵀX/n + α·I)·w = Xᵀy/n` on centred
 * data: the elastic net with `l1Ratio: 0`. (scikit-learn's `Ridge` writes the
 * penalty without the 1/n, so its α is n times this one.)
 *
 * @example
 * ```ts
 * import * as Linalg from "@thomasfosterau/effect-statistics/Linalg"
 * import * as Penalised from "@thomasfosterau/effect-statistics/Penalised"
 *
 * const x = Linalg.fromRows([[1, 3], [2, 1], [3, 4], [4, 1], [5, 5]])
 * Penalised.ridge(x, [1, 2, 3, 4, 5], { alpha: 0.5 })
 * ```
 *
 * @category fitting
 * @since 0.3.0
 */
export const ridge = (
  design: Linalg.Matrix,
  responses: ArrayLike<number>,
  options: Omit<ElasticNetOptions, "l1Ratio" | "tolerance" | "maxSweeps">,
): Result.Result<Penalised, Linalg.SingularMatrixError> => {
  const prepared = prepare(
    design,
    responses,
    options.intercept ?? true,
    options.standardize ?? false,
  );
  const { n: count, p: parameters, x: values, yc } = prepared;
  const xm = Linalg.make(count, parameters, values);
  const gram = Linalg.multiply(Linalg.transpose(xm), xm);
  const system = Linalg.make(
    parameters,
    parameters,
    Float64Array.from(
      gram.data,
      (index, position) => index / count + (position % (parameters + 1) === 0 ? options.alpha : 0),
    ),
  );
  const rhs = Float64Array.from(
    Linalg.multiplyVector(Linalg.transpose(xm), yc),
    (index) => index / count,
  );
  return Result.map(Linalg.solve(system, rhs), (weights) =>
    finish(prepared, Float64Array.from(weights), options.alpha, 0, 0),
  );
};

/**
 * Options for `path`.
 *
 * @category models
 * @since 0.3.0
 */
export interface PathOptions extends Omit<ElasticNetOptions, "alpha"> {
  /** The penalties, largest first. Default `count` values log-spaced from α_max down to `eps`·α_max. */
  readonly alphas?: ReadonlyArray<number>;
  /** Default 100. */
  readonly count?: number;
  /** Default 1e-3. */
  readonly eps?: number;
}

/**
 * The regularisation path: fits from the smallest α that zeroes every
 * coefficient, α_max = max|Xᵀy|/(nρ), down to `eps`·α_max, each warm-started
 * from the last, as scikit-learn's `enet_path`.
 *
 * @example
 * ```ts
 * import * as Linalg from "@thomasfosterau/effect-statistics/Linalg"
 * import * as Penalised from "@thomasfosterau/effect-statistics/Penalised"
 *
 * const x = Linalg.fromRows([[1, 3], [2, 1], [3, 4], [4, 1], [5, 5]])
 * Penalised.path(x, [1, 2, 3, 4, 5], { l1Ratio: 1, count: 10 })
 * ```
 *
 * @category fitting
 * @since 0.3.0
 */
export const path = (
  design: Linalg.Matrix,
  responses: ArrayLike<number>,
  options: PathOptions = {},
): Result.Result<Array<Penalised>, NotConvergedError> => {
  const prepared = prepare(
    design,
    responses,
    options.intercept ?? true,
    options.standardize ?? false,
  );
  const l1Ratio = options.l1Ratio ?? 0.5;
  const correlations = Kernel.correlations(prepared.x, prepared.n, prepared.p, prepared.yc);
  const alphaMax =
    Array.reduce(globalThis.Array.from(correlations), 0, (total, code) =>
      Math.max(total, Math.abs(code)),
    ) / Math.max(l1Ratio, 1e-3);
  const count = options.count ?? 100;
  const eps = options.eps ?? 1e-3;
  const alphas =
    options.alphas ??
    Array.makeBy(count, (index) => alphaMax * eps ** (count === 1 ? 0 : index / (count - 1)));
  const weights = new Float64Array(prepared.p);
  return Result.all(
    Array.map(alphas, (alpha) => descend(prepared, weights, alpha, l1Ratio, options)),
  );
};
