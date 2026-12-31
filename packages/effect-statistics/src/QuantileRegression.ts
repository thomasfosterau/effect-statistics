/**
 * Linear quantile regression, as quantreg's `rq`: the coefficients that
 * minimise the check loss `Σ ρ_τ(y − xβ)`, found exactly by basis exchange.
 * The median (`τ = ½`) is least absolute deviations.
 *
 * @example
 * ```ts
 * import { Result } from "effect"
 * import * as Linalg from "@thomasfosterau/effect-statistics/Linalg"
 * import * as QuantileRegression from "@thomasfosterau/effect-statistics/QuantileRegression"
 *
 * const x = Linalg.fromRows([[1, 1], [1, 2], [1, 3], [1, 4], [1, 5]])
 * const fit = QuantileRegression.fit(x, [1.1, 1.9, 3.2, 3.9, 30], { tau: 0.5 })
 * Result.getOrThrow(fit).coefficients // the outlier barely moves the median line
 * ```
 *
 * @since 0.3.0
 */
import * as Array from "effect/Array";
import * as Option from "effect/Option";
import * as Result from "effect/Result";
import * as Kernel from "./internal/quantreg.ts";
import * as Linalg from "./Linalg.ts";
import { NotConvergedError } from "./Optimise.ts";

/**
 * How to fit.
 *
 * @category fitting
 * @since 0.3.0
 */
export interface Options {
  /** The quantile, strictly between 0 and 1. Default 0.5. */
  readonly tau?: number;
  /** The most basis exchanges. Default `10 n`. */
  readonly maxIterations?: number;
}

/**
 * A fitted regression quantile.
 *
 * @category fitting
 * @since 0.3.0
 */
export interface Fit {
  readonly tau: number;
  readonly coefficients: Float64Array;
  /** `y − Xβ`. */
  readonly residuals: Float64Array;
  /** The minimised check loss. */
  readonly objective: number;
  /** The `p` observations the fit passes through. */
  readonly basis: Int32Array;
  readonly iterations: number;
}

/**
 * Fits the `tau` regression quantile exactly (Koenker and Bassett), by the
 * simplex method on the linear programme, as `rq(method = "br")`. When the
 * solution is not unique, this returns one of the optimal vertices. Fails
 * with a `SingularMatrixError` when the design is rank-deficient, or a
 * `NotConvergedError` when the exchanges run out.
 *
 * @example
 * ```ts
 * import { Result } from "effect"
 * import * as Linalg from "@thomasfosterau/effect-statistics/Linalg"
 * import * as QuantileRegression from "@thomasfosterau/effect-statistics/QuantileRegression"
 *
 * const x = Linalg.fromRows([[1], [1], [1], [1], [1]])
 * Result.getOrThrow(QuantileRegression.fit(x, [3, 1, 4, 1, 5])).coefficients // [3], the median
 * ```
 *
 * @category fitting
 * @since 0.3.0
 */
export const fit = (
  design: Linalg.Matrix,
  responses: ArrayLike<number>,
  options: Options = {},
): Result.Result<Fit, Linalg.SingularMatrixError | NotConvergedError> => {
  const { rows, cols } = design;
  const tau = options.tau ?? 0.5;
  if (responses.length !== rows || !(tau > 0 && tau < 1) || rows < cols) {
    throw new Linalg.DimensionError({
      operation: "QuantileRegression.fit",
      reason: `needs ${rows} responses, at least ${cols} rows and a tau in (0, 1)`,
    });
  }
  const singular = () => new Linalg.SingularMatrixError({ operation: "QuantileRegression.fit" });
  const start = Result.match(Linalg.leastSquares(design, responses), {
    onFailure: () => new Float64Array(rows),
    onSuccess: (ls) => {
      const fitted = Linalg.multiplyVector(design, ls.solution);
      return Float64Array.from(fitted, (index, row) => (responses[row] ?? 0) - index);
    },
  });
  return Option.match(Kernel.initialBasis(design.data, rows, cols, start), {
    onNone: () => Result.fail(singular()),
    onSome: (basis) =>
      Option.match(
        Kernel.solve(
          design.data,
          responses,
          rows,
          cols,
          tau,
          basis,
          options.maxIterations ?? 10 * rows,
        ),
        {
          onNone: () =>
            Result.fail(
              new NotConvergedError({
                method: "QuantileRegression.fit",
                reason: "maxIterations",
                iterations: options.maxIterations ?? 10 * rows,
                value: Number.NaN,
              }),
            ),
          onSome: (solution) => {
            const fitted = Linalg.multiplyVector(design, solution.coefficients);
            return Result.succeed({
              tau,
              coefficients: solution.coefficients,
              residuals: Float64Array.from(fitted, (index, row) => (responses[row] ?? 0) - index),
              objective: solution.objective,
              basis: solution.basis,
              iterations: solution.iterations,
            });
          },
        },
      ),
  });
};

/**
 * Regression quantiles at several `tau`, as `rq(tau = c(…))`.
 *
 * @example
 * ```ts
 * import * as Linalg from "@thomasfosterau/effect-statistics/Linalg"
 * import * as QuantileRegression from "@thomasfosterau/effect-statistics/QuantileRegression"
 *
 * const x = Linalg.fromRows([[1], [1], [1], [1], [1]])
 * QuantileRegression.fitMany(x, [3, 1, 4, 1, 5], [0.25, 0.5, 0.75]).length // 3
 * ```
 *
 * @category fitting
 * @since 0.3.0
 */
export const fitMany = (
  design: Linalg.Matrix,
  responses: ArrayLike<number>,
  taus: ReadonlyArray<number>,
): Array<Result.Result<Fit, Linalg.SingularMatrixError | NotConvergedError>> =>
  Array.map(taus, (tau) => fit(design, responses, { tau }));
