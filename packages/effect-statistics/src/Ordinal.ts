/**
 * Ordinal regression: the proportional-odds model and its probit and
 * complementary log-log relatives, as MASS's `polr` fits them. Ordered
 * categories, such as a five-point approval scale, share coefficients across
 * cut-points: `P(Y ≤ k) = F(ζ_k − xβ)`.
 *
 * @example
 * ```ts
 * import { Result } from "effect"
 * import * as Linalg from "@thomasfosterau/effect-statistics/Linalg"
 * import * as Ordinal from "@thomasfosterau/effect-statistics/Ordinal"
 *
 * // Approval (0 = disapprove, 1 = neutral, 2 = approve) against age in decades.
 * const age = Linalg.fromRows([[2], [3], [3], [4], [5], [5], [6], [7], [7], [8]])
 * const fit = Ordinal.fit(age, [0, 0, 1, 0, 1, 2, 1, 2, 2, 2])
 * Result.getOrThrow(fit).coefficients // older, more approving
 * ```
 *
 * @since 0.3.0
 */
import * as Array from "effect/Array";
import * as Result from "effect/Result";
import * as LinalgKernel from "./internal/linalg.ts";
import * as Optimise from "./internal/optimise.ts";
import * as Kernel from "./internal/ordinal.ts";
import * as Special from "./internal/special.ts";
import * as Linalg from "./Linalg.ts";
import { NotConvergedError } from "./Optimise.ts";

const require = (condition: boolean, reason: string): void => {
  if (!condition) throw new Linalg.DimensionError({ operation: "Ordinal.fit", reason });
};

/**
 * How to fit.
 *
 * @category fitting
 * @since 0.3.0
 */
export interface Options {
  /** The cumulative link: `"logit"` (proportional odds, the default), `"probit"` or `"cloglog"`. */
  readonly link?: "logit" | "probit" | "cloglog";
  /** Frequency weights, one per row. */
  readonly weights?: ArrayLike<number>;
  /** The number of categories. Default one more than the largest in `y`. */
  readonly categories?: number;
  /** The most optimiser iterations. Default 1000. */
  readonly maxIterations?: number;
}

/**
 * A fitted ordinal model.
 *
 * @category fitting
 * @since 0.3.0
 */
export interface Fit {
  /** `β`, one per design column. A positive coefficient moves weight to higher categories. */
  readonly coefficients: Float64Array;
  /** The cut-points `ζ`, increasing: `categories − 1` of them. */
  readonly thresholds: Float64Array;
  /** Of `β`, then of `ζ`, as `polr`'s `vcov` orders them. */
  readonly standardErrors: Float64Array;
  readonly covariance: Linalg.Matrix;
  readonly logLikelihood: number;
  readonly deviance: number;
  readonly aic: number;
  /** Each row's probability of each category (`n × categories`). */
  readonly probabilities: Linalg.Matrix;
  readonly iterations: number;
}

/**
 * Fits a cumulative link model by maximum likelihood, as MASS's `polr`. The
 * design has no intercept column: the thresholds take its place. Categories
 * are integers from 0. Fails with a `NotConvergedError` when the search stops
 * short, or a `SingularMatrixError` when the information is singular (as
 * when a category is empty).
 *
 * @example
 * ```ts
 * import { Result } from "effect"
 * import * as Linalg from "@thomasfosterau/effect-statistics/Linalg"
 * import * as Ordinal from "@thomasfosterau/effect-statistics/Ordinal"
 *
 * const x = Linalg.fromRows([[0], [0], [0], [1], [1], [1]])
 * const fit = Ordinal.fit(x, [0, 1, 1, 1, 2, 2])
 * Result.getOrThrow(fit).thresholds.length // 2
 * ```
 *
 * @category fitting
 * @since 0.3.0
 */
export const fit = (
  design: Linalg.Matrix,
  responses: ArrayLike<number>,
  options: Options = {},
): Result.Result<Fit, NotConvergedError | Linalg.SingularMatrixError> => {
  const { rows, cols } = design;
  require(responses.length === rows, `y needs ${rows} entries, got ${responses.length}`);
  require(Array.every(
    globalThis.Array.from(responses),
    (value) => Number.isInteger(value) && value >= 0,
  ), "categories must be integers from 0");
  const categories = options.categories ?? Math.max(...globalThis.Array.from(responses)) + 1;
  require(categories >= 2, "needs at least two categories");
  const weights = Float64Array.from({ length: rows }, (_, row) => options.weights?.[row] ?? 1);
  require(options.weights === undefined ||
    options.weights.length === rows, `weights need ${rows} entries`);
  const data: Kernel.Data = {
    x: design.data,
    n: rows,
    p: cols,
    y: Int32Array.from(responses),
    k: categories,
    weights,
    link: Kernel.links[options.link ?? "logit"],
  };
  const difference = cols + categories - 1;
  // Optimise over ζ₁ and the logs of the gaps, so the thresholds stay ordered.
  const toTheta = (target: Float64Array) => {
    const theta = Float64Array.from(target);
    Array.forEach(Array.range(cols + 1, difference - 1), (column) => {
      if (column < difference)
        theta[column] = (theta[column - 1] ?? 0) + Math.exp(target[column] ?? 0);
    });
    return theta;
  };
  const gradient = new Float64Array(difference);
  const objective = (target: Float64Array, values: Float64Array): number => {
    const theta = toTheta(target);
    const value = -Kernel.logLikelihood(data, theta, gradient);
    Array.forEach(Array.range(0, difference - 1), (column) => {
      const tail = Array.reduce(
        Array.range(Math.max(column, cols), difference - 1),
        0,
        (result, amount) => (amount >= column ? result + (gradient[amount] ?? 0) : result),
      );
      values[column] =
        column < cols
          ? -(gradient[column] ?? 0)
          : column === cols
            ? -tail
            : -tail * Math.exp(target[column] ?? 0);
    });
    return value;
  };
  const total = Array.reduce(
    globalThis.Array.from(weights),
    0,
    (result, weight) => result + weight,
  );
  const cumulative = Array.makeBy(
    categories - 1,
    (index) =>
      Array.reduce(Array.range(0, rows - 1), 0, (result, row) =>
        (responses[row] ?? 0) <= index ? result + (weights[row] ?? 0) : result,
      ) / total,
  );
  const inverse = (position: number) =>
    Special.normalQuantile(Math.min(Math.max(position, 1e-6), 1 - 1e-6)) *
    (options.link === "probit" ? 1 : 1.7);
  const start = new Float64Array(difference);
  Array.forEach(cumulative, (position, index) => {
    const score = inverse(position);
    start[cols + index] =
      index === 0 ? score : Math.log(Math.max(score - inverse(cumulative[index - 1] ?? 0), 1e-3));
  });
  const outcome = Optimise.lbfgs(
    objective,
    start,
    {
      gradientTolerance: 1e-9,
      valueTolerance: 1e-15,
      maxIterations: options.maxIterations ?? 1000,
    },
    10,
  );
  if (!(
    outcome.stop === "converged" ||
    (outcome.stop === "lineSearch" && LinalgKernel.maxAbs(outcome.gradient) < 1e-5)
  )) {
    return Result.fail(
      new NotConvergedError({
        method: "Ordinal.fit",
        reason: outcome.stop,
        iterations: outcome.iterations,
        value: outcome.value,
      }),
    );
  }
  const theta = toTheta(outcome.x);
  // The observed information by central differences of the analytic gradient in (β, ζ).
  const plus = new Float64Array(difference);
  const minus = new Float64Array(difference);
  const hessian = new Float64Array(difference * difference);
  Array.forEach(Array.range(0, difference - 1), (amount) => {
    const product = 1e-5 * Math.max(1, Math.abs(theta[amount] ?? 0));
    const up = Float64Array.from(theta);
    const down = Float64Array.from(theta);
    up[amount] = (up[amount] ?? 0) + product;
    down[amount] = (down[amount] ?? 0) - product;
    Kernel.logLikelihood(data, up, plus);
    Kernel.logLikelihood(data, down, minus);
    Array.forEach(Array.range(0, difference - 1), (bound) => {
      hessian[amount * difference + bound] =
        -((plus[bound] ?? 0) - (minus[bound] ?? 0)) / (2 * product);
    });
  });
  const symmetric = Float64Array.from(
    hessian,
    (index, at) =>
      (index + (hessian[(at % difference) * difference + Math.floor(at / difference)] ?? 0)) / 2,
  );
  return Result.map(
    Linalg.inverse(Linalg.make(difference, difference, symmetric)),
    (covariance) => {
      const logLikelihood = Kernel.logLikelihood(data, theta, plus);
      const eta = Linalg.multiplyVector(design, theta.subarray(0, cols));
      const cdf = (code: number, exponent: number) =>
        code < 0
          ? 0
          : code >= categories - 1
            ? 1
            : data.link.cdf((theta[cols + code] ?? 0) - exponent);
      return {
        coefficients: Float64Array.from(theta.subarray(0, cols)),
        thresholds: Float64Array.from(theta.subarray(cols)),
        standardErrors: Float64Array.from({ length: difference }, (_, index) =>
          Math.sqrt(Linalg.get(covariance, index, index)),
        ),
        covariance,
        logLikelihood,
        deviance: -2 * logLikelihood,
        aic: -2 * logLikelihood + 2 * difference,
        probabilities: Linalg.make(
          rows,
          categories,
          Float64Array.from({ length: rows * categories }, (_, at) => {
            const remainder = at % categories;
            const etaEntry = eta[Math.floor(at / categories)] ?? 0;
            return cdf(remainder, etaEntry) - cdf(remainder - 1, etaEntry);
          }),
        ),
        iterations: outcome.iterations,
      };
    },
  );
};
