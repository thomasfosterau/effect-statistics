/**
 * Multivariate analysis: principal components as scikit-learn's `PCA` and
 * R's `prcomp` compute them, and maximum-likelihood factor analysis with
 * optional varimax rotation, as R's `factanal`.
 *
 * @example
 * ```ts
 * import * as Linalg from "@thomasfosterau/effect-statistics/Linalg"
 * import * as Multivariate from "@thomasfosterau/effect-statistics/Multivariate"
 *
 * const x = Linalg.fromRows([[2, 0], [0, 1], [-2, 0], [0, -1]])
 * Multivariate.pca(x).proportions // [0.8, 0.2]
 * ```
 *
 * @since 0.3.0
 */
import * as Array from "effect/Array";
import * as Result from "effect/Result";
import * as Kernel from "./internal/multivariate.ts";
import * as Optimise from "./internal/optimise.ts";
import * as Special from "./internal/special.ts";
import * as Linalg from "./Linalg.ts";
import { NotConvergedError } from "./Optimise.ts";

const require = (condition: boolean, operation: string, reason: string): void => {
  if (!condition)
    throw new Linalg.DimensionError({ operation: `Multivariate.${operation}`, reason });
};

/** Column means and, when `scale`, sample standard deviations. */
const centring = (matrix: Linalg.Matrix, scale: boolean) => {
  const { rows, cols } = matrix;
  const mean = Float64Array.from(
    { length: cols },
    (_, innerIndex) =>
      Array.reduce(
        Array.range(0, rows - 1),
        0,
        (total, row) => total + Linalg.get(matrix, row, innerIndex),
      ) / rows,
  );
  const sd = Float64Array.from({ length: cols }, (_, innerIndex) =>
    scale
      ? Math.sqrt(
          Array.reduce(
            Array.range(0, rows - 1),
            0,
            (total, row) =>
              total + (Linalg.get(matrix, row, innerIndex) - (mean[innerIndex] ?? 0)) ** 2,
          ) /
            (rows - 1),
        )
      : 1,
  );
  const centred = Linalg.make(
    rows,
    cols,
    Float64Array.from(
      matrix.data,
      (index, count) => (index - (mean[count % cols] ?? 0)) / (sd[count % cols] ?? 1),
    ),
  );
  return { mean, sd, centred };
};

/** `XᵀX / (n − 1)`. */
const crossProduct = (matrix: Linalg.Matrix): Linalg.Matrix => {
  const product = Linalg.multiply(Linalg.transpose(matrix), matrix);
  return Linalg.make(
    product.rows,
    product.cols,
    Float64Array.from(product.data, (index) => index / (matrix.rows - 1)),
  );
};

/**
 * How to compute principal components.
 *
 * @category principal components
 * @since 0.3.0
 */
export interface PcaOptions {
  /** How many components to keep. Default all `min(n, d)`. */
  readonly components?: number;
  /** Divide each column by its standard deviation, R's `prcomp(scale. = TRUE)`. Default `false`. */
  readonly scale?: boolean;
}

/**
 * Principal components.
 *
 * @category principal components
 * @since 0.3.0
 */
export interface Pca {
  /** The column means subtracted. */
  readonly mean: Float64Array;
  /** The column scales divided by: ones unless `scale`. */
  readonly scale: Float64Array;
  /** The principal axes as rows (`k × d`), each with its largest entry positive. */
  readonly components: Linalg.Matrix;
  /** Each component's variance, with the `n − 1` divisor (R's `sdev²`). */
  readonly variances: Float64Array;
  /** Each component's share of the total variance. */
  readonly proportions: Float64Array;
  /** The singular values of the centred data. */
  readonly singularValues: Float64Array;
  /** The data projected onto the components (`n × k`). */
  readonly scores: Linalg.Matrix;
}

/**
 * Principal components analysis by the eigendecomposition of the sample
 * covariance (or correlation, when `scale`). Signs follow scikit-learn: each
 * axis's largest-magnitude entry is positive. Throws a `DimensionError` for
 * fewer than two rows or too many components.
 *
 * @example
 * ```ts
 * import * as Linalg from "@thomasfosterau/effect-statistics/Linalg"
 * import * as Multivariate from "@thomasfosterau/effect-statistics/Multivariate"
 *
 * const x = Linalg.fromRows([[1, 2], [2, 4.1], [3, 5.9], [4, 8]])
 * const pca = Multivariate.pca(x, { components: 1 })
 * pca.proportions[0] // ≈ 0.9999
 * ```
 *
 * @category principal components
 * @since 0.3.0
 */
export const pca = (matrix: Linalg.Matrix, options: PcaOptions = {}): Pca => {
  const { rows, cols } = matrix;
  require(rows >= 2, "pca", "needs at least two rows");
  const optionsComponents = options.components ?? Math.min(rows, cols);
  require(Number.isInteger(optionsComponents) &&
    optionsComponents >= 1 &&
    optionsComponents <=
      Math.min(rows, cols), "pca", `components must be 1 to ${Math.min(rows, cols)}`);
  const { mean, sd, centred } = centring(matrix, options.scale ?? false);
  const eigen = Linalg.eigenSymmetric(crossProduct(centred));
  const all = Float64Array.from(eigen.values).reverse();
  const total = Array.reduce(all, 0, (result, value) => result + Math.max(value, 0));
  const components = Linalg.make(
    optionsComponents,
    cols,
    Float64Array.from({ length: optionsComponents * cols }, (_, at) => {
      const column = cols - 1 - Math.floor(at / cols);
      const axis = Array.makeBy(cols, (innerIndex) =>
        Linalg.get(eigen.vectors, innerIndex, column),
      );
      const largest = Array.reduce(axis, 0, (result, value) =>
        Math.abs(value) > Math.abs(result) ? value : result,
      );
      return Math.sign(largest || 1) * (axis[at % cols] ?? 0);
    }),
  );
  const variances = Float64Array.from(all.subarray(0, optionsComponents), (index) =>
    Math.max(index, 0),
  );
  return {
    mean,
    scale: sd,
    components,
    variances,
    proportions: Float64Array.from(variances, (index) => index / total),
    singularValues: Float64Array.from(variances, (index) => Math.sqrt(index * (rows - 1))),
    scores: Linalg.multiply(centred, Linalg.transpose(components)),
  };
};

/**
 * How to fit a factor model.
 *
 * @category factor analysis
 * @since 0.3.0
 */
export interface FactorOptions {
  /** Rotate the loadings by varimax. Default `"varimax"`, as `factanal`. */
  readonly rotation?: "varimax" | "none";
  /** The smallest uniqueness allowed. Default 0.005, as `factanal`. */
  readonly lower?: number;
  /** The most optimiser iterations. Default 1000. */
  readonly maxIterations?: number;
}

/**
 * A fitted factor model.
 *
 * @category factor analysis
 * @since 0.3.0
 */
export interface FactorModel {
  /** `p × q` loadings on the correlation scale, sorted and signed as `factanal`'s. */
  readonly loadings: Linalg.Matrix;
  /** Each variable's uniqueness, `1 − communality`. */
  readonly uniquenesses: Float64Array;
  /** The minimised discrepancy (`factanal`'s `criteria["objective"]`). */
  readonly objective: number;
  /** The likelihood ratio test that `q` factors suffice, with Bartlett's correction. */
  readonly statistic: number;
  readonly degreesOfFreedom: number;
  /** `NaN` when there are no degrees of freedom. */
  readonly pValue: number;
}

/**
 * Maximum-likelihood factor analysis from a covariance or correlation
 * matrix and the number of observations behind it, as R's
 * `factanal(covmat = , n.obs = )`. Fails with a `NotConvergedError` when the
 * uniquenesses' search stops short.
 *
 * @example
 * ```ts
 * import { Result } from "effect"
 * import * as Linalg from "@thomasfosterau/effect-statistics/Linalg"
 * import * as Multivariate from "@thomasfosterau/effect-statistics/Multivariate"
 *
 * const r = Linalg.fromRows([
 *   [1, 0.6, 0.5, 0.1],
 *   [0.6, 1, 0.55, 0.15],
 *   [0.5, 0.55, 1, 0.05],
 *   [0.1, 0.15, 0.05, 1],
 * ])
 * const model = Multivariate.factorAnalysisFromCovariance(r, 200, 1)
 * Result.getOrThrow(model).uniquenesses // the fourth variable mostly unique
 * ```
 *
 * @category factor analysis
 * @since 0.3.0
 */
export const factorAnalysisFromCovariance = (
  covariance: Linalg.Matrix,
  observations: number,
  factors: number,
  options: FactorOptions = {},
): Result.Result<FactorModel, NotConvergedError | Linalg.SingularMatrixError> => {
  const rows = covariance.rows;
  const currentFactors = factors;
  require(covariance.cols === rows, "factorAnalysis", "the covariance must be square");
  const dof = ((rows - currentFactors) ** 2 - rows - currentFactors) / 2;
  require(Number.isInteger(currentFactors) &&
    currentFactors >= 1 &&
    dof >= 0, "factorAnalysis", `${currentFactors} factors are too many for ${rows} variables`);
  const singular = Float64Array.from(covariance.data, (index, at) => {
    const whole = Math.floor(at / rows);
    const remainder = at % rows;
    return (
      index /
      Math.sqrt(Linalg.get(covariance, whole, whole) * Linalg.get(covariance, remainder, remainder))
    );
  });
  const lower = options.lower ?? 0.005;
  return Result.flatMap(Linalg.inverse(Linalg.make(rows, rows, singular)), (inverse) => {
    const toPsi = (target: Float64Array) =>
      Float64Array.from(target, (index) => lower + (1 - lower) * Special.expit(index));
    const start = Float64Array.from({ length: rows }, (_, index) => {
      const psi = (1 - (0.5 * currentFactors) / rows) / Linalg.get(inverse, index, index);
      const quotient = (Math.min(Math.max(psi, lower + 1e-6), 1 - 1e-6) - lower) / (1 - lower);
      return Math.log(quotient / (1 - quotient));
    });
    const outcome = Optimise.lbfgs(
      (target, values) => {
        const psi = toPsi(target);
        const at = Kernel.loadingsAt(singular, rows, currentFactors, psi);
        const gradient = Kernel.discrepancyGradient(
          singular,
          rows,
          currentFactors,
          psi,
          at.loadings,
        );
        Array.forEach(Array.range(0, rows - 1), (amount) => {
          const expitValue = Special.expit(target[amount] ?? 0);
          values[amount] = (gradient[amount] ?? 0) * (1 - lower) * expitValue * (1 - expitValue);
        });
        return Kernel.discrepancy(at.values, rows, currentFactors);
      },
      start,
      {
        gradientTolerance: 1e-10,
        valueTolerance: 1e-15,
        maxIterations: options.maxIterations ?? 1000,
      },
      10,
    );
    if (!(outcome.stop === "converged" || outcome.stop === "lineSearch")) {
      return Result.fail(
        new NotConvergedError({
          method: "Multivariate.factorAnalysis",
          reason: outcome.stop,
          iterations: outcome.iterations,
          value: outcome.value,
        }),
      );
    }
    const uniquenesses = toPsi(outcome.x);
    const fitted = Kernel.loadingsAt(singular, rows, currentFactors, uniquenesses);
    const rotated =
      (options.rotation ?? "varimax") === "varimax"
        ? Kernel.varimax(fitted.loadings, rows, currentFactors)
        : fitted.loadings;
    const objective = Kernel.discrepancy(fitted.values, rows, currentFactors);
    const statistic =
      (observations - 1 - (2 * rows + 5) / 6 - (2 * currentFactors) / 3) * objective;
    return Result.succeed({
      loadings: Linalg.make(
        rows,
        currentFactors,
        Kernel.sortLoadings(rotated, rows, currentFactors),
      ),
      uniquenesses,
      objective,
      statistic,
      degreesOfFreedom: dof,
      pValue: dof > 0 ? Special.gammaQ(dof / 2, statistic / 2) : Number.NaN,
    });
  });
};

/**
 * Maximum-likelihood factor analysis of the columns of `matrix`, as R's
 * `factanal(x, factors)`: `factorAnalysisFromCovariance` on their sample
 * covariance.
 *
 * @example
 * ```ts
 * import { Result } from "effect"
 * import * as Linalg from "@thomasfosterau/effect-statistics/Linalg"
 * import * as Multivariate from "@thomasfosterau/effect-statistics/Multivariate"
 *
 * const x = Linalg.fromRows(
 *   globalThis.Array.from({ length: 40 }, (_, i) => {
 *     const f = Math.sin(i)
 *     return [f + 0.3 * Math.cos(3 * i), f + 0.3 * Math.sin(5 * i), f + 0.3 * Math.cos(7 * i), Math.sin(11 * i)]
 *   }),
 * )
 * Result.isSuccess(Multivariate.factorAnalysis(x, 1)) // true
 * ```
 *
 * @category factor analysis
 * @since 0.3.0
 */
export const factorAnalysis = (
  matrix: Linalg.Matrix,
  factors: number,
  options: FactorOptions = {},
): Result.Result<FactorModel, NotConvergedError | Linalg.SingularMatrixError> => {
  require(matrix.rows >= 2, "factorAnalysis", "needs at least two rows");
  return factorAnalysisFromCovariance(
    crossProduct(centring(matrix, false).centred),
    matrix.rows,
    factors,
    options,
  );
};
