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
const centring = (x: Linalg.Matrix, scale: boolean) => {
  const { rows: n, cols: d } = x;
  const mean = Float64Array.from(
    { length: d },
    (_, j) => Array.reduce(Array.range(0, n - 1), 0, (s, i) => s + Linalg.get(x, i, j)) / n,
  );
  const sd = Float64Array.from({ length: d }, (_, j) =>
    scale
      ? Math.sqrt(
          Array.reduce(
            Array.range(0, n - 1),
            0,
            (s, i) => s + (Linalg.get(x, i, j) - (mean[j] ?? 0)) ** 2,
          ) /
            (n - 1),
        )
      : 1,
  );
  const centred = Linalg.make(
    n,
    d,
    Float64Array.from(x.data, (v, k) => (v - (mean[k % d] ?? 0)) / (sd[k % d] ?? 1)),
  );
  return { mean, sd, centred };
};

/** `XᵀX / (n − 1)`. */
const crossProduct = (x: Linalg.Matrix): Linalg.Matrix => {
  const product = Linalg.multiply(Linalg.transpose(x), x);
  return Linalg.make(
    product.rows,
    product.cols,
    Float64Array.from(product.data, (v) => v / (x.rows - 1)),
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
export const pca = (x: Linalg.Matrix, options: PcaOptions = {}): Pca => {
  const { rows: n, cols: d } = x;
  require(n >= 2, "pca", "needs at least two rows");
  const k = options.components ?? Math.min(n, d);
  require(Number.isInteger(k) &&
    k >= 1 &&
    k <= Math.min(n, d), "pca", `components must be 1 to ${Math.min(n, d)}`);
  const { mean, sd, centred } = centring(x, options.scale ?? false);
  const eigen = Linalg.eigenSymmetric(crossProduct(centred));
  const all = Float64Array.from(eigen.values).reverse();
  const total = Array.reduce(all, 0, (s, v) => s + Math.max(v, 0));
  const components = Linalg.make(
    k,
    d,
    Float64Array.from({ length: k * d }, (_, at) => {
      const column = d - 1 - Math.floor(at / d);
      const axis = Array.makeBy(d, (j) => Linalg.get(eigen.vectors, j, column));
      const largest = Array.reduce(axis, 0, (m, v) => (Math.abs(v) > Math.abs(m) ? v : m));
      return Math.sign(largest || 1) * (axis[at % d] ?? 0);
    }),
  );
  const variances = Float64Array.from(all.subarray(0, k), (v) => Math.max(v, 0));
  return {
    mean,
    scale: sd,
    components,
    variances,
    proportions: Float64Array.from(variances, (v) => v / total),
    singularValues: Float64Array.from(variances, (v) => Math.sqrt(v * (n - 1))),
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
  const p = covariance.rows;
  const q = factors;
  require(covariance.cols === p, "factorAnalysis", "the covariance must be square");
  const dof = ((p - q) ** 2 - p - q) / 2;
  require(Number.isInteger(q) &&
    q >= 1 &&
    dof >= 0, "factorAnalysis", `${q} factors are too many for ${p} variables`);
  const s = Float64Array.from(covariance.data, (v, at) => {
    const a = Math.floor(at / p);
    const b = at % p;
    return v / Math.sqrt(Linalg.get(covariance, a, a) * Linalg.get(covariance, b, b));
  });
  const lower = options.lower ?? 0.005;
  return Result.flatMap(Linalg.inverse(Linalg.make(p, p, s)), (inverse) => {
    const toPsi = (t: Float64Array) =>
      Float64Array.from(t, (v) => lower + (1 - lower) * Special.expit(v));
    const start = Float64Array.from({ length: p }, (_, a) => {
      const psi = (1 - (0.5 * q) / p) / Linalg.get(inverse, a, a);
      const u = (Math.min(Math.max(psi, lower + 1e-6), 1 - 1e-6) - lower) / (1 - lower);
      return Math.log(u / (1 - u));
    });
    const outcome = Optimise.lbfgs(
      (t, g) => {
        const psi = toPsi(t);
        const at = Kernel.loadingsAt(s, p, q, psi);
        const gradient = Kernel.discrepancyGradient(s, p, q, psi, at.loadings);
        Array.forEach(Array.range(0, p - 1), (a) => {
          const e = Special.expit(t[a] ?? 0);
          g[a] = (gradient[a] ?? 0) * (1 - lower) * e * (1 - e);
        });
        return Kernel.discrepancy(at.values, p, q);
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
    const fitted = Kernel.loadingsAt(s, p, q, uniquenesses);
    const rotated =
      (options.rotation ?? "varimax") === "varimax"
        ? Kernel.varimax(fitted.loadings, p, q)
        : fitted.loadings;
    const objective = Kernel.discrepancy(fitted.values, p, q);
    const statistic = (observations - 1 - (2 * p + 5) / 6 - (2 * q) / 3) * objective;
    return Result.succeed({
      loadings: Linalg.make(p, q, Kernel.sortLoadings(rotated, p, q)),
      uniquenesses,
      objective,
      statistic,
      degreesOfFreedom: dof,
      pValue: dof > 0 ? Special.gammaQ(dof / 2, statistic / 2) : Number.NaN,
    });
  });
};

/**
 * Maximum-likelihood factor analysis of the columns of `x`, as R's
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
  x: Linalg.Matrix,
  factors: number,
  options: FactorOptions = {},
): Result.Result<FactorModel, NotConvergedError | Linalg.SingularMatrixError> => {
  require(x.rows >= 2, "factorAnalysis", "needs at least two rows");
  return factorAnalysisFromCovariance(
    crossProduct(centring(x, false).centred),
    x.rows,
    factors,
    options,
  );
};
