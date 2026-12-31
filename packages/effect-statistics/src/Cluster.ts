/**
 * Clustering: k-means (Lloyd's algorithm with k-means++ restarts),
 * optimal one-dimensional k-means for map classes (Ckmeans.1d.dp), and
 * Gaussian mixtures by EM with scikit-learn's covariance forms.
 *
 * @example
 * ```ts
 * import * as Cluster from "@thomasfosterau/effect-statistics/Cluster"
 *
 * // Five colour classes for a choropleth of vote shares.
 * const shares = [0.31, 0.33, 0.35, 0.42, 0.44, 0.47, 0.52, 0.55, 0.61, 0.64, 0.7, 0.72]
 * Cluster.ckmeans(shares, 5).bounds // each class's [min, max]
 * ```
 *
 * @since 0.3.0
 */
import * as Array from "effect/Array";
import * as Option from "effect/Option";
import * as Order from "effect/Order";
import * as Result from "effect/Result";
import type { Source } from "./Distribution.ts";
import * as Kernel from "./internal/cluster.ts";
import * as Linalg from "./Linalg.ts";
import { NotConvergedError } from "./Optimise.ts";

const require = (condition: boolean, operation: string, reason: string): void => {
  if (!condition) throw new Linalg.DimensionError({ operation: `Cluster.${operation}`, reason });
};

/**
 * How to run k-means.
 *
 * @category k-means
 * @since 0.3.0
 */
export interface KMeansOptions {
  /** Starting centres (`k × d`); without them, k-means++ seeds from `source`. */
  readonly init?: Linalg.Matrix;
  /** Randomness for k-means++ seeding. Required without `init`. */
  readonly source?: Source;
  /** Seeded runs to try, keeping the lowest inertia. Default 10; 1 with `init`. */
  readonly restarts?: number;
  /** The most Lloyd iterations per run. Default 300. */
  readonly maxIterations?: number;
}

/**
 * A k-means clustering.
 *
 * @category k-means
 * @since 0.3.0
 */
export interface KMeans {
  /** `k × d`. */
  readonly centres: Linalg.Matrix;
  /** Each row's cluster. */
  readonly labels: Int32Array;
  readonly sizes: Float64Array;
  /** The within-cluster sum of squared distances. */
  readonly inertia: number;
  /** Lloyd iterations of the run kept. */
  readonly iterations: number;
}

/**
 * k-means by Lloyd's algorithm, from `init` or from the best of several
 * k-means++ seedings. An empty cluster takes the point farthest from its
 * centre, as in scikit-learn. Fails with a `NotConvergedError` when the kept
 * run's labels still change after `maxIterations`; throws a `DimensionError`
 * for a bad `k` or `init`, or neither `init` nor `source`.
 *
 * @example
 * ```ts
 * import { Result } from "effect"
 * import * as Cluster from "@thomasfosterau/effect-statistics/Cluster"
 * import * as Linalg from "@thomasfosterau/effect-statistics/Linalg"
 *
 * const x = Linalg.fromRows([[0, 0], [0, 1], [10, 10], [10, 11]])
 * const fit = Cluster.kMeans(x, 2, { init: Linalg.fromRows([[0, 0], [10, 10]]) })
 * Result.getOrThrow(fit).inertia // 1
 * ```
 *
 * @category k-means
 * @since 0.3.0
 */
export const kMeans = (
  matrix: Linalg.Matrix,
  count: number,
  options: KMeansOptions = {},
): Result.Result<KMeans, NotConvergedError> => {
  const { rows, cols } = matrix;
  require(Number.isInteger(count) &&
    count >= 1 &&
    count <= rows, "kMeans", `k must be 1 to ${rows}`);
  const maxIterations = options.maxIterations ?? 300;
  const starts = Option.match(Option.fromUndefinedOr(options.init), {
    onSome: (init) => {
      require(init.rows === count &&
        init.cols === cols, "kMeans", `init must be ${count} × ${cols}`);
      return [init.data];
    },
    onNone: () =>
      Option.match(Option.fromUndefinedOr(options.source), {
        onSome: (source) =>
          Array.makeBy(Math.max(1, options.restarts ?? 10), () =>
            Kernel.plusPlus(matrix.data, rows, cols, count, source),
          ),
        onNone: () => {
          throw new Linalg.DimensionError({
            operation: "Cluster.kMeans",
            reason: "needs init or a source",
          });
        },
      }),
  });
  const runs = Array.map(starts, (start) =>
    Kernel.lloyd(matrix.data, rows, cols, start, count, maxIterations),
  );
  const best = Array.reduce(
    runs,
    runs[0] ?? Kernel.lloyd(matrix.data, rows, cols, new Float64Array(count * cols), count, 0),
    (accumulated, run) => (run.inertia < accumulated.inertia ? run : accumulated),
  );
  if (!best.converged) {
    return Result.fail(
      new NotConvergedError({
        method: "Cluster.kMeans",
        reason: "maxIterations",
        iterations: best.iterations,
        value: best.inertia,
      }),
    );
  }
  return Result.succeed({
    centres: Linalg.make(count, cols, best.centres),
    labels: best.labels,
    sizes: best.sizes,
    inertia: best.inertia,
    iterations: best.iterations,
  });
};

/**
 * An optimal one-dimensional clustering.
 *
 * @category one-dimensional
 * @since 0.3.0
 */
export interface Ckmeans {
  /** Each value's cluster, numbered from the smallest values up. */
  readonly labels: Int32Array;
  readonly centres: Float64Array;
  readonly sizes: Float64Array;
  /** Each cluster's sum of squared deviations. */
  readonly withinSumOfSquares: Float64Array;
  /** Each cluster's smallest and largest value: map class breaks. */
  readonly bounds: ReadonlyArray<readonly [number, number]>;
}

/**
 * Optimal k-means in one dimension (Wang and Song's Ckmeans.1d.dp, as
 * simple-statistics' `ckmeans`): the partition of the sorted values into
 * `count` runs with the least within-cluster sum of squares, found exactly by
 * dynamic programming in `O(k n log n)`. Gives fewer clusters when there
 * are fewer distinct values. Throws a `DimensionError` for a `count` below 1,
 * no values, or a value that is not finite.
 *
 * @example
 * ```ts
 * import * as Cluster from "@thomasfosterau/effect-statistics/Cluster"
 *
 * Cluster.ckmeans([-1, 2, -1, 2, 4, 5, 6, -1, 2, -1], 3).centres // [-1, 2, 5]
 * ```
 *
 * @category one-dimensional
 * @since 0.3.0
 */
export const ckmeans = (values: ArrayLike<number>, count: number): Ckmeans => {
  const valuesLength = values.length;
  require(valuesLength >= 1 &&
    Number.isInteger(count) &&
    count >= 1, "ckmeans", "needs values and a positive integer k");
  require(Array.every(
    globalThis.Array.from(values),
    Number.isFinite,
  ), "ckmeans", "values must be finite");
  const order = Array.sort(
    Array.makeBy(valuesLength, (row) => row),
    Order.mapInput(Order.Number, (row: number) => values[row] ?? 0),
  );
  const sorted = Float64Array.from(order, (row) => values[row] ?? 0);
  const distinct = Array.reduce(Array.range(1, valuesLength - 1), 1, (total, row) =>
    row < valuesLength && sorted[row] !== sorted[row - 1] ? total + 1 : total,
  );
  const smallest = Math.min(count, distinct);
  const { starts } = Kernel.ckmeans(sorted, smallest);
  const labels = new Int32Array(valuesLength);
  const clusters = Array.makeBy(smallest, (index) =>
    sorted.subarray(starts[index] ?? 0, starts[index + 1] ?? valuesLength),
  );
  Array.forEach(clusters, (_, index) =>
    Array.forEach(
      Array.range(starts[index] ?? 0, (starts[index + 1] ?? valuesLength) - 1),
      (scale) => {
        labels[order[scale] ?? 0] = index;
      },
    ),
  );
  const centres = Float64Array.from(
    clusters,
    (cl) => Array.reduce(cl, 0, (total, value) => total + value) / cl.length,
  );
  return {
    labels,
    centres,
    sizes: Float64Array.from(clusters, (cl) => cl.length),
    withinSumOfSquares: Float64Array.from(clusters, (cl, index) =>
      Array.reduce(cl, 0, (total, value) => total + (value - (centres[index] ?? 0)) ** 2),
    ),
    bounds: Array.map(
      clusters,
      (cl) => [cl[0] ?? Number.NaN, cl[cl.length - 1] ?? Number.NaN] as const,
    ),
  };
};

/**
 * The shape of each component's covariance, as scikit-learn's
 * `covariance_type`: its own full matrix, one shared full matrix, its own
 * diagonal, or its own single variance.
 *
 * @category mixtures
 * @since 0.3.0
 */
export type CovarianceType = Kernel.CovarianceType;

/**
 * Starting parameters for EM.
 *
 * @category mixtures
 * @since 0.3.0
 */
export interface MixtureStart {
  readonly weights: ArrayLike<number>;
  /** `k × d`. */
  readonly means: Linalg.Matrix;
  /** One `d × d` covariance per component. */
  readonly covariances: ReadonlyArray<Linalg.Matrix>;
}

/**
 * How to fit a Gaussian mixture.
 *
 * @category mixtures
 * @since 0.3.0
 */
export interface MixtureOptions {
  /** Default `"full"`. */
  readonly covariance?: CovarianceType;
  /** Starting parameters; without them, k-means from `source` gives hard responsibilities, as scikit-learn. */
  readonly init?: MixtureStart;
  /** Randomness for the k-means start. Required without `init`. */
  readonly source?: Source;
  /** Added to each covariance's diagonal, scikit-learn's `reg_covar`. Default `1e-6`. */
  readonly regularisation?: number;
  /** Stop when the mean log-likelihood changes by less. Default `1e-8`. */
  readonly tolerance?: number;
  /** The most EM iterations. Default 1000. */
  readonly maxIterations?: number;
}

/**
 * A fitted Gaussian mixture.
 *
 * @category mixtures
 * @since 0.3.0
 */
export interface Mixture {
  readonly covarianceType: CovarianceType;
  readonly weights: Float64Array;
  /** `k × d`. */
  readonly means: Linalg.Matrix;
  /** Each component's full `d × d` covariance, whatever its form. */
  readonly covariances: ReadonlyArray<Linalg.Matrix>;
  /** `n × k`: each row's posterior probability of each component. */
  readonly responsibilities: Linalg.Matrix;
  /** Each row's most probable component. */
  readonly labels: Int32Array;
  readonly logLikelihood: number;
  readonly aic: number;
  readonly bic: number;
  readonly iterations: number;
}

const parameterCount = (type: CovarianceType, count: number, dimensions: number): number => {
  const covariance = {
    full: (count * dimensions * (dimensions + 1)) / 2,
    tied: (dimensions * (dimensions + 1)) / 2,
    diag: count * dimensions,
    spherical: count,
  }[type];
  return covariance + count * dimensions + count - 1;
};

const fromHard = (
  matrix: Linalg.Matrix,
  count: number,
  labels: Int32Array,
  type: CovarianceType,
  reg: number,
): Kernel.Mixture => {
  const resp = new Float64Array(matrix.rows * count);
  Array.forEach(Array.range(0, matrix.rows - 1), (row) => {
    resp[row * count + (labels[row] ?? 0)] = 1;
  });
  return Kernel.maximise(matrix.data, matrix.rows, matrix.cols, resp, count, type, reg);
};

const fromStart = (start: MixtureStart, count: number, dimensions: number): Kernel.Mixture => {
  require(start.weights.length === count &&
    start.means.rows === count &&
    start.means.cols === dimensions &&
    start.covariances.length ===
      count, "gaussianMixture", `init needs ${count} weights, a ${count} × ${dimensions} matrix of means and ${count} covariances`);
  const covariances = new Float64Array(count * dimensions * dimensions);
  Array.forEach(start.covariances, (covariance, index) => {
    require(covariance.rows === dimensions &&
      covariance.cols ===
        dimensions, "gaussianMixture", `each covariance must be ${dimensions} × ${dimensions}`);
    covariances.set(covariance.data, index * dimensions * dimensions);
  });
  return {
    weights: Float64Array.from(start.weights),
    means: Float64Array.from(start.means.data),
    covariances,
  };
};

/**
 * Fits a mixture of `count` Gaussians by EM, as scikit-learn's
 * `GaussianMixture`. Fails with a `NotConvergedError` when EM runs out of
 * iterations, or a `Linalg.NotPositiveDefiniteError` when a covariance
 * collapses (raise `regularisation`). Throws a `DimensionError` for a bad
 * `count` or `init`, or neither `init` nor `source`.
 *
 * @example
 * ```ts
 * import { Result } from "effect"
 * import * as Cluster from "@thomasfosterau/effect-statistics/Cluster"
 * import * as Linalg from "@thomasfosterau/effect-statistics/Linalg"
 *
 * const x = Linalg.fromRows([[0], [0.2], [-0.1], [5], [5.3], [4.9]])
 * const start = {
 *   weights: [0.5, 0.5],
 *   means: Linalg.fromRows([[0], [5]]),
 *   covariances: [Linalg.fromRows([[1]]), Linalg.fromRows([[1]])],
 * }
 * const fit = Cluster.gaussianMixture(x, 2, { init: start })
 * Result.getOrThrow(fit).labels // [0, 0, 0, 1, 1, 1]
 * ```
 *
 * @category mixtures
 * @since 0.3.0
 */
export const gaussianMixture = (
  matrix: Linalg.Matrix,
  count: number,
  options: MixtureOptions = {},
): Result.Result<Mixture, NotConvergedError | Linalg.NotPositiveDefiniteError> => {
  const { rows, cols } = matrix;
  require(Number.isInteger(count) &&
    count >= 1 &&
    count <= rows, "gaussianMixture", `k must be 1 to ${rows}`);
  const type = options.covariance ?? "full";
  const reg = options.regularisation ?? 1e-6;
  const start: Result.Result<Kernel.Mixture, NotConvergedError> = Option.match(
    Option.fromUndefinedOr(options.init),
    {
      onSome: (init) => Result.succeed(fromStart(init, count, cols)),
      onNone: () =>
        Result.map(
          kMeans(matrix, count, {
            ...Option.match(Option.fromUndefinedOr(options.source), {
              onSome: (source) => ({ source, restarts: 1 }),
              onNone: () => ({}),
            }),
          }),
          (fit) => fromHard(matrix, count, fit.labels, type, reg),
        ),
    },
  );
  type Outcome = Result.Result<Mixture, NotConvergedError | Linalg.NotPositiveDefiniteError>;
  return Result.flatMap(start, (mixture): Outcome =>
    Option.match(
      Kernel.em(
        matrix.data,
        rows,
        cols,
        mixture,
        count,
        type,
        reg,
        options.tolerance ?? 1e-8,
        options.maxIterations ?? 1000,
      ),
      {
        onNone: (): Outcome => Result.fail(new Linalg.NotPositiveDefiniteError()),
        onSome: (fit): Outcome => {
          if (!fit.converged) {
            return Result.fail(
              new NotConvergedError({
                method: "Cluster.gaussianMixture",
                reason: "maxIterations",
                iterations: fit.iterations,
                value: fit.logLikelihood,
              }),
            );
          }
          const responsibilities = Linalg.make(rows, count, fit.responsibilities);
          const parameters = parameterCount(type, count, cols);
          return Result.succeed({
            covarianceType: type,
            weights: fit.mixture.weights,
            means: Linalg.make(count, cols, fit.mixture.means),
            covariances: Array.makeBy(count, (index) =>
              Linalg.make(
                cols,
                cols,
                fit.mixture.covariances.slice(index * cols * cols, (index + 1) * cols * cols),
              ),
            ),
            responsibilities,
            labels: Int32Array.from({ length: rows }, (_, row) =>
              Array.reduce(Array.range(0, count - 1), 0, (best, code) =>
                Linalg.get(responsibilities, row, code) > Linalg.get(responsibilities, row, best)
                  ? code
                  : best,
              ),
            ),
            logLikelihood: fit.logLikelihood,
            aic: -2 * fit.logLikelihood + 2 * parameters,
            bic: -2 * fit.logLikelihood + parameters * Math.log(rows),
            iterations: fit.iterations,
          });
        },
      },
    ),
  );
};
