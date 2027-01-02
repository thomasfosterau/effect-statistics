import * as Result from "effect/Result";
import * as Kernel from "../linalg.ts";
import * as Sampling from "../sampling.ts";
import * as Special from "../special.ts";
import * as Linalg from "../../Linalg.ts";
import {
  isPositive,
  type Multivariate,
  ParameterError,
  require,
  type Source,
  type WritableArray,
} from "./model.ts";

interface LocationScale {
  readonly mu: Float64Array;
  readonly factor: Linalg.Cholesky;
}

/** The Cholesky factor of a location–scale family's matrix, or a `ParameterError`. */
const choleskyOf = (
  tag: string,
  location: ArrayLike<number>,
  matrix: Linalg.Matrix,
): LocationScale => {
  const mu = Float64Array.from(location);
  const length = mu.length;
  require(length > 0, tag, "needs at least one dimension");
  require(mu.every(Number.isFinite), tag, "every entry of the mean must be finite");
  require(matrix.rows === length &&
    matrix.cols ===
      length, tag, `needs a ${length} × ${length} matrix, got ${matrix.rows} × ${matrix.cols}`);
  const factor = Linalg.cholesky(matrix);
  if (Result.isFailure(factor))
    throw new ParameterError({
      distribution: tag,
      reason: "the matrix must be symmetric positive definite",
    });
  return { mu, factor: factor.success };
};

/**
 * A location–scale draw `μ + L·z / s` for standard normal `z` and a per-draw
 * divisor `s` (1 for the normal, a scaled chi for the t).
 */
const locationScale = (
  tag: string,
  { factor, mu }: LocationScale,
  divisor: (source: Source) => number,
  logDensity: (mahalanobis: number) => number,
  mean: Float64Array,
): Multivariate => {
  const length = mu.length;
  const data = factor.lower.data;
  const scores = new Float64Array(length);
  const sampleInto = <W extends WritableArray>(source: Source, out: W): W => {
    Sampling.fillNormal(source, scores, 0, 1);
    const divisorValue = divisor(source);
    Kernel.lowerTimes(data, length, scores, out);
    globalThis.Array.from(mu, (index, row) => (out[row] = (out[row] ?? 0) / divisorValue + index));
    return out;
  };
  return {
    _tag: tag,
    dimension: length,
    mean,
    sample: (source) => sampleInto(source, new Float64Array(length)),
    sampleInto,
    logDensity: (design) =>
      design.length === length ? logDensity(mahalanobis(factor, mu, design)) : Number.NaN,
  };
};

/** The squared Mahalanobis distance `|L⁻¹(x − μ)|²`. */
const mahalanobis = (
  factor: Linalg.Cholesky,
  mu: Float64Array,
  design: ArrayLike<number>,
): number =>
  factor
    .solveLower(Float64Array.from(mu, (index, row) => (design[row] ?? Number.NaN) - index))
    .reduce((total, variance) => total + variance * variance, 0);

/**
 * The multivariate normal distribution with mean `mean` and covariance
 * `covariance`, through its Cholesky factor `L`: a draw is `mean + L·z` for
 * standard normal `z`.
 *
 * Throws a `ParameterError` unless the mean is finite and the covariance is
 * a matching symmetric positive definite matrix.
 *
 * @example
 * ```ts
 * import * as Random from "@thomasfosterau/effect-ext/Random"
 * import * as Distribution from "@thomasfosterau/effect-statistics/Distribution"
 * import * as Linalg from "@thomasfosterau/effect-statistics/Linalg"
 *
 * // Correlated two-party swings in two seats.
 * const swing = Distribution.multivariateNormal([0, 0], Linalg.fromRows([[4, 3], [3, 4]]))
 * swing.sample(Random.philox(1))
 * ```
 *
 * @category constructors
 * @since 0.2.0
 */
export const multivariateNormal = (
  mean: ArrayLike<number>,
  covariance: Linalg.Matrix,
): Multivariate => {
  const fit = choleskyOf("MultivariateNormal", mean, covariance);
  const base = -0.5 * fit.factor.logDeterminant - fit.mu.length * Special.LN_SQRT_2PI;
  return locationScale(
    "MultivariateNormal",
    fit,
    () => 1,
    (value) => base - 0.5 * value,
    fit.mu,
  );
};

/**
 * The multivariate Student-t distribution with `df` degrees of freedom,
 * location `location` and scale matrix `scale` (its covariance is
 * `scale · df / (df − 2)` for `df > 2`): a multivariate normal over the root
 * of a scaled chi-squared, so it has heavier, jointly fat tails.
 *
 * Throws a `ParameterError` unless `df` is finite and positive, the
 * location is finite and the scale is a matching symmetric positive
 * definite matrix.
 *
 * @example
 * ```ts
 * import * as Distribution from "@thomasfosterau/effect-statistics/Distribution"
 * import * as Linalg from "@thomasfosterau/effect-statistics/Linalg"
 *
 * Distribution.multivariateT(5, [0, 0], Linalg.identity(2)).mean // [0, 0]
 * ```
 *
 * @category constructors
 * @since 0.2.0
 */
export const multivariateT = (
  df: number,
  location: ArrayLike<number>,
  scale: Linalg.Matrix,
): Multivariate => {
  require(isPositive(df), "MultivariateT", `df must be finite and > 0, got ${df}`);
  const fit = choleskyOf("MultivariateT", location, scale);
  const length = fit.mu.length;
  const base =
    Special.logGamma((df + length) / 2) -
    Special.logGamma(df / 2) -
    (length / 2) * Math.log(df * Math.PI) -
    0.5 * fit.factor.logDeterminant;
  return locationScale(
    "MultivariateT",
    fit,
    (source) => Math.sqrt((2 * Sampling.standardGamma(source, df / 2)) / df),
    (mean) => base - ((df + length) / 2) * Math.log1p(mean / df),
    df > 1 ? fit.mu : fit.mu.map(() => Number.NaN),
  );
};
