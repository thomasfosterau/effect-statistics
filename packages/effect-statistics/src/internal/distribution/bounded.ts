import { require, type Univariate, univariate } from "./model.ts";

/**
 * The uniform distribution on `[lower, upper]`.
 *
 * Throws a `ParameterError` unless both are finite and `lower < upper`.
 *
 * @example
 * ```ts
 * import * as Distribution from "@thomasfosterau/effect-statistics/Distribution"
 *
 * Distribution.uniform(-1, 1).variance // 1 / 3
 * ```
 *
 * @category constructors
 * @since 0.2.0
 */
export const uniform = (lower = 0, upper = 1): Univariate => {
  require(Number.isFinite(lower) &&
    Number.isFinite(upper) &&
    lower < upper, "Uniform", `needs finite lower < upper, got [${lower}, ${upper}]`);
  const width = upper - lower;
  return univariate({
    tag: "Uniform",
    discrete: false,
    support: [lower, upper],
    mean: lower + width / 2,
    variance: (width * width) / 12,
    median: lower + width / 2,
    mode: Number.NaN,
    skewness: 0,
    kurtosis: -1.2,
    entropy: Math.log(width),
    sample: (source) => lower + width * source.nextDouble(),
    logDensity: () => -Math.log(width),
    cdf: (value) => (value - lower) / width,
    survival: (value) => (upper - value) / width,
    quantile: (probability) => lower + width * probability,
    inverseSurvival: (quantile) => upper - width * quantile,
  });
};

/**
 * The triangular distribution on `[lower, upper]` with its peak at `mode`.
 * Sampled by inversion.
 *
 * Throws a `ParameterError` unless all three are finite and
 * `lower ≤ mode ≤ upper` with `lower < upper`.
 *
 * @example
 * ```ts
 * import * as Distribution from "@thomasfosterau/effect-statistics/Distribution"
 *
 * // A three-point estimate of a project's duration, in weeks.
 * Distribution.triangular(4, 6, 12).mean // 22 / 3
 * ```
 *
 * @category constructors
 * @since 0.3.0
 */
export const triangular = (lower: number, mode: number, upper: number): Univariate => {
  require([lower, mode, upper].every(Number.isFinite) &&
    lower <= mode &&
    mode <= upper &&
    lower <
      upper, "Triangular", `needs finite lower ≤ mode ≤ upper with lower < upper, got ${lower}, ${mode}, ${upper}`);
  const width = upper - lower;
  const left = mode - lower;
  const right = upper - mode;
  const peak = left / width;
  const spread = lower ** 2 + mode ** 2 + upper ** 2 - lower * mode - lower * upper - mode * upper;
  const fromLeft = (probability: number) => lower + Math.sqrt(probability * width * left);
  const fromRight = (value: number) => upper - Math.sqrt(value * width * right);
  const quantile = (probability: number) =>
    probability < peak ? fromLeft(probability) : fromRight(1 - probability);
  return univariate({
    tag: "Triangular",
    discrete: false,
    support: [lower, upper],
    mean: (lower + mode + upper) / 3,
    variance: spread / 18,
    median: quantile(0.5),
    mode,
    skewness:
      (Math.SQRT2 *
        (lower + upper - 2 * mode) *
        (2 * lower - upper - mode) *
        (lower - 2 * upper + mode)) /
      (5 * spread ** 1.5),
    kurtosis: -0.6,
    entropy: 0.5 + Math.log(width / 2),
    sample: (source) => quantile(source.nextDouble()),
    logDensity: (value) =>
      Math.LN2 -
      Math.log(width) +
      (value < mode
        ? Math.log((value - lower) / left)
        : value > mode
          ? Math.log((upper - value) / right)
          : 0),
    cdf: (value) =>
      value < mode || (value === mode && left > 0)
        ? (value - lower) ** 2 / (width * left)
        : 1 - (upper - value) ** 2 / (width * right),
    survival: (value) =>
      value < mode || (value === mode && left > 0)
        ? 1 - (value - lower) ** 2 / (width * left)
        : (upper - value) ** 2 / (width * right),
    quantile,
    inverseSurvival: (value) => (1 - value < peak ? fromLeft(1 - value) : fromRight(value)),
  });
};
