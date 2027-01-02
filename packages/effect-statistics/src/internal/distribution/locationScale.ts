import * as Special from "../special.ts";
import { requireLocationScale, type Univariate, univariate } from "./model.ts";

/**
 * The logistic distribution with location `μ` and scale `s`: `P(X ≤ x) =
 * 1 / (1 + e^{−(x − μ)/s})`. Sampled by inversion.
 *
 * Throws a `ParameterError` unless `location` is finite and `scale` finite
 * and positive.
 *
 * @example
 * ```ts
 * import * as Distribution from "@thomasfosterau/effect-statistics/Distribution"
 *
 * Distribution.logistic(0, 1).cdf(0) // 0.5
 * ```
 *
 * @category constructors
 * @since 0.3.0
 */
export const logistic = (location = 0, scale = 1): Univariate => {
  requireLocationScale("Logistic", location, scale);
  const callback = (value: number) => (value - location) / scale;
  const quantile = (probability: number) => location + scale * Special.logit(probability);
  return univariate({
    tag: "Logistic",
    discrete: false,
    support: [-Infinity, Infinity],
    mean: location,
    variance: (Math.PI * scale) ** 2 / 3,
    median: location,
    mode: location,
    skewness: 0,
    kurtosis: 1.2,
    entropy: Math.log(scale) + 2,
    sample: (source) => quantile(source.nextDouble()),
    logDensity: (value) => {
      const magnitude = Math.abs(callback(value));
      return -magnitude - Math.log(scale) - 2 * Math.log1p(Math.exp(-magnitude));
    },
    cdf: (value) => Special.expit(callback(value)),
    survival: (value) => Special.expit(-callback(value)),
    quantile,
    inverseSurvival: (value) => location - scale * Special.logit(value),
  });
};

/** `P(Z > t)` for the standard Cauchy and `t ≥ 0`. */
const cauchyTail = (statistic: number): number => Math.atan2(1, statistic) / Math.PI;

/**
 * The Cauchy distribution with location `x₀` and scale `γ`: Student's t
 * with one degree of freedom, whose mean and variance do not exist (`NaN`).
 * Sampled by inversion.
 *
 * Throws a `ParameterError` unless `location` is finite and `scale` finite
 * and positive.
 *
 * @example
 * ```ts
 * import * as Distribution from "@thomasfosterau/effect-statistics/Distribution"
 *
 * Distribution.cauchy(0, 1).quantile(0.75) // 1
 * ```
 *
 * @category constructors
 * @since 0.3.0
 */
export const cauchy = (location = 0, scale = 1): Univariate => {
  requireLocationScale("Cauchy", location, scale);
  const callback = (value: number) => (value - location) / scale;
  // Each tail from its own end, so neither loses digits to 1 − p.
  const quantile = (probability: number) =>
    probability < 0.5
      ? location - scale / Math.tan(Math.PI * probability)
      : location + scale / Math.tan(Math.PI * (1 - probability));
  return univariate({
    tag: "Cauchy",
    discrete: false,
    support: [-Infinity, Infinity],
    mean: Number.NaN,
    variance: Number.NaN,
    median: location,
    mode: location,
    skewness: Number.NaN,
    kurtosis: Number.NaN,
    entropy: Math.log(4 * Math.PI * scale),
    sample: (source) => quantile(source.nextDouble()),
    logDensity: (value) => -Math.log(Math.PI * scale) - Math.log1p(callback(value) ** 2),
    cdf: (value) =>
      callback(value) < 0 ? cauchyTail(-callback(value)) : 1 - cauchyTail(callback(value)),
    survival: (value) =>
      callback(value) > 0 ? cauchyTail(callback(value)) : 1 - cauchyTail(-callback(value)),
    quantile,
    inverseSurvival: (value) => 2 * location - quantile(value),
  });
};

/** The standard Laplace's tail probability beyond `statistic >= 0`. */
const laplaceTail = (statistic: number): number => 0.5 * Math.exp(-statistic);

/**
 * The Laplace (double exponential) distribution with location `μ` and scale
 * `b`: density `e^{−|x − μ|/b} / 2b`. Sampled by inversion.
 *
 * Throws a `ParameterError` unless `location` is finite and `scale` finite
 * and positive.
 *
 * @example
 * ```ts
 * import * as Distribution from "@thomasfosterau/effect-statistics/Distribution"
 *
 * Distribution.laplace(0, 1).variance // 2
 * ```
 *
 * @category constructors
 * @since 0.3.0
 */
export const laplace = (location = 0, scale = 1): Univariate => {
  requireLocationScale("Laplace", location, scale);
  const callback = (value: number) => (value - location) / scale;
  const quantile = (probability: number) =>
    probability < 0.5
      ? location + scale * Math.log(2 * probability)
      : location - scale * Math.log(2 * (1 - probability));
  return univariate({
    tag: "Laplace",
    discrete: false,
    support: [-Infinity, Infinity],
    mean: location,
    variance: 2 * scale * scale,
    median: location,
    mode: location,
    skewness: 0,
    kurtosis: 3,
    entropy: Math.log(2 * scale) + 1,
    sample: (source) => quantile(source.nextDouble()),
    logDensity: (value) => -Math.log(2 * scale) - Math.abs(callback(value)),
    cdf: (value) =>
      callback(value) < 0 ? laplaceTail(-callback(value)) : 1 - laplaceTail(callback(value)),
    survival: (value) =>
      callback(value) > 0 ? laplaceTail(callback(value)) : 1 - laplaceTail(-callback(value)),
    quantile,
    inverseSurvival: (value) => 2 * location - quantile(value),
  });
};
