import * as Sampling from "../sampling.ts";
import * as Special from "../special.ts";
import { isPositive, require, type Univariate, univariate } from "./model.ts";

// Normals built here, whose truncations have closed-form moments.
export const normals = new WeakSet<Univariate>();

/**
 * The normal distribution with mean `mean` and standard deviation `sd`,
 * sampled by Box–Muller (a fill uses both values of each pair). With `sd = 0`
 * it is a point mass at `mean`, whose density is infinite there.
 *
 * Throws a `ParameterError` unless `mean` is finite and `sd` finite and
 * non-negative.
 *
 * @example
 * ```ts
 * import * as Random from "@thomasfosterau/effect-ext/Random"
 * import * as Distribution from "@thomasfosterau/effect-statistics/Distribution"
 *
 * Distribution.normal().sample(Random.philox(1)) // standard normal
 * Distribution.normal().quantile(0.975) // 1.959963984540054
 * ```
 *
 * @category constructors
 * @since 0.1.0
 */
export const normal = (mean = 0, sd = 1): Univariate => {
  require(Number.isFinite(mean), "Normal", `mean must be finite, got ${mean}`);
  require(Number.isFinite(sd) && sd >= 0, "Normal", `sd must be finite and >= 0, got ${sd}`);
  const logSd = Math.log(sd);
  const univariateResult = univariate({
    tag: "Normal",
    discrete: false,
    support: [-Infinity, Infinity],
    mean,
    variance: sd * sd,
    median: mean,
    mode: mean,
    skewness: 0,
    kurtosis: 0,
    entropy: 0.5 + Special.LN_SQRT_2PI + logSd,
    sample: (source) => mean + sd * Sampling.standardNormal(source),
    fill: (source, out) => Sampling.fillNormal(source, out, mean, sd),
    logDensity: (value) => {
      const quotient = (value - mean) / sd;
      return -0.5 * quotient * quotient - logSd - Special.LN_SQRT_2PI;
    },
    cdf: (value) => Special.normalCdf((value - mean) / sd),
    survival: (value) => Special.normalCdf((mean - value) / sd),
    quantile: (probability) => mean + sd * Special.normalQuantile(probability),
    inverseSurvival: (quantile) => mean + sd * Special.normalQuantileUpper(quantile),
  });
  normals.add(univariateResult);
  return univariateResult;
};

/**
 * The lognormal distribution: `exp` of a normal with mean `mu` and standard
 * deviation `sigma` on the log scale.
 *
 * Throws a `ParameterError` unless `mu` is finite and `sigma` finite and
 * positive.
 *
 * @example
 * ```ts
 * import * as Distribution from "@thomasfosterau/effect-statistics/Distribution"
 *
 * const income = Distribution.lognormal(11, 0.6)
 * income.quantile(0.5) // e¹¹, the median
 * ```
 *
 * @category constructors
 * @since 0.2.0
 */
export const lognormal = (mu = 0, sigma = 1): Univariate => {
  require(Number.isFinite(mu), "Lognormal", `mu must be finite, got ${mu}`);
  require(isPositive(sigma), "Lognormal", `sigma must be finite and > 0, got ${sigma}`);
  const s2 = sigma * sigma;
  const base = normal(mu, sigma);
  return univariate({
    tag: "Lognormal",
    discrete: false,
    support: [0, Infinity],
    mean: Math.exp(mu + s2 / 2),
    variance: Math.expm1(s2) * Math.exp(2 * mu + s2),
    median: Math.exp(mu),
    mode: Math.exp(mu - s2),
    skewness: (Math.exp(s2) + 2) * Math.sqrt(Math.expm1(s2)),
    kurtosis: Math.exp(4 * s2) + 2 * Math.exp(3 * s2) + 3 * Math.exp(2 * s2) - 6,
    entropy: mu + 0.5 + Special.LN_SQRT_2PI + Math.log(sigma),
    sample: (source) => Math.exp(base.sample(source)),
    fill: (source, out) => {
      Sampling.fillNormal(source, out, mu, sigma);
      Sampling.mapInPlace(out, Math.exp);
    },
    logDensity: (value) =>
      value === 0 ? -Infinity : base.logDensity(Math.log(value)) - Math.log(value),
    cdf: (value) => (value === 0 ? 0 : base.cdf(Math.log(value))),
    survival: (value) => (value === 0 ? 1 : base.survival(Math.log(value))),
    quantile: (probability) => Math.exp(base.quantile(probability)),
    inverseSurvival: (quantile) => Math.exp(base.inverseSurvival(quantile)),
  });
};
