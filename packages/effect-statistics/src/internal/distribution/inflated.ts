import * as Families from "../families.ts";
import { isProbability, require, type Source, type Univariate, univariate } from "./model.ts";

const requireCount = (tag: string, distribution: Univariate, zeroProbability: number): void => {
  require(distribution.discrete &&
    distribution.support[0] ===
      0, tag, `needs a count distribution on 0, 1, 2, …, got ${distribution._tag}`);
  require(isProbability(
    zeroProbability,
  ), tag, `zeroProbability must be in [0, 1], got ${zeroProbability}`);
};

/**
 * A zero-inflated count distribution: zero with probability `π` (a
 * structural zero), otherwise a draw from `distribution`, which may itself
 * be zero. Zero-inflated Poisson and negative binomial are the usual cases.
 *
 * Throws a `ParameterError` unless `distribution` is discrete on
 * `0, 1, 2, …` and `zeroProbability` is in `[0, 1]`.
 *
 * @example
 * ```ts
 * import * as Distribution from "@thomasfosterau/effect-statistics/Distribution"
 *
 * const claims = Distribution.zeroInflated(Distribution.poisson(2), 0.3)
 * claims.density(0) // 0.3 + 0.7 · e⁻²
 * ```
 *
 * @category combinators
 * @since 0.3.0
 */
export const zeroInflated = (distribution: Univariate, zeroProbability: number): Univariate => {
  requireCount("ZeroInflated", distribution, zeroProbability);
  const pi = zeroProbability;
  const mu = distribution.mean;
  return univariate({
    tag: "ZeroInflated",
    discrete: true,
    support: distribution.support,
    mean: (1 - pi) * mu,
    variance: (1 - pi) * distribution.variance + pi * (1 - pi) * mu * mu,
    sample: (source) => (source.nextDouble() < pi ? 0 : distribution.sample(source)),
    logDensity: (component) =>
      component === 0
        ? Math.log(pi + (1 - pi) * distribution.density(0))
        : Math.log1p(-pi) + distribution.logDensity(component),
    cdf: (component) => pi + (1 - pi) * distribution.cdf(component),
    survival: (component) => (1 - pi) * distribution.survival(component),
  });
};

/**
 * A hurdle count distribution: zero with probability `π`, otherwise a draw
 * from `distribution` conditioned to be positive. Unlike `zeroInflated`,
 * every zero comes from the hurdle, so it can model too few zeros as well
 * as too many.
 *
 * Throws a `ParameterError` unless `distribution` is discrete on
 * `0, 1, 2, …` with some mass above zero, and `zeroProbability` is in
 * `[0, 1]`.
 *
 * @example
 * ```ts
 * import * as Distribution from "@thomasfosterau/effect-statistics/Distribution"
 *
 * const visits = Distribution.hurdle(Distribution.negativeBinomial(2, 0.4), 0.6)
 * visits.density(0) // 0.6
 * ```
 *
 * @category combinators
 * @since 0.3.0
 */
export const hurdle = (distribution: Univariate, zeroProbability: number): Univariate => {
  requireCount("Hurdle", distribution, zeroProbability);
  const positive = distribution.survival(0);
  require(positive > 0, "Hurdle", `${distribution._tag} has no mass above zero`);
  const pi = zeroProbability;
  const zero = distribution.density(0);
  const scale = (1 - pi) / positive;
  const mean = scale * distribution.mean;
  const positiveDraw = (source: Source): number => {
    // Rejection while zeros are rare, inversion of the upper tail otherwise.
    if (zero < 0.5) return Families.positive(() => distribution.sample(source));
    return Math.max(1, distribution.inverseSurvival(positive * (1 - source.nextDouble())));
  };
  return univariate({
    tag: "Hurdle",
    discrete: true,
    support: distribution.support,
    mean,
    variance: scale * (distribution.variance + distribution.mean ** 2) - mean * mean,
    sample: (source) => (source.nextDouble() < pi ? 0 : positiveDraw(source)),
    logDensity: (component) =>
      component === 0 ? Math.log(pi) : Math.log(scale) + distribution.logDensity(component),
    cdf: (component) => pi + scale * (distribution.cdf(component) - zero),
    survival: (component) => scale * distribution.survival(component),
  });
};
