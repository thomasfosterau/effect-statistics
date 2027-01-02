import * as Sampling from "../sampling.ts";
import * as Special from "../special.ts";
import { isPositive, require, type Univariate, univariate } from "./model.ts";

/**
 * Student's t distribution with `df` degrees of freedom, shifted by
 * `location` and stretched by `scale`; sampled as a normal over the root of
 * a scaled chi-squared.
 *
 * Throws a `ParameterError` unless `df` and `scale` are finite and positive
 * and `location` is finite.
 *
 * @example
 * ```ts
 * import * as Distribution from "@thomasfosterau/effect-statistics/Distribution"
 *
 * Distribution.studentT(10).quantile(0.975) // 2.228…
 * ```
 *
 * @category constructors
 * @since 0.2.0
 */
export const studentT = (df: number, location = 0, scale = 1): Univariate => {
  require(isPositive(df), "StudentT", `df must be finite and > 0, got ${df}`);
  require(Number.isFinite(location), "StudentT", `location must be finite, got ${location}`);
  require(isPositive(scale), "StudentT", `scale must be finite and > 0, got ${scale}`);
  const half = df / 2;
  // ln Γ((ν + 1) / 2) − ln Γ(ν / 2).
  const logGammaRatio = Special.logGammaHalfStep(half) + 0.5 * Math.log(half);
  const logNormaliser = logGammaRatio - 0.5 * Math.log(df * Math.PI) - Math.log(scale);
  /** `P(T > t)` for the standard t, `t ≥ 0`. */
  const upperTail = (statistic: number): number => {
    const t2 = statistic * statistic;
    if (df / t2 < Special.BETA_LEADING_ONLY)
      return 0.5 * Special.betaILeading(half, 0.5, Math.log(df) - 2 * Math.log(statistic));
    return t2 < df
      ? 0.5 * Special.betaIComplement(0.5, half, t2 / (df + t2), df / (df + t2))
      : 0.5 * Special.betaI(half, 0.5, df / (df + t2), t2 / (df + t2));
  };
  const standardLogNormaliser = logGammaRatio - 0.5 * Math.log(df * Math.PI);
  /** The standard `t > 0` with `P(T > t) = r` by inverting the incomplete beta function. */
  const upperQuantileByBeta = (correlation: number): number => {
    if (correlation > 0.25) {
      const response = Special.betaIInverse(0.5, half, 1 - 2 * correlation, 2 * correlation);
      if (response <= 0.5) return Math.sqrt((df * response) / (1 - response));
    }
    const value = Special.betaIInverse(half, 0.5, 2 * correlation, 1 - 2 * correlation);
    if (value < Special.BETA_LEADING_ONLY) {
      const logValue = Special.logBetaIInverseLeading(half, 0.5, 2 * correlation);
      return Math.exp((Math.log(df) - logValue) / 2);
    }
    return Math.sqrt((df * (1 - value)) / value);
  };
  /** The standard `t > 0` with `P(T > t) = r`, for `r ≤ ½`. */
  const upperQuantile = (correlation: number): number => {
    if (correlation === 0.5) return 0;
    if (correlation === 0) return Infinity;
    const closed = Special.studentTUpperQuantileClosed(df, correlation);
    const studentTUpperQuantileValue =
      Number.isNaN(closed) && df >= 3
        ? Special.studentTUpperQuantile(df, correlation, standardLogNormaliser, upperTail)
        : closed;
    return studentTUpperQuantileValue >= 0
      ? studentTUpperQuantileValue
      : upperQuantileByBeta(correlation);
  };
  return univariate({
    tag: "StudentT",
    discrete: false,
    support: [-Infinity, Infinity],
    mean: df > 1 ? location : Number.NaN,
    variance: df > 2 ? (scale * scale * df) / (df - 2) : df > 1 ? Infinity : Number.NaN,
    median: location,
    mode: location,
    skewness: df > 3 ? 0 : Number.NaN,
    kurtosis: df > 4 ? 6 / (df - 4) : df > 2 ? Infinity : Number.NaN,
    entropy:
      ((df + 1) / 2) * (Special.digamma((df + 1) / 2) - Special.digamma(half)) +
      Math.log(Math.sqrt(df) * scale) +
      Special.logBeta(half, 0.5),
    sample: (source) =>
      location +
      (scale * Sampling.standardNormal(source)) /
        Math.sqrt((2 * Sampling.standardGamma(source, half)) / df),
    logDensity: (value) => {
      const quotient = (value - location) / scale;
      const square = (quotient * quotient) / df;
      const logarithm = Number.isFinite(square)
        ? Math.log1p(square)
        : 2 * Math.log(Math.abs(quotient)) - Math.log(df);
      return logNormaliser - ((df + 1) / 2) * logarithm;
    },
    cdf: (value) => {
      const quotient = (value - location) / scale;
      return quotient < 0 ? upperTail(-quotient) : 1 - upperTail(quotient);
    },
    survival: (value) => {
      const quotient = (value - location) / scale;
      return quotient > 0 ? upperTail(quotient) : 1 - upperTail(-quotient);
    },
    quantile: (probability) =>
      location +
      scale * (probability < 0.5 ? -upperQuantile(probability) : upperQuantile(1 - probability)),
    inverseSurvival: (quantile) =>
      location + scale * (quantile < 0.5 ? upperQuantile(quantile) : -upperQuantile(1 - quantile)),
  });
};
