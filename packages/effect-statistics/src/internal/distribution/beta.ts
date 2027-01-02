import * as Sampling from "../sampling.ts";
import * as Special from "../special.ts";
import { isPositive, require, type Spec, type Univariate, univariate } from "./model.ts";

/** The beta's mode: `NaN` where it is not unique (a = b = 1, or both below 1). */
const betaMode = (first: number, second: number): number => {
  if (first > 1 && second > 1) return (first - 1) / (first + second - 2);
  const left = first <= 1 && second >= 1;
  const right = first >= 1 && second <= 1;
  return left === right ? Number.NaN : left ? 0 : 1;
};

/**
 * The beta distribution on `[0, 1]` with shapes `left` and `right`. Jöhnk's method
 * when both are at most 1, a ratio of gammas otherwise. Its CDF is the
 * regularised incomplete beta function.
 *
 * Throws a `ParameterError` unless both are finite and positive.
 *
 * @example
 * ```ts
 * import * as Distribution from "@thomasfosterau/effect-statistics/Distribution"
 *
 * Distribution.beta(2, 5).mean // 2 / 7
 * ```
 *
 * @category constructors
 * @since 0.1.0
 */
export const beta = (left: number, right: number): Univariate => {
  require(isPositive(left), "Beta", `a must be finite and > 0, got ${left}`);
  require(isPositive(right), "Beta", `b must be finite and > 0, got ${right}`);
  const sum = left + right;
  const logNormaliser = Math.log(sum - 1);
  // The binomial's form needs shapes above 1, and loses digits of one much smaller than the other.
  const isLopsided = left <= 2 || right <= 2 || sum >= 1e5;
  return univariate({
    tag: "Beta",
    discrete: false,
    support: [0, 1],
    mean: left / sum,
    variance: ((left / sum) * (right / sum)) / (sum + 1),
    mode: betaMode(left, right),
    skewness: 2 * ((right - left) / (sum + 2)) * Math.sqrt((sum + 1) / left / right),
    kurtosis:
      (6 * (((left - right) / left) * ((left - right) / right) * ((sum + 1) / (sum + 2)) - 1)) /
      (sum + 3),
    entropy:
      Special.betaEntropyCore(left, right) +
      Special.digamma(left) +
      Special.digamma(right) -
      2 * Special.digamma(sum),
    sample: (source) => Sampling.beta(source, left, right),
    logDensity: (value) => {
      if (value === 0) return left < 1 ? Infinity : left === 1 ? Math.log(right) : -Infinity;
      if (value === 1) return right < 1 ? Infinity : right === 1 ? Math.log(left) : -Infinity;
      return isLopsided
        ? Special.logBetaPrefix(left, right, value, 1 - value) -
            Math.log(value) -
            Math.log1p(-value)
        : logNormaliser + Special.logBinomialRaw(left - 1, sum - 2, value, 1 - value);
    },
    cdf: (value) => Special.betaI(left, right, value),
    survival: (value) => Special.betaIComplement(left, right, value),
    quantile: (probability) => Special.betaIInverse(left, right, probability),
    inverseSurvival: (quantile) => Special.betaIInverse(left, right, 1 - quantile, quantile),
  });
};

/**
 * `scale · y / (1 − y)` for `y = I⁻¹(a, b; p)`, taken from whichever end of the
 * beta is nearer so that neither tail loses digits, and through logarithms
 * where `y` or `1 − y` is too small for a double but the quantile may not be.
 */
const betaPrimeQuantile = (
  first: number,
  second: number,
  scale: number,
  probability: number,
  quantile: number,
): number => {
  const response = Special.betaIInverse(first, second, probability, quantile);
  if (response < Special.BETA_LEADING_ONLY)
    return Math.exp(Math.log(scale) + Special.logBetaIInverseLeading(first, second, probability));
  if (response <= 0.5) return scale * (response / (1 - response));
  const complement = Special.betaIInverse(second, first, quantile, probability);
  return complement < Special.BETA_LEADING_ONLY
    ? Math.exp(Math.log(scale) - Special.logBetaIInverseLeading(second, first, quantile))
    : scale * ((1 - complement) / complement);
};

const betaPrimeSpec = (tag: string, first: number, second: number, scale: number): Spec => {
  const lnBeta = Special.logBeta(first, second);
  const logScale = Math.log(scale);
  const difference = first + second - 1;
  const fraction = (value: number): [number, number] => {
    const quotient = value / scale;
    return [quotient === Infinity ? 1 : quotient / (1 + quotient), 1 / (1 + quotient)];
  };
  return {
    tag,
    discrete: false,
    support: [0, Infinity],
    mean: second > 1 ? (scale * first) / (second - 1) : Infinity,
    variance:
      second > 2
        ? ((scale * first) / (second - 1)) * (scale / (second - 1)) * (difference / (second - 2))
        : Infinity,
    mode: first >= 1 ? (scale * (first - 1)) / (second + 1) : 0,
    skewness:
      second > 3
        ? ((2 * (2 * first + second - 1)) / (second - 3)) *
          Math.sqrt((second - 2) / difference / first)
        : Number.NaN,
    kurtosis:
      second > 4
        ? 6 *
          ((5 * second - 11) / (second - 3) / (second - 4) +
            (((second - 1) / difference) *
              ((second - 1) / (second - 3)) *
              ((second - 2) / (second - 4))) /
              first)
        : Number.NaN,
    entropy:
      logScale +
      Special.betaEntropyCore(first, second) +
      Special.digamma(first) -
      Special.digamma(second),
    sample: (source) =>
      (scale * Sampling.standardGamma(source, first)) / Sampling.standardGamma(source, second),
    logDensity: (value) => {
      const quotient = value / scale;
      if (quotient === 0)
        return first < 1 ? Infinity : first === 1 ? -lnBeta - logScale : -Infinity;
      if (first >= 10 && second >= 10)
        return Special.logBetaPrefix(first, second, ...fraction(value)) - Math.log(value);
      return (
        (first - 1) * Math.log(quotient) -
        (first + second) * Math.log1p(quotient) -
        lnBeta -
        logScale
      );
    },
    cdf: (value) => Special.betaI(first, second, ...fraction(value)),
    survival: (value) => Special.betaIComplement(first, second, ...fraction(value)),
    quantile: (probability) =>
      betaPrimeQuantile(first, second, scale, probability, 1 - probability),
    inverseSurvival: (quantile) => betaPrimeQuantile(first, second, scale, 1 - quantile, quantile),
  };
};

/**
 * The beta prime distribution with shapes `first` and `second`, stretched by
 * `scale`: `Y / (1 − Y)` for a beta `Y`, or a ratio of gammas.
 *
 * Throws a `ParameterError` unless all three are finite and positive.
 *
 * @example
 * ```ts
 * import * as Distribution from "@thomasfosterau/effect-statistics/Distribution"
 *
 * Distribution.betaPrime(2, 3).mean // 1
 * ```
 *
 * @category constructors
 * @since 0.3.0
 */
export const betaPrime = (first: number, second: number, scale = 1): Univariate => {
  require(isPositive(first), "BetaPrime", `a must be finite and > 0, got ${first}`);
  require(isPositive(second), "BetaPrime", `b must be finite and > 0, got ${second}`);
  require(isPositive(scale), "BetaPrime", `scale must be finite and > 0, got ${scale}`);
  return univariate(betaPrimeSpec("BetaPrime", first, second, scale));
};

const fisher = (d1: number, d2: number): Univariate => {
  require(isPositive(d1), "F", `d1 must be finite and > 0, got ${d1}`);
  require(isPositive(d2), "F", `d2 must be finite and > 0, got ${d2}`);
  return univariate(betaPrimeSpec("F", d1 / 2, d2 / 2, d2 / d1));
};

export {
  /**
   * Snedecor's F distribution with `d1` and `d2` degrees of freedom: the
   * ratio of two independent chi-squares, each over its degrees of freedom.
   *
   * Throws a `ParameterError` unless both are finite and positive.
   *
   * @example
   * ```ts
   * import * as Distribution from "@thomasfosterau/effect-statistics/Distribution"
   *
   * Distribution.f(3, 20).inverseSurvival(0.05) // 3.098…, the 5% critical value
   * ```
   *
   * @category constructors
   * @since 0.3.0
   */
  fisher as f,
};
