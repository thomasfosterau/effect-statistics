import * as Array from "effect/Array";
import * as Special from "../special.ts";
import {
  isPositive,
  require,
  requireLocationScale,
  type Spec,
  type Univariate,
  univariate,
} from "./model.ts";

/**
 * The Pareto distribution with tail index `shape` above `scale` (the
 * minimum), by inversion.
 *
 * Throws a `ParameterError` unless both are finite and positive.
 *
 * @example
 * ```ts
 * import * as Distribution from "@thomasfosterau/effect-statistics/Distribution"
 *
 * Distribution.pareto(3, 2).mean // 3
 * ```
 *
 * @category constructors
 * @since 0.2.0
 */
export const pareto = (shape: number, scale = 1): Univariate => {
  require(isPositive(shape), "Pareto", `shape must be finite and > 0, got ${shape}`);
  require(isPositive(scale), "Pareto", `scale must be finite and > 0, got ${scale}`);
  const logNormaliser = Math.log(shape) + shape * Math.log(scale);
  return univariate({
    tag: "Pareto",
    discrete: false,
    support: [scale, Infinity],
    mean: shape > 1 ? (shape * scale) / (shape - 1) : Infinity,
    variance:
      shape > 2 ? (scale * scale * shape) / ((shape - 1) * (shape - 1) * (shape - 2)) : Infinity,
    median: scale * 2 ** (1 / shape),
    mode: scale,
    skewness:
      shape > 3 ? ((2 * (1 + shape)) / (shape - 3)) * Math.sqrt((shape - 2) / shape) : Number.NaN,
    kurtosis:
      shape > 4
        ? (6 * (shape ** 3 + shape ** 2 - 6 * shape - 2)) / (shape * (shape - 3) * (shape - 4))
        : Number.NaN,
    entropy: Math.log(scale / shape) + 1 / shape + 1,
    sample: (source) => scale * (1 - source.nextDouble()) ** (-1 / shape),
    logDensity: (value) => logNormaliser - (shape + 1) * Math.log(value),
    cdf: (value) => -Math.expm1(shape * Math.log(scale / value)),
    survival: (value) => (scale / value) ** shape,
    quantile: (probability) => scale * Math.exp(-Math.log1p(-probability) / shape),
    inverseSurvival: (quantile) => scale * quantile ** (-1 / shape),
  });
};

const EULER = 0.5772156649015329;

const APERY = 1.2020569031595942;

/** `ln(1 + ξw) / ξ`, which is `w` at `ξ = 0`. */
const log1pOver = (xi: number, weight: number): number =>
  xi === 0 ? weight : Math.log1p(xi * weight) / xi;

/** `(e^{ξv} − 1) / ξ`, which is `v` at `ξ = 0`. */
const expm1Over = (xi: number, variance: number): number =>
  xi === 0 ? variance : Math.expm1(xi * variance) / xi;

// ζ(2), ζ(3), …: over `n`, the coefficients of `ln Γ(1 − s) = γs + Σ ζ(n) sⁿ / n`.
const ZETA = [
  1.6449340668482264, 1.2020569031595942, 1.0823232337111381, 1.03692775514337, 1.017343061984449,
  1.0083492773819227, 1.0040773561979444, 1.0020083928260821, 1.0009945751278182,
  1.0004941886041194, 1.000246086553308, 1.0001227133475785, 1.0000612481350586, 1.000030588236307,
  1.0000152822594086, 1.0000076371976379, 1.000003817293265, 1.0000019082127165, 1.0000009539620338,
  1.0000004769329869, 1.0000002384505027, 1.000000119219926, 1.000000059608189, 1.0000000298035034,
  1.0000000149015549, 1.0000000074507118, 1.000000003725334, 1.0000000018626598,
] as const;

/** `K(t)`, then the second, third and fourth of the differences below. */
type Differences = readonly [first: number, second: number, third: number, fourth: number];

/**
 * `K(t)` and its second, third and fourth differences `K(2t) − 2K(t)`,
 * `K(3t) − 3K(2t) + 3K(t)` and `K(4t) − 4K(3t) + 6K(2t) − 4K(t)`, for
 * `K(s) = ln Γ(1 − s)`. They are of order `t`, `t²`, `t³` and `t⁴`, which
 * subtracting would lose for small `t`, so there they are summed as series.
 */
const logGammaDifferences = (shape: number): Differences => {
  if (Math.abs(shape) > 1 / 16) {
    const at = (multiple: number) => Special.logGamma(1 - multiple * shape);
    return [
      at(1),
      at(2) - 2 * at(1),
      at(3) - 3 * at(2) + 3 * at(1),
      at(4) - 4 * at(3) + 6 * at(2) - 4 * at(1),
    ];
  }
  const start: Differences = [EULER * shape, 0, 0, 0];
  return Array.reduce(ZETA, start, ([first, second, third, fourth], zeta, index): Differences => {
    const power = index + 2;
    const term = (zeta * shape ** power) / power;
    return [
      first + term,
      second + term * (2 ** power - 2),
      third + term * (3 ** power - 3 * 2 ** power + 3),
      fourth + term * (4 ** power - 4 * 3 ** power + 6 * 2 ** power - 4),
    ];
  });
};

/**
 * The moments of `(e^{tG} − 1) / t` for a standard Gumbel `G`: the standard
 * GEV with shape `t`, and through `e^{−G/k}` the Weibull with shape `k`.
 * They tend to `G`'s as `t` tends to 0, without losing digits. A moment that
 * doesn't exist (the `k`th, for `kt ≥ 1`) is meaningless.
 */
const gumbelPowerMoments = (tailShape: number) => {
  // Nearer 0 than this the moments no longer change, but its powers would underflow.
  const shape = Math.sign(tailShape) * Math.max(Math.abs(tailShape), 1e-20);
  const [first, second, third, fourth] = logGammaDifferences(shape);
  // With `W = e^{tG}` and `m` its mean, `E W² / m² = 1 + u`, `E W³ / m³ = (1 + u)³(1 + v)` and
  // `E W⁴ / m⁴ = (1 + u)⁶(1 + v)⁴(1 + w)`, for `u`, `v` and `w` of order `t²`, `t³` and `t⁴`.
  // The central moments are expanded in them, so that no leading terms are left to cancel.
  const square = Math.expm1(second);
  const cubic = Math.expm1(third);
  const quartic = Math.expm1(fourth);
  const cube = (1 + square) ** 3;
  const thirdMoment = square * square * (3 + square) + cubic * cube;
  const excess =
    cube * cube * (1 + cubic) ** 4 * quartic +
    square ** 3 * (16 + square * (15 + square * (6 + square))) +
    4 * cubic * cube * square * (3 + square * (3 + square)) +
    (cube * cubic) ** 2 * (6 + cubic * (4 + cubic));
  return {
    mean: Math.expm1(first) / shape,
    variance: Math.exp(2 * first) * (square / (shape * shape)),
    skewness: (Math.sign(shape) * thirdMoment) / square ** 1.5,
    kurtosis: excess / (square * square),
  };
};

/**
 * The Weibull distribution with shape `k` and scale `λ`: `P(X > x) =
 * exp(−(x/λ)ᵏ)`. Sampled by inversion. The exponential is `k = 1`.
 *
 * Throws a `ParameterError` unless both are finite and positive.
 *
 * @example
 * ```ts
 * import * as Distribution from "@thomasfosterau/effect-statistics/Distribution"
 *
 * Distribution.weibull(2, 3).median // 3 · √(ln 2)
 * ```
 *
 * @category constructors
 * @since 0.3.0
 */
export const weibull = (shape: number, scale = 1): Univariate => {
  require(isPositive(shape), "Weibull", `shape must be finite and > 0, got ${shape}`);
  require(isPositive(scale), "Weibull", `scale must be finite and > 0, got ${scale}`);
  const moments = gumbelPowerMoments(-1 / shape);
  const power = (value: number) => (value / scale) ** shape;
  return univariate({
    tag: "Weibull",
    discrete: false,
    support: [0, Infinity],
    mean: scale * Math.exp(Special.logGamma(1 + 1 / shape)),
    variance: (scale / shape) ** 2 * moments.variance,
    median: scale * Math.LN2 ** (1 / shape),
    mode: shape > 1 ? scale * ((shape - 1) / shape) ** (1 / shape) : 0,
    skewness: -moments.skewness,
    kurtosis: moments.kurtosis,
    entropy: EULER * (1 - 1 / shape) + Math.log(scale / shape) + 1,
    sample: (source) => scale * (-Math.log(1 - source.nextDouble())) ** (1 / shape),
    logDensity: (value) =>
      value === 0
        ? shape < 1
          ? Infinity
          : shape === 1
            ? -Math.log(scale)
            : -Infinity
        : Math.log(shape / scale) + (shape - 1) * Math.log(value / scale) - power(value),
    cdf: (value) => -Math.expm1(-power(value)),
    survival: (value) => Math.exp(-power(value)),
    quantile: (probability) => scale * (-Math.log1p(-probability)) ** (1 / shape),
    inverseSurvival: (quantile) => scale * (-Math.log(quantile)) ** (1 / shape),
  });
};

const gumbelSpec = (tag: string, location: number, scale: number): Spec => {
  const callback = (value: number) => (value - location) / scale;
  const quantile = (probability: number) => location - scale * Math.log(-Math.log(probability));
  return {
    tag,
    discrete: false,
    support: [-Infinity, Infinity],
    mean: location + EULER * scale,
    variance: (Math.PI * scale) ** 2 / 6,
    median: location - scale * Math.log(Math.LN2),
    mode: location,
    skewness: (12 * Math.sqrt(6) * APERY) / Math.PI ** 3,
    kurtosis: 2.4,
    entropy: Math.log(scale) + EULER + 1,
    sample: (source) => quantile(1 - source.nextDouble()),
    logDensity: (value) => -Math.log(scale) - callback(value) - Math.exp(-callback(value)),
    cdf: (value) => Math.exp(-Math.exp(-callback(value))),
    survival: (value) => -Math.expm1(-Math.exp(-callback(value))),
    quantile,
    inverseSurvival: (value) => location - scale * Math.log(-Math.log1p(-value)),
  };
};

/**
 * The Gumbel (type I extreme value) distribution of maxima, with `P(X ≤ x)
 * = exp(−e^{−(x − μ)/β})`. Sampled by inversion.
 *
 * Throws a `ParameterError` unless `location` is finite and `scale` finite
 * and positive.
 *
 * @example
 * ```ts
 * import * as Distribution from "@thomasfosterau/effect-statistics/Distribution"
 *
 * Distribution.gumbel(0, 1).mean // Euler's γ, 0.5772…
 * ```
 *
 * @category constructors
 * @since 0.3.0
 */
export const gumbel = (location = 0, scale = 1): Univariate => {
  requireLocationScale("Gumbel", location, scale);
  return univariate(gumbelSpec("Gumbel", location, scale));
};

/**
 * The generalised extreme value distribution with shape `ξ`: `P(X ≤ x) =
 * exp(−(1 + ξz)^{−1/ξ})` for `z = (x − μ)/σ`. Fréchet for `ξ > 0`, Gumbel
 * at `ξ = 0`, reversed Weibull for `ξ < 0`. Note SciPy's `genextreme` takes
 * `c = −ξ`. Sampled by inversion.
 *
 * Throws a `ParameterError` unless `shape` and `location` are finite and
 * `scale` finite and positive.
 *
 * @example
 * ```ts
 * import * as Distribution from "@thomasfosterau/effect-statistics/Distribution"
 *
 * // Annual maximum daily rainfall, in millimetres.
 * Distribution.generalisedExtremeValue(0.1, 60, 15).inverseSurvival(0.01) // the 100-year level
 * ```
 *
 * @category constructors
 * @since 0.3.0
 */
export const generalisedExtremeValue = (shape: number, location = 0, scale = 1): Univariate => {
  const tag = "GeneralisedExtremeValue";
  require(Number.isFinite(shape), tag, `shape must be finite, got ${shape}`);
  requireLocationScale(tag, location, scale);
  if (shape === 0) return univariate(gumbelSpec(tag, location, scale));
  // −ln(−ln P(X ≤ x)) = ln(1 + ξz) / ξ, infinite at the end of the support.
  const reduced = (value: number) => {
    const quotient = (value - location) / scale;
    return shape * quotient <= -1 ? -Infinity / shape : log1pOver(shape, quotient);
  };
  const minusLogCdf = (value: number) => Math.exp(-reduced(value));
  const level = (minusLogP: number) => location + scale * expm1Over(shape, -Math.log(minusLogP));
  const moments = gumbelPowerMoments(shape);
  const bound = location - scale / shape;
  return univariate({
    tag,
    discrete: false,
    support: shape > 0 ? [bound, Infinity] : [-Infinity, bound],
    mean: shape < 1 ? location + scale * moments.mean : Infinity,
    variance: shape < 0.5 ? scale * scale * moments.variance : Infinity,
    median: level(Math.LN2),
    mode: location + scale * expm1Over(shape, -Math.log1p(shape)),
    skewness: shape < 1 / 3 ? moments.skewness : Number.NaN,
    kurtosis: shape < 0.25 ? moments.kurtosis : Number.NaN,
    entropy: Math.log(scale) + EULER * (1 + shape) + 1,
    sample: (source) => level(-Math.log(1 - source.nextDouble())),
    logDensity: (value) => {
      const response = reduced(value);
      if (Number.isFinite(response))
        return -Math.log(scale) - (1 + shape) * response - Math.exp(-response);
      return shape > -1 ? -Infinity : shape === -1 ? -Math.log(scale) : Infinity;
    },
    cdf: (value) => Math.exp(-minusLogCdf(value)),
    survival: (value) => -Math.expm1(-minusLogCdf(value)),
    quantile: (probability) => level(-Math.log(probability)),
    inverseSurvival: (quantile) => level(-Math.log1p(-quantile)),
  });
};

/**
 * The generalised Pareto distribution with shape `ξ`: `P(X > x) =
 * (1 + ξz)^{−1/ξ}` for `z = (x − μ)/σ ≥ 0`, the limit of exceedances over a
 * high threshold. Exponential at `ξ = 0`, bounded above for `ξ < 0`.
 * Sampled by inversion.
 *
 * Throws a `ParameterError` unless `shape` and `location` are finite and
 * `scale` finite and positive.
 *
 * @example
 * ```ts
 * import * as Distribution from "@thomasfosterau/effect-statistics/Distribution"
 *
 * Distribution.generalisedPareto(0.5).mean // 2
 * ```
 *
 * @category constructors
 * @since 0.3.0
 */
export const generalisedPareto = (shape: number, location = 0, scale = 1): Univariate => {
  const tag = "GeneralisedPareto";
  require(Number.isFinite(shape), tag, `shape must be finite, got ${shape}`);
  requireLocationScale(tag, location, scale);
  // −ln P(X > x).
  const callback = (value: number) => log1pOver(shape, (value - location) / scale);
  const level = (minusLogQ: number) => location + scale * expm1Over(shape, minusLogQ);
  return univariate({
    tag,
    discrete: false,
    support: [location, shape < 0 ? location - scale / shape : Infinity],
    mean: shape < 1 ? location + scale / (1 - shape) : Infinity,
    variance: shape < 0.5 ? (scale * scale) / ((1 - shape) ** 2 * (1 - 2 * shape)) : Infinity,
    median: level(Math.LN2),
    mode: shape > -1 ? location : shape === -1 ? Number.NaN : location - scale / shape,
    skewness:
      shape < 1 / 3 ? (2 * (1 + shape) * Math.sqrt(1 - 2 * shape)) / (1 - 3 * shape) : Number.NaN,
    kurtosis:
      shape < 0.25
        ? (3 * (1 - 2 * shape) * (2 * shape * shape + shape + 3)) /
            ((1 - 3 * shape) * (1 - 4 * shape)) -
          3
        : Number.NaN,
    entropy: Math.log(scale) + shape + 1,
    sample: (source) => level(-Math.log(1 - source.nextDouble())),
    logDensity: (value) => {
      const variance = callback(value);
      if (Number.isFinite(variance)) return -Math.log(scale) - (1 + shape) * variance;
      return shape > -1 ? -Infinity : shape === -1 ? -Math.log(scale) : Infinity;
    },
    cdf: (value) => -Math.expm1(-callback(value)),
    survival: (value) => Math.exp(-callback(value)),
    quantile: (probability) => level(-Math.log1p(-probability)),
    inverseSurvival: (quantile) => level(-Math.log(quantile)),
  });
};
