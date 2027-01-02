import * as Sampling from "../sampling.ts";
import * as Special from "../special.ts";
import { isPositive, require, type Spec, type Univariate, univariate } from "./model.ts";

/**
 * The exponential distribution with rate `rate` (mean `1 / rate`), by
 * inversion.
 *
 * Throws a `ParameterError` unless `rate` is finite and positive.
 *
 * @example
 * ```ts
 * import * as Distribution from "@thomasfosterau/effect-statistics/Distribution"
 *
 * Distribution.exponential(2).survival(1) // e⁻²
 * ```
 *
 * @category constructors
 * @since 0.2.0
 */
export const exponential = (rate = 1): Univariate => {
  require(isPositive(rate), "Exponential", `rate must be finite and > 0, got ${rate}`);
  const logRate = Math.log(rate);
  return univariate({
    tag: "Exponential",
    discrete: false,
    support: [0, Infinity],
    mean: 1 / rate,
    variance: 1 / (rate * rate),
    median: Math.LN2 / rate,
    mode: 0,
    skewness: 2,
    kurtosis: 6,
    entropy: 1 - Math.log(rate),
    sample: (source) => -Math.log(1 - source.nextDouble()) / rate,
    logDensity: (value) => logRate - rate * value,
    cdf: (value) => -Math.expm1(-rate * value),
    survival: (value) => Math.exp(-rate * value),
    quantile: (probability) => -Math.log1p(-probability) / rate,
    inverseSurvival: (quantile) => -Math.log(quantile) / rate,
  });
};

/**
 * The gamma distribution with shape `shape` and scale `scale` (mean
 * `shape · scale`), by Marsaglia and Tsang's method. Its CDF is the
 * regularised incomplete gamma function.
 *
 * Throws a `ParameterError` unless both are finite and positive.
 *
 * @example
 * ```ts
 * import * as Distribution from "@thomasfosterau/effect-statistics/Distribution"
 *
 * Distribution.gamma(2, 3).mean // 6
 * ```
 *
 * @category constructors
 * @since 0.1.0
 */
export const gamma = (shape: number, scale = 1): Univariate => {
  require(isPositive(shape), "Gamma", `shape must be finite and > 0, got ${shape}`);
  require(isPositive(scale), "Gamma", `scale must be finite and > 0, got ${scale}`);
  return univariate(gammaSpec("Gamma", shape, scale));
};

/** The standard gamma's log density at `y`, in Loader's form as R's `dgamma`. */
const logStandardGamma = (shape: number, response: number): number => {
  if (response === 0) return shape < 1 ? Infinity : shape === 1 ? 0 : -Infinity;
  // A Poisson mass with the roles swapped.
  return shape < 1
    ? Special.logPoissonRaw(shape, response) + Math.log(shape / response)
    : Special.logPoissonRaw(shape - 1, response);
};

const gammaSpec = (tag: string, shape: number, scale: number): Spec => {
  const logScale = Math.log(scale);
  return {
    tag,
    discrete: false,
    support: [0, Infinity],
    mean: shape * scale,
    variance: shape * scale * scale,
    mode: shape >= 1 ? (shape - 1) * scale : 0,
    skewness: 2 / Math.sqrt(shape),
    kurtosis: 6 / shape,
    entropy: shape + logScale + Special.logGamma(shape) + (1 - shape) * Special.digamma(shape),
    sample: (source) => scale * Sampling.standardGamma(source, shape),
    logDensity: (value) => logStandardGamma(shape, value / scale) - logScale,
    cdf: (value) => Special.gammaP(shape, value / scale),
    survival: (value) => Special.gammaQ(shape, value / scale),
    quantile: (probability) => scale * Special.gammaPInverse(shape, probability),
    inverseSurvival: (quantile) => scale * Special.gammaPInverse(shape, 1 - quantile, quantile),
  };
};

/**
 * The chi-squared distribution with `component` degrees of freedom: a gamma with
 * shape `k/2` and scale 2.
 *
 * Throws a `ParameterError` unless `component` is finite and positive.
 *
 * @example
 * ```ts
 * import * as Distribution from "@thomasfosterau/effect-statistics/Distribution"
 *
 * Distribution.chiSquared(1).quantile(0.95) // 3.841…
 * ```
 *
 * @category constructors
 * @since 0.3.0
 */
export const chiSquared = (component: number): Univariate => {
  require(isPositive(
    component,
  ), "ChiSquared", `degrees of freedom must be finite and > 0, got ${component}`);
  return univariate(gammaSpec("ChiSquared", component / 2, 2));
};

// Asymptotic series in `1 / k`, highest degree first and with exact coefficients, of the chi's
// `(1 − 2σ²) k` and `kurtosis · k²`, which cancel to rounding error when `k` is large.
const CHI_ASYMPTOTIC = 40;

const CHI_SPREAD = [
  1.7680587768554688, -3.360687255859375, -0.31524658203125, 0.5791015625, 0.103515625, -0.1796875,
  -0.078125, 0.125, 0.25,
] as const;

const CHI_KURTOSIS = [
  120.62816619873047, -230.01937866210938, -12.92266845703125, 23.9501953125, 2.197265625,
  -3.8671875, -0.703125, 1.125, 0.75,
] as const;

/** The chi's first four moments. */
const chiMoments = (component: number) => {
  // ln(μ² / k).
  const logRatio = 2 * Special.logGammaHalfStep(component / 2);
  const mean = Math.sqrt(component) * Math.exp(logRatio / 2);
  const variance = -component * Math.expm1(logRatio);
  const sd = Math.sqrt(variance);
  const isLarge = component >= CHI_ASYMPTOTIC;
  const spread = isLarge ? Special.horner(1 / component, CHI_SPREAD) / component : 1 - 2 * variance;
  const skewness = (mean * spread) / sd ** 3;
  const kurtosis = isLarge
    ? Special.horner(1 / component, CHI_KURTOSIS) / component / component
    : (2 * (1 - mean * sd * skewness - variance)) / variance;
  return { mean, variance, skewness, kurtosis };
};

/**
 * The chi distribution with `component` degrees of freedom: the length of a vector
 * of `component` standard normals (Rayleigh at `k = 2`, Maxwell at `k = 3`).
 *
 * Throws a `ParameterError` unless `component` is finite and positive.
 *
 * @example
 * ```ts
 * import * as Distribution from "@thomasfosterau/effect-statistics/Distribution"
 *
 * Distribution.chi(3).mean // 2√(2/π)
 * ```
 *
 * @category constructors
 * @since 0.3.0
 */
export const chi = (component: number): Univariate => {
  require(isPositive(
    component,
  ), "Chi", `degrees of freedom must be finite and > 0, got ${component}`);
  const half = component / 2;
  const base = (1 - half) * Math.LN2 - Special.logGamma(half);
  return univariate({
    tag: "Chi",
    discrete: false,
    support: [0, Infinity],
    ...chiMoments(component),
    mode: component >= 1 ? Math.sqrt(component - 1) : 0,
    entropy:
      Special.logGamma(half) +
      0.5 * (component - Math.LN2 - (component - 1) * Special.digamma(half)),
    sample: (source) => Math.sqrt(2 * Sampling.standardGamma(source, half)),
    logDensity: (value) =>
      value === 0
        ? component < 1
          ? Infinity
          : component === 1
            ? base
            : -Infinity
        : base + (component - 1) * Math.log(value) - (value * value) / 2,
    cdf: (value) => Special.gammaP(half, (value * value) / 2),
    survival: (value) => Special.gammaQ(half, (value * value) / 2),
    quantile: (probability) => Math.sqrt(2 * Special.gammaPInverse(half, probability)),
    inverseSurvival: (quantile) =>
      Math.sqrt(2 * Special.gammaPInverse(half, 1 - quantile, quantile)),
  });
};

/**
 * The inverse gamma distribution with shape `α` and scale `β`: `1/X` for a
 * gamma `X` with shape `α` and rate `β`. The conjugate prior of a normal
 * variance.
 *
 * Throws a `ParameterError` unless both are finite and positive.
 *
 * @example
 * ```ts
 * import * as Distribution from "@thomasfosterau/effect-statistics/Distribution"
 *
 * Distribution.inverseGamma(3, 2).mean // 1
 * ```
 *
 * @category constructors
 * @since 0.3.0
 */
export const inverseGamma = (shape: number, scale = 1): Univariate => {
  require(isPositive(shape), "InverseGamma", `shape must be finite and > 0, got ${shape}`);
  require(isPositive(scale), "InverseGamma", `scale must be finite and > 0, got ${scale}`);
  const currentShape = shape;
  return univariate({
    tag: "InverseGamma",
    discrete: false,
    support: [0, Infinity],
    mean: currentShape > 1 ? scale / (currentShape - 1) : Infinity,
    variance:
      currentShape > 2
        ? (scale * scale) / ((currentShape - 1) ** 2 * (currentShape - 2))
        : Infinity,
    mode: scale / (currentShape + 1),
    skewness:
      currentShape > 3 ? (4 * Math.sqrt(currentShape - 2)) / (currentShape - 3) : Number.NaN,
    kurtosis:
      currentShape > 4
        ? (30 * currentShape - 66) / ((currentShape - 3) * (currentShape - 4))
        : Number.NaN,
    entropy:
      currentShape +
      Math.log(scale) +
      Special.logGamma(currentShape) -
      (1 + currentShape) * Special.digamma(currentShape),
    sample: (source) => scale / Sampling.standardGamma(source, currentShape),
    logDensity: (value) =>
      value === 0
        ? -Infinity
        : logStandardGamma(currentShape, scale / value) + Math.log(scale) - 2 * Math.log(value),
    cdf: (value) => Special.gammaQ(currentShape, scale / value),
    survival: (value) => Special.gammaP(currentShape, scale / value),
    quantile: (probability) =>
      scale / Special.gammaPInverse(currentShape, 1 - probability, probability),
    inverseSurvival: (quantile) =>
      scale / Special.gammaPInverse(currentShape, quantile, 1 - quantile),
  });
};
