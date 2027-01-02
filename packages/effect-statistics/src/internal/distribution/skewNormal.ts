import * as Families from "../families.ts";
import * as Sampling from "../sampling.ts";
import * as Special from "../special.ts";
import { require, requireLocationScale, type Univariate, univariate } from "./model.ts";

/**
 * The skew-normal distribution with location `ξ`, scale `ω` and shape `α`:
 * density `(2/ω) φ(z) Φ(αz)` for `z = (x − ξ)/ω`. The normal at `α = 0`;
 * positive `α` skews right. Its CDF is `Φ(z) − 2T(z, α)` with Owen's T, or
 * the integrated density in the tail where that difference cancels.
 * Sampled as `δ|U| + √(1 − δ²) V` for standard normals `U`, `V` and
 * `δ = α / √(1 + α²)`.
 *
 * Throws a `ParameterError` unless `location` and `shape` are finite and
 * `scale` finite and positive.
 *
 * @example
 * ```ts
 * import * as Distribution from "@thomasfosterau/effect-statistics/Distribution"
 *
 * Distribution.skewNormal(0, 1, 4).skewness // 0.784…
 * ```
 *
 * @category constructors
 * @since 0.3.0
 */
export const skewNormal = (location: number, scale: number, shape: number): Univariate => {
  requireLocationScale("SkewNormal", location, scale);
  require(Number.isFinite(shape), "SkewNormal", `shape must be finite, got ${shape}`);
  const delta = shape / Math.sqrt(1 + shape * shape);
  const mean = delta * Math.sqrt(2 / Math.PI);
  const difference = 1 - mean * mean;
  const callback = (value: number) => (value - location) / scale;
  return univariate({
    tag: "SkewNormal",
    discrete: false,
    support: [-Infinity, Infinity],
    mean: location + scale * mean,
    variance: scale * scale * difference,
    skewness: ((4 - Math.PI) / 2) * (mean ** 3 / difference ** 1.5),
    kurtosis: (2 * (Math.PI - 3) * mean ** 4) / (difference * difference),
    sample: (source) => {
      const magnitude = Math.abs(Sampling.standardNormal(source));
      const standardNormalValue = Sampling.standardNormal(source);
      return (
        location + scale * (delta * magnitude + Math.sqrt(1 - delta * delta) * standardNormalValue)
      );
    },
    logDensity: (value) =>
      Math.LN2 -
      Math.log(scale) -
      callback(value) ** 2 / 2 -
      Special.LN_SQRT_2PI +
      Special.logNormalCdf(shape * callback(value)),
    cdf: (value) => Families.skewNormalCdf(callback(value), shape),
    survival: (value) => Families.skewNormalCdf(-callback(value), -shape),
  });
};
