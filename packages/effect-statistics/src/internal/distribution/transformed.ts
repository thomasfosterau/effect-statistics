import * as Search from "../search.ts";
import { require, type Spec, type Univariate, univariate } from "./model.ts";

/**
 * `shift + scale · X` for `X` from `distribution`. Its moments, entropy,
 * median and mode follow from the original's in closed form; a negative
 * scale reflects it. A discrete distribution can only be shifted by an
 * integer or reflected.
 *
 * Throws a `ParameterError` unless `shift` is finite and `scale` finite and
 * non-zero (and, for a discrete distribution, the result stays on the
 * integers).
 *
 * @example
 * ```ts
 * import * as Distribution from "@thomasfosterau/effect-statistics/Distribution"
 *
 * // A swing in points from a swing in proportion.
 * const swing = Distribution.affine(Distribution.beta(2, 3), -0.5, 100)
 * swing.mean // −10
 * ```
 *
 * @category combinators
 * @since 0.3.0
 */
export const affine = (distribution: Univariate, shift: number, scale: number): Univariate => {
  const currentDistribution = distribution;
  require(Number.isFinite(shift), "Affine", `shift must be finite, got ${shift}`);
  require(Number.isFinite(scale) &&
    scale !== 0, "Affine", `scale must be finite and non-zero, got ${scale}`);
  require(!currentDistribution.discrete ||
    (Number.isInteger(shift) &&
      Math.abs(scale) ===
        1), "Affine", "a discrete distribution can only be shifted by an integer or reflected");
  const up = scale > 0;
  const to = (value: number) => shift + scale * value;
  const from = (response: number) => (response - shift) / scale;
  // For a reflected discrete X, P(Y ≤ y) = P(X ≥ shift − y) = P(X > shift − y − 1).
  const below = currentDistribution.discrete ? 1 : 0;
  const logJacobian = currentDistribution.discrete ? 0 : Math.log(Math.abs(scale));
  const [lo, hi] = currentDistribution.support;
  const spec: Spec = {
    tag: "Affine",
    discrete: currentDistribution.discrete,
    support: up ? [to(lo), to(hi)] : [to(hi), to(lo)],
    mean: to(currentDistribution.mean),
    variance: scale * scale * currentDistribution.variance,
    median: to(currentDistribution.median),
    mode: to(currentDistribution.mode),
    skewness: up ? currentDistribution.skewness : -currentDistribution.skewness,
    kurtosis: currentDistribution.kurtosis,
    entropy: currentDistribution.entropy + logJacobian,
    sample: (source) => to(currentDistribution.sample(source)),
    logDensity: (response) => currentDistribution.logDensity(from(response)) - logJacobian,
    cdf: (response) =>
      up
        ? currentDistribution.cdf(from(response))
        : currentDistribution.survival(from(response) - below),
    survival: (response) =>
      up
        ? currentDistribution.survival(from(response))
        : currentDistribution.cdf(from(response) - below),
  };
  // A reflected discrete distribution's quantiles come from searching its CDF.
  if (currentDistribution.discrete && !up) return univariate(spec);
  return univariate({
    ...spec,
    quantile: (probability) =>
      to(
        up
          ? currentDistribution.quantile(probability)
          : currentDistribution.inverseSurvival(probability),
      ),
    inverseSurvival: (quantile) =>
      to(
        up ? currentDistribution.inverseSurvival(quantile) : currentDistribution.quantile(quantile),
      ),
  });
};

/**
 * `exp(X)` for `X` from a continuous `distribution`: `exp(normal(μ, σ))` is
 * `lognormal(μ, σ)`. Its quantiles and median map directly and its entropy
 * is `H(X) + E[X]`; its mean and variance are by quadrature, so they are
 * only as good as `E[exp(X)]` is finite.
 *
 * Throws a `ParameterError` for a discrete distribution.
 *
 * @example
 * ```ts
 * import * as Distribution from "@thomasfosterau/effect-statistics/Distribution"
 *
 * Distribution.exp(Distribution.normal(0, 0.5)).median // 1
 * ```
 *
 * @category combinators
 * @since 0.3.0
 */
export const exp = (distribution: Univariate): Univariate => {
  const currentDistribution = distribution;
  require(!currentDistribution.discrete, "Exp", "needs a continuous distribution");
  const at = (left: number, right: number) =>
    left < 0.5 ? currentDistribution.quantile(left) : currentDistribution.inverseSurvival(right);
  const mean = Search.tanhSinh((left, right) => Math.exp(at(left, right)));
  const variance = Search.tanhSinh((left, right) => (Math.exp(at(left, right)) - mean) ** 2);
  return univariate({
    tag: "Exp",
    discrete: false,
    support: [Math.exp(currentDistribution.support[0]), Math.exp(currentDistribution.support[1])],
    mean,
    variance,
    median: Math.exp(currentDistribution.median),
    entropy: currentDistribution.entropy + currentDistribution.mean,
    sample: (source) => Math.exp(currentDistribution.sample(source)),
    logDensity: (response) =>
      currentDistribution.logDensity(Math.log(response)) - Math.log(response),
    cdf: (response) => currentDistribution.cdf(Math.log(response)),
    survival: (response) => currentDistribution.survival(Math.log(response)),
    quantile: (probability) => Math.exp(currentDistribution.quantile(probability)),
    inverseSurvival: (quantile) => Math.exp(currentDistribution.inverseSurvival(quantile)),
  });
};
