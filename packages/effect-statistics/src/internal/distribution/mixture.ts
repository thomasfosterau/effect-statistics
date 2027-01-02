import * as Sampling from "../sampling.ts";
import * as Search from "../search.ts";
import * as Special from "../special.ts";
import { require, type Spec, type Univariate, univariate } from "./model.ts";

/**
 * A mixture: a draw picks a component in proportion to `weights` (an alias
 * table), then draws from it. Components must all be continuous or all
 * discrete.
 *
 * Throws a `ParameterError` unless there is one weight per component, each
 * finite and non-negative with a positive sum.
 *
 * @example
 * ```ts
 * import * as Distribution from "@thomasfosterau/effect-statistics/Distribution"
 *
 * // A bimodal swing: a 70% chance of a small swing, 30% of a big one.
 * const swing = Distribution.mixture(
 *   [Distribution.normal(1, 2), Distribution.normal(6, 3)],
 *   [0.7, 0.3],
 * )
 * swing.mean // 2.5
 * ```
 *
 * @category combinators
 * @since 0.2.0
 */
export const mixture = (
  components: ReadonlyArray<Univariate>,
  weights: ArrayLike<number>,
): Univariate => {
  const count = components.length;
  require(count > 0, "Mixture", "needs at least one component");
  require(weights.length === count, "Mixture", `needs ${count} weights, got ${weights.length}`);
  const discrete = components[0]?.discrete ?? false;
  require(components.every(
    (component) => component.discrete === discrete,
  ), "Mixture", "components must all be continuous or all discrete");
  const values = Float64Array.from(weights);
  require(values.every(
    (value) => Number.isFinite(value) && value >= 0,
  ), "Mixture", "every weight must be finite and >= 0");
  const total = values.reduce((result, value) => result + value, 0);
  require(total > 0 &&
    Number.isFinite(total), "Mixture", "weights must have a positive, finite sum");
  const probabilities = values.map((value) => value / total);
  const logP = probabilities.map(Math.log);
  const table = Sampling.aliasTable(probabilities, 1);
  const sum = (transform: (c: Univariate, i: number) => number) =>
    components.reduce(
      (result, component, index) =>
        result + (probabilities[index] ?? 0) * transform(component, index),
      0,
    );
  const mean = sum((current) => current.mean);
  const variance = sum(
    (current) => current.variance + (current.mean - mean) * (current.mean - mean),
  );
  // Each component's central moments, moved to the mixture's mean.
  const third = sum((current) => {
    const difference = current.mean - mean;
    return (
      current.skewness * current.variance ** 1.5 +
      3 * difference * current.variance +
      difference ** 3
    );
  });
  const fourth = sum((current) => {
    const difference = current.mean - mean;
    const m3 = current.skewness * current.variance ** 1.5;
    return (
      (current.kurtosis + 3) * current.variance ** 2 +
      4 * difference * m3 +
      6 * difference * difference * current.variance +
      difference ** 4
    );
  });
  // A component of zero weight contributes no values.
  const supports = components
    .filter((_, index) => (probabilities[index] ?? 0) > 0)
    .map((component) => component.support);
  const lower = Math.min(...supports.map(([from]) => from));
  const upper = Math.max(...supports.map(([, to]) => to));
  const cdf = (value: number) => sum((current) => current.cdf(value));
  const survival = (value: number) => sum((current) => current.survival(value));
  const bracket = (transform: (c: Univariate) => number) => {
    const xs = components.map(transform);
    return [Math.min(...xs), Math.max(...xs)] as const;
  };
  const spec: Spec = {
    tag: "Mixture",
    discrete,
    support: [lower, upper],
    mean,
    variance,
    skewness: third / variance ** 1.5,
    kurtosis: fourth / (variance * variance) - 3,
    sample: (source) =>
      components[Sampling.aliasSample(source, table)]?.sample(source) ?? Number.NaN,
    logDensity: (value) =>
      Special.logSumExp(
        components.map(
          (component, index) => (logP[index] ?? -Infinity) + component.logDensity(value),
        ),
      ),
    cdf,
    survival,
  };
  if (discrete) return univariate(spec);
  // Continuous: the root of the CDF between the components' own quantiles.
  return univariate({
    ...spec,
    quantile: (quantile) => {
      const [lo, hi] = bracket((current) => current.quantile(quantile));
      return Search.crossing(cdf, quantile, lo, hi);
    },
    // From the survival function, so tiny upper-tail probabilities keep their digits.
    inverseSurvival: (quantile) => {
      const [lo, hi] = bracket((current) => current.inverseSurvival(quantile));
      return Search.crossing((value) => -survival(value), -quantile, lo, hi);
    },
  });
};
