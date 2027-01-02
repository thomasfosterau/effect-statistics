import type { Multivariate, Source, Univariate, WritableArray } from "./model.ts";

/**
 * The joint distribution of independent `components`: a draw is one value
 * from each, and the log density is the sum of theirs.
 *
 * @example
 * ```ts
 * import * as Distribution from "@thomasfosterau/effect-statistics/Distribution"
 *
 * const prior = Distribution.product([Distribution.normal(0, 2.5), Distribution.exponential(1)])
 * prior.logDensity([0.3, 1.2])
 * ```
 *
 * @category combinators
 * @since 0.3.0
 */
export const product = (components: ReadonlyArray<Univariate>): Multivariate => {
  const sampleInto = <W extends WritableArray>(source: Source, out: W): W => {
    components.forEach((component, index) => {
      out[index] = component.sample(source);
    });
    return out;
  };
  return {
    _tag: "Product",
    dimension: components.length,
    mean: Float64Array.from(components, (current) => current.mean),
    sample: (source) => sampleInto(source, new Float64Array(components.length)),
    sampleInto,
    logDensity: (design) =>
      components.reduce(
        (total, component, index) => total + component.logDensity(design[index] ?? Number.NaN),
        0,
      ),
  };
};
