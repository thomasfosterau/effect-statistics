import * as Discrete from "../discrete.ts";
import * as Sampling from "../sampling.ts";
import * as Special from "../special.ts";
import {
  type Dirichlet,
  isCount,
  isPositive,
  type Multivariate,
  require,
  type Source,
  type WritableArray,
} from "./model.ts";

/**
 * The Dirichlet distribution with concentrations `alpha`: random probability
 * vectors. Normalised gammas, or beta stick-breaking when every `alpha` is
 * below 0.1, where the gammas could all underflow.
 *
 * Throws a `ParameterError` unless there are at least two concentrations, all
 * finite and positive.
 *
 * @example
 * ```ts
 * import * as Random from "@thomasfosterau/effect-ext/Random"
 * import * as Distribution from "@thomasfosterau/effect-statistics/Distribution"
 *
 * const shares = Distribution.dirichlet([40, 35, 25])
 * shares.sample(Random.philox(1)) // three shares summing to 1
 * ```
 *
 * @category constructors
 * @since 0.1.0
 */
export const dirichlet = (alpha: ArrayLike<number>): Dirichlet => {
  const concentrations = Float64Array.from(alpha);
  require(concentrations.length >= 2, "Dirichlet", "needs at least two concentrations");
  require(concentrations.every(
    isPositive,
  ), "Dirichlet", "every concentration must be finite and > 0");
  const total = concentrations.reduce((sum, concentration) => sum + concentration, 0);
  const logNormaliser =
    Special.logGamma(total) -
    concentrations.reduce((result, concentration) => result + Special.logGamma(concentration), 0);
  const sampleInto = <W extends WritableArray>(source: Source, out: W): W => {
    Sampling.dirichlet(source, concentrations, out);
    return out;
  };
  return {
    _tag: "Dirichlet",
    dimension: concentrations.length,
    mean: concentrations.map((concentration) => concentration / total),
    sample: (source) => sampleInto(source, new Float64Array(concentrations.length)),
    sampleInto,
    logDensity: (design) => {
      if (design.length !== concentrations.length) return Number.NaN;
      const xs = globalThis.Array.from(design);
      const sum = xs.reduce((result, variance) => result + variance, 0);
      if (xs.some((variance) => variance < 0) || Math.abs(sum - 1) > 1e-9) return -Infinity;
      return xs.reduce(
        (result, variance, index) =>
          result + ((concentrations[index] ?? 1) - 1) * Math.log(variance),
        logNormaliser,
      );
    },
  };
};

const countLogDensity = (
  design: ArrayLike<number>,
  dimension: number,
  count: number,
  logTerm: (k: number, i: number) => number,
  base: number,
): number => {
  if (design.length !== dimension) return Number.NaN;
  const ks = globalThis.Array.from(design);
  if (!ks.every((component) => Number.isInteger(component) && component >= 0)) return -Infinity;
  if (ks.reduce((total, component) => total + component, 0) !== count) return -Infinity;
  return ks.reduce(
    (total, component, index) =>
      total + logTerm(component, index) - Special.logGamma(component + 1),
    base,
  );
};

/**
 * The multinomial distribution: counts in each category of `count` trials with
 * category probabilities in proportion to `weights`. Sampled by a chain of
 * conditional binomials, so a draw costs `O(dimension · log n)` at worst.
 *
 * Throws a `ParameterError` unless `count` is a non-negative safe integer and the
 * weights are finite and non-negative with a positive sum.
 *
 * @example
 * ```ts
 * import * as Random from "@thomasfosterau/effect-ext/Random"
 * import * as Distribution from "@thomasfosterau/effect-statistics/Distribution"
 *
 * // First preferences of 1,000 voters.
 * Distribution.multinomial(1_000, [0.45, 0.35, 0.2]).sample(Random.philox(1))
 * ```
 *
 * @category constructors
 * @since 0.2.0
 */
export const multinomial = (count: number, weights: ArrayLike<number>): Multivariate => {
  require(isCount(count), "Multinomial", `n must be a non-negative safe integer, got ${count}`);
  const values = Float64Array.from(weights);
  const dimension = values.length;
  require(dimension > 0, "Multinomial", "needs at least one weight");
  require(values.every(
    (value) => Number.isFinite(value) && value >= 0,
  ), "Multinomial", "every weight must be finite and >= 0");
  const total = values.reduce((result, value) => result + value, 0);
  require(total > 0 &&
    Number.isFinite(total), "Multinomial", "weights must have a positive, finite sum");
  const probabilities = values.map((value) => value / total);
  const sampleInto = <W extends WritableArray>(source: Source, out: W): W => {
    Discrete.multinomial(source, count, probabilities, out);
    return out;
  };
  return {
    _tag: "Multinomial",
    dimension: probabilities.length,
    mean: probabilities.map((value) => count * value),
    sample: (source) => sampleInto(source, new Float64Array(probabilities.length)),
    sampleInto,
    logDensity: (design) =>
      countLogDensity(
        design,
        probabilities.length,
        count,
        (component, row) => (component === 0 ? 0 : component * Math.log(probabilities[row] ?? 0)),
        Special.logGamma(count + 1),
      ),
  };
};

/**
 * The Dirichlet-multinomial distribution: multinomial counts of `count` trials
 * whose probabilities are themselves Dirichlet with concentrations `alpha`.
 * An over-dispersed multinomial, as polls from a varied population are.
 *
 * Throws a `ParameterError` unless `count` is a non-negative safe integer and
 * there are at least two concentrations, all finite and positive.
 *
 * @example
 * ```ts
 * import * as Distribution from "@thomasfosterau/effect-statistics/Distribution"
 *
 * Distribution.dirichletMultinomial(1_000, [45, 35, 20]).mean // [450, 350, 200]
 * ```
 *
 * @category constructors
 * @since 0.2.0
 */
export const dirichletMultinomial = (count: number, alpha: ArrayLike<number>): Multivariate => {
  require(isCount(
    count,
  ), "DirichletMultinomial", `n must be a non-negative safe integer, got ${count}`);
  const shares = dirichlet(alpha);
  const concentrations = Float64Array.from(alpha);
  const total = concentrations.reduce((result, concentration) => result + concentration, 0);
  const sampleInto = <W extends WritableArray>(source: Source, out: W): W => {
    const sampleResult = shares.sample(source);
    Discrete.multinomial(source, count, sampleResult, out);
    return out;
  };
  const base =
    Special.logGamma(total) + Special.logGamma(count + 1) - Special.logGamma(count + total);
  return {
    _tag: "DirichletMultinomial",
    dimension: concentrations.length,
    mean: shares.mean.map((meanEntry) => count * meanEntry),
    sample: (source) => sampleInto(source, new Float64Array(concentrations.length)),
    sampleInto,
    logDensity: (design) =>
      countLogDensity(
        design,
        concentrations.length,
        count,
        (component, row) => {
          const concentration = concentrations[row] ?? Number.NaN;
          return Special.logGamma(component + concentration) - Special.logGamma(concentration);
        },
        base,
      ),
  };
};
