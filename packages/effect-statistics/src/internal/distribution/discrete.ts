import * as Discrete from "../discrete.ts";
import * as Sampling from "../sampling.ts";
import * as Search from "../search.ts";
import * as Special from "../special.ts";
import {
  isCount,
  isPositive,
  isProbability,
  require,
  type Univariate,
  univariate,
} from "./model.ts";

/**
 * The binomial distribution: successes in `count` trials of probability `probability`.
 * Sampled by inversion when `n · min(p, 1 − p) < 30`, else by
 * Kachitvichyanukul and Schmeiser's BTPE (as NumPy and R do): exact, and
 * constant time per draw whatever `count`. The mass function
 * uses Loader's saddle-point form, accurate for any `count`.
 *
 * Throws a `ParameterError` unless `count` is a non-negative safe integer and `probability`
 * is in `[0, 1]`.
 *
 * @example
 * ```ts
 * import * as Random from "@thomasfosterau/effect-ext/Random"
 * import * as Distribution from "@thomasfosterau/effect-statistics/Distribution"
 *
 * const votes = Distribution.binomial(10_000, 0.52)
 * votes.sample(Random.philox(1)) // about 5200
 * votes.cdf(5_000) // P(at most 5,000)
 * ```
 *
 * @category constructors
 * @since 0.1.0
 */
export const binomial = (count: number, probability: number): Univariate => {
  require(isCount(count), "Binomial", `n must be a non-negative safe integer, got ${count}`);
  require(isProbability(probability), "Binomial", `p must be in [0, 1], got ${probability}`);
  const draw = Sampling.binomialSampler(count, probability);
  return univariate({
    tag: "Binomial",
    discrete: true,
    support: [0, count],
    mean: count * probability,
    variance: count * probability * (1 - probability),
    skewness: (1 - 2 * probability) / Math.sqrt(count * probability * (1 - probability)),
    kurtosis: (1 - 6 * probability * (1 - probability)) / (count * probability * (1 - probability)),
    sample: draw,
    logDensity: (component) =>
      Special.logBinomialRaw(component, count, probability, 1 - probability),
    cdf: (component) =>
      Special.betaI(count - component, component + 1, 1 - probability, probability),
    survival: (component) =>
      Special.betaI(component + 1, count - component, probability, 1 - probability),
  });
};

/**
 * The Poisson distribution with mean `lambda`: multiplication of uniforms
 * below 10, Hörmann's transformed rejection (PTRS) from 10. Its CDF is the
 * regularised upper incomplete gamma function.
 *
 * Throws a `ParameterError` unless `lambda` is finite and non-negative.
 *
 * @example
 * ```ts
 * import * as Random from "@thomasfosterau/effect-ext/Random"
 * import * as Distribution from "@thomasfosterau/effect-statistics/Distribution"
 *
 * Distribution.poisson(4).fill(Random.philox(1), new Int32Array(100))
 * ```
 *
 * @category constructors
 * @since 0.1.0
 */
export const poisson = (lambda: number): Univariate => {
  require(Number.isFinite(lambda) &&
    lambda >= 0, "Poisson", `lambda must be finite and >= 0, got ${lambda}`);
  return univariate({
    tag: "Poisson",
    discrete: true,
    support: [0, lambda === 0 ? 0 : Infinity],
    mean: lambda,
    variance: lambda,
    skewness: 1 / Math.sqrt(lambda),
    kurtosis: 1 / lambda,
    sample: (source) => Sampling.poisson(source, lambda),
    logDensity: (component) => Special.logPoissonRaw(component, lambda),
    cdf: (component) => Special.gammaQ(component + 1, lambda),
    survival: (component) => Special.gammaP(component + 1, lambda),
  });
};

/**
 * The negative binomial distribution: failures before the `r`th success in
 * trials of probability `probability` (SciPy's `nbinom`). `correlation` may be any positive real,
 * making it the gamma–Poisson mixture it is sampled as: an over-dispersed
 * count.
 *
 * Throws a `ParameterError` unless `correlation` is finite and positive and `probability` is in
 * `(0, 1]`.
 *
 * @example
 * ```ts
 * import * as Distribution from "@thomasfosterau/effect-statistics/Distribution"
 *
 * const d = Distribution.negativeBinomial(5, 0.5)
 * d.mean // 5
 * d.variance // 10
 * ```
 *
 * @category constructors
 * @since 0.2.0
 */
export const negativeBinomial = (correlation: number, probability: number): Univariate => {
  require(isPositive(
    correlation,
  ), "NegativeBinomial", `r must be finite and > 0, got ${correlation}`);
  require(probability > 0 &&
    probability <= 1, "NegativeBinomial", `p must be in (0, 1], got ${probability}`);
  const difference = 1 - probability;
  return univariate({
    tag: "NegativeBinomial",
    discrete: true,
    support: [0, probability === 1 ? 0 : Infinity],
    mean: (correlation * difference) / probability,
    variance: (correlation * difference) / (probability * probability),
    skewness: (2 - probability) / Math.sqrt(correlation * difference),
    kurtosis: 6 / correlation + (probability * probability) / (correlation * difference),
    sample: (source) =>
      probability === 1
        ? 0
        : Sampling.poisson(
            source,
            Sampling.standardGamma(source, correlation) * (difference / probability),
          ),
    // As R's dnbinom: r / (r + k) times a binomial mass.
    logDensity: (component) =>
      component === 0
        ? correlation * Math.log(probability)
        : Math.log(correlation / (correlation + component)) +
          Special.logBinomialRaw(correlation, correlation + component, probability, difference),
    cdf: (component) => Special.betaI(correlation, component + 1, probability, difference),
    survival: (component) => Special.betaI(component + 1, correlation, difference, probability),
  });
};

/**
 * The hypergeometric distribution: successes in `draws` draws without
 * replacement from `population` items of which `successes` are successes.
 * Sampled by inversion walking out from the mode, so a draw costs about one
 * standard deviation's worth of steps.
 *
 * Throws a `ParameterError` unless all three are non-negative safe integers
 * with `successes` and `draws` at most `population`.
 *
 * @example
 * ```ts
 * import * as Distribution from "@thomasfosterau/effect-statistics/Distribution"
 *
 * // An audit of 200 ballots from a booth of 2,000, 1,100 of them for Labor.
 * Distribution.hypergeometric(2_000, 1_100, 200).mean // 110
 * ```
 *
 * @category constructors
 * @since 0.2.0
 */
export const hypergeometric = (
  population: number,
  successes: number,
  draws: number,
): Univariate => {
  require(isCount(
    population,
  ), "Hypergeometric", `population must be a non-negative safe integer, got ${population}`);
  require(isCount(successes) &&
    successes <=
      population, "Hypergeometric", `successes must be an integer in [0, population], got ${successes}`);
  require(isCount(draws) &&
    draws <=
      population, "Hypergeometric", `draws must be an integer in [0, population], got ${draws}`);
  const failures = population - successes;
  const lo = Math.max(0, draws - failures);
  const hi = Math.min(draws, successes);
  const quotient = population === 0 ? 0 : draws / population;
  // As R's dhyper: a ratio of binomial masses with p = draws / population.
  const logMass = (component: number) =>
    Special.logBinomialRaw(component, successes, quotient, 1 - quotient) +
    Special.logBinomialRaw(draws - component, failures, quotient, 1 - quotient) -
    Special.logBinomialRaw(draws, population, quotient, 1 - quotient);
  const mode = Math.min(
    hi,
    Math.max(lo, Math.floor(((draws + 1) * (successes + 1)) / (population + 2))),
  );
  const lowerSum = (component: number) => Search.massBetween(logMass, lo, component);
  const upperSum = (component: number) => Search.massBetween(logMass, component + 1, hi);
  const cdf = (component: number) =>
    component - lo <= hi - component ? lowerSum(component) : 1 - upperSum(component);
  const survival = (component: number) =>
    component - lo <= hi - component ? 1 - lowerSum(component) : upperSum(component);
  const table: Discrete.Hypergeometric = {
    population,
    successes,
    draws,
    lo,
    hi,
    mode,
    massAtMode: Math.exp(logMass(mode)),
    cdfAtMode: cdf(mode),
  };
  const currentPopulation = population;
  return univariate({
    tag: "Hypergeometric",
    discrete: true,
    support: [lo, hi],
    mean: currentPopulation === 0 ? 0 : (draws * successes) / currentPopulation,
    variance:
      currentPopulation <= 1
        ? 0
        : (draws * successes * failures * (currentPopulation - draws)) /
          (currentPopulation * currentPopulation * (currentPopulation - 1)),
    sample: (source) => Discrete.hypergeometric(source, table),
    logDensity: logMass,
    cdf,
    survival,
  });
};

/**
 * The geometric distribution: failures before the first success in trials
 * of probability `probability`, on `0, 1, 2, …` (as R's `dgeom`; SciPy's `geom`
 * counts trials, one more). Sampled by inversion.
 *
 * Throws a `ParameterError` unless `probability` is in `(0, 1]`.
 *
 * @example
 * ```ts
 * import * as Distribution from "@thomasfosterau/effect-statistics/Distribution"
 *
 * Distribution.geometric(0.25).mean // 3
 * ```
 *
 * @category constructors
 * @since 0.3.0
 */
export const geometric = (probability: number): Univariate => {
  require(probability > 0 &&
    probability <= 1, "Geometric", `p must be in (0, 1], got ${probability}`);
  const logFail = Math.log1p(-probability);
  const difference = 1 - probability;
  return univariate({
    tag: "Geometric",
    discrete: true,
    support: [0, probability === 1 ? 0 : Infinity],
    mean: difference / probability,
    variance: difference / (probability * probability),
    mode: 0,
    skewness: probability === 1 ? Number.NaN : (2 - probability) / Math.sqrt(difference),
    kurtosis: probability === 1 ? Number.NaN : 6 + (probability * probability) / difference,
    entropy:
      probability === 1
        ? 0
        : (-difference * Math.log(difference) - probability * Math.log(probability)) / probability,
    sample: (source) =>
      probability === 1 ? 0 : Math.floor(Math.log(1 - source.nextDouble()) / logFail),
    logDensity: (component) =>
      component === 0 ? Math.log(probability) : Math.log(probability) + component * logFail,
    cdf: (component) => -Math.expm1((component + 1) * logFail),
    survival: (component) => Math.exp((component + 1) * logFail),
  });
};

/**
 * The beta-binomial distribution: successes in `count` trials whose shared
 * probability is itself beta(`first`, `second`), so the count is overdispersed
 * relative to a binomial. Sampled as a binomial of a beta draw.
 *
 * Throws a `ParameterError` unless `count` is a non-negative safe integer and
 * `first`, `second` finite and positive.
 *
 * @example
 * ```ts
 * import * as Distribution from "@thomasfosterau/effect-statistics/Distribution"
 *
 * Distribution.betaBinomial(10, 2, 2).mean // 5
 * ```
 *
 * @category constructors
 * @since 0.3.0
 */
export const betaBinomial = (count: number, first: number, second: number): Univariate => {
  require(isCount(count), "BetaBinomial", `n must be a non-negative safe integer, got ${count}`);
  require(isPositive(first), "BetaBinomial", `a must be finite and > 0, got ${first}`);
  require(isPositive(second), "BetaBinomial", `b must be finite and > 0, got ${second}`);
  const lnBeta = Special.logBeta(first, second);
  const sum = first + second;
  const logMass = (component: number) =>
    Special.logChoose(count, component) +
    Special.logBeta(component + first, count - component + second) -
    lnBeta;
  const lowerSum = (component: number) => Search.massBetween(logMass, 0, component);
  const upperSum = (component: number) => Search.massBetween(logMass, component + 1, count);
  return univariate({
    tag: "BetaBinomial",
    discrete: true,
    support: [0, count],
    mean: (count * first) / sum,
    variance: (count * first * second * (sum + count)) / (sum * sum * (sum + 1)),
    skewness:
      count === 0
        ? Number.NaN
        : (((sum + 2 * count) * (second - first)) / (sum + 2)) *
          Math.sqrt((1 + sum) / (count * first * second * (count + sum))),
    sample: (source) => Sampling.binomial(source, count, Sampling.beta(source, first, second)),
    logDensity: logMass,
    cdf: (component) =>
      component <= count - component ? lowerSum(component) : 1 - upperSum(component),
    survival: (component) =>
      component <= count - component ? 1 - lowerSum(component) : upperSum(component),
  });
};

/**
 * A categorical distribution over the indices `0 … weights.length - 1`, in
 * proportion to `weights` (which need not sum to 1). Built once into an alias
 * table (Vose), so each draw is one double and one comparison whatever the
 * number of categories.
 *
 * Throws a `ParameterError` unless there is at least one weight, every weight
 * is finite and non-negative, and their sum is positive.
 *
 * @example
 * ```ts
 * import * as Random from "@thomasfosterau/effect-ext/Random"
 * import * as Distribution from "@thomasfosterau/effect-statistics/Distribution"
 *
 * const party = Distribution.categorical([0.45, 0.35, 0.2])
 * party.sample(Random.philox(1)) // 0, 1 or 2
 * party.density(1) // 0.35
 * ```
 *
 * @category constructors
 * @since 0.1.0
 */
export const categorical = (weights: ArrayLike<number>): Univariate => {
  const count = weights.length;
  require(count > 0, "Categorical", "needs at least one weight");
  let total = 0;
  let firstMoment = 0;
  let secondMoment = 0;
  const cumulative = Float64Array.from(weights, (index, row) => {
    require(Number.isFinite(index) &&
      index >= 0, "Categorical", `weight ${row} must be finite and >= 0, got ${index}`);
    total += index;
    firstMoment += index * row;
    secondMoment += index * row * row;
    return total;
  });
  require(Number.isFinite(total) &&
    total > 0, "Categorical", `weights must have a positive, finite sum, got ${total}`);
  const table = Sampling.aliasTable(weights, total);
  const mean = firstMoment / total;
  const logTotal = Math.log(total);
  return univariate({
    tag: "Categorical",
    discrete: true,
    support: [0, count - 1],
    mean,
    variance: secondMoment / total - mean * mean,
    sample: (source) => Sampling.aliasSample(source, table),
    logDensity: (component) => Math.log(weights[component] ?? 0) - logTotal,
    cdf: (component) => Math.min(1, (cumulative[component] ?? total) / total),
    survival: (component) => Math.max(0, (total - (cumulative[component] ?? total)) / total),
  });
};
