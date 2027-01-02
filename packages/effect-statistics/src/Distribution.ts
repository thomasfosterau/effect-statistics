/**
 * Probability distributions: sampling, log densities, CDFs and quantiles.
 * Continuous families (normal, lognormal, Student-t, gamma, exponential, beta,
 * uniform, Pareto), discrete ones (binomial, Poisson, negative binomial,
 * hypergeometric, categorical), multivariate ones (Dirichlet, multinomial,
 * Dirichlet-multinomial), and truncation and mixtures of any univariate
 * family. A distribution is a value; drawing takes any source of uniform
 * doubles, such as an effect-ext `Random` generator, synchronously or in bulk
 * into a typed array, or runs as an `Effect` drawing from Effect's `Random`
 * service.
 *
 * @example
 * ```ts
 * import { Effect, Random } from "effect"
 * import { philox } from "@thomasfosterau/effect-ext/Random"
 * import * as Distribution from "@thomasfosterau/effect-statistics/Distribution"
 *
 * const height = Distribution.normal(170, 10)
 * height.cdf(180) // 0.841…
 * height.quantile(0.975) // 189.6…
 *
 * // Any `{ nextDouble(): number }` is a source, such as effect-ext's seeded generators.
 * const source = philox(1)
 * height.sample(source)
 * height.fill(source, new Float64Array(1000))
 *
 * // Or as an Effect, from Effect's seeded Random service.
 * Effect.runSync(Distribution.sample(height).pipe(Random.withSeed("census")))
 * ```
 *
 * @since 0.1.0
 */
import * as Array from "effect/Array";
import * as Effect from "effect/Effect";
import * as Option from "effect/Option";
import * as Random from "effect/Random";
import * as Schema from "effect/Schema";
import * as Result from "effect/Result";
import * as Discrete from "./internal/discrete.ts";
import * as Families from "./internal/families.ts";
import * as Kernel from "./internal/linalg.ts";
import * as Sampling from "./internal/sampling.ts";
import * as Describe from "./internal/describe.ts";
import * as Search from "./internal/search.ts";
import * as Special from "./internal/special.ts";
import * as Linalg from "./Linalg.ts";

/**
 * A source of uniform doubles in `[0, 1)`. effect-ext's `Random` generators
 * are sources, and so is `fromRandom` of Effect's `Random` service.
 *
 * @category models
 * @since 0.1.0
 */
export interface Source {
  /** The next double in `[0, 1)`. */
  nextDouble(): number;
}

/**
 * A writable array of numbers: any typed array, or a plain array.
 *
 * @category models
 * @since 0.1.0
 */
export interface WritableArray {
  readonly length: number;
  [index: number]: number;
}

/**
 * A distribution: a value that draws samples of `A` from a `Source`.
 *
 * @category models
 * @since 0.1.0
 */
export interface Distribution<out A> {
  /** Which family it is, such as `"Normal"`. */
  readonly _tag: string;
  /** One draw. */
  readonly sample: (source: Source) => A;
}

/**
 * A distribution over numbers: its moments, density, CDF and quantiles, and a
 * bulk fill. For a discrete distribution the density is the mass function,
 * zero off the integers, and the CDF is a step function.
 *
 * @category models
 * @since 0.1.0
 */
export interface Univariate extends Distribution<number> {
  /** Whether it is over the integers. @since 0.2.0 */
  readonly discrete: boolean;
  /** The smallest and largest values it takes (possibly infinite). @since 0.2.0 */
  readonly support: readonly [lower: number, upper: number];
  /** The expected value (`NaN` where undefined, such as Student-t with one degree of freedom). */
  readonly mean: number;
  /** The variance (`Infinity` or `NaN` where it is not finite). */
  readonly variance: number;
  /** The median, `quantile(0.5)`. @since 0.3.0 */
  readonly median: number;
  /** The most likely value (`NaN` where it is not unique, such as the uniform). @since 0.3.0 */
  readonly mode: number;
  /** The skewness, `E[(X − μ)³] / σ³` (`NaN` where the third moment is not finite). @since 0.3.0 */
  readonly skewness: number;
  /** The excess kurtosis, `E[(X − μ)⁴] / σ⁴ − 3`: zero for the normal. @since 0.3.0 */
  readonly kurtosis: number;
  /**
   * The differential (or, for a discrete distribution, Shannon) entropy, in
   * nats. In closed form for the named families; otherwise summed, or by
   * quadrature of the quantile, which is good to about 1e-6 across a kink in
   * the density. @since 0.3.0
   */
  readonly entropy: number;
  /** Fills `out` with independent draws and returns it. */
  readonly fill: <W extends WritableArray>(source: Source, out: W) => W;
  /** The log density, or log mass for a discrete distribution. @since 0.2.0 */
  readonly logDensity: (x: number) => number;
  /** The density, or mass for a discrete distribution. @since 0.2.0 */
  readonly density: (x: number) => number;
  /** `P(X ≤ x)`. @since 0.2.0 */
  readonly cdf: (x: number) => number;
  /** `P(X > x)`, accurate where it is small. @since 0.2.0 */
  readonly survival: (x: number) => number;
  /** The smallest `x` with `P(X ≤ x) ≥ p`. @since 0.2.0 */
  readonly quantile: (p: number) => number;
  /** The smallest `x` with `P(X > x) ≤ q`, accurate for small `q`. @since 0.2.0 */
  readonly inverseSurvival: (q: number) => number;
}

/**
 * A distribution over vectors of `dimension` numbers.
 *
 * @category models
 * @since 0.2.0
 */
export interface Multivariate extends Distribution<Float64Array> {
  /** The length of each draw. */
  readonly dimension: number;
  /** The expected vector. */
  readonly mean: Float64Array;
  /** Writes one draw into `out` (of length `dimension`) and returns it. */
  readonly sampleInto: <W extends WritableArray>(source: Source, out: W) => W;
  /** The log density (or log mass) at `x`. */
  readonly logDensity: (x: ArrayLike<number>) => number;
}

/**
 * A Dirichlet distribution: draws are probability vectors of `dimension`
 * entries.
 *
 * @category models
 * @since 0.1.0
 */
export interface Dirichlet extends Multivariate {
  readonly _tag: "Dirichlet";
}

/**
 * A distribution's parameters are outside its domain, such as a negative
 * standard deviation. Constructors throw it: a bad parameter is a defect in
 * the caller, as a Rust panic is.
 *
 * @example
 * ```ts
 * import * as Distribution from "@thomasfosterau/effect-statistics/Distribution"
 *
 * try {
 *   Distribution.normal(0, -1)
 * } catch (error) {
 *   error instanceof Distribution.ParameterError // true
 * }
 * ```
 *
 * @category errors
 * @since 0.1.0
 */
export class ParameterError extends Schema.TaggedError<
  ParameterError,
  { readonly brand: unique symbol }
>()("ParameterError", {
  /** The distribution, such as `"Normal"`. */
  distribution: Schema.String,
  /** Which parameter is wrong and why. */
  reason: Schema.String,
}) {
  /** `"<distribution>: <reason>"`. */
  override get message(): string {
    return `${this.distribution}: ${this.reason}`;
  }
}

const require = (ok: boolean, distribution: string, reason: string): void => {
  if (!ok) throw new ParameterError({ distribution, reason });
};

const isPositive = (value: number) => Number.isFinite(value) && value > 0;
const isProbability = (probability: number) => probability >= 0 && probability <= 1;
const isCount = (count: number) => Number.isSafeInteger(count) && count >= 0;

/** Undoes rounding past 0 or 1; `NaN` stays `NaN`. */
const toProbability = (value: number) => Math.min(1, Math.max(0, value));

/** `NaN` unless `probability` is a probability. */
const guard =
  (transform: (p: number) => number) =>
  (probability: number): number =>
    isProbability(probability) ? transform(probability) : Number.NaN;

interface Spec {
  readonly tag: string;
  readonly discrete: boolean;
  readonly support: readonly [number, number];
  readonly mean: number;
  readonly variance: number;
  readonly sample: (source: Source) => number;
  readonly fill?: (source: Source, out: WritableArray) => void;
  readonly logDensity: (x: number) => number;
  readonly cdf: (x: number) => number;
  readonly survival?: (x: number) => number;
  readonly quantile?: (p: number) => number;
  readonly inverseSurvival?: (q: number) => number;
  readonly median?: number;
  readonly mode?: number;
  readonly skewness?: number;
  readonly kurtosis?: number;
  readonly entropy?: number;
}

const univariate = (spec: Spec): Univariate => {
  const [lower, upper] = spec.support;
  const survival = spec.survival ?? ((value: number) => 1 - spec.cdf(value));
  const sd = Math.sqrt(spec.variance);
  // A discrete search starts at the normal approximation's guess.
  const guess = (probability: number) =>
    Number.isFinite(spec.mean) && Number.isFinite(sd)
      ? spec.mean + sd * Special.normalQuantile(probability)
      : lower;
  const discreteSearch = (holds: (k: number) => boolean, probability: number) =>
    Search.smallestInteger(holds, guess(probability), lower, upper);
  const fuzz = 1 - 64 * Number.EPSILON;
  // The top of the support always qualifies; a family's own CDF may be NaN there.
  const findQuantile =
    spec.quantile ??
    (spec.discrete
      ? (probability: number) =>
          discreteSearch(
            (component) => component >= upper || spec.cdf(component) >= probability * fuzz,
            probability,
          )
      : (probability: number) => Search.crossing(spec.cdf, probability, lower, upper));
  const findInverseSurvival =
    spec.inverseSurvival ??
    (spec.discrete
      ? (value: number) =>
          discreteSearch(
            (component) => component >= upper || survival(component) <= value / fuzz,
            1 - value,
          )
      : (value: number) => Search.crossing((point) => -survival(point), -value, lower, upper));
  // Rounding can put a quantile just outside the support.
  const clamp = (value: number) => Math.min(upper, Math.max(lower, value));
  const quantile = (probability: number) =>
    probability === 0 ? lower : probability === 1 ? upper : clamp(findQuantile(probability));
  const inverseSurvival = (value: number) =>
    value === 1 ? lower : value === 0 ? upper : clamp(findInverseSurvival(value));
  const logDensity = spec.discrete
    ? (value: number) =>
        Number.isInteger(value) && value >= lower && value <= upper
          ? spec.logDensity(value)
          : -Infinity
    : (value: number) =>
        // At an infinity a family's own terms can cancel to NaN.
        Number.isFinite(value) && value >= lower && value <= upper
          ? spec.logDensity(value)
          : -Infinity;
  const described = {
    discrete: spec.discrete,
    mean: spec.mean,
    variance: spec.variance,
    logDensity,
    quantile,
    inverseSurvival,
  };
  const shape = Describe.lazy(() => Describe.shape(described));
  const median = Describe.lazy(() => spec.median ?? quantile(0.5));
  const mode = Describe.lazy(() => spec.mode ?? Describe.mode(described));
  return {
    _tag: spec.tag,
    discrete: spec.discrete,
    support: spec.support,
    mean: spec.mean,
    variance: spec.variance,
    get median() {
      return median();
    },
    get mode() {
      return mode();
    },
    get skewness() {
      return spec.skewness ?? shape().skewness;
    },
    get kurtosis() {
      return spec.kurtosis ?? shape().kurtosis;
    },
    get entropy() {
      return spec.entropy ?? shape().entropy;
    },
    sample: spec.sample,
    fill: (source, out) => {
      if (spec.fill) spec.fill(source, out);
      else Sampling.fillWith(out, () => spec.sample(source));
      return out;
    },
    logDensity: (value) => (Number.isNaN(value) ? Number.NaN : logDensity(value)),
    density: (value) => (Number.isNaN(value) ? Number.NaN : Math.exp(logDensity(value))),
    cdf: (value) =>
      Number.isNaN(value)
        ? Number.NaN
        : value < lower
          ? 0
          : value >= upper
            ? 1
            : toProbability(spec.cdf(spec.discrete ? Math.floor(value) : value)),
    survival: (value) =>
      Number.isNaN(value)
        ? Number.NaN
        : value < lower
          ? 1
          : value >= upper
            ? 0
            : toProbability(survival(spec.discrete ? Math.floor(value) : value)),
    quantile: guard(quantile),
    inverseSurvival: guard(inverseSurvival),
  };
};

// Normals built here, whose truncations have closed-form moments.
const normals = new WeakSet<Univariate>();

/**
 * The normal distribution with mean `mean` and standard deviation `sd`,
 * sampled by Box–Muller (a fill uses both values of each pair). With `sd = 0`
 * it is a point mass at `mean`, whose density is infinite there.
 *
 * Throws a `ParameterError` unless `mean` is finite and `sd` finite and
 * non-negative.
 *
 * @example
 * ```ts
 * import * as Random from "@thomasfosterau/effect-ext/Random"
 * import * as Distribution from "@thomasfosterau/effect-statistics/Distribution"
 *
 * Distribution.normal().sample(Random.philox(1)) // standard normal
 * Distribution.normal().quantile(0.975) // 1.959963984540054
 * ```
 *
 * @category constructors
 * @since 0.1.0
 */
export const normal = (mean = 0, sd = 1): Univariate => {
  require(Number.isFinite(mean), "Normal", `mean must be finite, got ${mean}`);
  require(Number.isFinite(sd) && sd >= 0, "Normal", `sd must be finite and >= 0, got ${sd}`);
  const logSd = Math.log(sd);
  const univariateResult = univariate({
    tag: "Normal",
    discrete: false,
    support: [-Infinity, Infinity],
    mean,
    variance: sd * sd,
    median: mean,
    mode: mean,
    skewness: 0,
    kurtosis: 0,
    entropy: 0.5 + Special.LN_SQRT_2PI + logSd,
    sample: (source) => mean + sd * Sampling.standardNormal(source),
    fill: (source, out) => Sampling.fillNormal(source, out, mean, sd),
    logDensity: (value) => {
      const quotient = (value - mean) / sd;
      return -0.5 * quotient * quotient - logSd - Special.LN_SQRT_2PI;
    },
    cdf: (value) => Special.normalCdf((value - mean) / sd),
    survival: (value) => Special.normalCdf((mean - value) / sd),
    quantile: (probability) => mean + sd * Special.normalQuantile(probability),
    inverseSurvival: (quantile) => mean + sd * Special.normalQuantileUpper(quantile),
  });
  normals.add(univariateResult);
  return univariateResult;
};

/**
 * The lognormal distribution: `exp` of a normal with mean `mu` and standard
 * deviation `sigma` on the log scale.
 *
 * Throws a `ParameterError` unless `mu` is finite and `sigma` finite and
 * positive.
 *
 * @example
 * ```ts
 * import * as Distribution from "@thomasfosterau/effect-statistics/Distribution"
 *
 * const income = Distribution.lognormal(11, 0.6)
 * income.quantile(0.5) // e¹¹, the median
 * ```
 *
 * @category constructors
 * @since 0.2.0
 */
export const lognormal = (mu = 0, sigma = 1): Univariate => {
  require(Number.isFinite(mu), "Lognormal", `mu must be finite, got ${mu}`);
  require(isPositive(sigma), "Lognormal", `sigma must be finite and > 0, got ${sigma}`);
  const s2 = sigma * sigma;
  const base = normal(mu, sigma);
  return univariate({
    tag: "Lognormal",
    discrete: false,
    support: [0, Infinity],
    mean: Math.exp(mu + s2 / 2),
    variance: Math.expm1(s2) * Math.exp(2 * mu + s2),
    median: Math.exp(mu),
    mode: Math.exp(mu - s2),
    skewness: (Math.exp(s2) + 2) * Math.sqrt(Math.expm1(s2)),
    kurtosis: Math.exp(4 * s2) + 2 * Math.exp(3 * s2) + 3 * Math.exp(2 * s2) - 6,
    entropy: mu + 0.5 + Special.LN_SQRT_2PI + Math.log(sigma),
    sample: (source) => Math.exp(base.sample(source)),
    fill: (source, out) => {
      Sampling.fillNormal(source, out, mu, sigma);
      Sampling.mapInPlace(out, Math.exp);
    },
    logDensity: (value) =>
      value === 0 ? -Infinity : base.logDensity(Math.log(value)) - Math.log(value),
    cdf: (value) => (value === 0 ? 0 : base.cdf(Math.log(value))),
    survival: (value) => (value === 0 ? 1 : base.survival(Math.log(value))),
    quantile: (probability) => Math.exp(base.quantile(probability)),
    inverseSurvival: (quantile) => Math.exp(base.inverseSurvival(quantile)),
  });
};

/**
 * The uniform distribution on `[lower, upper]`.
 *
 * Throws a `ParameterError` unless both are finite and `lower < upper`.
 *
 * @example
 * ```ts
 * import * as Distribution from "@thomasfosterau/effect-statistics/Distribution"
 *
 * Distribution.uniform(-1, 1).variance // 1 / 3
 * ```
 *
 * @category constructors
 * @since 0.2.0
 */
export const uniform = (lower = 0, upper = 1): Univariate => {
  require(Number.isFinite(lower) &&
    Number.isFinite(upper) &&
    lower < upper, "Uniform", `needs finite lower < upper, got [${lower}, ${upper}]`);
  const width = upper - lower;
  return univariate({
    tag: "Uniform",
    discrete: false,
    support: [lower, upper],
    mean: lower + width / 2,
    variance: (width * width) / 12,
    median: lower + width / 2,
    mode: Number.NaN,
    skewness: 0,
    kurtosis: -1.2,
    entropy: Math.log(width),
    sample: (source) => lower + width * source.nextDouble(),
    logDensity: () => -Math.log(width),
    cdf: (value) => (value - lower) / width,
    survival: (value) => (upper - value) / width,
    quantile: (probability) => lower + width * probability,
    inverseSurvival: (quantile) => upper - width * quantile,
  });
};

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
  const lnBeta = Special.logBeta(left, right);
  const logNormaliser = Math.log(sum - 1);
  return univariate({
    tag: "Beta",
    discrete: false,
    support: [0, 1],
    mean: left / sum,
    variance: (left * right) / (sum * sum * (sum + 1)),
    mode: betaMode(left, right),
    skewness: (2 * (right - left) * Math.sqrt(sum + 1)) / ((sum + 2) * Math.sqrt(left * right)),
    kurtosis:
      (6 * ((left - right) ** 2 * (sum + 1) - left * right * (sum + 2))) /
      (left * right * (sum + 2) * (sum + 3)),
    entropy:
      lnBeta -
      (left - 1) * Special.digamma(left) -
      (right - 1) * Special.digamma(right) +
      (sum - 2) * Special.digamma(sum),
    sample: (source) => Sampling.beta(source, left, right),
    logDensity: (value) => {
      if (value === 0) return left < 1 ? Infinity : left === 1 ? Math.log(right) : -Infinity;
      if (value === 1) return right < 1 ? Infinity : right === 1 ? Math.log(left) : -Infinity;
      return left <= 2 || right <= 2
        ? (left - 1) * Math.log(value) + (right - 1) * Math.log1p(-value) - lnBeta
        : logNormaliser + Special.logBinomialRaw(left - 1, sum - 2, value, 1 - value);
    },
    cdf: (value) => Special.betaI(left, right, value),
    survival: (value) => Special.betaIComplement(left, right, value),
    quantile: (probability) => Special.betaIInverse(left, right, probability),
    inverseSurvival: (quantile) => Special.betaIInverse(left, right, 1 - quantile, quantile),
  });
};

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

const requireLocationScale = (tag: string, location: number, scale: number): void => {
  require(Number.isFinite(location), tag, `location must be finite, got ${location}`);
  require(isPositive(scale), tag, `scale must be finite and > 0, got ${scale}`);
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

/**
 * The logistic distribution with location `μ` and scale `s`: `P(X ≤ x) =
 * 1 / (1 + e^{−(x − μ)/s})`. Sampled by inversion.
 *
 * Throws a `ParameterError` unless `location` is finite and `scale` finite
 * and positive.
 *
 * @example
 * ```ts
 * import * as Distribution from "@thomasfosterau/effect-statistics/Distribution"
 *
 * Distribution.logistic(0, 1).cdf(0) // 0.5
 * ```
 *
 * @category constructors
 * @since 0.3.0
 */
export const logistic = (location = 0, scale = 1): Univariate => {
  requireLocationScale("Logistic", location, scale);
  const callback = (value: number) => (value - location) / scale;
  const quantile = (probability: number) => location + scale * Special.logit(probability);
  return univariate({
    tag: "Logistic",
    discrete: false,
    support: [-Infinity, Infinity],
    mean: location,
    variance: (Math.PI * scale) ** 2 / 3,
    median: location,
    mode: location,
    skewness: 0,
    kurtosis: 1.2,
    entropy: Math.log(scale) + 2,
    sample: (source) => quantile(source.nextDouble()),
    logDensity: (value) => {
      const magnitude = Math.abs(callback(value));
      return -magnitude - Math.log(scale) - 2 * Math.log1p(Math.exp(-magnitude));
    },
    cdf: (value) => Special.expit(callback(value)),
    survival: (value) => Special.expit(-callback(value)),
    quantile,
    inverseSurvival: (value) => location - scale * Special.logit(value),
  });
};

/** `P(Z > t)` for the standard Cauchy and `t ≥ 0`. */
const cauchyTail = (statistic: number): number => Math.atan2(1, statistic) / Math.PI;

/**
 * The Cauchy distribution with location `x₀` and scale `γ`: Student's t
 * with one degree of freedom, whose mean and variance do not exist (`NaN`).
 * Sampled by inversion.
 *
 * Throws a `ParameterError` unless `location` is finite and `scale` finite
 * and positive.
 *
 * @example
 * ```ts
 * import * as Distribution from "@thomasfosterau/effect-statistics/Distribution"
 *
 * Distribution.cauchy(0, 1).quantile(0.75) // 1
 * ```
 *
 * @category constructors
 * @since 0.3.0
 */
export const cauchy = (location = 0, scale = 1): Univariate => {
  requireLocationScale("Cauchy", location, scale);
  const callback = (value: number) => (value - location) / scale;
  // Each tail from its own end, so neither loses digits to 1 − p.
  const quantile = (probability: number) =>
    probability < 0.5
      ? location - scale / Math.tan(Math.PI * probability)
      : location + scale / Math.tan(Math.PI * (1 - probability));
  return univariate({
    tag: "Cauchy",
    discrete: false,
    support: [-Infinity, Infinity],
    mean: Number.NaN,
    variance: Number.NaN,
    median: location,
    mode: location,
    skewness: Number.NaN,
    kurtosis: Number.NaN,
    entropy: Math.log(4 * Math.PI * scale),
    sample: (source) => quantile(source.nextDouble()),
    logDensity: (value) => -Math.log(Math.PI * scale) - Math.log1p(callback(value) ** 2),
    cdf: (value) =>
      callback(value) < 0 ? cauchyTail(-callback(value)) : 1 - cauchyTail(callback(value)),
    survival: (value) =>
      callback(value) > 0 ? cauchyTail(callback(value)) : 1 - cauchyTail(-callback(value)),
    quantile,
    inverseSurvival: (value) => 2 * location - quantile(value),
  });
};

/** The standard Laplace's tail probability beyond `statistic >= 0`. */
const laplaceTail = (statistic: number): number => 0.5 * Math.exp(-statistic);

/**
 * The Laplace (double exponential) distribution with location `μ` and scale
 * `b`: density `e^{−|x − μ|/b} / 2b`. Sampled by inversion.
 *
 * Throws a `ParameterError` unless `location` is finite and `scale` finite
 * and positive.
 *
 * @example
 * ```ts
 * import * as Distribution from "@thomasfosterau/effect-statistics/Distribution"
 *
 * Distribution.laplace(0, 1).variance // 2
 * ```
 *
 * @category constructors
 * @since 0.3.0
 */
export const laplace = (location = 0, scale = 1): Univariate => {
  requireLocationScale("Laplace", location, scale);
  const callback = (value: number) => (value - location) / scale;
  const quantile = (probability: number) =>
    probability < 0.5
      ? location + scale * Math.log(2 * probability)
      : location - scale * Math.log(2 * (1 - probability));
  return univariate({
    tag: "Laplace",
    discrete: false,
    support: [-Infinity, Infinity],
    mean: location,
    variance: 2 * scale * scale,
    median: location,
    mode: location,
    skewness: 0,
    kurtosis: 3,
    entropy: Math.log(2 * scale) + 1,
    sample: (source) => quantile(source.nextDouble()),
    logDensity: (value) => -Math.log(2 * scale) - Math.abs(callback(value)),
    cdf: (value) =>
      callback(value) < 0 ? laplaceTail(-callback(value)) : 1 - laplaceTail(callback(value)),
    survival: (value) =>
      callback(value) > 0 ? laplaceTail(callback(value)) : 1 - laplaceTail(-callback(value)),
    quantile,
    inverseSurvival: (value) => 2 * location - quantile(value),
  });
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
    return [quotient / (1 + quotient), 1 / (1 + quotient)];
  };
  return {
    tag,
    discrete: false,
    support: [0, Infinity],
    mean: second > 1 ? (scale * first) / (second - 1) : Infinity,
    variance:
      second > 2
        ? (scale * scale * first * difference) / ((second - 2) * (second - 1) ** 2)
        : Infinity,
    mode: first >= 1 ? (scale * (first - 1)) / (second + 1) : 0,
    skewness:
      second > 3
        ? ((2 * (2 * first + second - 1)) / (second - 3)) *
          Math.sqrt((second - 2) / (first * difference))
        : Number.NaN,
    kurtosis:
      second > 4
        ? (6 * (first * difference * (5 * second - 11) + (second - 1) ** 2 * (second - 2))) /
          (first * difference * (second - 3) * (second - 4))
        : Number.NaN,
    entropy:
      logScale +
      lnBeta -
      (first - 1) * Special.digamma(first) -
      (second + 1) * Special.digamma(second) +
      (first + second) * Special.digamma(first + second),
    sample: (source) =>
      (scale * Sampling.standardGamma(source, first)) / Sampling.standardGamma(source, second),
    logDensity: (value) => {
      const quotient = value / scale;
      if (quotient === 0)
        return first < 1 ? Infinity : first === 1 ? -lnBeta - logScale : -Infinity;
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

/**
 * The von Mises distribution on the circle, with mean direction `μ` and
 * concentration `κ`, as a distribution on `[μ − π, μ + π]`: density
 * `e^{κ cos(x − μ)} / 2π I₀(κ)`. Uniform at `κ = 0`. Its variance and
 * kurtosis are those of the angle on that interval, not circular ones. The
 * CDF is SciPy's (Hill's series, a normal approximation from `κ = 50`); the
 * sampler is Best and Fisher's.
 *
 * Throws a `ParameterError` unless `mean` is finite and `concentration`
 * finite and non-negative.
 *
 * @example
 * ```ts
 * import * as Distribution from "@thomasfosterau/effect-statistics/Distribution"
 *
 * // Wind direction, in radians from north.
 * Distribution.vonMises(Math.PI / 4, 2).density(Math.PI / 4)
 * ```
 *
 * @category constructors
 * @since 0.3.0
 */
export const vonMises = (mean: number, concentration: number): Univariate => {
  require(Number.isFinite(mean), "VonMises", `mean must be finite, got ${mean}`);
  require(Number.isFinite(concentration) &&
    concentration >= 0, "VonMises", `concentration must be finite and >= 0, got ${concentration}`);
  const currentConcentration = concentration;
  const i0e = Special.besselI0e(currentConcentration);
  const logNormaliser = Math.log(2 * Math.PI * i0e);
  const m2 = Families.vonMisesMoment(currentConcentration, 2);
  return univariate({
    tag: "VonMises",
    discrete: false,
    support: [mean - Math.PI, mean + Math.PI],
    mean,
    variance: m2,
    median: mean,
    mode: currentConcentration > 0 ? mean : Number.NaN,
    skewness: 0,
    kurtosis: Families.vonMisesMoment(currentConcentration, 4) / (m2 * m2) - 3,
    entropy:
      currentConcentration * (1 - Special.besselI1e(currentConcentration) / i0e) + logNormaliser,
    sample: (source) => mean + Families.vonMises(source, currentConcentration),
    logDensity: (value) => currentConcentration * (Math.cos(value - mean) - 1) - logNormaliser,
    cdf: (value) => Families.vonMisesCdf(currentConcentration, value - mean),
    survival: (value) => Families.vonMisesCdf(currentConcentration, mean - value),
  });
};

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

/**
 * The triangular distribution on `[lower, upper]` with its peak at `mode`.
 * Sampled by inversion.
 *
 * Throws a `ParameterError` unless all three are finite and
 * `lower ≤ mode ≤ upper` with `lower < upper`.
 *
 * @example
 * ```ts
 * import * as Distribution from "@thomasfosterau/effect-statistics/Distribution"
 *
 * // A three-point estimate of a project's duration, in weeks.
 * Distribution.triangular(4, 6, 12).mean // 22 / 3
 * ```
 *
 * @category constructors
 * @since 0.3.0
 */
export const triangular = (lower: number, mode: number, upper: number): Univariate => {
  require([lower, mode, upper].every(Number.isFinite) &&
    lower <= mode &&
    mode <= upper &&
    lower <
      upper, "Triangular", `needs finite lower ≤ mode ≤ upper with lower < upper, got ${lower}, ${mode}, ${upper}`);
  const width = upper - lower;
  const left = mode - lower;
  const right = upper - mode;
  const peak = left / width;
  const spread = lower ** 2 + mode ** 2 + upper ** 2 - lower * mode - lower * upper - mode * upper;
  const fromLeft = (probability: number) => lower + Math.sqrt(probability * width * left);
  const fromRight = (value: number) => upper - Math.sqrt(value * width * right);
  const quantile = (probability: number) =>
    probability < peak ? fromLeft(probability) : fromRight(1 - probability);
  return univariate({
    tag: "Triangular",
    discrete: false,
    support: [lower, upper],
    mean: (lower + mode + upper) / 3,
    variance: spread / 18,
    median: quantile(0.5),
    mode,
    skewness:
      (Math.SQRT2 *
        (lower + upper - 2 * mode) *
        (2 * lower - upper - mode) *
        (lower - 2 * upper + mode)) /
      (5 * spread ** 1.5),
    kurtosis: -0.6,
    entropy: 0.5 + Math.log(width / 2),
    sample: (source) => quantile(source.nextDouble()),
    logDensity: (value) =>
      Math.LN2 -
      Math.log(width) +
      (value < mode
        ? Math.log((value - lower) / left)
        : value > mode
          ? Math.log((upper - value) / right)
          : 0),
    cdf: (value) =>
      value < mode || (value === mode && left > 0)
        ? (value - lower) ** 2 / (width * left)
        : 1 - (upper - value) ** 2 / (width * right),
    survival: (value) =>
      value < mode || (value === mode && left > 0)
        ? 1 - (value - lower) ** 2 / (width * left)
        : (upper - value) ** 2 / (width * right),
    quantile,
    inverseSurvival: (value) => (1 - value < peak ? fromLeft(1 - value) : fromRight(value)),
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

const requireCount = (tag: string, distribution: Univariate, zeroProbability: number): void => {
  require(distribution.discrete &&
    distribution.support[0] ===
      0, tag, `needs a count distribution on 0, 1, 2, …, got ${distribution._tag}`);
  require(isProbability(
    zeroProbability,
  ), tag, `zeroProbability must be in [0, 1], got ${zeroProbability}`);
};

/**
 * A zero-inflated count distribution: zero with probability `π` (a
 * structural zero), otherwise a draw from `distribution`, which may itself
 * be zero. Zero-inflated Poisson and negative binomial are the usual cases.
 *
 * Throws a `ParameterError` unless `distribution` is discrete on
 * `0, 1, 2, …` and `zeroProbability` is in `[0, 1]`.
 *
 * @example
 * ```ts
 * import * as Distribution from "@thomasfosterau/effect-statistics/Distribution"
 *
 * const claims = Distribution.zeroInflated(Distribution.poisson(2), 0.3)
 * claims.density(0) // 0.3 + 0.7 · e⁻²
 * ```
 *
 * @category combinators
 * @since 0.3.0
 */
export const zeroInflated = (distribution: Univariate, zeroProbability: number): Univariate => {
  requireCount("ZeroInflated", distribution, zeroProbability);
  const pi = zeroProbability;
  const mu = distribution.mean;
  return univariate({
    tag: "ZeroInflated",
    discrete: true,
    support: distribution.support,
    mean: (1 - pi) * mu,
    variance: (1 - pi) * distribution.variance + pi * (1 - pi) * mu * mu,
    sample: (source) => (source.nextDouble() < pi ? 0 : distribution.sample(source)),
    logDensity: (component) =>
      component === 0
        ? Math.log(pi + (1 - pi) * distribution.density(0))
        : Math.log1p(-pi) + distribution.logDensity(component),
    cdf: (component) => pi + (1 - pi) * distribution.cdf(component),
    survival: (component) => (1 - pi) * distribution.survival(component),
  });
};

/**
 * A hurdle count distribution: zero with probability `π`, otherwise a draw
 * from `distribution` conditioned to be positive. Unlike `zeroInflated`,
 * every zero comes from the hurdle, so it can model too few zeros as well
 * as too many.
 *
 * Throws a `ParameterError` unless `distribution` is discrete on
 * `0, 1, 2, …` with some mass above zero, and `zeroProbability` is in
 * `[0, 1]`.
 *
 * @example
 * ```ts
 * import * as Distribution from "@thomasfosterau/effect-statistics/Distribution"
 *
 * const visits = Distribution.hurdle(Distribution.negativeBinomial(2, 0.4), 0.6)
 * visits.density(0) // 0.6
 * ```
 *
 * @category combinators
 * @since 0.3.0
 */
export const hurdle = (distribution: Univariate, zeroProbability: number): Univariate => {
  requireCount("Hurdle", distribution, zeroProbability);
  const positive = distribution.survival(0);
  require(positive > 0, "Hurdle", `${distribution._tag} has no mass above zero`);
  const pi = zeroProbability;
  const zero = distribution.density(0);
  const scale = (1 - pi) / positive;
  const mean = scale * distribution.mean;
  const positiveDraw = (source: Source): number => {
    // Rejection while zeros are rare, inversion of the upper tail otherwise.
    if (zero < 0.5) return Families.positive(() => distribution.sample(source));
    return Math.max(1, distribution.inverseSurvival(positive * (1 - source.nextDouble())));
  };
  return univariate({
    tag: "Hurdle",
    discrete: true,
    support: distribution.support,
    mean,
    variance: scale * (distribution.variance + distribution.mean ** 2) - mean * mean,
    sample: (source) => (source.nextDouble() < pi ? 0 : positiveDraw(source)),
    logDensity: (component) =>
      component === 0 ? Math.log(pi) : Math.log(scale) + distribution.logDensity(component),
    cdf: (component) => pi + scale * (distribution.cdf(component) - zero),
    survival: (component) => scale * distribution.survival(component),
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

/**
 * `distribution` conditioned on `lower ≤ X ≤ upper`. Draws by inversion,
 * from whichever tail holds the interval, so a truncation far into a tail
 * stays accurate. Its mean and variance are computed when it is built: by
 * the normal's closed form, by summing the mass function for a discrete
 * distribution, and by tanh–sinh quadrature of the quantile otherwise.
 *
 * Throws a `ParameterError` unless `lower < upper` (or `≤` for a discrete
 * distribution) and the interval has positive probability.
 *
 * @example
 * ```ts
 * import * as Distribution from "@thomasfosterau/effect-statistics/Distribution"
 *
 * // A swing that cannot exceed ±20 points.
 * const swing = Distribution.truncated(Distribution.normal(0, 8), -20, 20)
 * swing.cdf(20) // 1
 * ```
 *
 * @category combinators
 * @since 0.2.0
 */
export const truncated = (distribution: Univariate, lower: number, upper: number): Univariate => {
  const tag = `Truncated${distribution._tag}`;
  const currentDistribution = distribution;
  const lo = Math.max(
    currentDistribution.discrete ? Math.ceil(lower) : lower,
    currentDistribution.support[0],
  );
  const hi = Math.min(
    currentDistribution.discrete ? Math.floor(upper) : upper,
    currentDistribution.support[1],
  );
  require(currentDistribution.discrete
    ? lo <= hi
    : lo < hi, tag, `needs lower < upper within the support, got [${lower}, ${upper}]`);
  // Below `lo`: P(X < lo), and P(X > hi) above.
  const cdfBelow = currentDistribution.discrete
    ? currentDistribution.cdf(lo - 1)
    : currentDistribution.cdf(lo);
  const survivalBelow = currentDistribution.discrete
    ? currentDistribution.survival(lo - 1)
    : currentDistribution.survival(lo);
  const cdfAbove = currentDistribution.cdf(hi);
  const survivalAbove = currentDistribution.survival(hi);
  // Work from the upper tail when the interval lies above the median.
  const upperTail = cdfBelow > 0.5;
  const mass = upperTail ? survivalBelow - survivalAbove : cdfAbove - cdfBelow;
  require(mass > 0, tag, `the interval [${lower}, ${upper}] has zero probability`);
  const logMass = Math.log(mass);
  const clamp = (value: number) => Math.min(hi, Math.max(lo, value));
  const quantileAt = (value: number, oneMinusU: number) =>
    clamp(
      upperTail
        ? currentDistribution.inverseSurvival(survivalAbove + oneMinusU * mass)
        : currentDistribution.quantile(cdfBelow + value * mass),
    );
  const cdf = (value: number) =>
    upperTail
      ? (survivalBelow - currentDistribution.survival(value)) / mass
      : (currentDistribution.cdf(value) - cdfBelow) / mass;
  const survival = (value: number) =>
    upperTail
      ? (currentDistribution.survival(value) - survivalAbove) / mass
      : (cdfAbove - currentDistribution.cdf(value)) / mass;
  const moments = truncatedMoments(currentDistribution, lo, hi, quantileAt, logMass);
  return univariate({
    tag,
    discrete: currentDistribution.discrete,
    support: [lo, hi],
    mean: moments.mean,
    variance: moments.variance,
    sample: (source) => {
      const drawn = source.nextDouble();
      return quantileAt(drawn, 1 - drawn);
    },
    logDensity: (value) => currentDistribution.logDensity(value) - logMass,
    cdf,
    survival,
    quantile: (probability) => quantileAt(probability, 1 - probability),
    inverseSurvival: (quantile) => quantileAt(1 - quantile, quantile),
  });
};

interface Moments {
  readonly mean: number;
  readonly variance: number;
}

/** The standard normal density, zero at the infinities. */
const phi = (value: number): number =>
  Number.isFinite(value) ? Math.exp(-0.5 * value * value - Special.LN_SQRT_2PI) : 0;

/** `z φ(z)`, zero at the infinities. */
const zPhi = (value: number): number => (Number.isFinite(value) ? value * phi(value) : 0);

const truncatedMoments = (
  data: Univariate,
  lo: number,
  hi: number,
  quantileAt: (u: number, oneMinusU: number) => number,
  logMass: number,
): Moments => {
  if (normals.has(data)) {
    const sd = Math.sqrt(data.variance);
    if (sd === 0) return { mean: data.mean, variance: 0 };
    const lower = (lo - data.mean) / sd;
    const upper = (hi - data.mean) / sd;
    const zScore = Math.exp(logMass);
    const shift = (phi(lower) - phi(upper)) / zScore;
    return {
      mean: data.mean + sd * shift,
      variance: data.variance * (1 + (zPhi(lower) - zPhi(upper)) / zScore - shift * shift),
    };
  }
  if (data.discrete) {
    // Sum over the central range holding all but about 1e-15 of the mass.
    const from = quantileAt(1e-16, 1 - 1e-16);
    const to = quantileAt(1 - 1e-16, 1e-16);
    const weight = (component: number) => Math.exp(data.logDensity(component) - logMass);
    const mean = Search.sumOver(from, to, (component) => component * weight(component));
    const second = Search.sumOver(
      from,
      to,
      (component) => (component - mean) * (component - mean) * weight(component),
    );
    return { mean, variance: second };
  }
  const mean = Search.tanhSinh(quantileAt);
  const variance = Search.tanhSinh((left, right) => {
    const difference = quantileAt(left, right) - mean;
    return difference * difference;
  });
  return { mean, variance };
};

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

interface LocationScale {
  readonly mu: Float64Array;
  readonly factor: Linalg.Cholesky;
}

/** The Cholesky factor of a location–scale family's matrix, or a `ParameterError`. */
const choleskyOf = (
  tag: string,
  location: ArrayLike<number>,
  matrix: Linalg.Matrix,
): LocationScale => {
  const mu = Float64Array.from(location);
  const length = mu.length;
  require(length > 0, tag, "needs at least one dimension");
  require(mu.every(Number.isFinite), tag, "every entry of the mean must be finite");
  require(matrix.rows === length &&
    matrix.cols ===
      length, tag, `needs a ${length} × ${length} matrix, got ${matrix.rows} × ${matrix.cols}`);
  const factor = Linalg.cholesky(matrix);
  if (Result.isFailure(factor))
    throw new ParameterError({
      distribution: tag,
      reason: "the matrix must be symmetric positive definite",
    });
  return { mu, factor: factor.success };
};

/**
 * A location–scale draw `μ + L·z / s` for standard normal `z` and a per-draw
 * divisor `s` (1 for the normal, a scaled chi for the t).
 */
const locationScale = (
  tag: string,
  { factor, mu }: LocationScale,
  divisor: (source: Source) => number,
  logDensity: (mahalanobis: number) => number,
  mean: Float64Array,
): Multivariate => {
  const length = mu.length;
  const data = factor.lower.data;
  const scores = new Float64Array(length);
  const sampleInto = <W extends WritableArray>(source: Source, out: W): W => {
    Sampling.fillNormal(source, scores, 0, 1);
    const divisorValue = divisor(source);
    Kernel.lowerTimes(data, length, scores, out);
    globalThis.Array.from(mu, (index, row) => (out[row] = (out[row] ?? 0) / divisorValue + index));
    return out;
  };
  return {
    _tag: tag,
    dimension: length,
    mean,
    sample: (source) => sampleInto(source, new Float64Array(length)),
    sampleInto,
    logDensity: (design) =>
      design.length === length ? logDensity(mahalanobis(factor, mu, design)) : Number.NaN,
  };
};

/** The squared Mahalanobis distance `|L⁻¹(x − μ)|²`. */
const mahalanobis = (
  factor: Linalg.Cholesky,
  mu: Float64Array,
  design: ArrayLike<number>,
): number =>
  factor
    .solveLower(Float64Array.from(mu, (index, row) => (design[row] ?? Number.NaN) - index))
    .reduce((total, variance) => total + variance * variance, 0);

/**
 * The multivariate normal distribution with mean `mean` and covariance
 * `covariance`, through its Cholesky factor `L`: a draw is `mean + L·z` for
 * standard normal `z`.
 *
 * Throws a `ParameterError` unless the mean is finite and the covariance is
 * a matching symmetric positive definite matrix.
 *
 * @example
 * ```ts
 * import * as Random from "@thomasfosterau/effect-ext/Random"
 * import * as Distribution from "@thomasfosterau/effect-statistics/Distribution"
 * import * as Linalg from "@thomasfosterau/effect-statistics/Linalg"
 *
 * // Correlated two-party swings in two seats.
 * const swing = Distribution.multivariateNormal([0, 0], Linalg.fromRows([[4, 3], [3, 4]]))
 * swing.sample(Random.philox(1))
 * ```
 *
 * @category constructors
 * @since 0.2.0
 */
export const multivariateNormal = (
  mean: ArrayLike<number>,
  covariance: Linalg.Matrix,
): Multivariate => {
  const fit = choleskyOf("MultivariateNormal", mean, covariance);
  const base = -0.5 * fit.factor.logDeterminant - fit.mu.length * Special.LN_SQRT_2PI;
  return locationScale(
    "MultivariateNormal",
    fit,
    () => 1,
    (value) => base - 0.5 * value,
    fit.mu,
  );
};

/**
 * The multivariate Student-t distribution with `df` degrees of freedom,
 * location `location` and scale matrix `scale` (its covariance is
 * `scale · df / (df − 2)` for `df > 2`): a multivariate normal over the root
 * of a scaled chi-squared, so it has heavier, jointly fat tails.
 *
 * Throws a `ParameterError` unless `df` is finite and positive, the
 * location is finite and the scale is a matching symmetric positive
 * definite matrix.
 *
 * @example
 * ```ts
 * import * as Distribution from "@thomasfosterau/effect-statistics/Distribution"
 * import * as Linalg from "@thomasfosterau/effect-statistics/Linalg"
 *
 * Distribution.multivariateT(5, [0, 0], Linalg.identity(2)).mean // [0, 0]
 * ```
 *
 * @category constructors
 * @since 0.2.0
 */
export const multivariateT = (
  df: number,
  location: ArrayLike<number>,
  scale: Linalg.Matrix,
): Multivariate => {
  require(isPositive(df), "MultivariateT", `df must be finite and > 0, got ${df}`);
  const fit = choleskyOf("MultivariateT", location, scale);
  const length = fit.mu.length;
  const base =
    Special.logGamma((df + length) / 2) -
    Special.logGamma(df / 2) -
    (length / 2) * Math.log(df * Math.PI) -
    0.5 * fit.factor.logDeterminant;
  return locationScale(
    "MultivariateT",
    fit,
    (source) => Math.sqrt((2 * Sampling.standardGamma(source, df / 2)) / df),
    (mean) => base - ((df + length) / 2) * Math.log1p(mean / df),
    df > 1 ? fit.mu : fit.mu.map(() => Number.NaN),
  );
};

/**
 * A distribution over `rows × cols` matrices, such as covariance or
 * correlation matrices.
 *
 * @category models
 * @since 0.3.0
 */
export interface MatrixVariate extends Distribution<Linalg.Matrix> {
  readonly rows: number;
  readonly cols: number;
  /** The expected matrix (`NaN` entries where it is not finite). */
  readonly mean: Linalg.Matrix;
  /** The log density at `x`: `−Infinity` off the support, such as a matrix that is not positive definite. */
  readonly logDensity: (x: Linalg.Matrix) => number;
}

/** The Cholesky factor of a square symmetric positive definite parameter, or a `ParameterError`. */
const factorOf = (tag: string, name: string, matrix: Linalg.Matrix): Linalg.Cholesky => {
  require(matrix.rows === matrix.cols &&
    matrix.rows >
      0, tag, `${name} must be a non-empty square matrix, got ${matrix.rows} × ${matrix.cols}`);
  const factor = Linalg.cholesky(matrix);
  if (Result.isFailure(factor))
    throw new ParameterError({
      distribution: tag,
      reason: `${name} must be symmetric positive definite`,
    });
  return factor.success;
};

/** `tr(A⁻¹·B)` through `A`'s Cholesky factor. */
const traceSolve = (factor: Linalg.Cholesky, matrix: Linalg.Matrix): number => {
  const rows = matrix.rows;
  return Array.reduce(Array.range(0, rows - 1), 0, (sum, innerIndex) => {
    const column = Float64Array.from(
      { length: rows },
      (_, row) => matrix.data[row * rows + innerIndex] ?? Number.NaN,
    );
    return sum + (factor.solve(column)[innerIndex] ?? Number.NaN);
  });
};

/** `matrix`'s Cholesky factor when it is a `p × p` symmetric positive definite matrix. */
const supportFactor = (
  matrix: Linalg.Matrix,
  probability: number,
): Option.Option<Linalg.Cholesky> =>
  matrix.rows === probability && matrix.cols === probability
    ? Result.getSuccess(Linalg.cholesky(matrix))
    : Option.none();

const scaled = (matrix: Linalg.Matrix, by: number): Linalg.Matrix =>
  Linalg.make(
    matrix.rows,
    matrix.cols,
    matrix.data.map((datum) => datum * by),
  );

interface WishartParts {
  readonly mean: Linalg.Matrix;
  readonly draw: typeof Families.wishart;
  /** The log density at `x`, given its Cholesky factor and the shared normaliser. */
  readonly score: (x: Linalg.Matrix, fx: Linalg.Cholesky, base: number) => number;
}

/** The Wishart and inverse Wishart: shared checks, normaliser and support. */
const wishartFamily = (
  tag: string,
  df: number,
  scale: Linalg.Matrix,
  sign: 1 | -1,
  parts: (factor: Linalg.Cholesky, p: number) => WishartParts,
): MatrixVariate => {
  const factor = factorOf(tag, "scale", scale);
  const rows = scale.rows;
  require(Number.isFinite(df) &&
    df > rows - 1, tag, `df must be finite and > ${rows - 1}, got ${df}`);
  const base =
    -0.5 * sign * df * factor.logDeterminant -
    0.5 * df * rows * Math.LN2 -
    Special.logMultivariateGamma(rows, df / 2);
  const { draw, mean, score } = parts(factor, rows);
  return {
    _tag: tag,
    rows,
    cols: rows,
    mean,
    sample: (source) =>
      Linalg.make(
        rows,
        rows,
        draw(source, factor.lower.data, rows, df, new Float64Array(rows * rows)),
      ),
    logDensity: (matrix) =>
      Option.match(supportFactor(matrix, rows), {
        onNone: () => -Infinity,
        onSome: (fx) => score(matrix, fx, base),
      }),
  };
};

/**
 * The Wishart distribution with `df` degrees of freedom and scale matrix
 * `V`: the scatter matrix `Σ xᵢxᵢᵀ` of `df` draws from a zero-mean normal
 * with covariance `V`. Sampled by Bartlett's decomposition.
 *
 * Throws a `ParameterError` unless `scale` is symmetric positive definite
 * and `df > p − 1` for its size `p`.
 *
 * @example
 * ```ts
 * import * as Distribution from "@thomasfosterau/effect-statistics/Distribution"
 * import * as Linalg from "@thomasfosterau/effect-statistics/Linalg"
 *
 * Linalg.toRows(Distribution.wishart(5, Linalg.identity(2)).mean) // [[5, 0], [0, 5]]
 * ```
 *
 * @category constructors
 * @since 0.3.0
 */
export const wishart = (df: number, scale: Linalg.Matrix): MatrixVariate =>
  wishartFamily("Wishart", df, scale, 1, (factor, probability) => ({
    mean: scaled(scale, df),
    draw: Families.wishart,
    score: (matrix, fx, base) =>
      base + 0.5 * (df - probability - 1) * fx.logDeterminant - 0.5 * traceSolve(factor, matrix),
  }));

/**
 * The inverse Wishart distribution with `df` degrees of freedom and scale
 * matrix `Ψ`: the inverse of a Wishart draw with scale `Ψ⁻¹`, and the
 * conjugate prior of a normal covariance. Its mean is `Ψ / (df − p − 1)`.
 *
 * Throws a `ParameterError` unless `scale` is symmetric positive definite
 * and `df > p − 1` for its size `p`.
 *
 * @example
 * ```ts
 * import * as Distribution from "@thomasfosterau/effect-statistics/Distribution"
 * import * as Linalg from "@thomasfosterau/effect-statistics/Linalg"
 *
 * Linalg.toRows(Distribution.inverseWishart(5, Linalg.identity(2)).mean) // [[0.5, 0], [0, 0.5]]
 * ```
 *
 * @category constructors
 * @since 0.3.0
 */
export const inverseWishart = (df: number, scale: Linalg.Matrix): MatrixVariate =>
  wishartFamily("InverseWishart", df, scale, -1, (_, probability) => ({
    mean: scaled(scale, df > probability + 1 ? 1 / (df - probability - 1) : Number.NaN),
    draw: Families.inverseWishart,
    score: (_x, fx, base) =>
      base - 0.5 * (df + probability + 1) * fx.logDeterminant - 0.5 * traceSolve(fx, scale),
  }));

/** `ln c_d(η)`, the LKJ normaliser (Lewandowski, Kurowicka and Joe 2009). */
const lkjLogNormaliser = (dimensions: number, eta: number): number =>
  Array.reduce(Array.range(1, Math.max(1, dimensions - 1)), 0, (sum, component) => {
    if (component > dimensions - 1) return sum;
    const bound = eta + (dimensions - component - 1) / 2;
    return (
      sum +
      (2 * eta - 2 + dimensions - component) * (dimensions - component) * Math.LN2 +
      (dimensions - component) * Special.logBeta(bound, bound)
    );
  });

/**
 * The LKJ distribution over `d × d` correlation matrices, with density
 * proportional to `det(R)^{η − 1}`: uniform over correlation matrices at
 * `η = 1`, concentrated towards the identity as `η` grows. Each
 * off-diagonal correlation is marginally a beta(`η − 1 + d/2`) on `[−1, 1]`.
 * Sampled through canonical partial correlations, as Stan's
 * `lkj_corr_cholesky_rng`.
 *
 * Throws a `ParameterError` unless `dimension` is a positive safe integer
 * and `eta` finite and positive.
 *
 * @example
 * ```ts
 * import * as Random from "@thomasfosterau/effect-ext/Random"
 * import * as Distribution from "@thomasfosterau/effect-statistics/Distribution"
 *
 * // A weakly informative prior on how seats' swings correlate.
 * const prior = Distribution.lkj(4, 2)
 * prior.sample(Random.philox(1)).data // 16 entries, ones on the diagonal
 * ```
 *
 * @category constructors
 * @since 0.3.0
 */
export const lkj = (dimension: number, eta: number): MatrixVariate => {
  require(Number.isSafeInteger(dimension) &&
    dimension > 0, "Lkj", `dimension must be a positive safe integer, got ${dimension}`);
  require(isPositive(eta), "Lkj", `eta must be finite and > 0, got ${eta}`);
  const currentDimension = dimension;
  const logNormaliser = currentDimension === 1 ? 0 : lkjLogNormaliser(currentDimension, eta);
  const isCorrelation = (matrix: Linalg.Matrix) =>
    Array.every(
      Array.range(0, currentDimension - 1),
      (row) => Math.abs((matrix.data[row * currentDimension + row] ?? 0) - 1) <= 1e-12,
    );
  return {
    _tag: "Lkj",
    rows: currentDimension,
    cols: currentDimension,
    mean: Linalg.identity(currentDimension),
    sample: (source) =>
      Linalg.make(
        currentDimension,
        currentDimension,
        Families.lkj(
          (amount) => Sampling.beta(source, amount, amount),
          currentDimension,
          eta,
          new Float64Array(currentDimension * currentDimension),
        ),
      ),
    logDensity: (matrix) =>
      Option.match(supportFactor(matrix, currentDimension), {
        onNone: () => -Infinity,
        onSome: (fx) =>
          isCorrelation(matrix) ? (eta - 1) * fx.logDeterminant - logNormaliser : -Infinity,
      }),
  };
};

/**
 * The matrix normal distribution with mean `M` (`n × p`), row covariance
 * `U` (`n × n`) and column covariance `V` (`p × p`): `vec(X)` is normal
 * with covariance `V ⊗ U`. Sampled as `M + A·Z·Bᵀ` for the Cholesky factors
 * `A` and `B` and a matrix `Z` of standard normals.
 *
 * Throws a `ParameterError` unless `mean` is finite and the covariances are
 * symmetric positive definite matrices of matching sizes.
 *
 * @example
 * ```ts
 * import * as Random from "@thomasfosterau/effect-ext/Random"
 * import * as Distribution from "@thomasfosterau/effect-statistics/Distribution"
 * import * as Linalg from "@thomasfosterau/effect-statistics/Linalg"
 *
 * const effects = Distribution.matrixNormal(Linalg.make(3, 2), Linalg.identity(3), Linalg.identity(2))
 * effects.sample(Random.philox(1)).rows // 3
 * ```
 *
 * @category constructors
 * @since 0.3.0
 */
export const matrixNormal = (
  mean: Linalg.Matrix,
  rowCovariance: Linalg.Matrix,
  columnCovariance: Linalg.Matrix,
): MatrixVariate => {
  const tag = "MatrixNormal";
  const firstCholesky = factorOf(tag, "rowCovariance", rowCovariance);
  const secondCholesky = factorOf(tag, "columnCovariance", columnCovariance);
  const rows = mean.rows;
  const cols = mean.cols;
  require(mean.data.every(Number.isFinite), tag, "every entry of the mean must be finite");
  require(rowCovariance.rows === rows &&
    columnCovariance.rows ===
      cols, tag, `needs ${rows} × ${rows} and ${cols} × ${cols} covariances for a ${rows} × ${cols} mean`);
  const base =
    -rows * cols * Special.LN_SQRT_2PI -
    0.5 * cols * firstCholesky.logDeterminant -
    0.5 * rows * secondCholesky.logDeterminant;
  const columnFactorT = Linalg.transpose(secondCholesky.lower);
  return {
    _tag: tag,
    rows,
    cols,
    mean,
    sample: (source) => {
      const linalg = Linalg.make(rows, cols);
      Sampling.fillNormal(source, linalg.data, 0, 1);
      const draw = Linalg.multiply(Linalg.multiply(firstCholesky.lower, linalg), columnFactorT);
      return Linalg.make(
        rows,
        cols,
        draw.data.map((datum, index) => datum + (mean.data[index] ?? 0)),
      );
    },
    logDensity: (matrix) => {
      if (matrix.rows !== rows || matrix.cols !== cols) return -Infinity;
      // Whiten the columns by U, then the rows by V: the sum of squares is tr(V⁻¹DᵀU⁻¹D).
      const centred = matrix.data.map((value, index) => value - (mean.data[index] ?? 0));
      const columns = Array.map(Array.range(0, cols - 1), (column) =>
        firstCholesky.solveLower(
          Float64Array.from(
            { length: rows },
            (_, row) => centred[row * cols + column] ?? Number.NaN,
          ),
        ),
      );
      const squares = Array.reduce(Array.range(0, rows - 1), 0, (sum, index) => {
        const row = secondCholesky.solveLower(
          Float64Array.from(columns, (column) => column[index] ?? Number.NaN),
        );
        return sum + row.reduce((total, correlation) => total + correlation * correlation, 0);
      });
      return base - 0.5 * squares;
    },
  };
};

/**
 * A `Source` drawing from Effect's `Random` service.
 *
 * @example
 * ```ts
 * import { Effect, Random } from "effect"
 * import * as Distribution from "@thomasfosterau/effect-statistics/Distribution"
 *
 * const program = Effect.map(Effect.service(Random.Random), (random) =>
 *   Distribution.poisson(3).fill(Distribution.fromRandom(random), new Int32Array(10)),
 * )
 * Effect.runSync(program.pipe(Random.withSeed(1)))
 * ```
 *
 * @category interop
 * @since 0.1.0
 */
export const fromRandom = (random: Random.Random): Source => ({
  nextDouble: () => random.nextDoubleUnsafe(),
});

const withSource = <A>(transform: (source: Source) => A): Effect.Effect<A> =>
  Effect.map(Effect.service(Random.Random), (random) => transform(fromRandom(random)));

/**
 * One draw, as an `Effect` drawing from Effect's `Random` service: seed it
 * with `Random.withSeed`, or effect-ext's `Random.withGenerator`.
 *
 * @example
 * ```ts
 * import { Effect, Random } from "effect"
 * import * as Distribution from "@thomasfosterau/effect-statistics/Distribution"
 *
 * const shock = Distribution.sample(Distribution.normal(0, 0.02))
 * Effect.runSync(shock.pipe(Random.withSeed("2026")))
 * ```
 *
 * @category effects
 * @since 0.1.0
 */
export const sample = <A>(distribution: Distribution<A>): Effect.Effect<A> =>
  withSource(distribution.sample);

/**
 * `count` independent draws into a new `Float64Array`, as an `Effect` drawing
 * from Effect's `Random` service.
 *
 * Dies with a `ParameterError` unless `count` is a non-negative safe integer.
 *
 * @example
 * ```ts
 * import { Effect, Random } from "effect"
 * import * as Distribution from "@thomasfosterau/effect-statistics/Distribution"
 *
 * const turnout = Distribution.samples(Distribution.beta(30, 12), 151)
 * Effect.runSync(turnout.pipe(Random.withSeed(7)))
 * ```
 *
 * @category effects
 * @since 0.1.0
 */
export const samples = (distribution: Univariate, count: number): Effect.Effect<Float64Array> =>
  Number.isSafeInteger(count) && count >= 0
    ? withSource((source) => distribution.fill(source, new Float64Array(count)))
    : Effect.die(
        new ParameterError({
          distribution: distribution._tag,
          reason: `sample count must be a non-negative safe integer, got ${count}`,
        }),
      );
