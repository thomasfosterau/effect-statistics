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
 * import * as Distribution from "@thomasfosterau/effect-statistics/Distribution"
 *
 * const height = Distribution.normal(170, 10)
 * height.cdf(180) // 0.841…
 * height.quantile(0.975) // 189.6…
 *
 * // Any `{ nextDouble(): number }` is a source, such as effect-ext's generators.
 * const source = { nextDouble: Math.random }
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

const isPositive = (x: number) => Number.isFinite(x) && x > 0;
const isProbability = (p: number) => p >= 0 && p <= 1;
const isCount = (n: number) => Number.isSafeInteger(n) && n >= 0;

/** `NaN` unless `p` is a probability. */
const guard =
  (f: (p: number) => number) =>
  (p: number): number =>
    isProbability(p) ? f(p) : Number.NaN;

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
  const survival = spec.survival ?? ((x: number) => 1 - spec.cdf(x));
  const sd = Math.sqrt(spec.variance);
  // A discrete search starts at the normal approximation's guess.
  const guess = (p: number) =>
    Number.isFinite(spec.mean) && Number.isFinite(sd)
      ? spec.mean + sd * Special.normalQuantile(p)
      : lower;
  const discreteSearch = (holds: (k: number) => boolean, p: number) =>
    Search.smallestInteger(holds, guess(p), lower, upper);
  const fuzz = 1 - 64 * Number.EPSILON;
  const quantile =
    spec.quantile ??
    (spec.discrete
      ? (p: number) =>
          p === 0 ? lower : p === 1 ? upper : discreteSearch((k) => spec.cdf(k) >= p * fuzz, p)
      : (p: number) =>
          p === 0 ? lower : p === 1 ? upper : Search.crossing(spec.cdf, p, lower, upper));
  const inverseSurvival =
    spec.inverseSurvival ??
    (spec.discrete
      ? (q: number) =>
          q === 1 ? lower : q === 0 ? upper : discreteSearch((k) => survival(k) <= q / fuzz, 1 - q)
      : (q: number) => quantile(1 - q));
  const logDensity = spec.discrete
    ? (x: number) =>
        Number.isInteger(x) && x >= lower && x <= upper ? spec.logDensity(x) : -Infinity
    : (x: number) => (x >= lower && x <= upper ? spec.logDensity(x) : -Infinity);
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
    logDensity: (x) => (Number.isNaN(x) ? Number.NaN : logDensity(x)),
    density: (x) => (Number.isNaN(x) ? Number.NaN : Math.exp(logDensity(x))),
    cdf: (x) =>
      Number.isNaN(x)
        ? Number.NaN
        : x < lower
          ? 0
          : x >= upper
            ? 1
            : spec.cdf(spec.discrete ? Math.floor(x) : x),
    survival: (x) =>
      Number.isNaN(x)
        ? Number.NaN
        : x < lower
          ? 1
          : x >= upper
            ? 0
            : survival(spec.discrete ? Math.floor(x) : x),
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
 * import * as Distribution from "@thomasfosterau/effect-statistics/Distribution"
 *
 * Distribution.normal().sample({ nextDouble: Math.random }) // standard normal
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
  const d = univariate({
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
    logDensity: (x) => {
      const z = (x - mean) / sd;
      return -0.5 * z * z - logSd - Special.LN_SQRT_2PI;
    },
    cdf: (x) => Special.normalCdf((x - mean) / sd),
    survival: (x) => Special.normalCdf((mean - x) / sd),
    quantile: (p) => mean + sd * Special.normalQuantile(p),
    inverseSurvival: (q) => mean + sd * Special.normalQuantileUpper(q),
  });
  normals.add(d);
  return d;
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
    logDensity: (x) => (x === 0 ? -Infinity : base.logDensity(Math.log(x)) - Math.log(x)),
    cdf: (x) => (x === 0 ? 0 : base.cdf(Math.log(x))),
    survival: (x) => (x === 0 ? 1 : base.survival(Math.log(x))),
    quantile: (p) => Math.exp(base.quantile(p)),
    inverseSurvival: (q) => Math.exp(base.inverseSurvival(q)),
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
    cdf: (x) => (x - lower) / width,
    survival: (x) => (upper - x) / width,
    quantile: (p) => lower + width * p,
    inverseSurvival: (q) => upper - width * q,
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
    logDensity: (x) => logRate - rate * x,
    cdf: (x) => -Math.expm1(-rate * x),
    survival: (x) => Math.exp(-rate * x),
    quantile: (p) => -Math.log1p(-p) / rate,
    inverseSurvival: (q) => -Math.log(q) / rate,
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
const logStandardGamma = (shape: number, y: number): number => {
  if (y === 0) return shape < 1 ? Infinity : shape === 1 ? 0 : -Infinity;
  // A Poisson mass with the roles swapped.
  return shape < 1
    ? Special.logPoissonRaw(shape, y) + Math.log(shape / y)
    : Special.logPoissonRaw(shape - 1, y);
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
    logDensity: (x) => logStandardGamma(shape, x / scale) - logScale,
    cdf: (x) => Special.gammaP(shape, x / scale),
    survival: (x) => Special.gammaQ(shape, x / scale),
    quantile: (p) => scale * Special.gammaPInverse(shape, p),
    inverseSurvival: (q) => scale * Special.gammaPInverse(shape, 1 - q, q),
  };
};

/** The beta's mode: `NaN` where it is not unique (a = b = 1, or both below 1). */
const betaMode = (a: number, b: number): number => {
  if (a > 1 && b > 1) return (a - 1) / (a + b - 2);
  const left = a <= 1 && b >= 1;
  const right = a >= 1 && b <= 1;
  return left === right ? Number.NaN : left ? 0 : 1;
};

/**
 * The beta distribution on `[0, 1]` with shapes `a` and `b`. Jöhnk's method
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
export const beta = (a: number, b: number): Univariate => {
  require(isPositive(a), "Beta", `a must be finite and > 0, got ${a}`);
  require(isPositive(b), "Beta", `b must be finite and > 0, got ${b}`);
  const s = a + b;
  const lnBeta = Special.logBeta(a, b);
  const logNormaliser = Math.log(s - 1);
  return univariate({
    tag: "Beta",
    discrete: false,
    support: [0, 1],
    mean: a / s,
    variance: (a * b) / (s * s * (s + 1)),
    mode: betaMode(a, b),
    skewness: (2 * (b - a) * Math.sqrt(s + 1)) / ((s + 2) * Math.sqrt(a * b)),
    kurtosis: (6 * ((a - b) ** 2 * (s + 1) - a * b * (s + 2))) / (a * b * (s + 2) * (s + 3)),
    entropy:
      lnBeta -
      (a - 1) * Special.digamma(a) -
      (b - 1) * Special.digamma(b) +
      (s - 2) * Special.digamma(s),
    sample: (source) => Sampling.beta(source, a, b),
    logDensity: (x) => {
      if (x === 0) return a < 1 ? Infinity : a === 1 ? Math.log(b) : -Infinity;
      if (x === 1) return b < 1 ? Infinity : b === 1 ? Math.log(a) : -Infinity;
      return a <= 2 || b <= 2
        ? (a - 1) * Math.log(x) + (b - 1) * Math.log1p(-x) - lnBeta
        : logNormaliser + Special.logBinomialRaw(a - 1, s - 2, x, 1 - x);
    },
    cdf: (x) => Special.betaI(a, b, x),
    survival: (x) => Special.betaIComplement(a, b, x),
    quantile: (p) => Special.betaIInverse(a, b, p),
    inverseSurvival: (q) => Special.betaIInverse(a, b, 1 - q, q),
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
  // ln Γ((ν + 1) / 2) − ln Γ(ν / 2), by Stirling's series when ν is large.
  const logGammaRatio =
    half >= 15
      ? half * Special.log1pmx(0.5 / half) +
        0.5 * Math.log(half) +
        Special.stirlerr(half + 0.5) -
        Special.stirlerr(half)
      : Special.logGamma(half + 0.5) - Special.logGamma(half);
  const logNormaliser = logGammaRatio - 0.5 * Math.log(df * Math.PI) - Math.log(scale);
  /** `P(T > t)` for the standard t, `t ≥ 0`. */
  const upperTail = (t: number): number => {
    const t2 = t * t;
    return t2 < df
      ? 0.5 * Special.betaIComplement(0.5, half, t2 / (df + t2), df / (df + t2))
      : 0.5 * Special.betaI(half, 0.5, df / (df + t2), t2 / (df + t2));
  };
  const standardLogNormaliser = logGammaRatio - 0.5 * Math.log(df * Math.PI);
  /** The standard `t > 0` with `P(T > t) = r` by inverting the incomplete beta function. */
  const upperQuantileByBeta = (r: number): number => {
    if (r > 0.25) {
      const y = Special.betaIInverse(0.5, half, 1 - 2 * r, 2 * r);
      return Math.sqrt((df * y) / (1 - y));
    }
    const x = Special.betaIInverse(half, 0.5, 2 * r, 1 - 2 * r);
    return Math.sqrt((df * (1 - x)) / x);
  };
  /** The standard `t > 0` with `P(T > t) = r`, for `r ≤ ½`. */
  const upperQuantile = (r: number): number => {
    if (r === 0.5) return 0;
    if (r === 0) return Infinity;
    const closed = Special.studentTUpperQuantileClosed(df, r);
    const t =
      Number.isNaN(closed) && df >= 3
        ? Special.studentTUpperQuantile(df, r, standardLogNormaliser, upperTail)
        : closed;
    return t >= 0 ? t : upperQuantileByBeta(r);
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
    logDensity: (x) => {
      const z = (x - location) / scale;
      return logNormaliser - ((df + 1) / 2) * Math.log1p((z * z) / df);
    },
    cdf: (x) => {
      const z = (x - location) / scale;
      return z < 0 ? upperTail(-z) : 1 - upperTail(z);
    },
    survival: (x) => {
      const z = (x - location) / scale;
      return z > 0 ? upperTail(z) : 1 - upperTail(-z);
    },
    quantile: (p) => location + scale * (p < 0.5 ? -upperQuantile(p) : upperQuantile(1 - p)),
    inverseSurvival: (q) => location + scale * (q < 0.5 ? upperQuantile(q) : -upperQuantile(1 - q)),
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
    logDensity: (x) => logNormaliser - (shape + 1) * Math.log(x),
    cdf: (x) => -Math.expm1(shape * Math.log(scale / x)),
    survival: (x) => (scale / x) ** shape,
    quantile: (p) => scale * Math.exp(-Math.log1p(-p) / shape),
    inverseSurvival: (q) => scale * q ** (-1 / shape),
  });
};

/**
 * The binomial distribution: successes in `n` trials of probability `p`.
 * Sampled by inversion when `n · min(p, 1 − p) < 30`, else by
 * Kachitvichyanukul and Schmeiser's BTPE (as NumPy and R do): exact, and
 * constant time per draw whatever `n`. The mass function
 * uses Loader's saddle-point form, accurate for any `n`.
 *
 * Throws a `ParameterError` unless `n` is a non-negative safe integer and `p`
 * is in `[0, 1]`.
 *
 * @example
 * ```ts
 * import * as Distribution from "@thomasfosterau/effect-statistics/Distribution"
 *
 * const votes = Distribution.binomial(10_000, 0.52)
 * votes.sample({ nextDouble: Math.random }) // about 5200
 * votes.cdf(5_000) // P(at most 5,000)
 * ```
 *
 * @category constructors
 * @since 0.1.0
 */
export const binomial = (n: number, p: number): Univariate => {
  require(isCount(n), "Binomial", `n must be a non-negative safe integer, got ${n}`);
  require(isProbability(p), "Binomial", `p must be in [0, 1], got ${p}`);
  const draw = Sampling.binomialSampler(n, p);
  return univariate({
    tag: "Binomial",
    discrete: true,
    support: [0, n],
    mean: n * p,
    variance: n * p * (1 - p),
    skewness: (1 - 2 * p) / Math.sqrt(n * p * (1 - p)),
    kurtosis: (1 - 6 * p * (1 - p)) / (n * p * (1 - p)),
    sample: draw,
    logDensity: (k) => Special.logBinomialRaw(k, n, p, 1 - p),
    cdf: (k) => Special.betaI(n - k, k + 1, 1 - p, p),
    survival: (k) => Special.betaI(k + 1, n - k, p, 1 - p),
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
 * import * as Distribution from "@thomasfosterau/effect-statistics/Distribution"
 *
 * Distribution.poisson(4).fill({ nextDouble: Math.random }, new Int32Array(100))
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
    logDensity: (k) => Special.logPoissonRaw(k, lambda),
    cdf: (k) => Special.gammaQ(k + 1, lambda),
    survival: (k) => Special.gammaP(k + 1, lambda),
  });
};

/**
 * The negative binomial distribution: failures before the `r`th success in
 * trials of probability `p` (SciPy's `nbinom`). `r` may be any positive real,
 * making it the gamma–Poisson mixture it is sampled as: an over-dispersed
 * count.
 *
 * Throws a `ParameterError` unless `r` is finite and positive and `p` is in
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
export const negativeBinomial = (r: number, p: number): Univariate => {
  require(isPositive(r), "NegativeBinomial", `r must be finite and > 0, got ${r}`);
  require(p > 0 && p <= 1, "NegativeBinomial", `p must be in (0, 1], got ${p}`);
  const q = 1 - p;
  return univariate({
    tag: "NegativeBinomial",
    discrete: true,
    support: [0, p === 1 ? 0 : Infinity],
    mean: (r * q) / p,
    variance: (r * q) / (p * p),
    skewness: (2 - p) / Math.sqrt(r * q),
    kurtosis: 6 / r + (p * p) / (r * q),
    sample: (source) =>
      p === 1 ? 0 : Sampling.poisson(source, Sampling.standardGamma(source, r) * (q / p)),
    // As R's dnbinom: r / (r + k) times a binomial mass.
    logDensity: (k) =>
      k === 0 ? r * Math.log(p) : Math.log(r / (r + k)) + Special.logBinomialRaw(r, r + k, p, q),
    cdf: (k) => Special.betaI(r, k + 1, p, q),
    survival: (k) => Special.betaI(k + 1, r, q, p),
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
  const p = population === 0 ? 0 : draws / population;
  // As R's dhyper: a ratio of binomial masses with p = draws / population.
  const logMass = (k: number) =>
    Special.logBinomialRaw(k, successes, p, 1 - p) +
    Special.logBinomialRaw(draws - k, failures, p, 1 - p) -
    Special.logBinomialRaw(draws, population, p, 1 - p);
  const mode = Math.min(
    hi,
    Math.max(lo, Math.floor(((draws + 1) * (successes + 1)) / (population + 2))),
  );
  const lowerSum = (k: number) => Search.massBetween(logMass, lo, k);
  const upperSum = (k: number) => Search.massBetween(logMass, k + 1, hi);
  const cdf = (k: number) => (k - lo <= hi - k ? lowerSum(k) : 1 - upperSum(k));
  const survival = (k: number) => (k - lo <= hi - k ? 1 - lowerSum(k) : upperSum(k));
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
  const n = population;
  return univariate({
    tag: "Hypergeometric",
    discrete: true,
    support: [lo, hi],
    mean: n === 0 ? 0 : (draws * successes) / n,
    variance: n <= 1 ? 0 : (draws * successes * failures * (n - draws)) / (n * n * (n - 1)),
    sample: (source) => Discrete.hypergeometric(source, table),
    logDensity: logMass,
    cdf,
    survival,
  });
};

const EULER = 0.5772156649015329;
const APERY = 1.2020569031595942;

/** `ln(1 + ξw) / ξ`, which is `w` at `ξ = 0`. */
const log1pOver = (xi: number, w: number): number => (xi === 0 ? w : Math.log1p(xi * w) / xi);

/** `(e^{ξv} − 1) / ξ`, which is `v` at `ξ = 0`. */
const expm1Over = (xi: number, v: number): number => (xi === 0 ? v : Math.expm1(xi * v) / xi);

/** `Γ(1 + k·t)` for `k = 1 … 4`: the raw moments of the Weibull and GEV. */
const gammaPowers = (t: number) => [1, 2, 3, 4].map((k) => Math.exp(Special.logGamma(1 + k * t)));

/** Skewness and excess kurtosis from the first four raw moments `m`. */
const standardised = ([m1 = 0, m2 = 0, m3 = 0, m4 = 0]: ReadonlyArray<number>) => {
  const v = m2 - m1 * m1;
  return {
    skewness: (m3 - 3 * m1 * m2 + 2 * m1 ** 3) / v ** 1.5,
    kurtosis: (m4 - 4 * m1 * m3 + 6 * m1 * m1 * m2 - 3 * m1 ** 4) / (v * v) - 3,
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
  const g = gammaPowers(1 / shape);
  const [g1 = 0, g2 = 0] = g;
  const power = (x: number) => (x / scale) ** shape;
  return univariate({
    tag: "Weibull",
    discrete: false,
    support: [0, Infinity],
    mean: scale * g1,
    variance: scale * scale * (g2 - g1 * g1),
    median: scale * Math.LN2 ** (1 / shape),
    mode: shape > 1 ? scale * ((shape - 1) / shape) ** (1 / shape) : 0,
    ...standardised(g),
    entropy: EULER * (1 - 1 / shape) + Math.log(scale / shape) + 1,
    sample: (source) => scale * (-Math.log(1 - source.nextDouble())) ** (1 / shape),
    logDensity: (x) =>
      x === 0
        ? shape < 1
          ? Infinity
          : shape === 1
            ? -Math.log(scale)
            : -Infinity
        : Math.log(shape / scale) + (shape - 1) * Math.log(x / scale) - power(x),
    cdf: (x) => -Math.expm1(-power(x)),
    survival: (x) => Math.exp(-power(x)),
    quantile: (p) => scale * (-Math.log1p(-p)) ** (1 / shape),
    inverseSurvival: (q) => scale * (-Math.log(q)) ** (1 / shape),
  });
};

const requireLocationScale = (tag: string, location: number, scale: number): void => {
  require(Number.isFinite(location), tag, `location must be finite, got ${location}`);
  require(isPositive(scale), tag, `scale must be finite and > 0, got ${scale}`);
};

const gumbelSpec = (tag: string, location: number, scale: number): Spec => {
  const z = (x: number) => (x - location) / scale;
  const quantile = (p: number) => location - scale * Math.log(-Math.log(p));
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
    logDensity: (x) => -Math.log(scale) - z(x) - Math.exp(-z(x)),
    cdf: (x) => Math.exp(-Math.exp(-z(x))),
    survival: (x) => -Math.expm1(-Math.exp(-z(x))),
    quantile,
    inverseSurvival: (q) => location - scale * Math.log(-Math.log1p(-q)),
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

/** The GEV's log density, handling the end of its support. */
const gevLogDensity = (shape: number, scale: number, t: number): number => {
  if (t <= 0) return shape > -1 ? -Infinity : shape === -1 ? -Math.log(scale) : Infinity;
  const w = Math.log(t) / shape;
  return -Math.log(scale) - (1 + shape) * w - Math.exp(-w);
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
  const t = (x: number) => 1 + (shape * (x - location)) / scale;
  // −ln P(X ≤ x) = (1 + ξz)^{−1/ξ}.
  const minusLogCdf = (x: number) =>
    t(x) <= 0 ? (shape > 0 ? Infinity : 0) : t(x) ** (-1 / shape);
  const level = (minusLogP: number) => location + scale * expm1Over(shape, -Math.log(minusLogP));
  const g = gammaPowers(-shape);
  const [g1 = 0, g2 = 0] = g;
  const moments = standardised(g);
  const bound = location - scale / shape;
  return univariate({
    tag,
    discrete: false,
    support: shape > 0 ? [bound, Infinity] : [-Infinity, bound],
    mean:
      shape < 1 ? location + (scale * Math.expm1(Special.logGamma(1 - shape))) / shape : Infinity,
    variance: shape < 0.5 ? (scale / shape) ** 2 * (g2 - g1 * g1) : Infinity,
    median: level(Math.LN2),
    mode: location + scale * expm1Over(shape, -Math.log1p(shape)),
    // X is μ + (σ/ξ)(W − 1) for W = T^{−ξ}, T exponential, whose raw moments are Γ(1 − kξ).
    skewness: shape < 1 / 3 ? Math.sign(shape) * moments.skewness : Number.NaN,
    kurtosis: shape < 0.25 ? moments.kurtosis : Number.NaN,
    entropy: Math.log(scale) + EULER * (1 + shape) + 1,
    sample: (source) => level(-Math.log(1 - source.nextDouble())),
    logDensity: (x) => gevLogDensity(shape, scale, t(x)),
    cdf: (x) => Math.exp(-minusLogCdf(x)),
    survival: (x) => -Math.expm1(-minusLogCdf(x)),
    quantile: (p) => level(-Math.log(p)),
    inverseSurvival: (q) => level(-Math.log1p(-q)),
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
  const w = (x: number) => log1pOver(shape, (x - location) / scale);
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
    logDensity: (x) => {
      const v = w(x);
      if (Number.isFinite(v)) return -Math.log(scale) - (1 + shape) * v;
      return shape > -1 ? -Infinity : shape === -1 ? -Math.log(scale) : Infinity;
    },
    cdf: (x) => -Math.expm1(-w(x)),
    survival: (x) => Math.exp(-w(x)),
    quantile: (p) => level(-Math.log1p(-p)),
    inverseSurvival: (q) => level(-Math.log(q)),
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
  const z = (x: number) => (x - location) / scale;
  const quantile = (p: number) => location + scale * Special.logit(p);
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
    logDensity: (x) => {
      const a = Math.abs(z(x));
      return -a - Math.log(scale) - 2 * Math.log1p(Math.exp(-a));
    },
    cdf: (x) => Special.expit(z(x)),
    survival: (x) => Special.expit(-z(x)),
    quantile,
    inverseSurvival: (q) => location - scale * Special.logit(q),
  });
};

/** `P(Z > t)` for the standard Cauchy and `t ≥ 0`. */
const cauchyTail = (t: number): number => Math.atan2(1, t) / Math.PI;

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
  const z = (x: number) => (x - location) / scale;
  // Each tail from its own end, so neither loses digits to 1 − p.
  const quantile = (p: number) =>
    p < 0.5
      ? location - scale / Math.tan(Math.PI * p)
      : location + scale / Math.tan(Math.PI * (1 - p));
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
    logDensity: (x) => -Math.log(Math.PI * scale) - Math.log1p(z(x) ** 2),
    cdf: (x) => (z(x) < 0 ? cauchyTail(-z(x)) : 1 - cauchyTail(z(x))),
    survival: (x) => (z(x) > 0 ? cauchyTail(z(x)) : 1 - cauchyTail(-z(x))),
    quantile,
    inverseSurvival: (q) => 2 * location - quantile(q),
  });
};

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
  const z = (x: number) => (x - location) / scale;
  const lower = (t: number) => 0.5 * Math.exp(-t);
  const quantile = (p: number) =>
    p < 0.5 ? location + scale * Math.log(2 * p) : location - scale * Math.log(2 * (1 - p));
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
    logDensity: (x) => -Math.log(2 * scale) - Math.abs(z(x)),
    cdf: (x) => (z(x) < 0 ? lower(-z(x)) : 1 - lower(z(x))),
    survival: (x) => (z(x) > 0 ? lower(z(x)) : 1 - lower(-z(x))),
    quantile,
    inverseSurvival: (q) => 2 * location - quantile(q),
  });
};

/**
 * The chi-squared distribution with `k` degrees of freedom: a gamma with
 * shape `k/2` and scale 2.
 *
 * Throws a `ParameterError` unless `k` is finite and positive.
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
export const chiSquared = (k: number): Univariate => {
  require(isPositive(k), "ChiSquared", `degrees of freedom must be finite and > 0, got ${k}`);
  return univariate(gammaSpec("ChiSquared", k / 2, 2));
};

/**
 * The chi distribution with `k` degrees of freedom: the length of a vector
 * of `k` standard normals (Rayleigh at `k = 2`, Maxwell at `k = 3`).
 *
 * Throws a `ParameterError` unless `k` is finite and positive.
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
export const chi = (k: number): Univariate => {
  require(isPositive(k), "Chi", `degrees of freedom must be finite and > 0, got ${k}`);
  const half = k / 2;
  const mean = Math.SQRT2 * Math.exp(Special.logGamma((k + 1) / 2) - Special.logGamma(half));
  const variance = k - mean * mean;
  const sd = Math.sqrt(variance);
  const skewness = (mean * (1 - 2 * variance)) / sd ** 3;
  const base = (1 - half) * Math.LN2 - Special.logGamma(half);
  return univariate({
    tag: "Chi",
    discrete: false,
    support: [0, Infinity],
    mean,
    variance,
    mode: k >= 1 ? Math.sqrt(k - 1) : 0,
    skewness,
    kurtosis: (2 * (1 - mean * sd * skewness - variance)) / variance,
    entropy: Special.logGamma(half) + 0.5 * (k - Math.LN2 - (k - 1) * Special.digamma(half)),
    sample: (source) => Math.sqrt(2 * Sampling.standardGamma(source, half)),
    logDensity: (x) =>
      x === 0
        ? k < 1
          ? Infinity
          : k === 1
            ? base
            : -Infinity
        : base + (k - 1) * Math.log(x) - (x * x) / 2,
    cdf: (x) => Special.gammaP(half, (x * x) / 2),
    survival: (x) => Special.gammaQ(half, (x * x) / 2),
    quantile: (p) => Math.sqrt(2 * Special.gammaPInverse(half, p)),
    inverseSurvival: (q) => Math.sqrt(2 * Special.gammaPInverse(half, 1 - q, q)),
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
  const a = shape;
  return univariate({
    tag: "InverseGamma",
    discrete: false,
    support: [0, Infinity],
    mean: a > 1 ? scale / (a - 1) : Infinity,
    variance: a > 2 ? (scale * scale) / ((a - 1) ** 2 * (a - 2)) : Infinity,
    mode: scale / (a + 1),
    skewness: a > 3 ? (4 * Math.sqrt(a - 2)) / (a - 3) : Number.NaN,
    kurtosis: a > 4 ? (30 * a - 66) / ((a - 3) * (a - 4)) : Number.NaN,
    entropy: a + Math.log(scale) + Special.logGamma(a) - (1 + a) * Special.digamma(a),
    sample: (source) => scale / Sampling.standardGamma(source, a),
    logDensity: (x) =>
      x === 0 ? -Infinity : logStandardGamma(a, scale / x) + Math.log(scale) - 2 * Math.log(x),
    cdf: (x) => Special.gammaQ(a, scale / x),
    survival: (x) => Special.gammaP(a, scale / x),
    quantile: (p) => scale / Special.gammaPInverse(a, 1 - p, p),
    inverseSurvival: (q) => scale / Special.gammaPInverse(a, q, 1 - q),
  });
};

/**
 * `y / (1 − y)` for `y = I⁻¹(a, b; p)`, taken from whichever end of the beta
 * is nearer so that neither tail loses digits.
 */
const betaPrimeQuantile = (a: number, b: number, p: number, q: number): number => {
  const y = Special.betaIInverse(a, b, p, q);
  if (y <= 0.5) return y / (1 - y);
  const complement = Special.betaIInverse(b, a, q, p);
  return (1 - complement) / complement;
};

const betaPrimeSpec = (tag: string, a: number, b: number, scale: number): Spec => {
  const lnBeta = Special.logBeta(a, b);
  const logScale = Math.log(scale);
  const s = a + b - 1;
  const fraction = (x: number): [number, number] => {
    const y = x / scale;
    return [y / (1 + y), 1 / (1 + y)];
  };
  return {
    tag,
    discrete: false,
    support: [0, Infinity],
    mean: b > 1 ? (scale * a) / (b - 1) : Infinity,
    variance: b > 2 ? (scale * scale * a * s) / ((b - 2) * (b - 1) ** 2) : Infinity,
    mode: a >= 1 ? (scale * (a - 1)) / (b + 1) : 0,
    skewness: b > 3 ? ((2 * (2 * a + b - 1)) / (b - 3)) * Math.sqrt((b - 2) / (a * s)) : Number.NaN,
    kurtosis:
      b > 4
        ? (6 * (a * s * (5 * b - 11) + (b - 1) ** 2 * (b - 2))) / (a * s * (b - 3) * (b - 4))
        : Number.NaN,
    entropy:
      logScale +
      lnBeta -
      (a - 1) * Special.digamma(a) -
      (b + 1) * Special.digamma(b) +
      (a + b) * Special.digamma(a + b),
    sample: (source) =>
      (scale * Sampling.standardGamma(source, a)) / Sampling.standardGamma(source, b),
    logDensity: (x) => {
      const y = x / scale;
      if (y === 0) return a < 1 ? Infinity : a === 1 ? -lnBeta - logScale : -Infinity;
      return (a - 1) * Math.log(y) - (a + b) * Math.log1p(y) - lnBeta - logScale;
    },
    cdf: (x) => Special.betaI(a, b, ...fraction(x)),
    survival: (x) => Special.betaIComplement(a, b, ...fraction(x)),
    quantile: (p) => scale * betaPrimeQuantile(a, b, p, 1 - p),
    inverseSurvival: (q) => scale * betaPrimeQuantile(a, b, 1 - q, q),
  };
};

/**
 * The beta prime distribution with shapes `a` and `b`, stretched by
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
export const betaPrime = (a: number, b: number, scale = 1): Univariate => {
  require(isPositive(a), "BetaPrime", `a must be finite and > 0, got ${a}`);
  require(isPositive(b), "BetaPrime", `b must be finite and > 0, got ${b}`);
  require(isPositive(scale), "BetaPrime", `scale must be finite and > 0, got ${scale}`);
  return univariate(betaPrimeSpec("BetaPrime", a, b, scale));
};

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
export const f = (d1: number, d2: number): Univariate => {
  require(isPositive(d1), "F", `d1 must be finite and > 0, got ${d1}`);
  require(isPositive(d2), "F", `d2 must be finite and > 0, got ${d2}`);
  return univariate(betaPrimeSpec("F", d1 / 2, d2 / 2, d2 / d1));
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
  const k = concentration;
  const i0e = Special.besselI0e(k);
  const logNormaliser = Math.log(2 * Math.PI * i0e);
  const m2 = Families.vonMisesMoment(k, 2);
  return univariate({
    tag: "VonMises",
    discrete: false,
    support: [mean - Math.PI, mean + Math.PI],
    mean,
    variance: m2,
    median: mean,
    mode: k > 0 ? mean : Number.NaN,
    skewness: 0,
    kurtosis: Families.vonMisesMoment(k, 4) / (m2 * m2) - 3,
    entropy: k * (1 - Special.besselI1e(k) / i0e) + logNormaliser,
    sample: (source) => mean + Families.vonMises(source, k),
    logDensity: (x) => k * (Math.cos(x - mean) - 1) - logNormaliser,
    cdf: (x) => Families.vonMisesCdf(k, x - mean),
    survival: (x) => Families.vonMisesCdf(k, mean - x),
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
  const m = delta * Math.sqrt(2 / Math.PI);
  const v = 1 - m * m;
  const z = (x: number) => (x - location) / scale;
  return univariate({
    tag: "SkewNormal",
    discrete: false,
    support: [-Infinity, Infinity],
    mean: location + scale * m,
    variance: scale * scale * v,
    skewness: ((4 - Math.PI) / 2) * (m ** 3 / v ** 1.5),
    kurtosis: (2 * (Math.PI - 3) * m ** 4) / (v * v),
    sample: (source) => {
      const u = Math.abs(Sampling.standardNormal(source));
      const w = Sampling.standardNormal(source);
      return location + scale * (delta * u + Math.sqrt(1 - delta * delta) * w);
    },
    logDensity: (x) =>
      Math.LN2 -
      Math.log(scale) -
      z(x) ** 2 / 2 -
      Special.LN_SQRT_2PI +
      Special.logNormalCdf(shape * z(x)),
    cdf: (x) => Families.skewNormalCdf(z(x), shape),
    survival: (x) => Families.skewNormalCdf(-z(x), -shape),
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
  const fromLeft = (p: number) => lower + Math.sqrt(p * width * left);
  const fromRight = (q: number) => upper - Math.sqrt(q * width * right);
  const quantile = (p: number) => (p < peak ? fromLeft(p) : fromRight(1 - p));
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
    logDensity: (x) =>
      Math.LN2 -
      Math.log(width) +
      (x < mode ? Math.log((x - lower) / left) : x > mode ? Math.log((upper - x) / right) : 0),
    cdf: (x) =>
      x < mode || (x === mode && left > 0)
        ? (x - lower) ** 2 / (width * left)
        : 1 - (upper - x) ** 2 / (width * right),
    survival: (x) =>
      x < mode || (x === mode && left > 0)
        ? 1 - (x - lower) ** 2 / (width * left)
        : (upper - x) ** 2 / (width * right),
    quantile,
    inverseSurvival: (q) => (1 - q < peak ? fromLeft(1 - q) : fromRight(q)),
  });
};

/**
 * The geometric distribution: failures before the first success in trials
 * of probability `p`, on `0, 1, 2, …` (as R's `dgeom`; SciPy's `geom`
 * counts trials, one more). Sampled by inversion.
 *
 * Throws a `ParameterError` unless `p` is in `(0, 1]`.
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
export const geometric = (p: number): Univariate => {
  require(p > 0 && p <= 1, "Geometric", `p must be in (0, 1], got ${p}`);
  const logFail = Math.log1p(-p);
  const q = 1 - p;
  return univariate({
    tag: "Geometric",
    discrete: true,
    support: [0, p === 1 ? 0 : Infinity],
    mean: q / p,
    variance: q / (p * p),
    mode: 0,
    skewness: p === 1 ? Number.NaN : (2 - p) / Math.sqrt(q),
    kurtosis: p === 1 ? Number.NaN : 6 + (p * p) / q,
    entropy: p === 1 ? 0 : (-q * Math.log(q) - p * Math.log(p)) / p,
    sample: (source) => (p === 1 ? 0 : Math.floor(Math.log(1 - source.nextDouble()) / logFail)),
    logDensity: (k) => (k === 0 ? Math.log(p) : Math.log(p) + k * logFail),
    cdf: (k) => -Math.expm1((k + 1) * logFail),
    survival: (k) => Math.exp((k + 1) * logFail),
  });
};

/**
 * The beta-binomial distribution: successes in `n` trials whose shared
 * probability is itself beta(`a`, `b`), so the count is overdispersed
 * relative to a binomial. Sampled as a binomial of a beta draw.
 *
 * Throws a `ParameterError` unless `n` is a non-negative safe integer and
 * `a`, `b` finite and positive.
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
export const betaBinomial = (n: number, a: number, b: number): Univariate => {
  require(isCount(n), "BetaBinomial", `n must be a non-negative safe integer, got ${n}`);
  require(isPositive(a), "BetaBinomial", `a must be finite and > 0, got ${a}`);
  require(isPositive(b), "BetaBinomial", `b must be finite and > 0, got ${b}`);
  const lnBeta = Special.logBeta(a, b);
  const s = a + b;
  const logMass = (k: number) =>
    Special.logChoose(n, k) + Special.logBeta(k + a, n - k + b) - lnBeta;
  const lowerSum = (k: number) => Search.massBetween(logMass, 0, k);
  const upperSum = (k: number) => Search.massBetween(logMass, k + 1, n);
  return univariate({
    tag: "BetaBinomial",
    discrete: true,
    support: [0, n],
    mean: (n * a) / s,
    variance: (n * a * b * (s + n)) / (s * s * (s + 1)),
    skewness:
      n === 0
        ? Number.NaN
        : (((s + 2 * n) * (b - a)) / (s + 2)) * Math.sqrt((1 + s) / (n * a * b * (n + s))),
    sample: (source) => Sampling.binomial(source, n, Sampling.beta(source, a, b)),
    logDensity: logMass,
    cdf: (k) => (k <= n - k ? lowerSum(k) : 1 - upperSum(k)),
    survival: (k) => (k <= n - k ? 1 - lowerSum(k) : upperSum(k)),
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
    logDensity: (k) =>
      k === 0
        ? Math.log(pi + (1 - pi) * distribution.density(0))
        : Math.log1p(-pi) + distribution.logDensity(k),
    cdf: (k) => pi + (1 - pi) * distribution.cdf(k),
    survival: (k) => (1 - pi) * distribution.survival(k),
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
    logDensity: (k) => (k === 0 ? Math.log(pi) : Math.log(scale) + distribution.logDensity(k)),
    cdf: (k) => pi + scale * (distribution.cdf(k) - zero),
    survival: (k) => scale * distribution.survival(k),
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
 * import * as Distribution from "@thomasfosterau/effect-statistics/Distribution"
 *
 * const party = Distribution.categorical([0.45, 0.35, 0.2])
 * party.sample({ nextDouble: Math.random }) // 0, 1 or 2
 * party.density(1) // 0.35
 * ```
 *
 * @category constructors
 * @since 0.1.0
 */
export const categorical = (weights: ArrayLike<number>): Univariate => {
  const n = weights.length;
  require(n > 0, "Categorical", "needs at least one weight");
  let total = 0;
  let firstMoment = 0;
  let secondMoment = 0;
  const cumulative = Float64Array.from(weights, (w, i) => {
    require(Number.isFinite(w) &&
      w >= 0, "Categorical", `weight ${i} must be finite and >= 0, got ${w}`);
    total += w;
    firstMoment += w * i;
    secondMoment += w * i * i;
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
    support: [0, n - 1],
    mean,
    variance: secondMoment / total - mean * mean,
    sample: (source) => Sampling.aliasSample(source, table),
    logDensity: (k) => Math.log(weights[k] ?? 0) - logTotal,
    cdf: (k) => Math.min(1, (cumulative[k] ?? total) / total),
    survival: (k) => Math.max(0, (total - (cumulative[k] ?? total)) / total),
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
  const d = distribution;
  const lo = Math.max(d.discrete ? Math.ceil(lower) : lower, d.support[0]);
  const hi = Math.min(d.discrete ? Math.floor(upper) : upper, d.support[1]);
  require(d.discrete
    ? lo <= hi
    : lo < hi, tag, `needs lower < upper within the support, got [${lower}, ${upper}]`);
  // Below `lo`: P(X < lo), and P(X > hi) above.
  const cdfBelow = d.discrete ? d.cdf(lo - 1) : d.cdf(lo);
  const survivalBelow = d.discrete ? d.survival(lo - 1) : d.survival(lo);
  const cdfAbove = d.cdf(hi);
  const survivalAbove = d.survival(hi);
  // Work from the upper tail when the interval lies above the median.
  const upperTail = cdfBelow > 0.5;
  const mass = upperTail ? survivalBelow - survivalAbove : cdfAbove - cdfBelow;
  require(mass > 0, tag, `the interval [${lower}, ${upper}] has zero probability`);
  const logMass = Math.log(mass);
  const clamp = (x: number) => Math.min(hi, Math.max(lo, x));
  const quantileAt = (u: number, oneMinusU: number) =>
    clamp(
      upperTail
        ? d.inverseSurvival(survivalAbove + oneMinusU * mass)
        : d.quantile(cdfBelow + u * mass),
    );
  const cdf = (x: number) =>
    upperTail ? (survivalBelow - d.survival(x)) / mass : (d.cdf(x) - cdfBelow) / mass;
  const survival = (x: number) =>
    upperTail ? (d.survival(x) - survivalAbove) / mass : (cdfAbove - d.cdf(x)) / mass;
  const moments = truncatedMoments(d, lo, hi, quantileAt, logMass);
  return univariate({
    tag,
    discrete: d.discrete,
    support: [lo, hi],
    mean: moments.mean,
    variance: moments.variance,
    sample: (source) => {
      const u = source.nextDouble();
      return quantileAt(u, 1 - u);
    },
    logDensity: (x) => d.logDensity(x) - logMass,
    cdf: (x) => Math.min(1, Math.max(0, cdf(x))),
    survival: (x) => Math.min(1, Math.max(0, survival(x))),
    quantile: (p) => quantileAt(p, 1 - p),
    inverseSurvival: (q) => quantileAt(1 - q, q),
  });
};

interface Moments {
  readonly mean: number;
  readonly variance: number;
}

const truncatedMoments = (
  d: Univariate,
  lo: number,
  hi: number,
  quantileAt: (u: number, oneMinusU: number) => number,
  logMass: number,
): Moments => {
  if (normals.has(d)) {
    const sd = Math.sqrt(d.variance);
    if (sd === 0) return { mean: d.mean, variance: 0 };
    const alpha = (lo - d.mean) / sd;
    const beta = (hi - d.mean) / sd;
    const phi = (z: number) =>
      Number.isFinite(z) ? Math.exp(-0.5 * z * z - Special.LN_SQRT_2PI) : 0;
    const zPhi = (z: number) => (Number.isFinite(z) ? z * phi(z) : 0);
    const z = Math.exp(logMass);
    const shift = (phi(alpha) - phi(beta)) / z;
    return {
      mean: d.mean + sd * shift,
      variance: d.variance * (1 + (zPhi(alpha) - zPhi(beta)) / z - shift * shift),
    };
  }
  if (d.discrete) {
    // Sum over the central range holding all but about 1e-15 of the mass.
    const from = quantileAt(1e-16, 1 - 1e-16);
    const to = quantileAt(1 - 1e-16, 1e-16);
    const weight = (k: number) => Math.exp(d.logDensity(k) - logMass);
    const mean = Search.sumOver(from, to, (k) => k * weight(k));
    const second = Search.sumOver(from, to, (k) => (k - mean) * (k - mean) * weight(k));
    return { mean, variance: second };
  }
  const mean = Search.tanhSinh(quantileAt);
  const variance = Search.tanhSinh((u, v) => {
    const x = quantileAt(u, v) - mean;
    return x * x;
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
  const n = components.length;
  require(n > 0, "Mixture", "needs at least one component");
  require(weights.length === n, "Mixture", `needs ${n} weights, got ${weights.length}`);
  const discrete = components[0]?.discrete ?? false;
  require(components.every(
    (c) => c.discrete === discrete,
  ), "Mixture", "components must all be continuous or all discrete");
  const w = Float64Array.from(weights);
  require(w.every(
    (x) => Number.isFinite(x) && x >= 0,
  ), "Mixture", "every weight must be finite and >= 0");
  const total = w.reduce((s, x) => s + x, 0);
  require(total > 0 &&
    Number.isFinite(total), "Mixture", "weights must have a positive, finite sum");
  const p = w.map((x) => x / total);
  const logP = p.map(Math.log);
  const table = Sampling.aliasTable(p, 1);
  const sum = (f: (c: Univariate, i: number) => number) =>
    components.reduce((s, c, i) => s + (p[i] ?? 0) * f(c, i), 0);
  const mean = sum((c) => c.mean);
  const variance = sum((c) => c.variance + (c.mean - mean) * (c.mean - mean));
  // Each component's central moments, moved to the mixture's mean.
  const third = sum((c) => {
    const d = c.mean - mean;
    return c.skewness * c.variance ** 1.5 + 3 * d * c.variance + d ** 3;
  });
  const fourth = sum((c) => {
    const d = c.mean - mean;
    const m3 = c.skewness * c.variance ** 1.5;
    return (c.kurtosis + 3) * c.variance ** 2 + 4 * d * m3 + 6 * d * d * c.variance + d ** 4;
  });
  const lower = Math.min(...components.map((c) => c.support[0]));
  const upper = Math.max(...components.map((c) => c.support[1]));
  const cdf = (x: number) => sum((c) => c.cdf(x));
  const survival = (x: number) => sum((c) => c.survival(x));
  const bracket = (f: (c: Univariate) => number) => {
    const xs = components.map(f);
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
    logDensity: (x) =>
      Special.logSumExp(components.map((c, i) => (logP[i] ?? -Infinity) + c.logDensity(x))),
    cdf,
    survival,
  };
  if (discrete) return univariate(spec);
  // Continuous: the root of the CDF between the components' own quantiles.
  return univariate({
    ...spec,
    quantile: (q) => {
      const [lo, hi] = bracket((c) => c.quantile(q));
      return Search.crossing(cdf, q, lo, hi);
    },
    // From the survival function, so tiny upper-tail probabilities keep their digits.
    inverseSurvival: (q) => {
      const [lo, hi] = bracket((c) => c.inverseSurvival(q));
      return Search.crossing((x) => -survival(x), -q, lo, hi);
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
  const d = distribution;
  require(Number.isFinite(shift), "Affine", `shift must be finite, got ${shift}`);
  require(Number.isFinite(scale) &&
    scale !== 0, "Affine", `scale must be finite and non-zero, got ${scale}`);
  require(!d.discrete ||
    (Number.isInteger(shift) &&
      Math.abs(scale) ===
        1), "Affine", "a discrete distribution can only be shifted by an integer or reflected");
  const up = scale > 0;
  const to = (x: number) => shift + scale * x;
  const from = (y: number) => (y - shift) / scale;
  // For a reflected discrete X, P(Y ≤ y) = P(X ≥ shift − y) = P(X > shift − y − 1).
  const below = d.discrete ? 1 : 0;
  const logJacobian = d.discrete ? 0 : Math.log(Math.abs(scale));
  const [lo, hi] = d.support;
  const spec: Spec = {
    tag: "Affine",
    discrete: d.discrete,
    support: up ? [to(lo), to(hi)] : [to(hi), to(lo)],
    mean: to(d.mean),
    variance: scale * scale * d.variance,
    median: to(d.median),
    mode: to(d.mode),
    skewness: up ? d.skewness : -d.skewness,
    kurtosis: d.kurtosis,
    entropy: d.entropy + logJacobian,
    sample: (source) => to(d.sample(source)),
    logDensity: (y) => d.logDensity(from(y)) - logJacobian,
    cdf: (y) => (up ? d.cdf(from(y)) : d.survival(from(y) - below)),
    survival: (y) => (up ? d.survival(from(y)) : d.cdf(from(y) - below)),
  };
  // A reflected discrete distribution's quantiles come from searching its CDF.
  if (d.discrete && !up) return univariate(spec);
  return univariate({
    ...spec,
    quantile: (p) => to(up ? d.quantile(p) : d.inverseSurvival(p)),
    inverseSurvival: (q) => to(up ? d.inverseSurvival(q) : d.quantile(q)),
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
  const d = distribution;
  require(!d.discrete, "Exp", "needs a continuous distribution");
  const at = (u: number, v: number) => (u < 0.5 ? d.quantile(u) : d.inverseSurvival(v));
  const mean = Search.tanhSinh((u, v) => Math.exp(at(u, v)));
  const variance = Search.tanhSinh((u, v) => (Math.exp(at(u, v)) - mean) ** 2);
  return univariate({
    tag: "Exp",
    discrete: false,
    support: [Math.exp(d.support[0]), Math.exp(d.support[1])],
    mean,
    variance,
    median: Math.exp(d.median),
    entropy: d.entropy + d.mean,
    sample: (source) => Math.exp(d.sample(source)),
    logDensity: (y) => d.logDensity(Math.log(y)) - Math.log(y),
    cdf: (y) => d.cdf(Math.log(y)),
    survival: (y) => d.survival(Math.log(y)),
    quantile: (p) => Math.exp(d.quantile(p)),
    inverseSurvival: (q) => Math.exp(d.inverseSurvival(q)),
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
    components.forEach((c, i) => {
      out[i] = c.sample(source);
    });
    return out;
  };
  return {
    _tag: "Product",
    dimension: components.length,
    mean: Float64Array.from(components, (c) => c.mean),
    sample: (source) => sampleInto(source, new Float64Array(components.length)),
    sampleInto,
    logDensity: (x) => components.reduce((s, c, i) => s + c.logDensity(x[i] ?? Number.NaN), 0),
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
 * import * as Distribution from "@thomasfosterau/effect-statistics/Distribution"
 *
 * const shares = Distribution.dirichlet([40, 35, 25])
 * shares.sample({ nextDouble: Math.random }) // three shares summing to 1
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
  const total = concentrations.reduce((sum, a) => sum + a, 0);
  const logNormaliser =
    Special.logGamma(total) - concentrations.reduce((s, a) => s + Special.logGamma(a), 0);
  const sampleInto = <W extends WritableArray>(source: Source, out: W): W => {
    Sampling.dirichlet(source, concentrations, out);
    return out;
  };
  return {
    _tag: "Dirichlet",
    dimension: concentrations.length,
    mean: concentrations.map((a) => a / total),
    sample: (source) => sampleInto(source, new Float64Array(concentrations.length)),
    sampleInto,
    logDensity: (x) => {
      if (x.length !== concentrations.length) return Number.NaN;
      const xs = globalThis.Array.from(x);
      const sum = xs.reduce((s, v) => s + v, 0);
      if (xs.some((v) => v < 0) || Math.abs(sum - 1) > 1e-9) return -Infinity;
      return xs.reduce(
        (s, v, i) => s + ((concentrations[i] ?? 1) - 1) * Math.log(v),
        logNormaliser,
      );
    },
  };
};

const countLogDensity = (
  x: ArrayLike<number>,
  dimension: number,
  n: number,
  logTerm: (k: number, i: number) => number,
  base: number,
): number => {
  if (x.length !== dimension) return Number.NaN;
  const ks = globalThis.Array.from(x);
  if (!ks.every((k) => Number.isInteger(k) && k >= 0)) return -Infinity;
  if (ks.reduce((s, k) => s + k, 0) !== n) return -Infinity;
  return ks.reduce((s, k, i) => s + logTerm(k, i) - Special.logGamma(k + 1), base);
};

/**
 * The multinomial distribution: counts in each category of `n` trials with
 * category probabilities in proportion to `weights`. Sampled by a chain of
 * conditional binomials, so a draw costs `O(dimension · log n)` at worst.
 *
 * Throws a `ParameterError` unless `n` is a non-negative safe integer and the
 * weights are finite and non-negative with a positive sum.
 *
 * @example
 * ```ts
 * import * as Distribution from "@thomasfosterau/effect-statistics/Distribution"
 *
 * // First preferences of 1,000 voters.
 * Distribution.multinomial(1_000, [0.45, 0.35, 0.2]).sample({ nextDouble: Math.random })
 * ```
 *
 * @category constructors
 * @since 0.2.0
 */
export const multinomial = (n: number, weights: ArrayLike<number>): Multivariate => {
  require(isCount(n), "Multinomial", `n must be a non-negative safe integer, got ${n}`);
  const w = Float64Array.from(weights);
  const dimension = w.length;
  require(dimension > 0, "Multinomial", "needs at least one weight");
  require(w.every(
    (x) => Number.isFinite(x) && x >= 0,
  ), "Multinomial", "every weight must be finite and >= 0");
  const total = w.reduce((s, x) => s + x, 0);
  require(total > 0 &&
    Number.isFinite(total), "Multinomial", "weights must have a positive, finite sum");
  const p = w.map((x) => x / total);
  const sampleInto = <W extends WritableArray>(source: Source, out: W): W => {
    Discrete.multinomial(source, n, p, out);
    return out;
  };
  return {
    _tag: "Multinomial",
    dimension: p.length,
    mean: p.map((x) => n * x),
    sample: (source) => sampleInto(source, new Float64Array(p.length)),
    sampleInto,
    logDensity: (x) =>
      countLogDensity(
        x,
        p.length,
        n,
        (k, i) => (k === 0 ? 0 : k * Math.log(p[i] ?? 0)),
        Special.logGamma(n + 1),
      ),
  };
};

/**
 * The Dirichlet-multinomial distribution: multinomial counts of `n` trials
 * whose probabilities are themselves Dirichlet with concentrations `alpha`.
 * An over-dispersed multinomial, as polls from a varied population are.
 *
 * Throws a `ParameterError` unless `n` is a non-negative safe integer and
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
export const dirichletMultinomial = (n: number, alpha: ArrayLike<number>): Multivariate => {
  require(isCount(n), "DirichletMultinomial", `n must be a non-negative safe integer, got ${n}`);
  const shares = dirichlet(alpha);
  const concentrations = Float64Array.from(alpha);
  const total = concentrations.reduce((s, a) => s + a, 0);
  const sampleInto = <W extends WritableArray>(source: Source, out: W): W => {
    const p = shares.sample(source);
    Discrete.multinomial(source, n, p, out);
    return out;
  };
  const base = Special.logGamma(total) + Special.logGamma(n + 1) - Special.logGamma(n + total);
  return {
    _tag: "DirichletMultinomial",
    dimension: concentrations.length,
    mean: shares.mean.map((x) => n * x),
    sample: (source) => sampleInto(source, new Float64Array(concentrations.length)),
    sampleInto,
    logDensity: (x) =>
      countLogDensity(
        x,
        concentrations.length,
        n,
        (k, i) => {
          const a = concentrations[i] ?? Number.NaN;
          return Special.logGamma(k + a) - Special.logGamma(a);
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
  const d = mu.length;
  require(d > 0, tag, "needs at least one dimension");
  require(mu.every(Number.isFinite), tag, "every entry of the mean must be finite");
  require(matrix.rows === d &&
    matrix.cols === d, tag, `needs a ${d} × ${d} matrix, got ${matrix.rows} × ${matrix.cols}`);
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
  const d = mu.length;
  const l = factor.lower.data;
  const z = new Float64Array(d);
  const sampleInto = <W extends WritableArray>(source: Source, out: W): W => {
    Sampling.fillNormal(source, z, 0, 1);
    const s = divisor(source);
    Kernel.lowerTimes(l, d, z, out);
    globalThis.Array.from(mu, (m, i) => (out[i] = (out[i] ?? 0) / s + m));
    return out;
  };
  return {
    _tag: tag,
    dimension: d,
    mean,
    sample: (source) => sampleInto(source, new Float64Array(d)),
    sampleInto,
    logDensity: (x) => (x.length === d ? logDensity(mahalanobis(factor, mu, x)) : Number.NaN),
  };
};

/** The squared Mahalanobis distance `|L⁻¹(x − μ)|²`. */
const mahalanobis = (factor: Linalg.Cholesky, mu: Float64Array, x: ArrayLike<number>): number =>
  factor
    .solveLower(Float64Array.from(mu, (m, i) => (x[i] ?? Number.NaN) - m))
    .reduce((s, v) => s + v * v, 0);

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
 * import * as Distribution from "@thomasfosterau/effect-statistics/Distribution"
 * import * as Linalg from "@thomasfosterau/effect-statistics/Linalg"
 *
 * // Correlated two-party swings in two seats.
 * const swing = Distribution.multivariateNormal([0, 0], Linalg.fromRows([[4, 3], [3, 4]]))
 * swing.sample({ nextDouble: Math.random })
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
    (m) => base - 0.5 * m,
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
  const d = fit.mu.length;
  const base =
    Special.logGamma((df + d) / 2) -
    Special.logGamma(df / 2) -
    (d / 2) * Math.log(df * Math.PI) -
    0.5 * fit.factor.logDeterminant;
  return locationScale(
    "MultivariateT",
    fit,
    (source) => Math.sqrt((2 * Sampling.standardGamma(source, df / 2)) / df),
    (m) => base - ((df + d) / 2) * Math.log1p(m / df),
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
const factorOf = (tag: string, name: string, m: Linalg.Matrix): Linalg.Cholesky => {
  require(m.rows === m.cols &&
    m.rows > 0, tag, `${name} must be a non-empty square matrix, got ${m.rows} × ${m.cols}`);
  const factor = Linalg.cholesky(m);
  if (Result.isFailure(factor))
    throw new ParameterError({
      distribution: tag,
      reason: `${name} must be symmetric positive definite`,
    });
  return factor.success;
};

/** `tr(A⁻¹·B)` through `A`'s Cholesky factor. */
const traceSolve = (factor: Linalg.Cholesky, b: Linalg.Matrix): number => {
  const n = b.rows;
  return Array.reduce(Array.range(0, n - 1), 0, (sum, j) => {
    const column = Float64Array.from({ length: n }, (_, i) => b.data[i * n + j] ?? Number.NaN);
    return sum + (factor.solve(column)[j] ?? Number.NaN);
  });
};

/** `x`'s Cholesky factor when it is a `p × p` symmetric positive definite matrix. */
const supportFactor = (x: Linalg.Matrix, p: number): Option.Option<Linalg.Cholesky> =>
  x.rows === p && x.cols === p ? Result.getSuccess(Linalg.cholesky(x)) : Option.none();

const scaled = (m: Linalg.Matrix, by: number): Linalg.Matrix =>
  Linalg.make(
    m.rows,
    m.cols,
    m.data.map((v) => v * by),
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
  const p = scale.rows;
  require(Number.isFinite(df) && df > p - 1, tag, `df must be finite and > ${p - 1}, got ${df}`);
  const base =
    -0.5 * sign * df * factor.logDeterminant -
    0.5 * df * p * Math.LN2 -
    Special.logMultivariateGamma(p, df / 2);
  const { draw, mean, score } = parts(factor, p);
  return {
    _tag: tag,
    rows: p,
    cols: p,
    mean,
    sample: (source) =>
      Linalg.make(p, p, draw(source, factor.lower.data, p, df, new Float64Array(p * p))),
    logDensity: (x) =>
      Option.match(supportFactor(x, p), {
        onNone: () => -Infinity,
        onSome: (fx) => score(x, fx, base),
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
  wishartFamily("Wishart", df, scale, 1, (factor, p) => ({
    mean: scaled(scale, df),
    draw: Families.wishart,
    score: (x, fx, base) =>
      base + 0.5 * (df - p - 1) * fx.logDeterminant - 0.5 * traceSolve(factor, x),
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
  wishartFamily("InverseWishart", df, scale, -1, (_, p) => ({
    mean: scaled(scale, df > p + 1 ? 1 / (df - p - 1) : Number.NaN),
    draw: Families.inverseWishart,
    score: (_x, fx, base) =>
      base - 0.5 * (df + p + 1) * fx.logDeterminant - 0.5 * traceSolve(fx, scale),
  }));

/** `ln c_d(η)`, the LKJ normaliser (Lewandowski, Kurowicka and Joe 2009). */
const lkjLogNormaliser = (d: number, eta: number): number =>
  Array.reduce(Array.range(1, Math.max(1, d - 1)), 0, (sum, k) => {
    if (k > d - 1) return sum;
    const b = eta + (d - k - 1) / 2;
    return sum + (2 * eta - 2 + d - k) * (d - k) * Math.LN2 + (d - k) * Special.logBeta(b, b);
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
 * import * as Distribution from "@thomasfosterau/effect-statistics/Distribution"
 *
 * // A weakly informative prior on how seats' swings correlate.
 * const prior = Distribution.lkj(4, 2)
 * prior.sample({ nextDouble: Math.random }).data // 16 entries, ones on the diagonal
 * ```
 *
 * @category constructors
 * @since 0.3.0
 */
export const lkj = (dimension: number, eta: number): MatrixVariate => {
  require(Number.isSafeInteger(dimension) &&
    dimension > 0, "Lkj", `dimension must be a positive safe integer, got ${dimension}`);
  require(isPositive(eta), "Lkj", `eta must be finite and > 0, got ${eta}`);
  const d = dimension;
  const logNormaliser = d === 1 ? 0 : lkjLogNormaliser(d, eta);
  const isCorrelation = (x: Linalg.Matrix) =>
    Array.every(Array.range(0, d - 1), (i) => Math.abs((x.data[i * d + i] ?? 0) - 1) <= 1e-12);
  return {
    _tag: "Lkj",
    rows: d,
    cols: d,
    mean: Linalg.identity(d),
    sample: (source) =>
      Linalg.make(
        d,
        d,
        Families.lkj((a) => Sampling.beta(source, a, a), d, eta, new Float64Array(d * d)),
      ),
    logDensity: (x) =>
      Option.match(supportFactor(x, d), {
        onNone: () => -Infinity,
        onSome: (fx) =>
          isCorrelation(x) ? (eta - 1) * fx.logDeterminant - logNormaliser : -Infinity,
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
 * import * as Distribution from "@thomasfosterau/effect-statistics/Distribution"
 * import * as Linalg from "@thomasfosterau/effect-statistics/Linalg"
 *
 * const effects = Distribution.matrixNormal(Linalg.make(3, 2), Linalg.identity(3), Linalg.identity(2))
 * effects.sample({ nextDouble: Math.random }).rows // 3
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
  const u = factorOf(tag, "rowCovariance", rowCovariance);
  const v = factorOf(tag, "columnCovariance", columnCovariance);
  const n = mean.rows;
  const p = mean.cols;
  require(mean.data.every(Number.isFinite), tag, "every entry of the mean must be finite");
  require(rowCovariance.rows === n &&
    columnCovariance.rows ===
      p, tag, `needs ${n} × ${n} and ${p} × ${p} covariances for a ${n} × ${p} mean`);
  const base =
    -n * p * Special.LN_SQRT_2PI - 0.5 * p * u.logDeterminant - 0.5 * n * v.logDeterminant;
  const columnFactorT = Linalg.transpose(v.lower);
  return {
    _tag: tag,
    rows: n,
    cols: p,
    mean,
    sample: (source) => {
      const z = Linalg.make(n, p);
      Sampling.fillNormal(source, z.data, 0, 1);
      const draw = Linalg.multiply(Linalg.multiply(u.lower, z), columnFactorT);
      return Linalg.make(
        n,
        p,
        draw.data.map((x, i) => x + (mean.data[i] ?? 0)),
      );
    },
    logDensity: (x) => {
      if (x.rows !== n || x.cols !== p) return -Infinity;
      // Whiten the columns by U, then the rows by V: the sum of squares is tr(V⁻¹DᵀU⁻¹D).
      const centred = x.data.map((value, i) => value - (mean.data[i] ?? 0));
      const columns = Array.map(Array.range(0, p - 1), (j) =>
        u.solveLower(Float64Array.from({ length: n }, (_, i) => centred[i * p + j] ?? Number.NaN)),
      );
      const squares = Array.reduce(Array.range(0, n - 1), 0, (sum, i) => {
        const row = v.solveLower(Float64Array.from(columns, (column) => column[i] ?? Number.NaN));
        return sum + row.reduce((s, r) => s + r * r, 0);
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

const withSource = <A>(f: (source: Source) => A): Effect.Effect<A> =>
  Effect.map(Effect.service(Random.Random), (random) => f(fromRandom(random)));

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
 * `n` independent draws into a new `Float64Array`, as an `Effect` drawing
 * from Effect's `Random` service.
 *
 * Dies with a `ParameterError` unless `n` is a non-negative safe integer.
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
export const samples = (distribution: Univariate, n: number): Effect.Effect<Float64Array> =>
  Number.isSafeInteger(n) && n >= 0
    ? withSource((source) => distribution.fill(source, new Float64Array(n)))
    : Effect.die(
        new ParameterError({
          distribution: distribution._tag,
          reason: `sample count must be a non-negative safe integer, got ${n}`,
        }),
      );
