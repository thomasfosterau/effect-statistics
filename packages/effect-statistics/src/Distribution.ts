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
import * as Effect from "effect/Effect";
import * as Random from "effect/Random";
import * as Schema from "effect/Schema";
import * as Result from "effect/Result";
import * as Discrete from "./internal/discrete.ts";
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
  const logScale = Math.log(scale);
  return univariate({
    tag: "Gamma",
    discrete: false,
    support: [0, Infinity],
    mean: shape * scale,
    variance: shape * scale * scale,
    mode: shape >= 1 ? (shape - 1) * scale : 0,
    skewness: 2 / Math.sqrt(shape),
    kurtosis: 6 / shape,
    entropy: shape + logScale + Special.logGamma(shape) + (1 - shape) * Special.digamma(shape),
    sample: (source) => scale * Sampling.standardGamma(source, shape),
    logDensity: (x) => {
      const y = x / scale;
      if (y === 0) return shape < 1 ? Infinity : shape === 1 ? -logScale : -Infinity;
      // Loader's form, as R's dgamma: a Poisson mass with the roles swapped.
      return shape < 1
        ? Special.logPoissonRaw(shape, y) + Math.log(shape / x)
        : Special.logPoissonRaw(shape - 1, y) - logScale;
    },
    cdf: (x) => Special.gammaP(shape, x / scale),
    survival: (x) => Special.gammaQ(shape, x / scale),
    quantile: (p) => scale * Special.gammaPInverse(shape, p),
    inverseSurvival: (q) => scale * Special.gammaPInverse(shape, 1 - q, q),
  });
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
  /** The standard `t > 0` with `P(T > t) = r`, for `r ≤ ½`. */
  const upperQuantile = (r: number): number => {
    if (r === 0.5) return 0;
    if (r > 0.25) {
      const y = Special.betaIInverse(0.5, half, 1 - 2 * r, 2 * r);
      return Math.sqrt((df * y) / (1 - y));
    }
    const x = Special.betaIInverse(half, 0.5, 2 * r, 1 - 2 * r);
    return Math.sqrt((df * (1 - x)) / x);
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
 * Exact for any `n`: large `n` is reduced by beta-distributed order
 * statistics (`O(log n)` betas), then sampled by inversion. The mass function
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
  return univariate({
    tag: "Binomial",
    discrete: true,
    support: [0, n],
    mean: n * p,
    variance: n * p * (1 - p),
    skewness: (1 - 2 * p) / Math.sqrt(n * p * (1 - p)),
    kurtosis: (1 - 6 * p * (1 - p)) / (n * p * (1 - p)),
    sample: (source) => Sampling.binomial(source, n, p),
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
      const xs = Array.from(x);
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
  const ks = Array.from(x);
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
    Array.from(mu, (m, i) => (out[i] = (out[i] ?? 0) / s + m));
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
