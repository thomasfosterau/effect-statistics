/**
 * Probability distributions to sample from: normal, gamma, beta, Dirichlet,
 * binomial, Poisson and categorical (alias tables). A distribution is a value;
 * drawing takes any source of uniform doubles, such as an effect-ext
 * `Random` generator, synchronously or in bulk into a typed array, or runs as
 * an `Effect` drawing from Effect's `Random` service.
 *
 * @example
 * ```ts
 * import { Effect, Random } from "effect"
 * import * as Distribution from "@thomasfosterau/effect-statistics/Distribution"
 *
 * const height = Distribution.normal(170, 10)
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
import * as Sampling from "./internal/sampling.ts";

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
 * A distribution over numbers, with its moments and a bulk fill.
 *
 * @category models
 * @since 0.1.0
 */
export interface Univariate extends Distribution<number> {
  /** The expected value. */
  readonly mean: number;
  /** The variance. */
  readonly variance: number;
  /** Fills `out` with independent draws and returns it. */
  readonly fill: <W extends WritableArray>(source: Source, out: W) => W;
}

/**
 * A Dirichlet distribution: draws are probability vectors of `dimension`
 * entries.
 *
 * @category models
 * @since 0.1.0
 */
export interface Dirichlet extends Distribution<Float64Array> {
  readonly _tag: "Dirichlet";
  /** The number of categories. */
  readonly dimension: number;
  /** The expected vector, `alpha / sum(alpha)`. */
  readonly mean: Float64Array;
  /** Writes one draw into `out` (of length `dimension`) and returns it. */
  readonly sampleInto: <W extends WritableArray>(source: Source, out: W) => W;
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

const univariate = (
  tag: string,
  mean: number,
  variance: number,
  draw: (source: Source) => number,
  fill?: (source: Source, out: WritableArray) => void,
): Univariate => ({
  _tag: tag,
  mean,
  variance,
  sample: draw,
  fill: (source, out) => {
    if (fill) fill(source, out);
    else Sampling.fillWith(out, () => draw(source));
    return out;
  },
});

/**
 * The normal distribution with mean `mean` and standard deviation `sd`,
 * sampled by Box–Muller (a fill uses both values of each pair).
 *
 * Throws a `ParameterError` unless `mean` is finite and `sd` finite and
 * non-negative.
 *
 * @example
 * ```ts
 * import * as Distribution from "@thomasfosterau/effect-statistics/Distribution"
 *
 * Distribution.normal().sample({ nextDouble: Math.random }) // standard normal
 * ```
 *
 * @category constructors
 * @since 0.1.0
 */
export const normal = (mean = 0, sd = 1): Univariate => {
  require(Number.isFinite(mean), "Normal", `mean must be finite, got ${mean}`);
  require(Number.isFinite(sd) && sd >= 0, "Normal", `sd must be finite and >= 0, got ${sd}`);
  return univariate(
    "Normal",
    mean,
    sd * sd,
    (source) => mean + sd * Sampling.standardNormal(source),
    (source, out) => Sampling.fillNormal(source, out, mean, sd),
  );
};

/**
 * The gamma distribution with shape `shape` and scale `scale` (mean
 * `shape · scale`), by Marsaglia and Tsang's method.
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
  return univariate(
    "Gamma",
    shape * scale,
    shape * scale * scale,
    (source) => scale * Sampling.standardGamma(source, shape),
  );
};

/**
 * The beta distribution on `[0, 1]` with shapes `a` and `b`. Jöhnk's method
 * when both are at most 1, a ratio of gammas otherwise.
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
  return univariate("Beta", a / s, (a * b) / (s * s * (s + 1)), (source) =>
    Sampling.beta(source, a, b),
  );
};

/**
 * The binomial distribution: successes in `n` trials of probability `p`.
 * Exact for any `n`: large `n` is reduced by beta-distributed order
 * statistics (`O(log n)` betas), then sampled by inversion.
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
 * ```
 *
 * @category constructors
 * @since 0.1.0
 */
export const binomial = (n: number, p: number): Univariate => {
  require(Number.isSafeInteger(n) &&
    n >= 0, "Binomial", `n must be a non-negative safe integer, got ${n}`);
  require(p >= 0 && p <= 1, "Binomial", `p must be in [0, 1], got ${p}`);
  return univariate("Binomial", n * p, n * p * (1 - p), (source) =>
    Sampling.binomial(source, n, p),
  );
};

/**
 * The Poisson distribution with mean `lambda`: multiplication of uniforms
 * below 10, Hörmann's transformed rejection (PTRS) from 10.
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
  return univariate("Poisson", lambda, lambda, (source) => Sampling.poisson(source, lambda));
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
  Array.from(weights, (w, i) => {
    require(Number.isFinite(w) &&
      w >= 0, "Categorical", `weight ${i} must be finite and >= 0, got ${w}`);
    total += w;
    firstMoment += w * i;
    secondMoment += w * i * i;
    return w;
  });
  require(Number.isFinite(total) &&
    total > 0, "Categorical", `weights must have a positive, finite sum, got ${total}`);
  const table = Sampling.aliasTable(weights, total);
  const mean = firstMoment / total;
  return univariate("Categorical", mean, secondMoment / total - mean * mean, (source) =>
    Sampling.aliasSample(source, table),
  );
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
