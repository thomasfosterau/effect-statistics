import * as Schema from "effect/Schema";
import * as Sampling from "../sampling.ts";
import * as Describe from "../describe.ts";
import * as Search from "../search.ts";
import * as Special from "../special.ts";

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

export const require = (ok: boolean, distribution: string, reason: string): void => {
  if (!ok) throw new ParameterError({ distribution, reason });
};

export const isPositive = (value: number) => Number.isFinite(value) && value > 0;

export const isProbability = (probability: number) => probability >= 0 && probability <= 1;

export const isCount = (count: number) => Number.isSafeInteger(count) && count >= 0;

/** Undoes rounding past 0 or 1; `NaN` stays `NaN`. */
const toProbability = (value: number) => Math.min(1, Math.max(0, value));

/** `NaN` unless `probability` is a probability. */
const guard =
  (transform: (p: number) => number) =>
  (probability: number): number =>
    isProbability(probability) ? transform(probability) : Number.NaN;

export interface Spec {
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

export const univariate = (spec: Spec): Univariate => {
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

export const requireLocationScale = (tag: string, location: number, scale: number): void => {
  require(Number.isFinite(location), tag, `location must be finite, got ${location}`);
  require(isPositive(scale), tag, `scale must be finite and > 0, got ${scale}`);
};
