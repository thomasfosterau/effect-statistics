/**
 * Resampling over any statistic, as SciPy's `bootstrap`, `permutation_test`
 * and `monte_carlo_test` and R's `boot`: bootstrap intervals (percentile,
 * basic, BCa), the jackknife, permutation tests and Monte Carlo tests.
 *
 * A statistic sees a resample as indices into data it holds, not as a copy.
 * Each resample draws from its own random stream, keyed by its index, so a
 * run split into slices (one per worker, say) and joined gives exactly the
 * replicates of a single run.
 *
 * @example
 * ```ts
 * import * as Random from "@thomasfosterau/effect-ext/Random"
 * import * as Resample from "@thomasfosterau/effect-statistics/Resample"
 *
 * const x = [2.1, 0.4, 1.7, 3.9, 0.8, 1.2, 5.6, 0.9, 1.4, 2.6]
 * const mean = (indices: ArrayLike<number>) =>
 *   globalThis.Array.from(indices, (i) => x[i] ?? 0).reduce((s, v) => s + v, 0) / indices.length
 *
 * const result = Resample.bootstrap({
 *   size: x.length,
 *   statistic: mean,
 *   resamples: 2000,
 *   stream: (resample) => Random.philox(7, { stream: resample }),
 * })
 * result.interval // BCa, 95%
 * ```
 *
 * @since 0.3.0
 */
import * as Array from "effect/Array";
import type { Source } from "./Distribution.ts";
import * as Kernel from "./internal/resample.ts";
import * as Special from "./internal/special.ts";
import * as Summary from "./internal/summary.ts";
import type { Alternative, Interval } from "./Test.ts";

/**
 * A statistic of a resample, given as indices into the data it closes over.
 * The array is reused between calls: copy it to keep it.
 *
 * @category models
 * @since 0.3.0
 */
export type Statistic = (indices: Int32Array) => number;

/**
 * Keyed random streams: the stream for resample `i`. Key it by `i` alone
 * (for instance effect-ext's `Random.philox(seed, { stream: i })`).
 *
 * @category models
 * @since 0.3.0
 */
export type Streams = (resample: number) => Source;

/**
 * Options for drawing bootstrap replicates.
 *
 * @category models
 * @since 0.3.0
 */
export interface ReplicateOptions {
  /** The number of observations. */
  readonly size: number;
  readonly statistic: Statistic;
  readonly resamples: number;
  readonly stream: Streams;
  /** The first resample's index, to run one slice of a larger run. Default 0. */
  readonly from?: number;
}

/**
 * The statistic over `resamples` bootstrap resamples (drawn with
 * replacement), from resample `from` on.
 *
 * @example
 * ```ts
 * import * as Random from "@thomasfosterau/effect-ext/Random"
 * import * as Resample from "@thomasfosterau/effect-statistics/Resample"
 *
 * const x = [3, 1, 4, 1, 5, 9, 2, 6]
 * const max = (indices: Int32Array) => Math.max(...globalThis.Array.from(indices, (i) => x[i] ?? 0))
 * const stream = (i: number) => Random.philox(1, { stream: i })
 * // Two slices of 500 equal one run of 1000.
 * Resample.replicates({ size: 8, statistic: max, resamples: 500, from: 500, stream })
 * ```
 *
 * @category bootstrap
 * @since 0.3.0
 */
export const replicates = (options: ReplicateOptions): Float64Array => {
  const from = options.from ?? 0;
  const indices = new Int32Array(options.size);
  return Float64Array.from({ length: options.resamples }, (_, row) =>
    options.statistic(Kernel.drawIndices(options.stream(from + row), options.size, indices)),
  );
};

/**
 * The jackknife: the statistic leaving out each observation in turn, its
 * bias estimate and standard error, as R's `bootstrap::jackknife`.
 *
 * @category models
 * @since 0.3.0
 */
export interface Jackknife {
  readonly values: Float64Array;
  readonly bias: number;
  readonly standardError: number;
}

/**
 * The jackknife of `statistic` over `size` observations.
 *
 * @example
 * ```ts
 * import * as Resample from "@thomasfosterau/effect-statistics/Resample"
 *
 * const x = [2.1, 0.4, 1.7, 3.9, 0.8]
 * const mean = (indices: ArrayLike<number>) =>
 *   globalThis.Array.from(indices, (i) => x[i] ?? 0).reduce((s, v) => s + v, 0) / indices.length
 * Resample.jackknife(x.length, mean).bias // 0: the mean is unbiased
 * ```
 *
 * @category jackknife
 * @since 0.3.0
 */
export const jackknife = (size: number, statistic: Statistic): Jackknife => {
  const values = Kernel.leaveOneOut(size, statistic);
  const currentSize = size;
  const mean = Array.reduce(values, 0, (total, value) => total + value) / currentSize;
  const full = statistic(Int32Array.from({ length: currentSize }, (_, row) => row));
  const spread = Array.reduce(values, 0, (total, value) => total + (value - mean) ** 2);
  return {
    values,
    bias: (currentSize - 1) * (mean - full),
    standardError: Math.sqrt(((currentSize - 1) / currentSize) * spread),
  };
};

/**
 * How to turn bootstrap replicates into an interval. BCa needs the
 * jackknife values of the statistic, for its acceleration.
 *
 * @category models
 * @since 0.3.0
 */
export type IntervalMethod =
  | { readonly method: "percentile" }
  | { readonly method: "basic" }
  | { readonly method: "bca"; readonly jackknife: ArrayLike<number> };

/**
 * Options for a bootstrap interval.
 *
 * @category models
 * @since 0.3.0
 */
export interface IntervalOptions {
  /** Default 0.95. */
  readonly level?: number;
  /** A one-sided interval is open on the side away from the alternative. Default two-sided. */
  readonly alternative?: Alternative;
}

/**
 * A bootstrap confidence interval from the replicates `values` around the statistic's
 * `observed` value, as SciPy's `bootstrap` computes it: percentile, basic
 * (reflected percentile), or bias-corrected and accelerated, with linear
 * interpolation between order statistics. Join slices' replicates first.
 * A `NaN` replicate makes the bounds `NaN`, except a one-sided interval's
 * infinite one.
 *
 * @example
 * ```ts
 * import * as Resample from "@thomasfosterau/effect-statistics/Resample"
 *
 * Resample.interval([1.9, 2.4, 2.0, 2.2, 2.6, 2.1, 1.8, 2.3], 2.15, { method: "basic" })
 * ```
 *
 * @category bootstrap
 * @since 0.3.0
 */
export const interval = (
  values: ArrayLike<number>,
  observed: number,
  method: IntervalMethod = { method: "percentile" },
  options: IntervalOptions = {},
): Interval => {
  const level = options.level ?? 0.95;
  const alternative = options.alternative ?? "twoSided";
  const alpha = alternative === "twoSided" ? (1 - level) / 2 : 1 - level;
  const sorted = Summary.sortedCopy(values);
  const hasNaN = Summary.hasNaN(values);
  const at = (parameters: number) =>
    hasNaN ? Number.NaN : Summary.quantileSorted(sorted, parameters, 7);
  const [p1, p2] =
    method.method === "bca"
      ? bcaLevels(sorted, observed, method.jackknife, alpha)
      : [alpha, 1 - alpha];
  const [lower, upper] =
    method.method === "basic" ? [2 * observed - at(p2), 2 * observed - at(p1)] : [at(p1), at(p2)];
  return {
    lower: alternative === "less" ? Number.NEGATIVE_INFINITY : lower,
    upper: alternative === "greater" ? Number.POSITIVE_INFINITY : upper,
  };
};

const bcaLevels = (
  values: ArrayLike<number>,
  observed: number,
  jackknifeValues: ArrayLike<number>,
  alpha: number,
): readonly [number, number] => {
  const z0 = Special.normalQuantile(Kernel.fractionBelow(values, observed));
  const accelerationValue = Kernel.acceleration(jackknifeValues);
  const adjusted = (value: number) =>
    Special.normalCdf(z0 + (z0 + value) / (1 - accelerationValue * (z0 + value)));
  const score = Special.normalQuantile(alpha);
  return [adjusted(score), adjusted(-score)];
};

/**
 * A bootstrap's result: the statistic on the data, the replicates' bias and
 * standard error, and the interval.
 *
 * @category models
 * @since 0.3.0
 */
export interface Bootstrap {
  readonly estimate: number;
  readonly bias: number;
  readonly standardError: number;
  readonly interval: Interval;
  readonly replicates: Float64Array;
}

/**
 * Options for `bootstrap`.
 *
 * @category models
 * @since 0.3.0
 */
export interface BootstrapOptions extends IntervalOptions {
  readonly size: number;
  readonly statistic: Statistic;
  /** Default 9999, as SciPy. */
  readonly resamples?: number;
  readonly stream: Streams;
  /** Default `"bca"`. */
  readonly method?: "percentile" | "basic" | "bca";
}

/**
 * The bootstrap of `statistic` with an interval, as SciPy's `bootstrap`
 * (BCa by default). For a run split across workers, call `replicates` per
 * slice and `interval` on the joined result instead.
 *
 * @example
 * ```ts
 * import * as Random from "@thomasfosterau/effect-ext/Random"
 * import * as Resample from "@thomasfosterau/effect-statistics/Resample"
 *
 * const x = [2.1, 0.4, 1.7, 3.9, 0.8, 1.2, 5.6, 0.9, 1.4, 2.6]
 * const median = (indices: ArrayLike<number>) => {
 *   const v = globalThis.Array.from(indices, (i) => x[i] ?? 0).sort((a, b) => a - b)
 *   return (v[4]! + v[5]!) / 2
 * }
 * Resample.bootstrap({
 *   size: x.length,
 *   statistic: median,
 *   method: "percentile",
 *   stream: (i) => Random.philox(3, { stream: i }),
 * }).interval
 * ```
 *
 * @category bootstrap
 * @since 0.3.0
 */
export const bootstrap = (options: BootstrapOptions): Bootstrap => {
  const values = replicates({ ...options, resamples: options.resamples ?? 9999 });
  const estimate = options.statistic(Int32Array.from({ length: options.size }, (_, row) => row));
  const moments = Summary.accumulate(values);
  const method: IntervalMethod =
    options.method === "percentile" || options.method === "basic"
      ? { method: options.method }
      : { method: "bca", jackknife: Kernel.leaveOneOut(options.size, options.statistic) };
  return {
    estimate,
    bias: moments.mean - estimate,
    standardError: Math.sqrt(moments.m2 / (values.length - 1)),
    interval: interval(values, estimate, method, options),
    replicates: values,
  };
};

/**
 * A permutation or Monte Carlo test's result: the observed statistic, its
 * p-value, the null distribution, and whether that was enumerated exactly.
 *
 * @category models
 * @since 0.3.0
 */
export interface ResamplingTest {
  readonly statistic: number;
  readonly pValue: number;
  readonly exact: boolean;
  readonly null: Float64Array;
}

const pValue = (
  values: Float64Array,
  observed: number,
  alternative: Alternative,
  adjustment: number,
): number =>
  alternative === "twoSided"
    ? Math.min(
        1,
        2 *
          Math.min(
            Kernel.nullTail(values, observed, "less", adjustment),
            Kernel.nullTail(values, observed, "greater", adjustment),
          ),
      )
    : Kernel.nullTail(values, observed, alternative, adjustment);

const test = (
  values: Float64Array,
  observed: number,
  alternative: Alternative = "twoSided",
  exact = false,
): ResamplingTest => ({
  statistic: observed,
  pValue: pValue(values, observed, alternative, exact ? 0 : 1),
  exact,
  null: values,
});

const binomial = (firstCount: number, secondCount: number): number =>
  Math.round(Math.exp(Special.logChoose(firstCount, secondCount)));

/**
 * Options for `permutationTest`.
 *
 * @category models
 * @since 0.3.0
 */
export interface PermutationOptions {
  /** The sizes of the groups, in order. */
  readonly groups: ReadonlyArray<number>;
  /**
   * The statistic of an arrangement of the pooled observations: the first
   * `groups[0]` indices are the first group, and so on.
   */
  readonly statistic: Statistic;
  /** Random permutations to draw. Default 9999. Two groups with no more splits than this are enumerated exactly. */
  readonly permutations?: number;
  readonly stream: Streams;
  readonly alternative?: Alternative;
}

/**
 * A permutation test that independent groups share a distribution, as
 * SciPy's `permutation_test` with `permutation_type="independent"`. The
 * p-value counts the observed arrangement (exact) or adds one to both sides
 * of the ratio (random permutations).
 *
 * @example
 * ```ts
 * import * as Random from "@thomasfosterau/effect-ext/Random"
 * import * as Resample from "@thomasfosterau/effect-statistics/Resample"
 *
 * const pooled = [4.1, 5.2, 3.9, 4.8, 6.0, 6.3, 5.9, 7.1]
 * const meanOf = (ix: Int32Array, from: number, to: number) =>
 *   globalThis.Array.from(ix.subarray(from, to), (i) => pooled[i] ?? 0).reduce((s, v) => s + v, 0) / (to - from)
 * Resample.permutationTest({
 *   groups: [4, 4],
 *   statistic: (ix) => meanOf(ix, 0, 4) - meanOf(ix, 4, 8),
 *   stream: (i) => Random.philox(5, { stream: i }),
 * }).pValue // ≈ 0.029, exact over the 70 splits
 * ```
 *
 * @category permutation tests
 * @since 0.3.0
 */
export const permutationTest = (options: PermutationOptions): ResamplingTest => {
  const total = Array.reduce(options.groups, 0, (result, group) => result + group);
  const identity = Int32Array.from({ length: total }, (_, row) => row);
  const observed = options.statistic(identity);
  const permutations = options.permutations ?? 9999;
  const [size = 0, count = 0] = options.groups;
  if (options.groups.length === 2 && binomial(size + count, size) <= permutations) {
    return test(Kernel.splits(size, count, options.statistic), observed, options.alternative, true);
  }
  const buffer = new Int32Array(total);
  const values = Float64Array.from({ length: permutations }, (_, row) =>
    options.statistic(Kernel.shuffle(options.stream(row), buffer)),
  );
  return test(values, observed, options.alternative);
};

/**
 * Options for `pairedPermutationTest`.
 *
 * @category models
 * @since 0.3.0
 */
export interface PairedPermutationOptions {
  /** The number of pairs. */
  readonly size: number;
  /** The statistic with the pairs flagged `1` swapped. Reused between calls. */
  readonly statistic: (swapped: Uint8Array) => number;
  /** Random patterns to draw. Default 9999; with no more than 2^size, all are enumerated. */
  readonly permutations?: number;
  readonly stream: Streams;
  readonly alternative?: Alternative;
}

/**
 * A permutation test of paired observations, swapping within pairs, as
 * SciPy's `permutation_test` with `permutation_type="samples"`. For a
 * statistic of the differences, a swap flips a difference's sign.
 *
 * @example
 * ```ts
 * import * as Random from "@thomasfosterau/effect-ext/Random"
 * import * as Resample from "@thomasfosterau/effect-statistics/Resample"
 *
 * const d = [0.8, 1.6, -0.3, 2.1, 0.9, 1.2, -0.1]
 * Resample.pairedPermutationTest({
 *   size: d.length,
 *   statistic: (swapped) => d.reduce((s, v, i) => s + (swapped[i] === 1 ? -v : v), 0),
 *   stream: (i) => Random.philox(5, { stream: i }),
 * }).pValue // 0.0625, exact over the 128 patterns
 * ```
 *
 * @category permutation tests
 * @since 0.3.0
 */
export const pairedPermutationTest = (options: PairedPermutationOptions): ResamplingTest => {
  const observed = options.statistic(new Uint8Array(options.size));
  const permutations = options.permutations ?? 9999;
  if (2 ** options.size <= permutations) {
    return test(
      Kernel.allFlips(options.size, options.statistic),
      observed,
      options.alternative,
      true,
    );
  }
  const buffer = new Uint8Array(options.size);
  const values = Float64Array.from({ length: permutations }, (_, row) =>
    options.statistic(Kernel.flips(options.stream(row), buffer)),
  );
  return test(values, observed, options.alternative);
};

/**
 * Options for `monteCarloTest`.
 *
 * @category models
 * @since 0.3.0
 */
export interface MonteCarloTestOptions {
  /** The statistic on the data. */
  readonly observed: number;
  /** The statistic on one data set simulated under the null. */
  readonly simulate: (source: Source, simulation: number) => number;
  /** Default 9999. */
  readonly simulations?: number;
  readonly stream: Streams;
  readonly alternative?: Alternative;
}

/**
 * A Monte Carlo test: the observed statistic against its distribution in
 * data simulated under the null, as SciPy's `monte_carlo_test`, with
 * p-value `(1 + #as extreme) / (1 + simulations)`.
 *
 * @example
 * ```ts
 * import * as Random from "@thomasfosterau/effect-ext/Random"
 * import * as Resample from "@thomasfosterau/effect-statistics/Resample"
 *
 * // Is a maximum of 0.99 out of 5 uniforms surprising?
 * Resample.monteCarloTest({
 *   observed: 0.99,
 *   simulate: (source) => Math.max(...globalThis.Array.from({ length: 5 }, () => source.nextDouble())),
 *   alternative: "greater",
 *   stream: (i) => Random.philox(9, { stream: i }),
 * }).pValue // ≈ 0.049
 * ```
 *
 * @category Monte Carlo tests
 * @since 0.3.0
 */
export const monteCarloTest = (options: MonteCarloTestOptions): ResamplingTest =>
  test(
    Float64Array.from({ length: options.simulations ?? 9999 }, (_, row) =>
      options.simulate(options.stream(row), row),
    ),
    options.observed,
    options.alternative,
  );
