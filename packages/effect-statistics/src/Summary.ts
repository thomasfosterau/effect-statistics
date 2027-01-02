/**
 * Descriptive statistics over plain and typed arrays, including mergeable
 * moments, Hyndman–Fan quantiles, histograms, covariance, correlation,
 * Lorenz curves, Gini coefficients and grouped reductions.
 *
 * Any `NaN` observation, even with zero weight, makes all quantiles and
 * ECDF evaluations `NaN`. Grouped quantiles apply this rule per group.
 *
 * @example
 * ```ts
 * import * as Summary from "@thomasfosterau/effect-statistics/Summary"
 *
 * const incomes = [32_000, 45_000, 51_000, 60_000, 250_000]
 * Summary.median(incomes) // 51000
 * Summary.quantile(incomes, 0.9) // R's default, type 7
 * Summary.gini(incomes) // 0.45…
 * ```
 *
 * @since 0.2.0
 */
import * as Array from "effect/Array";
import * as Match from "effect/Match";
import * as Order from "effect/Order";
import * as Predicate from "effect/Predicate";
import * as Schema from "effect/Schema";
import * as Linalg from "./Linalg.ts";
import * as RankKernel from "./internal/rank.ts";
import * as Kernel from "./internal/summary.ts";

/**
 * Bad input to a summary, such as weights of the wrong length or a
 * probability outside `[0, 1]`. Thrown: it is a defect in the caller.
 *
 * @example
 * ```ts
 * import * as Summary from "@thomasfosterau/effect-statistics/Summary"
 *
 * try {
 *   Summary.quantile([1, 2, 3], 1.5)
 * } catch (error) {
 *   error instanceof Summary.SummaryError // true
 * }
 * ```
 *
 * @category errors
 * @since 0.2.0
 */
export class SummaryError extends Schema.TaggedError<
  SummaryError,
  { readonly brand: unique symbol }
>()("SummaryError", {
  /** The function, such as `"quantile"`. */
  operation: Schema.String,
  /** What was wrong. */
  reason: Schema.String,
}) {
  /** `"<operation>: <reason>"`. */
  override get message(): string {
    return `${this.operation}: ${this.reason}`;
  }
}

const require = (ok: boolean, operation: string, reason: string): void => {
  if (!ok) throw new SummaryError({ operation, reason });
};

const requireWeights = (
  operation: string,
  values: ArrayLike<number>,
  weights?: ArrayLike<number>,
): void => {
  if (weights === undefined) return;
  require(weights.length ===
    values.length, operation, `needs ${values.length} weights, got ${weights.length}`);
  require(globalThis.Array.from(weights).every(
    (weight) => weight >= 0 && Number.isFinite(weight),
  ), operation, "weights must be finite and >= 0");
};

const requireProbability = (operation: string, parameters: number) =>
  require(parameters >= 0 &&
    parameters <= 1, operation, `probabilities must be in [0, 1], got ${parameters}`);

/**
 * What weights mean, which decides the variance's bias correction (as Julia's
 * StatsBase): `"frequency"` weights count repeated observations,
 * `"analytic"` weights are inverse variances (such as group sizes behind
 * group means), `"probability"` weights are inverse sampling probabilities
 * (survey weights).
 *
 * @category models
 * @since 0.2.0
 */
export type WeightKind = "frequency" | "analytic" | "probability";

/**
 * Weighted central moments: an immutable, mergeable summary. Summarise
 * chunks (or workers' shares) separately and `combine` them: the result
 * equals summarising the concatenation.
 *
 * @category models
 * @since 0.2.0
 */
export interface Moments {
  /** The number of observations with positive weight. */
  readonly count: number;
  /** The sum of the weights. */
  readonly weight: number;
  /** The sum of the squared weights. */
  readonly weight2: number;
  /** The weighted mean. */
  readonly mean: number;
  /** `Σ w (x − mean)²`. */
  readonly m2: number;
  /** `Σ w (x − mean)³`. */
  readonly m3: number;
  /** `Σ w (x − mean)⁴`. */
  readonly m4: number;
}

/**
 * The moments of `values`, optionally weighted, in two passes (a corrected
 * mean, then central sums), so a large common offset costs no accuracy.
 *
 * Throws a `SummaryError` unless the weights match the values in length and
 * are finite and non-negative.
 *
 * @example
 * ```ts
 * import * as Summary from "@thomasfosterau/effect-statistics/Summary"
 *
 * const m = Summary.moments([2, 4, 4, 4, 5, 5, 7, 9])
 * m.mean // 5
 * Summary.variance(m) // 4.571…, with Bessel's correction
 * ```
 *
 * @category moments
 * @since 0.2.0
 */
export const moments = (values: ArrayLike<number>, weights?: ArrayLike<number>): Moments => {
  requireWeights("moments", values, weights);
  return Kernel.accumulate(values, weights);
};

/**
 * The moments of no observations: the identity of `combine`.
 *
 * @example
 * ```ts
 * import * as Summary from "@thomasfosterau/effect-statistics/Summary"
 *
 * Summary.empty.count // 0
 * ```
 *
 * @category moments
 * @since 0.2.0
 */
export const empty: Moments = Kernel.accumulate([], undefined);

/**
 * Merges two summaries, as if their observations had been summarised
 * together (Pébay's pairwise update). Associative, with `empty` as identity.
 *
 * @example
 * ```ts
 * import * as Summary from "@thomasfosterau/effect-statistics/Summary"
 *
 * const both = Summary.combine(Summary.moments([1, 2]), Summary.moments([3, 4]))
 * both.mean // 2.5
 * ```
 *
 * @category moments
 * @since 0.2.0
 */
export const combine: (a: Moments, b: Moments) => Moments = Kernel.combine;

/**
 * Adds one observation (with weight `weight`) to a summary.
 *
 * @example
 * ```ts
 * import * as Summary from "@thomasfosterau/effect-statistics/Summary"
 *
 * Summary.add(Summary.empty, 3).mean // 3
 * ```
 *
 * @category moments
 * @since 0.2.0
 */
export const add = (match: Moments, value: number, weight = 1): Moments =>
  weight === 0 ? match : Kernel.combine(match, Kernel.accumulate([value], [weight]));

/**
 * The variance from a summary. With no `kind` it treats observations as
 * unweighted (or frequency-weighted) and divides by `Σw − 1`; `"analytic"`
 * divides by `Σw − Σw²/Σw`, `"probability"` scales `m2/Σw` by `n/(n − 1)`.
 * `corrected: false` gives the population variance `m2 / Σw`.
 *
 * @example
 * ```ts
 * import * as Summary from "@thomasfosterau/effect-statistics/Summary"
 *
 * const m = Summary.moments([1, 2, 3, 4])
 * Summary.variance(m) // 1.666…
 * Summary.variance(m, { corrected: false }) // 1.25
 * ```
 *
 * @category moments
 * @since 0.2.0
 */
export const variance = (
  match: Moments,
  options: { readonly kind?: WeightKind; readonly corrected?: boolean } = {},
): number => {
  if (options.corrected === false) return match.m2 / match.weight;
  return Match.value(options.kind ?? "frequency").pipe(
    Match.when("analytic", () => match.m2 / (match.weight - match.weight2 / match.weight)),
    Match.when("probability", () => ((match.m2 / match.weight) * match.count) / (match.count - 1)),
    Match.when("frequency", () => match.m2 / (match.weight - 1)),
    Match.exhaustive,
  );
};

/**
 * The standard deviation: the root of `variance` with the same options.
 *
 * @example
 * ```ts
 * import * as Summary from "@thomasfosterau/effect-statistics/Summary"
 *
 * Summary.standardDeviation(Summary.moments([2, 4, 4, 4, 5, 5, 7, 9]), { corrected: false }) // 2
 * ```
 *
 * @category moments
 * @since 0.2.0
 */
export const standardDeviation = (
  match: Moments,
  options: { readonly kind?: WeightKind; readonly corrected?: boolean } = {},
): number => Math.sqrt(variance(match, options));

/**
 * The (population) skewness `g₁ = √W · m3 / m2^{3/2}`, as SciPy's
 * `skew(bias=True)`.
 *
 * @example
 * ```ts
 * import * as Summary from "@thomasfosterau/effect-statistics/Summary"
 *
 * Summary.skewness(Summary.moments([1, 2, 3])) // 0
 * ```
 *
 * @category moments
 * @since 0.2.0
 */
export const skewness = (match: Moments): number =>
  (Math.sqrt(match.weight) * match.m3) / match.m2 ** 1.5;

/**
 * The (population) excess kurtosis `W · m4 / m2² − 3`, as SciPy's
 * `kurtosis(bias=True)`.
 *
 * @example
 * ```ts
 * import * as Summary from "@thomasfosterau/effect-statistics/Summary"
 *
 * Summary.kurtosis(Summary.moments([1, 2, 3, 4])) // −1.36
 * ```
 *
 * @category moments
 * @since 0.2.0
 */
export const kurtosis = (match: Moments): number =>
  (match.weight * match.m4) / (match.m2 * match.m2) - 3;

/**
 * The mean of `values`, optionally weighted. A sample that holds an infinity
 * has that infinity as its mean, or `NaN` if it holds both.
 *
 * @example
 * ```ts
 * import * as Summary from "@thomasfosterau/effect-statistics/Summary"
 *
 * Summary.mean([1, 2, 3], [1, 1, 2]) // 2.25
 * ```
 *
 * @category moments
 * @since 0.2.0
 */
export const mean = (values: ArrayLike<number>, weights?: ArrayLike<number>): number =>
  weights === undefined ? Kernel.mean(Kernel.toFloat64(values)) : moments(values, weights).mean;

/**
 * A quantile definition: Hyndman and Fan's types 1–9, numbered as R's
 * `quantile(type = )`. Type 7 (linear interpolation, NumPy's default) is the
 * default; type 8 is median-unbiased; types 1–3 return sample values.
 *
 * @category models
 * @since 0.2.0
 */
export type QuantileType = 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9;

/**
 * The `p` quantile of `values` by Hyndman and Fan's `type` (default 7).
 * Selects the order statistics it needs in expected linear time, without
 * sorting or changing `values`.
 *
 * Throws a `SummaryError` unless `p` is in `[0, 1]`.
 *
 * @example
 * ```ts
 * import * as Summary from "@thomasfosterau/effect-statistics/Summary"
 *
 * Summary.quantile([1, 2, 3, 4], 0.25) // 1.75
 * Summary.quantile([1, 2, 3, 4], 0.25, 1) // 1
 * ```
 *
 * @category quantiles
 * @since 0.2.0
 */
export const quantile = (
  values: ArrayLike<number>,
  parameters: number,
  type: QuantileType = 7,
): number => {
  requireProbability("quantile", parameters);
  return Kernel.quantileInPlace(new Float64Array(values), parameters, type);
};

/**
 * Several quantiles at once, selecting each order statistic they need from
 * one copy in expected linear time, without sorting.
 *
 * Throws a `SummaryError` unless every probability is in `[0, 1]`.
 *
 * @example
 * ```ts
 * import * as Summary from "@thomasfosterau/effect-statistics/Summary"
 *
 * Summary.quantiles([5, 1, 4, 2, 3], [0.1, 0.5, 0.9]) // [1.4, 3, 4.6]
 * ```
 *
 * @category quantiles
 * @since 0.2.0
 */
export const quantiles = (
  values: ArrayLike<number>,
  ps: ArrayLike<number>,
  type: QuantileType = 7,
): Float64Array => {
  globalThis.Array.from(ps, (index) => requireProbability("quantiles", index));
  return Kernel.quantilesInPlace(new Float64Array(values), ps, type);
};

/**
 * The median (type 7, so the mean of the middle two for an even count), by
 * selection.
 *
 * @example
 * ```ts
 * import * as Summary from "@thomasfosterau/effect-statistics/Summary"
 *
 * Summary.median([3, 1, 4, 1, 5]) // 3
 * ```
 *
 * @category quantiles
 * @since 0.2.0
 */
export const median = (values: ArrayLike<number>): number => quantile(values, 0.5);

/**
 * The weighted `parameters` quantile by the inverted CDF: the smallest value whose
 * cumulative weight reaches `p · Σw` (NumPy's `quantile(weights=,
 * method="inverted_cdf")`). With equal weights it is type 1.
 *
 * Throws a `SummaryError` unless `parameters` is in `[0, 1]` and the weights match the
 * values and are finite and non-negative.
 *
 * @example
 * ```ts
 * import * as Summary from "@thomasfosterau/effect-statistics/Summary"
 *
 * // The median income, weighting each household by its size.
 * Summary.weightedQuantile([40_000, 60_000, 90_000], [4, 1, 1], 0.5) // 40000
 * ```
 *
 * @category quantiles
 * @since 0.2.0
 */
export const weightedQuantile = (
  values: ArrayLike<number>,
  weights: ArrayLike<number>,
  parameters: number,
): number => {
  requireProbability("weightedQuantile", parameters);
  requireWeights("weightedQuantile", values, weights);
  if (Kernel.hasNaN(values)) return Number.NaN;
  const total = globalThis.Array.from(weights).reduce((result, weight) => result + weight, 0);
  return Kernel.weightedQuantile(values, weights, Kernel.argsort(values), total, parameters);
};

/**
 * The (weighted) empirical CDF: a function giving the share of weight at or
 * below `x`, by binary search over a sorted copy.
 *
 * Throws a `SummaryError` unless the weights match the values and are finite
 * and non-negative.
 *
 * @example
 * ```ts
 * import * as Summary from "@thomasfosterau/effect-statistics/Summary"
 *
 * const F = Summary.ecdf([1, 2, 2, 3])
 * F(2) // 0.75
 * ```
 *
 * @category quantiles
 * @since 0.2.0
 */
export const ecdf = (
  values: ArrayLike<number>,
  weights?: ArrayLike<number>,
): ((x: number) => number) => {
  requireWeights("ecdf", values, weights);
  if (Kernel.hasNaN(values)) return () => Number.NaN;
  const order = Kernel.argsort(values);
  const sorted = Float64Array.from(order, (row) => values[row] ?? Number.NaN);
  const cumulative = new Float64Array(order.length);
  globalThis.Array.from(order).reduce(
    (total, row, index) => (cumulative[index] = total + (weights?.[row] ?? 1)),
    0,
  );
  const total = cumulative[order.length - 1] ?? 0;
  return (value) => {
    const count = Kernel.upperBound(sorted, value);
    return count === 0 ? 0 : (cumulative[count - 1] ?? 0) / total;
  };
};

/**
 * How to choose a histogram's bins: a count of equal-width bins, explicit
 * increasing edges, or a rule from the data (NumPy's names): `"sturges"`,
 * `"scott"`, `"fd"` (Freedman–Diaconis) or `"auto"` (Freedman–Diaconis held
 * above half the square-root rule's width, or Sturges if narrower).
 *
 * @category models
 * @since 0.2.0
 */
export type Bins = number | ArrayLike<number> | "sturges" | "scott" | "fd" | "auto";

/**
 * A histogram: `counts[i]` is the (weighted) count in `[edges[i],
 * edges[i + 1])`, the last bin closed.
 *
 * @category models
 * @since 0.2.0
 */
export interface Histogram {
  readonly edges: Float64Array;
  readonly counts: Float64Array;
}

const binCount = (
  values: ArrayLike<number>,
  rule: "sturges" | "scott" | "fd" | "auto",
  lo: number,
  hi: number,
) => {
  const count = values.length;
  const range = hi - lo;
  if (count === 0 || range === 0) return 1;
  const sd = Math.sqrt(variance(moments(values), { corrected: false }));
  const iqr = quantile(values, 0.75) - quantile(values, 0.25);
  const sturges = range / (Math.log2(count) + 1);
  const fd = (2 * iqr) / Math.cbrt(count);
  const width =
    rule === "sturges"
      ? sturges
      : rule === "scott"
        ? ((24 * Math.sqrt(Math.PI)) / count) ** (1 / 3) * sd
        : rule === "fd"
          ? fd
          : // NumPy's "auto": Freedman–Diaconis, kept from going below half the
            // square-root rule's width, unless Sturges is narrower.
            Math.min(Math.max(fd, range / Math.sqrt(count) / 2), sturges);
  return width > 0 ? Math.ceil(range / width) : 1;
};

/**
 * A histogram of `values`, with bins chosen as `bins` says (default
 * `"auto"`) over `range` (default the data's extent).
 *
 * Throws a `SummaryError` for a non-positive bin count, edges that don't
 * increase, or weights that don't match the values.
 *
 * @example
 * ```ts
 * import * as Summary from "@thomasfosterau/effect-statistics/Summary"
 *
 * Summary.histogram([1, 2, 2, 3, 3, 3], { bins: 3 }).counts // [1, 2, 3]
 * ```
 *
 * @category histograms
 * @since 0.2.0
 */
export const histogram = (
  values: ArrayLike<number>,
  options: {
    readonly bins?: Bins;
    readonly range?: readonly [number, number];
    readonly weights?: ArrayLike<number>;
  } = {},
): Histogram => {
  requireWeights("histogram", values, options.weights);
  const bins = options.bins ?? "auto";
  const edges =
    Predicate.isNumber(bins) || Predicate.isString(bins)
      ? uniformEdges(values, bins, options.range)
      : Float64Array.from(bins);
  require(edges.length >= 2 &&
    edges.every(
      (edge, index) => index === 0 || edge > (edges[index - 1] ?? -Infinity),
    ), "histogram", "edges must increase");
  return { edges, counts: Kernel.histogram(values, edges, options.weights) };
};

const uniformEdges = (
  values: ArrayLike<number>,
  bins: Exclude<Bins, ArrayLike<number>>,
  range?: readonly [number, number],
): Float64Array => {
  const [lo0, hi0] = range ?? Kernel.extent(values);
  // An empty sample or a single value gets the unit interval around it, as NumPy does.
  const [lo, hi] = !Number.isFinite(lo0)
    ? [0, 1]
    : lo0 === hi0
      ? [lo0 - 0.5, hi0 + 0.5]
      : [lo0, hi0];
  const inRange =
    range === undefined
      ? values
      : globalThis.Array.from(values).filter((value) => value >= lo && value <= hi);
  const count = Predicate.isNumber(bins) ? bins : binCount(inRange, bins, lo, hi);
  require(Number.isSafeInteger(count) &&
    count > 0, "histogram", `bin count must be a positive integer, got ${count}`);
  return Float64Array.from({ length: count + 1 }, (_, row) =>
    row === count ? hi : lo + (row * (hi - lo)) / count,
  );
};

/**
 * The (weighted) covariance of two equal-length arrays, with Bessel's
 * correction unless `corrected: false`.
 *
 * Throws a `SummaryError` unless the arrays (and weights) have the same
 * length.
 *
 * @example
 * ```ts
 * import * as Summary from "@thomasfosterau/effect-statistics/Summary"
 *
 * Summary.covariance([1, 2, 3], [1, 2, 4]) // 1.5
 * ```
 *
 * @category association
 * @since 0.2.0
 */
export const covariance = (
  design: ArrayLike<number>,
  responses: ArrayLike<number>,
  options: { readonly weights?: ArrayLike<number>; readonly corrected?: boolean } = {},
): number => {
  require(design.length ===
    responses.length, "covariance", `lengths differ: ${design.length} and ${responses.length}`);
  requireWeights("covariance", design, options.weights);
  const callback = (row: number) => options.weights?.[row] ?? 1;
  const mx = mean(design, options.weights);
  const my = mean(responses, options.weights);
  const { cross, total } = globalThis.Array.from(design).reduce(
    (acc, xi, index) => ({
      cross: acc.cross + callback(index) * (xi - mx) * ((responses[index] ?? Number.NaN) - my),
      total: acc.total + callback(index),
    }),
    { cross: 0, total: 0 },
  );
  return cross / (options.corrected === false ? total : total - 1);
};

/**
 * Pearson's correlation of two equal-length arrays, optionally weighted: in
 * `[-1, 1]`, or `NaN` when either is constant or holds a value that is not
 * finite.
 *
 * Throws a `SummaryError` unless the arrays (and weights) have the same
 * length.
 *
 * @example
 * ```ts
 * import * as Summary from "@thomasfosterau/effect-statistics/Summary"
 *
 * Summary.correlation([1, 2, 3], [2, 4, 6]) // 1
 * ```
 *
 * @category association
 * @since 0.2.0
 */
export const correlation = (
  design: ArrayLike<number>,
  responses: ArrayLike<number>,
  weights?: ArrayLike<number>,
): number => {
  require(design.length ===
    responses.length, "correlation", `lengths differ: ${design.length} and ${responses.length}`);
  requireWeights("correlation", design, weights);
  return weights === undefined
    ? Kernel.correlation(design, responses)
    : Kernel.weightedCorrelation(design, responses, weights);
};

/**
 * The covariance matrix of `columns` (one array per variable).
 *
 * Throws a `SummaryError` unless the columns have the same length.
 *
 * @example
 * ```ts
 * import * as Summary from "@thomasfosterau/effect-statistics/Summary"
 *
 * Summary.covarianceMatrix([[1, 2, 3], [1, 2, 4]])
 * ```
 *
 * @category association
 * @since 0.2.0
 */
export const covarianceMatrix = (
  columns: ReadonlyArray<ArrayLike<number>>,
  options: { readonly weights?: ArrayLike<number>; readonly corrected?: boolean } = {},
): Linalg.Matrix => {
  const length = columns.length;
  const entries = Array.flatMap(Array.range(0, length - 1), (row) =>
    Array.map(Array.range(0, length - 1), (column) =>
      column < row ? Number.NaN : covariance(columns[row] ?? [], columns[column] ?? [], options),
    ),
  );
  // Fill the lower triangle from the upper.
  const data = Float64Array.from(entries, (index, idx) => {
    const whole = Math.floor(idx / length);
    const remainder = idx % length;
    return remainder < whole ? (entries[remainder * length + whole] ?? Number.NaN) : index;
  });
  return length === 0 ? Linalg.make(0, 0) : Linalg.make(length, length, data);
};

/**
 * A Lorenz curve: `share[k]` of the total held by the poorest
 * `population[k]` of the population.
 *
 * @category models
 * @since 0.2.0
 */
export interface Lorenz {
  /** Cumulative population shares, from 0 to 1. */
  readonly population: Float64Array;
  /** Cumulative value shares, from 0 to 1. */
  readonly share: Float64Array;
}

/**
 * The Lorenz curve of `values`, each weighted by a population size (default
 * one): cumulative population shares and value shares, from `(0, 0)` to
 * `(1, 1)`.
 *
 * Throws a `SummaryError` unless the weights match the values and are finite
 * and non-negative.
 *
 * @example
 * ```ts
 * import * as Summary from "@thomasfosterau/effect-statistics/Summary"
 *
 * Summary.lorenz([1, 1, 2]).share // [0, 0.25, 0.5, 1]
 * ```
 *
 * @category inequality
 * @since 0.2.0
 */
export const lorenz = (values: ArrayLike<number>, weights?: ArrayLike<number>): Lorenz => {
  requireWeights("lorenz", values, weights);
  return Kernel.lorenz(values, weights);
};

/**
 * The Gini coefficient: twice the area between the Lorenz curve and the line
 * of equality. With weights it is the grouped Gini of group means weighted
 * by group sizes (the population-weighted Gini of a table).
 *
 * Throws a `SummaryError` unless the weights match the values and are finite
 * and non-negative.
 *
 * @example
 * ```ts
 * import * as Summary from "@thomasfosterau/effect-statistics/Summary"
 *
 * Summary.gini([1, 1, 1, 1]) // 0
 * Summary.gini([0, 0, 0, 1]) // 0.75
 * ```
 *
 * @category inequality
 * @since 0.2.0
 */
export const gini = (values: ArrayLike<number>, weights?: ArrayLike<number>): number =>
  Kernel.gini(lorenz(values, weights));

const requireKeys = (operation: string, keys: ArrayLike<number>, count: number, groups: number) => {
  require(keys.length === count, operation, `needs ${count} keys, got ${keys.length}`);
  require(Number.isSafeInteger(groups) &&
    groups >= 0, operation, `groups must be a non-negative integer, got ${groups}`);
};

/**
 * The (weighted) count of rows in each group, for integer `keys` in
 * `[0, groups)`; other keys are ignored.
 *
 * @example
 * ```ts
 * import * as Summary from "@thomasfosterau/effect-statistics/Summary"
 *
 * Summary.groupCount(new Int32Array([0, 1, 1, 2]), 3) // [1, 2, 1]
 * ```
 *
 * @category grouped
 * @since 0.2.0
 */
export const groupCount = (
  keys: ArrayLike<number>,
  groups: number,
  weights?: ArrayLike<number>,
): Float64Array => {
  requireKeys("groupCount", keys, weights?.length ?? keys.length, groups);
  return Kernel.groupSums(keys, groups, undefined, weights).weights;
};

/**
 * The (weighted) sum of `values` in each group.
 *
 * @example
 * ```ts
 * import * as Summary from "@thomasfosterau/effect-statistics/Summary"
 *
 * Summary.groupSum(new Int32Array([0, 1, 1]), [5, 2, 3], 2) // [5, 5]
 * ```
 *
 * @category grouped
 * @since 0.2.0
 */
export const groupSum = (
  keys: ArrayLike<number>,
  values: ArrayLike<number>,
  groups: number,
  weights?: ArrayLike<number>,
): Float64Array => {
  requireKeys("groupSum", keys, values.length, groups);
  requireWeights("groupSum", values, weights);
  return Kernel.groupSums(keys, groups, values, weights).sums;
};

/**
 * The (weighted) mean of `values` in each group; `NaN` for an empty group.
 *
 * @example
 * ```ts
 * import * as Summary from "@thomasfosterau/effect-statistics/Summary"
 *
 * // Mean income by region.
 * Summary.groupMean(new Int32Array([0, 1, 1]), [50, 40, 60], 2) // [50, 50]
 * ```
 *
 * @category grouped
 * @since 0.2.0
 */
export const groupMean = (
  keys: ArrayLike<number>,
  values: ArrayLike<number>,
  groups: number,
  weights?: ArrayLike<number>,
): Float64Array => {
  requireKeys("groupMean", keys, values.length, groups);
  requireWeights("groupMean", values, weights);
  const { sums, weights: totals } = Kernel.groupSums(keys, groups, values, weights);
  return sums.map((sum, index) => sum / (totals[index] ?? 0));
};

/**
 * The `parameters` quantile of `values` in each group (Hyndman–Fan `type`, default
 * 7); `NaN` for an empty group. One counting sort by key, then a selection
 * per group.
 *
 * @example
 * ```ts
 * import * as Summary from "@thomasfosterau/effect-statistics/Summary"
 *
 * // Median income by region.
 * Summary.groupQuantile(new Int32Array([0, 0, 0, 1]), [1, 5, 3, 7], 2, 0.5) // [3, 7]
 * ```
 *
 * @category grouped
 * @since 0.2.0
 */
export const groupQuantile = (
  keys: ArrayLike<number>,
  values: ArrayLike<number>,
  groups: number,
  parameters: number,
  type: QuantileType = 7,
): Float64Array => {
  requireKeys("groupQuantile", keys, values.length, groups);
  requireProbability("groupQuantile", parameters);
  const { sorted, starts } = Kernel.byGroup(keys, values, groups);
  return Float64Array.from({ length: groups }, (_, index) =>
    Kernel.quantileInPlace(
      sorted.subarray(starts[index] ?? 0, starts[index + 1] ?? 0),
      parameters,
      type,
    ),
  );
};

/**
 * How `ranks` treats ties: their mean rank, the lowest or highest, ranks
 * that skip no integers, or the order they appear in.
 *
 * @category ranks
 * @since 0.3.0
 */
export type TieMethod = RankKernel.TieMethod;

/**
 * The rank of each value, from 1, as SciPy's `rankdata` (default ties:
 * `"average"`). A `NaN` anywhere makes every rank `NaN`.
 *
 * @example
 * ```ts
 * import * as Summary from "@thomasfosterau/effect-statistics/Summary"
 *
 * Summary.ranks([30, 10, 20, 10]) // [4, 1.5, 3, 1.5]
 * Summary.ranks([30, 10, 20, 10], "dense") // [3, 1, 2, 1]
 * ```
 *
 * @category ranks
 * @since 0.3.0
 */
export const ranks = (values: ArrayLike<number>, ties: TieMethod = "average"): Float64Array =>
  RankKernel.ranks(values, ties);

/**
 * Each distinct value with how often it occurs, in ascending order of value.
 *
 * @category ranks
 * @since 0.3.0
 */
export interface Frequencies {
  readonly values: Float64Array;
  readonly counts: Float64Array;
  /** `counts` over the total. */
  readonly proportions: Float64Array;
}

/**
 * The distinct values and their counts and proportions.
 *
 * @example
 * ```ts
 * import * as Summary from "@thomasfosterau/effect-statistics/Summary"
 *
 * Summary.frequencies([2, 1, 2, 3, 2]) // values [1, 2, 3], counts [1, 3, 1], proportions [0.2, 0.6, 0.2]
 * ```
 *
 * @category ranks
 * @since 0.3.0
 */
export const frequencies = (values: ArrayLike<number>): Frequencies => {
  const sorted = Array.sort(globalThis.Array.from(values), Order.Number);
  const runs = Array.chop(sorted, (rest) => {
    const head = rest[0] ?? Number.NaN;
    const run = Array.takeWhile(rest, (value) => value === head);
    return [run, rest.slice(run.length)];
  });
  const count = sorted.length;
  return {
    values: Float64Array.from(runs, (run) => run[0] ?? Number.NaN),
    counts: Float64Array.from(runs, (run) => run.length),
    proportions: Float64Array.from(runs, (run) => run.length / count),
  };
};

/**
 * The most frequent value, the smallest of any tied (as SciPy's `mode`);
 * `NaN` for no values.
 *
 * @example
 * ```ts
 * import * as Summary from "@thomasfosterau/effect-statistics/Summary"
 *
 * Summary.mode([3, 1, 3, 2, 1]) // 1
 * ```
 *
 * @category ranks
 * @since 0.3.0
 */
export const mode = (values: ArrayLike<number>): number => {
  const frequenciesResult = frequencies(values);
  const best = Array.reduce(
    globalThis.Array.from(frequenciesResult.counts),
    -1,
    (total, third, index) =>
      total < 0 || third > (frequenciesResult.counts[total] ?? 0) ? index : total,
  );
  return frequenciesResult.values[best] ?? Number.NaN;
};

/**
 * The median absolute deviation from the median, scaled by `constant`
 * (default 1.4826, which makes it consistent for the normal's standard
 * deviation), as R's `mad`.
 *
 * @example
 * ```ts
 * import * as Summary from "@thomasfosterau/effect-statistics/Summary"
 *
 * Summary.medianAbsoluteDeviation([1, 2, 3, 4, 100], 1) // 1
 * ```
 *
 * @category robust
 * @since 0.3.0
 */
export const medianAbsoluteDeviation = (values: ArrayLike<number>, constant = 1.4826): number => {
  const centre = median(values);
  return constant * median(Float64Array.from(values, (index) => Math.abs(index - centre)));
};

/**
 * The interquartile range, `quantile(0.75) − quantile(0.25)` (type 7, as R's
 * `IQR`).
 *
 * @example
 * ```ts
 * import * as Summary from "@thomasfosterau/effect-statistics/Summary"
 *
 * Summary.interquartileRange([1, 2, 3, 4, 5, 6, 7, 8]) // 3.5
 * ```
 *
 * @category robust
 * @since 0.3.0
 */
export const interquartileRange = (values: ArrayLike<number>): number => {
  const [lower = Number.NaN, upper = Number.NaN] = quantiles(values, [0.25, 0.75]);
  return upper - lower;
};

const cut = (count: number, proportion: number) => Math.floor(count * proportion);

/**
 * The mean after dropping `⌊n · proportion⌋` values from each end, as R's
 * `mean(x, trim = proportion)`; the median at a proportion of 0.5. `NaN` if
 * any value is, even one that would be dropped.
 *
 * @example
 * ```ts
 * import * as Summary from "@thomasfosterau/effect-statistics/Summary"
 *
 * Summary.trimmedMean([1, 2, 3, 4, 100], 0.2) // 3
 * ```
 *
 * @category robust
 * @since 0.3.0
 */
export const trimmedMean = (values: ArrayLike<number>, proportion: number): number => {
  if (proportion >= 0.5) return median(values);
  if (Kernel.hasNaN(values)) return Number.NaN;
  const sorted = Kernel.sortedCopy(values);
  const count = cut(sorted.length, proportion);
  const kept = sorted.subarray(count, sorted.length - count);
  return kept.reduce((total, value) => total + value, 0) / kept.length;
};

/**
 * The mean after replacing the `⌊n · proportion⌋` smallest and largest
 * values with the nearest value kept, as SciPy's `mstats.winsorize`. `NaN` if
 * any value is.
 *
 * @example
 * ```ts
 * import * as Summary from "@thomasfosterau/effect-statistics/Summary"
 *
 * Summary.winsorizedMean([1, 2, 3, 4, 100], 0.2) // (2 + 2 + 3 + 4 + 4) / 5
 * ```
 *
 * @category robust
 * @since 0.3.0
 */
export const winsorizedMean = (values: ArrayLike<number>, proportion: number): number => {
  if (Kernel.hasNaN(values)) return Number.NaN;
  const sorted = Kernel.sortedCopy(values);
  const firstCount = sorted.length;
  const secondCount = cut(firstCount, proportion);
  const lo = sorted[secondCount] ?? Number.NaN;
  const hi = sorted[firstCount - 1 - secondCount] ?? Number.NaN;
  return sorted.reduce((total, value) => total + Math.min(hi, Math.max(lo, value)), 0) / firstCount;
};

/**
 * The sample autocorrelations at lags `0 … maxLag`, about the mean and
 * divided by `n`, as R's `acf`.
 *
 * @example
 * ```ts
 * import * as Summary from "@thomasfosterau/effect-statistics/Summary"
 *
 * Summary.autocorrelation([1, 3, 2, 4, 3, 5], 2) // [1, …, …]
 * ```
 *
 * @category time series
 * @since 0.3.0
 */
export const autocorrelation = (values: ArrayLike<number>, maxLag: number): Float64Array =>
  RankKernel.autocorrelation(values, Math.min(maxLag, values.length - 1));

/**
 * The sample partial autocorrelations at lags `1 … maxLag`, by the
 * Durbin–Levinson recursion on the autocorrelations, as R's `pacf`.
 *
 * @example
 * ```ts
 * import * as Summary from "@thomasfosterau/effect-statistics/Summary"
 *
 * Summary.partialAutocorrelation([1, 3, 2, 4, 3, 5], 2)
 * ```
 *
 * @category time series
 * @since 0.3.0
 */
export const partialAutocorrelation = (values: ArrayLike<number>, maxLag: number): Float64Array => {
  const lag = Math.min(maxLag, values.length - 1);
  return RankKernel.partialAutocorrelation(RankKernel.autocorrelation(values, lag), lag);
};
