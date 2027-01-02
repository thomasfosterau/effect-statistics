/**
 * Classical tests and intervals, matching R: t-tests, χ² tests, rank tests,
 * ANOVA, proportion and exact tests, normality tests, correlation tests,
 * multiple-testing corrections, and intervals for a proportion.
 *
 * @since 0.2.0
 */
import * as Array from "effect/Array";
import * as Result from "effect/Result";
import * as Schema from "effect/Schema";
import * as Distribution from "./Distribution.ts";
import * as Kernel from "./internal/classical.ts";
import * as Ks from "./internal/ks.ts";
import * as Special from "./internal/special.ts";
import * as Summary from "./internal/summary.ts";
import * as Linalg from "./Linalg.ts";

/**
 * The alternative hypothesis: the parameter differs from the null value,
 * or is less, or greater.
 *
 * @category models
 * @since 0.2.0
 */
export type Alternative = "twoSided" | "less" | "greater";

/**
 * Options shared by the t-tests.
 *
 * @category models
 * @since 0.2.0
 */
export interface TTestOptions {
  /** The null value of the mean (or difference). Default 0. */
  readonly mu?: number;
  readonly alternative?: Alternative;
  /** The confidence interval's level. Default 0.95. */
  readonly level?: number;
}

/**
 * A t-test's result, with the confidence interval for the mean (or
 * difference) on the side the alternative names.
 *
 * @category models
 * @since 0.2.0
 */
export interface TTest {
  readonly statistic: number;
  readonly df: number;
  readonly pValue: number;
  readonly estimate: number;
  readonly lower: number;
  readonly upper: number;
}

const sum = (xs: ArrayLike<number>): number =>
  Array.reduce(globalThis.Array.from(xs), 0, (total, value) => total + value);

const meanVariance = (xs: ArrayLike<number>) => {
  const count = xs.length;
  const mean = sum(xs) / count;
  const variance =
    Array.reduce(globalThis.Array.from(xs), 0, (total, value) => total + (value - mean) ** 2) /
    (count - 1);
  return { n: count, mean, variance };
};

const tResult = (
  estimate: number,
  standardError: number,
  df: number,
  options: TTestOptions,
): TTest => {
  const alternative = options.alternative ?? "twoSided";
  const level = options.level ?? 0.95;
  const univariate = Distribution.studentT(df);
  const statistic = (estimate - (options.mu ?? 0)) / standardError;
  if (alternative === "less") {
    return {
      statistic,
      df,
      pValue: univariate.cdf(statistic),
      estimate,
      lower: Number.NEGATIVE_INFINITY,
      upper: estimate + univariate.quantile(level) * standardError,
    };
  }
  if (alternative === "greater") {
    return {
      statistic,
      df,
      pValue: univariate.survival(statistic),
      estimate,
      lower: estimate - univariate.quantile(level) * standardError,
      upper: Number.POSITIVE_INFINITY,
    };
  }
  const half = univariate.quantile((1 + level) / 2) * standardError;
  return {
    statistic,
    df,
    pValue: Math.min(1, 2 * univariate.survival(Math.abs(statistic))),
    estimate,
    lower: estimate - half,
    upper: estimate + half,
  };
};

/**
 * One-sample t-test of the mean of `x`, as R's `t.test(x)`.
 *
 * @example
 * ```ts
 * import * as Test from "@thomasfosterau/effect-statistics/Test"
 *
 * Test.tTest([5.1, 4.9, 5.6, 5.8, 6.0, 5.2], { mu: 5 }).pValue // ≈ 0.08
 * ```
 *
 * @category t-tests
 * @since 0.2.0
 */
export const tTest = (design: ArrayLike<number>, options: TTestOptions = {}): TTest => {
  const { mean, n: count, variance } = meanVariance(design);
  return tResult(mean, Math.sqrt(variance / count), count - 1, options);
};

/**
 * Two-sample t-test of `mean(x) − mean(y)`: Welch's by default, or with a
 * pooled variance when `equalVariance` is set, as R's `t.test(x, y)`.
 *
 * @example
 * ```ts
 * import * as Test from "@thomasfosterau/effect-statistics/Test"
 *
 * Test.twoSampleTTest([5.1, 4.9, 5.6, 5.8], [4.2, 4.8, 4.4, 5.0, 4.6]).pValue
 * ```
 *
 * @category t-tests
 * @since 0.2.0
 */
export const twoSampleTTest = (
  design: ArrayLike<number>,
  responses: ArrayLike<number>,
  options: TTestOptions & { readonly equalVariance?: boolean } = {},
): TTest => {
  const firstMeanVarianceResult = meanVariance(design);
  const secondMeanVarianceResult = meanVariance(responses);
  const estimate = firstMeanVarianceResult.mean - secondMeanVarianceResult.mean;
  if (options.equalVariance === true) {
    const df = firstMeanVarianceResult.n + secondMeanVarianceResult.n - 2;
    const pooled =
      ((firstMeanVarianceResult.n - 1) * firstMeanVarianceResult.variance +
        (secondMeanVarianceResult.n - 1) * secondMeanVarianceResult.variance) /
      df;
    return tResult(
      estimate,
      Math.sqrt(pooled * (1 / firstMeanVarianceResult.n + 1 / secondMeanVarianceResult.n)),
      df,
      options,
    );
  }
  const va = firstMeanVarianceResult.variance / firstMeanVarianceResult.n;
  const vb = secondMeanVarianceResult.variance / secondMeanVarianceResult.n;
  const df =
    (va + vb) ** 2 /
    (va ** 2 / (firstMeanVarianceResult.n - 1) + vb ** 2 / (secondMeanVarianceResult.n - 1));
  return tResult(estimate, Math.sqrt(va + vb), df, options);
};

/**
 * Paired t-test of the mean of `x − y`, as R's `t.test(x, y, paired = TRUE)`.
 *
 * @example
 * ```ts
 * import * as Test from "@thomasfosterau/effect-statistics/Test"
 *
 * Test.pairedTTest([12.1, 11.4, 13.0, 12.6], [11.2, 11.0, 12.1, 12.4]).estimate // ≈ 0.6
 * ```
 *
 * @category t-tests
 * @since 0.2.0
 */
export const pairedTTest = (
  design: ArrayLike<number>,
  responses: ArrayLike<number>,
  options: TTestOptions = {},
): TTest =>
  tTest(
    Float64Array.from(design, (index, row) => index - (responses[row] ?? Number.NaN)),
    options,
  );

/**
 * A chi-squared test's result, with the expected counts under the null.
 *
 * @category models
 * @since 0.2.0
 */
export interface ChiSquared {
  readonly statistic: number;
  readonly df: number;
  readonly pValue: number;
  readonly expected: Float64Array;
}

const chiSquaredSurvival = (statistic: number, df: number): number =>
  Special.gammaQ(df / 2, statistic / 2);

/**
 * Pearson's goodness-of-fit test of `observed` counts against
 * `probabilities` (uniform by default, rescaled to sum to one), as R's
 * `chisq.test(x, p = …)`.
 *
 * @example
 * ```ts
 * import * as Test from "@thomasfosterau/effect-statistics/Test"
 *
 * Test.chiSquaredGoodnessOfFit([18, 30, 25, 27], [0.2, 0.3, 0.25, 0.25]).pValue // ≈ 0.95
 * ```
 *
 * @category chi-squared
 * @since 0.2.0
 */
export const chiSquaredGoodnessOfFit = (
  observed: ArrayLike<number>,
  probabilities?: ArrayLike<number>,
): ChiSquared => {
  const length = observed.length;
  const total = sum(observed);
  const weights = probabilities ?? new Float64Array(length).fill(1);
  const scale = sum(weights);
  const expected = Float64Array.from(weights, (index) => (total * index) / scale);
  const statistic = Array.reduce(
    globalThis.Array.from(observed),
    0,
    (result, offset, index) =>
      result + (offset - (expected[index] ?? 0)) ** 2 / (expected[index] ?? 1),
  );
  return { statistic, df: length - 1, pValue: chiSquaredSurvival(statistic, length - 1), expected };
};

/**
 * Pearson's test of independence of a contingency table's rows and
 * columns, as R's `chisq.test(table)`: with Yates's continuity correction for
 * a 2 × 2 table unless `correct` is false. `expected` is row-major.
 *
 * @example
 * ```ts
 * import * as Test from "@thomasfosterau/effect-statistics/Test"
 *
 * Test.chiSquaredIndependence([[15, 6], [8, 13]]).pValue // ≈ 0.063, Yates-corrected
 * ```
 *
 * @category chi-squared
 * @since 0.2.0
 */
export const chiSquaredIndependence = (
  table: ReadonlyArray<ArrayLike<number>>,
  options: { readonly correct?: boolean } = {},
): ChiSquared => {
  const rows = Array.map(table, (row) => globalThis.Array.from(row));
  const firstLength = rows.length;
  const secondLength = rows[0]?.length ?? 0;
  const rowSums = Array.map(rows, sum);
  const colSums = Array.makeBy(Math.max(secondLength, 1), (innerIndex) =>
    sum(Array.map(rows, (row) => row[innerIndex] ?? 0)),
  );
  const total = sum(rowSums);
  const expected = Float64Array.from(
    Array.flatMap(rows, (_, index) =>
      Array.map(colSums, (cs) => ((rowSums[index] ?? 0) * cs) / total),
    ),
  );
  const observed = Array.flatten(rows);
  const yates =
    firstLength === 2 && secondLength === 2 && options.correct !== false
      ? Math.min(
          0.5,
          ...Array.map(observed, (offset, index) => Math.abs(offset - (expected[index] ?? 0))),
        )
      : 0;
  const statistic = Array.reduce(
    observed,
    0,
    (result, offset, index) =>
      result + (Math.abs(offset - (expected[index] ?? 0)) - yates) ** 2 / (expected[index] ?? 1),
  );
  const df = (firstLength - 1) * (secondLength - 1);
  return { statistic, df, pValue: chiSquaredSurvival(statistic, df), expected };
};

/**
 * A Kolmogorov–Smirnov test's result: whether the p-value is exact or from
 * the limiting distribution.
 *
 * @category models
 * @since 0.2.0
 */
export interface KolmogorovSmirnov {
  readonly statistic: number;
  readonly pValue: number;
  readonly exact: boolean;
}

const clampP = (probability: number): number => Math.min(1, Math.max(0, probability));

/**
 * The two-sided one-sample Kolmogorov–Smirnov test of `design` against a
 * continuous `cdf`, as R's `ks.test(x, cdf)`: the exact distribution
 * (Marsaglia, Tsang and Wang) below 100 observations unless `exact` says
 * otherwise, Kolmogorov's limit above. Assumes no ties.
 *
 * @example
 * ```ts
 * import * as Distribution from "@thomasfosterau/effect-statistics/Distribution"
 * import * as Test from "@thomasfosterau/effect-statistics/Test"
 *
 * Test.kolmogorovSmirnov([0.1, -0.4, 1.3, 0.8, -1.1, 0.2], Distribution.normal().cdf).pValue
 * ```
 *
 * @category distribution tests
 * @since 0.2.0
 */
export const kolmogorovSmirnov = (
  design: ArrayLike<number>,
  cdf: (x: number) => number,
  options: { readonly exact?: boolean } = {},
): KolmogorovSmirnov => {
  const count = design.length;
  const statistic = Ks.oneSampleStatistic(Summary.sortedNaNFirst(design), cdf);
  const exact = options.exact ?? count < 100;
  const pValue = exact
    ? Ks.kolmogorovExactUpper(count, statistic)
    : Ks.kolmogorovLimitUpper(Math.sqrt(count) * statistic);
  return { statistic, pValue: clampP(pValue), exact };
};

/**
 * The two-sided two-sample Kolmogorov–Smirnov test, as R's `ks.test(x, y)`:
 * exact (by counting lattice paths) when `m · n < 10000` unless `exact`
 * says otherwise, Kolmogorov's limit above. Assumes no ties. A `NaN` in
 * either sample makes the statistic and p-value `NaN`.
 *
 * @example
 * ```ts
 * import * as Test from "@thomasfosterau/effect-statistics/Test"
 *
 * Test.kolmogorovSmirnovTwoSample([0.1, 0.5, 0.9, 1.4], [1.2, 1.8, 2.2, 2.5, 3.1]).pValue
 * ```
 *
 * @category distribution tests
 * @since 0.2.0
 */
export const kolmogorovSmirnovTwoSample = (
  design: ArrayLike<number>,
  responses: ArrayLike<number>,
  options: { readonly exact?: boolean } = {},
): KolmogorovSmirnov => {
  const firstCount = design.length;
  const secondCount = responses.length;
  const statistic = Ks.twoSampleStatistic(
    Summary.sortedNaNFirst(design),
    Summary.sortedNaNFirst(responses),
  );
  const exact = options.exact ?? firstCount * secondCount < 10_000;
  const pValue = exact
    ? Ks.smirnovExactUpper(firstCount, secondCount, statistic)
    : Ks.kolmogorovLimitUpper(
        Math.sqrt((firstCount * secondCount) / (firstCount + secondCount)) * statistic,
      );
  return { statistic, pValue: clampP(pValue), exact };
};

/**
 * A confidence interval.
 *
 * @category models
 * @since 0.2.0
 */
export interface Interval {
  readonly lower: number;
  readonly upper: number;
}

/**
 * The Wilson score interval for a proportion, as R's
 * `prop.test(x, n, correct = …)$conf.int`: without the continuity
 * correction unless `correct` is set.
 *
 * @example
 * ```ts
 * import * as Test from "@thomasfosterau/effect-statistics/Test"
 *
 * Test.wilson(7, 20) // { lower: ≈ 0.181, upper: ≈ 0.567 }
 * ```
 *
 * @category intervals
 * @since 0.2.0
 */
export const wilson = (
  successes: number,
  trials: number,
  options: { readonly level?: number; readonly correct?: boolean } = {},
): Interval => {
  const currentTrials = trials;
  const estimate = successes / currentTrials;
  const zScore = Special.normalQuantile((1 + (options.level ?? 0.95)) / 2);
  const yates =
    options.correct === true ? Math.min(0.5, Math.abs(successes - currentTrials / 2)) : 0;
  const z22n = (zScore * zScore) / (2 * currentTrials);
  const bound = (probability: number, sign: number) =>
    (probability +
      z22n +
      sign *
        zScore *
        Math.sqrt((probability * (1 - probability)) / currentTrials + z22n / (2 * currentTrials))) /
    (1 + 2 * z22n);
  const high = estimate + yates / currentTrials;
  const low = estimate - yates / currentTrials;
  return { lower: low <= 0 ? 0 : bound(low, -1), upper: high >= 1 ? 1 : bound(high, 1) };
};

/**
 * The Clopper–Pearson ("exact") interval for a proportion, from beta
 * quantiles, as R's `binom.test(x, n)$conf.int`.
 *
 * @example
 * ```ts
 * import * as Test from "@thomasfosterau/effect-statistics/Test"
 *
 * Test.clopperPearson(7, 20) // { lower: ≈ 0.154, upper: ≈ 0.592 }
 * ```
 *
 * @category intervals
 * @since 0.2.0
 */
export const clopperPearson = (
  successes: number,
  trials: number,
  options: { readonly level?: number } = {},
): Interval => {
  const alpha = 1 - (options.level ?? 0.95);
  return {
    lower:
      successes <= 0 ? 0 : Distribution.beta(successes, trials - successes + 1).quantile(alpha / 2),
    upper:
      successes >= trials
        ? 1
        : Distribution.beta(successes + 1, trials - successes).quantile(1 - alpha / 2),
  };
};

/**
 * A test's statistic and p-value, as a `Schema` so results can be stored and
 * sent.
 *
 * @category models
 * @since 0.3.0
 */
export const Outcome = Schema.Struct({ statistic: Schema.Finite, pValue: Schema.Finite });

/**
 * @category models
 * @since 0.3.0
 */
export type Outcome = typeof Outcome.Type;

/**
 * A test whose statistic has a reference distribution with `df` degrees of
 * freedom.
 *
 * @category models
 * @since 0.3.0
 */
export const OutcomeWithDf = Schema.Struct({
  statistic: Schema.Finite,
  pValue: Schema.Finite,
  df: Schema.Finite,
});

/**
 * @category models
 * @since 0.3.0
 */
export type OutcomeWithDf = typeof OutcomeWithDf.Type;

/**
 * A correlation test: the coefficient as `estimate`.
 *
 * @category models
 * @since 0.3.0
 */
export const Correlation = Schema.Struct({
  statistic: Schema.Finite,
  pValue: Schema.Finite,
  estimate: Schema.Finite,
});

/**
 * @category models
 * @since 0.3.0
 */
export type Correlation = typeof Correlation.Type;

/**
 * Options for the rank tests.
 *
 * @category models
 * @since 0.3.0
 */
export interface RankTestOptions {
  readonly alternative?: Alternative;
  /** The null location shift. Default 0. */
  readonly mu?: number;
  /** Continuity correction in the normal approximation. Default true. */
  readonly correct?: boolean;
  /** The exact null distribution; default below 50 observations (per sample), and only without ties. */
  readonly exact?: boolean;
}

const normalTail = (zScore: number, alternative: Alternative): number =>
  alternative === "less"
    ? Special.normalCdf(zScore)
    : alternative === "greater"
      ? Special.normalCdf(-zScore)
      : 2 * Math.min(Special.normalCdf(zScore), Special.normalCdf(-zScore));

const correction = (zScore: number, options: RankTestOptions): number => {
  if (options.correct === false) return 0;
  const alternative = options.alternative ?? "twoSided";
  return alternative === "less" ? -0.5 : alternative === "greater" ? 0.5 : Math.sign(zScore) * 0.5;
};

/**
 * An exact p-value from a symmetric discrete null with mean `centre`. The upper
 * tail is the mirrored lower one: `1 −` the CDF would cancel to 0.
 */
const exactTail = (
  counts: Float64Array,
  statistic: number,
  centre: number,
  alternative: Alternative,
): number => {
  const lower = () => Kernel.lowerTail(counts, statistic);
  const upper = () => Kernel.lowerTail(counts, 2 * centre - statistic);
  if (alternative === "less") return lower();
  if (alternative === "greater") return upper();
  return Math.min(1, 2 * (statistic > centre ? upper() : lower()));
};

const hasTies = (design: ArrayLike<number>): boolean =>
  Array.some(Kernel.tieSizes(design), (tieSize) => tieSize > 1);

/**
 * The Mann–Whitney U (Wilcoxon rank-sum) test of a location shift between
 * `design` and `responses`, as R's `wilcox.test(x, y)`. The statistic is R's `W`, the
 * U of `design`. Exact without ties when both samples are under 50, otherwise
 * the normal approximation with the tie correction. A `NaN` in either sample
 * makes the statistic and p-value `NaN`.
 *
 * @example
 * ```ts
 * import * as Test from "@thomasfosterau/effect-statistics/Test"
 *
 * Test.mannWhitney([1.1, 2.3, 0.4, 1.9], [2.8, 3.1, 2.2, 4.0, 3.6]).pValue // ≈ 0.032
 * ```
 *
 * @category rank tests
 * @since 0.3.0
 */
export const mannWhitney = (
  design: ArrayLike<number>,
  responses: ArrayLike<number>,
  options: RankTestOptions = {},
): Outcome => {
  const firstCount = design.length;
  const secondCount = responses.length;
  const mu = options.mu ?? 0;
  const pooled = Float64Array.from([
    ...globalThis.Array.from(design, (index) => index - mu),
    ...globalThis.Array.from(responses),
  ]);
  const ranksResult = Kernel.ranks(pooled);
  const statistic = sum(ranksResult.subarray(0, firstCount)) - (firstCount * (firstCount + 1)) / 2;
  const alternative = options.alternative ?? "twoSided";
  if ((options.exact ?? (firstCount < 50 && secondCount < 50)) && !hasTies(pooled)) {
    const pValue = exactTail(
      Kernel.mannWhitneyCounts(firstCount, secondCount),
      statistic,
      (firstCount * secondCount) / 2,
      alternative,
    );
    return { statistic, pValue };
  }
  const difference = statistic - (firstCount * secondCount) / 2;
  const sigma = Math.sqrt(
    ((firstCount * secondCount) / 12) *
      (firstCount +
        secondCount +
        1 -
        Kernel.tieSum(ranksResult) / ((firstCount + secondCount) * (firstCount + secondCount - 1))),
  );
  return {
    statistic,
    pValue: normalTail((difference - correction(difference, options)) / sigma, alternative),
  };
};

/**
 * The Wilcoxon signed-rank test of `x` (or of differences) about `mu`, as
 * R's `wilcox.test(x)`. The statistic is `V`, the sum of the positive ranks;
 * zeros are dropped. Exact below 50 observations without ties or zeros,
 * otherwise the normal approximation with the tie correction. A `NaN` makes
 * the statistic and p-value `NaN`.
 *
 * @example
 * ```ts
 * import * as Test from "@thomasfosterau/effect-statistics/Test"
 *
 * Test.wilcoxonSignedRank([0.8, 1.6, -0.3, 2.1, 0.9, 1.2, -0.1]).pValue // 0.078125
 * ```
 *
 * @category rank tests
 * @since 0.3.0
 */
export const wilcoxonSignedRank = (
  design: ArrayLike<number>,
  options: RankTestOptions = {},
): Outcome => {
  const mu = options.mu ?? 0;
  const shifted = Array.map(globalThis.Array.from(design), (variance) => variance - mu);
  const dimensions = Array.filter(shifted, (variance) => variance !== 0);
  const count = dimensions.length;
  const ranksResult = Kernel.ranks(Array.map(dimensions, Math.abs));
  const statistic = Array.reduce(dimensions, 0, (total, variance, index) =>
    // Every rank is NaN when any value is, so none may be skipped.
    variance > 0 || Number.isNaN(variance) ? total + (ranksResult[index] ?? 0) : total,
  );
  const alternative = options.alternative ?? "twoSided";
  const centre = (count * (count + 1)) / 4;
  if (
    (options.exact ?? count < 50) &&
    !hasTies(ranksResult) &&
    dimensions.length === shifted.length
  ) {
    return {
      statistic,
      pValue: exactTail(Kernel.signedRankCounts(count), statistic, centre, alternative),
    };
  }
  const difference = statistic - centre;
  const sigma = Math.sqrt(
    (count * (count + 1) * (2 * count + 1)) / 24 - Kernel.tieSum(ranksResult) / 48,
  );
  return {
    statistic,
    pValue: normalTail((difference - correction(difference, options)) / sigma, alternative),
  };
};

/**
 * The paired Wilcoxon signed-rank test of `x − y`, as R's
 * `wilcox.test(x, y, paired = TRUE)`. A `NaN` in either sample makes the
 * statistic and p-value `NaN`.
 *
 * @example
 * ```ts
 * import * as Test from "@thomasfosterau/effect-statistics/Test"
 *
 * Test.pairedWilcoxon([5.1, 4.8, 6.0, 5.5, 5.9], [4.6, 4.9, 5.2, 5.0, 5.1]).statistic // 14
 * ```
 *
 * @category rank tests
 * @since 0.3.0
 */
export const pairedWilcoxon = (
  design: ArrayLike<number>,
  responses: ArrayLike<number>,
  options: RankTestOptions = {},
): Outcome =>
  wilcoxonSignedRank(
    Array.map(
      globalThis.Array.from(design),
      (variance, index) => variance - (responses[index] ?? 0),
    ),
    options,
  );

/**
 * The Kruskal–Wallis rank-sum test that `groups` share a distribution, as
 * R's `kruskal.test`: H with the tie correction, against χ² with k − 1 df.
 * A `NaN` in any group makes H and the p-value `NaN`.
 *
 * @example
 * ```ts
 * import * as Test from "@thomasfosterau/effect-statistics/Test"
 *
 * Test.kruskalWallis([[2.9, 3.0, 2.5, 2.6, 3.2], [3.8, 2.7, 4.0, 2.4], [2.8, 3.4, 3.7, 2.2, 2.0]]).pValue // ≈ 0.68
 * ```
 *
 * @category rank tests
 * @since 0.3.0
 */
export const kruskalWallis = (groups: ReadonlyArray<ArrayLike<number>>): OutcomeWithDf => {
  const pooled = Array.flatMap(groups, (group) => globalThis.Array.from(group));
  const total = pooled.length;
  const ranksResult = Kernel.ranks(pooled);
  const { h: step } = Array.reduce(groups, { h: 0, start: 0 }, (acc, group) => ({
    h: acc.h + sum(ranksResult.subarray(acc.start, acc.start + group.length)) ** 2 / group.length,
    start: acc.start + group.length,
  }));
  const statistic =
    ((12 * step) / (total * (total + 1)) - 3 * (total + 1)) /
    (1 - Kernel.tieSum(ranksResult) / (total ** 3 - total));
  const df = groups.length - 1;
  return { statistic, pValue: chiSquaredSurvival(statistic, df), df };
};

/**
 * One term of an analysis-of-variance table.
 *
 * @category models
 * @since 0.3.0
 */
export const AnovaTerm = Schema.Struct({
  term: Schema.String,
  df: Schema.Finite,
  sumSq: Schema.Finite,
  meanSq: Schema.Finite,
  statistic: Schema.Finite,
  pValue: Schema.Finite,
});

/**
 * @category models
 * @since 0.3.0
 */
export type AnovaTerm = typeof AnovaTerm.Type;

/**
 * An analysis-of-variance table: each term's F test, then the residual.
 *
 * @category models
 * @since 0.3.0
 */
export const Anova = Schema.Struct({
  terms: Schema.Array(AnovaTerm),
  residual: Schema.Struct({ df: Schema.Finite, sumSq: Schema.Finite, meanSq: Schema.Finite }),
});

/**
 * @category models
 * @since 0.3.0
 */
export type Anova = typeof Anova.Type;

const fSurvival = (density: number, d1: number, d2: number): number =>
  Special.betaI(d2 / 2, d1 / 2, d2 / (d2 + d1 * density));

const anovaTable = (
  terms: ReadonlyArray<{ readonly term: string; readonly df: number; readonly sumSq: number }>,
  df: number,
  sumSq: number,
): Anova => {
  const meanSq = sumSq / df;
  return {
    terms: Array.map(terms, (term) => {
      const statistic = term.sumSq / term.df / meanSq;
      return {
        ...term,
        meanSq: term.sumSq / term.df,
        statistic,
        pValue: fSurvival(statistic, term.df, df),
      };
    }),
    residual: { df, sumSq, meanSq },
  };
};

/**
 * One-way analysis of variance of `groups`, as R's `anova(lm(y ~ group))`.
 *
 * @example
 * ```ts
 * import * as Test from "@thomasfosterau/effect-statistics/Test"
 *
 * Test.oneWayAnova([[4.2, 4.8, 5.1], [5.9, 6.3, 5.7], [4.9, 5.2, 5.6]]).terms[0]?.pValue // ≈ 0.018
 * ```
 *
 * @category ANOVA
 * @since 0.3.0
 */
export const oneWayAnova = (groups: ReadonlyArray<ArrayLike<number>>): Anova => {
  const pooled = Array.flatMap(groups, (group) => globalThis.Array.from(group));
  const grand = sum(pooled) / pooled.length;
  const between = Array.reduce(
    groups,
    0,
    (result, group) => result + group.length * (sum(group) / group.length - grand) ** 2,
  );
  const total = Array.reduce(pooled, 0, (result, variance) => result + (variance - grand) ** 2);
  return anovaTable(
    [{ term: "group", df: groups.length - 1, sumSq: between }],
    pooled.length - groups.length,
    total - between,
  );
};

const dummies = (factor: ReadonlyArray<string | number>) => {
  const levels = Array.dedupe(factor);
  return Array.map(factor, (value) =>
    Array.map(levels.slice(1), (level) => (value === level ? 1 : 0)),
  );
};

const residualSumOfSquares = (
  responses: ArrayLike<number>,
  columns: ReadonlyArray<ReadonlyArray<number>>,
): Result.Result<{ readonly rss: number; readonly params: number }, Linalg.SingularMatrixError> =>
  Result.map(Linalg.leastSquares(Linalg.fromRows(columns), responses), (fit) => ({
    rss: fit.residualSumOfSquares,
    params: columns[0]?.length ?? 0,
  }));

/**
 * Two-way analysis of variance of `responses` on the factors `matrix` and `rightHandSide`, with their
 * interaction unless `interaction` is false, as R's
 * `anova(lm(y ~ a * b))`: sequential (type I) sums of squares, so with
 * unbalanced data the order of `matrix` and `rightHandSide` matters. Fails when a cell of
 * the design is empty.
 *
 * @example
 * ```ts
 * import * as Test from "@thomasfosterau/effect-statistics/Test"
 *
 * const y = [4.1, 4.5, 5.2, 5.6, 4.0, 4.4, 6.1, 6.6]
 * Test.twoWayAnova(y, ["x", "x", "x", "x", "z", "z", "z", "z"], [0, 0, 1, 1, 0, 0, 1, 1])
 * ```
 *
 * @category ANOVA
 * @since 0.3.0
 */
export const twoWayAnova = (
  responses: ArrayLike<number>,
  matrix: ReadonlyArray<string | number>,
  rightHandSide: ReadonlyArray<string | number>,
  options: { readonly interaction?: boolean } = {},
): Result.Result<Anova, Linalg.SingularMatrixError> => {
  const da = dummies(matrix);
  const db = dummies(rightHandSide);
  const steps: ReadonlyArray<{
    readonly term: string;
    readonly row: (i: number) => ReadonlyArray<number>;
  }> = [
    { term: "a", row: (row) => da[row] ?? [] },
    { term: "b", row: (row) => db[row] ?? [] },
    ...(options.interaction === false
      ? []
      : [
          {
            term: "a:b",
            row: (row: number) =>
              Array.flatMap(da[row] ?? [], (uniform) =>
                Array.map(db[row] ?? [], (variance) => uniform * variance),
              ),
          },
        ]),
  ];
  const count = responses.length;
  const design = Array.scan(
    steps,
    Array.makeBy(count, (): ReadonlyArray<number> => [1]),
    (rows, step) => Array.map(rows, (row, index) => [...row, ...step.row(index)]),
  );
  return Result.map(
    Result.all(Array.map(design, (columns) => residualSumOfSquares(responses, columns))),
    (fits) => {
      const terms = Array.map(steps, (step, index) => ({
        term: step.term,
        df: (fits[index + 1]?.params ?? 0) - (fits[index]?.params ?? 0),
        sumSq: (fits[index]?.rss ?? 0) - (fits[index + 1]?.rss ?? 0),
      }));
      const last = fits[fits.length - 1];
      return anovaTable(terms, count - (last?.params ?? 0), last?.rss ?? 0);
    },
  );
};

/**
 * Options for `proportionTest`.
 *
 * @category models
 * @since 0.3.0
 */
export interface ProportionTestOptions {
  /** Null proportions, one per group. Default: one half for one group, equal (pooled) for several. */
  readonly p?: ArrayLike<number>;
  /** One-sided alternatives need one group, or two without `p`. */
  readonly alternative?: Alternative;
  /** Yates's continuity correction, for one or two groups. Default true. */
  readonly correct?: boolean;
}

/** R's continuity correction for one or two proportions, capped at the distance from the null. */
const yatesCorrection = (
  value: ReadonlyArray<number>,
  count: ReadonlyArray<number>,
  probability: ReadonlyArray<number>,
  given: boolean,
): number => {
  if (value.length === 1)
    return Math.min(0.5, Math.abs((value[0] ?? 0) - (count[0] ?? 0) * (probability[0] ?? 0)));
  if (given) return 0.5;
  const delta = (value[0] ?? 0) / (count[0] ?? 1) - (value[1] ?? 0) / (count[1] ?? 1);
  return Math.min(0.5, Math.abs(delta) / sum(Array.map(count, (ni) => 1 / ni)));
};

/**
 * The χ² test of proportions `successes[i] / trials[i]`, as R's
 * `prop.test`: against `p` when given (or one half for one group),
 * otherwise that the groups share a proportion.
 *
 * @example
 * ```ts
 * import * as Test from "@thomasfosterau/effect-statistics/Test"
 *
 * Test.proportionTest([37, 52], [80, 90]).pValue // ≈ 0.18
 * ```
 *
 * @category proportions
 * @since 0.3.0
 */
export const proportionTest = (
  successes: ArrayLike<number>,
  trials: ArrayLike<number>,
  options: ProportionTestOptions = {},
): OutcomeWithDf => {
  const value = globalThis.Array.from(successes);
  const count = globalThis.Array.from(trials);
  const length = value.length;
  const estimate = Array.map(value, (xi, index) => xi / (count[index] ?? 1));
  const delta = (estimate[0] ?? 0) - (estimate[1] ?? 0);
  const given = options.p !== undefined || length === 1;
  const makeByValue = given
    ? globalThis.Array.from(options.p ?? [0.5])
    : Array.makeBy(length, () => sum(value) / sum(count));
  const yates =
    options.correct === false || length > 2 ? 0 : yatesCorrection(value, count, makeByValue, given);
  const statistic = Array.reduce(value, 0, (total, xi, index) => {
    const ni = count[index] ?? 0;
    const pi = makeByValue[index] ?? 0;
    const cell = (offset: number, exponent: number) =>
      (Math.abs(offset - exponent) - yates) ** 2 / exponent;
    return total + cell(xi, ni * pi) + cell(ni - xi, ni * (1 - pi));
  });
  const df = given ? length : length - 1;
  const alternative = options.alternative ?? "twoSided";
  if (alternative === "twoSided")
    return { statistic, pValue: chiSquaredSurvival(statistic, df), df };
  const product =
    Math.sign(length === 1 ? (estimate[0] ?? 0) - (makeByValue[0] ?? 0) : delta) *
    Math.sqrt(statistic);
  return { statistic, pValue: normalTail(product, alternative), df };
};

/**
 * Fisher's exact test's p-value, with the sample odds ratio `ad / bc`
 * (R reports the conditional maximum-likelihood estimate instead), which is
 * infinite when `b` or `c` is zero.
 *
 * @category models
 * @since 0.3.0
 */
export interface FisherExact {
  readonly oddsRatio: number;
  readonly pValue: number;
}

/**
 * Fisher's exact test of independence in a 2 × 2 table (rows of counts), as
 * R's `fisher.test`.
 *
 * @example
 * ```ts
 * import * as Test from "@thomasfosterau/effect-statistics/Test"
 *
 * Test.fisherExact([[3, 9], [10, 4]]).pValue // ≈ 0.047
 * ```
 *
 * @category proportions
 * @since 0.3.0
 */
export const fisherExact = (
  table: readonly [readonly [number, number], readonly [number, number]],
  options: { readonly alternative?: Alternative } = {},
): FisherExact => {
  const [[first, second], [third, dimensions]] = table;
  const firstSum = first + third;
  const secondSum = second + dimensions;
  const thirdSum = first + second;
  const lo = Math.max(0, thirdSum - secondSum);
  const support = Array.range(lo, Math.min(thirdSum, firstSum));
  const logDensity = (value: number) =>
    Special.logChoose(firstSum, value) +
    Special.logChoose(secondSum, thirdSum - value) -
    Special.logChoose(firstSum + secondSum, thirdSum);
  const density = Array.map(support, (value) => Math.exp(logDensity(value)));
  const at = (pick: (x: number, dx: number) => boolean) =>
    clampP(
      Array.reduce(support, 0, (total, value, index) =>
        pick(value, density[index] ?? 0) ? total + (density[index] ?? 0) : total,
      ),
    );
  const observed = Math.exp(logDensity(first));
  const alternative = options.alternative ?? "twoSided";
  const pValue =
    alternative === "less"
      ? at((value) => value <= first)
      : alternative === "greater"
        ? at((value) => value >= first)
        : at((_, dx) => dx <= observed * (1 + 1e-7));
  return { oddsRatio: (first * dimensions) / (second * third), pValue };
};

/**
 * The Anderson–Darling test of normality, as R's `nortest::ad.test`: the
 * statistic is A², and the p-value is from Stephens's approximation for
 * the adjusted A². Needs at least 8 observations.
 *
 * @example
 * ```ts
 * import * as Test from "@thomasfosterau/effect-statistics/Test"
 *
 * Test.andersonDarling([2.1, 3.4, 1.9, 2.8, 3.1, 2.5, 2.2, 3.9, 2.7, 3.0]).pValue
 * ```
 *
 * @category distribution tests
 * @since 0.3.0
 */
export const andersonDarling = (design: ArrayLike<number>): Outcome => {
  const count = design.length;
  const statistic = Kernel.andersonDarling(Summary.sortedNaNFirst(design));
  const aa = (1 + 0.75 / count + 2.25 / (count * count)) * statistic;
  const pValue =
    aa < 0.2
      ? 1 - Math.exp(-13.436 + 101.14 * aa - 223.73 * aa * aa)
      : aa < 0.34
        ? 1 - Math.exp(-8.318 + 42.796 * aa - 59.938 * aa * aa)
        : aa < 0.6
          ? Math.exp(0.9177 - 4.279 * aa - 1.38 * aa * aa)
          : aa < 10
            ? Math.exp(1.2937 - 5.709 * aa + 0.0186 * aa * aa)
            : 3.7e-24;
  return { statistic, pValue };
};

/**
 * The Shapiro–Wilk test of normality, as R's `shapiro.test` (Royston's
 * algorithm AS R94). Takes 3 to 5000 observations.
 *
 * @example
 * ```ts
 * import * as Test from "@thomasfosterau/effect-statistics/Test"
 *
 * Test.shapiroWilk([2.1, 3.4, 1.9, 2.8, 3.1, 2.5, 2.2, 3.9, 2.7, 3.0]).statistic
 * ```
 *
 * @category distribution tests
 * @since 0.3.0
 */
export const shapiroWilk = (design: ArrayLike<number>): Outcome => {
  const result = Kernel.shapiroWilk(Summary.sortedNaNFirst(design));
  return { statistic: result.w, pValue: result.pValue };
};

/**
 * A Pearson correlation test, with the Fisher-z confidence interval.
 *
 * @category models
 * @since 0.3.0
 */
export const PearsonCorrelation = Schema.Struct({
  statistic: Schema.Finite,
  pValue: Schema.Finite,
  estimate: Schema.Finite,
  df: Schema.Finite,
  lower: Schema.Finite,
  upper: Schema.Finite,
});

/**
 * @category models
 * @since 0.3.0
 */
export type PearsonCorrelation = typeof PearsonCorrelation.Type;

const pearson = (left: ArrayLike<number>, right: ArrayLike<number>): number => {
  const mx = sum(left) / left.length;
  const my = sum(right) / right.length;
  const xs = globalThis.Array.from(left, (index) => index - mx);
  const ys = globalThis.Array.from(right, (index) => index - my);
  const sxy = Array.reduce(xs, 0, (total, variance, index) => total + variance * (ys[index] ?? 0));
  const sxx = Array.reduce(xs, 0, (total, variance) => total + variance * variance);
  const syy = Array.reduce(ys, 0, (total, variance) => total + variance * variance);
  return sxy / Math.sqrt(sxx * syy);
};

/**
 * Pearson's product-moment correlation test, as R's `cor.test(x, y)`: t
 * with n − 2 df, and the interval from Fisher's z.
 *
 * @example
 * ```ts
 * import * as Test from "@thomasfosterau/effect-statistics/Test"
 *
 * Test.pearsonTest([1.2, 3.4, 2.2, 5.1, 4.0], [0.8, 2.9, 3.5, 4.1, 3.0]).estimate // ≈ 0.78
 * ```
 *
 * @category correlation
 * @since 0.3.0
 */
export const pearsonTest = (
  design: ArrayLike<number>,
  responses: ArrayLike<number>,
  options: { readonly alternative?: Alternative; readonly level?: number } = {},
): PearsonCorrelation => {
  const count = design.length;
  const estimate = pearson(design, responses);
  const df = count - 2;
  const statistic = estimate * Math.sqrt(df / (1 - estimate * estimate));
  const alternative = options.alternative ?? "twoSided";
  const level = options.level ?? 0.95;
  const univariate = Distribution.studentT(df);
  const zScore = Math.atanh(estimate);
  const sigma = 1 / Math.sqrt(count - 3);
  const tail = (quantile: number) => Special.normalQuantile(quantile) * sigma;
  const interval =
    alternative === "less"
      ? { lower: -1, upper: Math.tanh(zScore + tail(level)), pValue: univariate.cdf(statistic) }
      : alternative === "greater"
        ? {
            lower: Math.tanh(zScore - tail(level)),
            upper: 1,
            pValue: univariate.survival(statistic),
          }
        : {
            lower: Math.tanh(zScore - tail((1 + level) / 2)),
            upper: Math.tanh(zScore + tail((1 + level) / 2)),
            pValue: Math.min(1, 2 * univariate.survival(Math.abs(statistic))),
          };
  return { statistic, estimate, df, ...interval };
};

/**
 * Spearman's rank correlation test, as R's `cor.test(method = "spearman")`.
 * The statistic is `S = (n³ − n)(1 − ρ)/6`. Without ties and below 1290
 * observations the p-value is exact up to 9 and from the Edgeworth series
 * (AS 89) above; with ties, or when `exact` is false, from the t
 * approximation. A `NaN` in either sample makes every field `NaN`.
 *
 * @example
 * ```ts
 * import * as Test from "@thomasfosterau/effect-statistics/Test"
 *
 * Test.spearmanTest([1.2, 3.4, 2.2, 5.1, 4.0, 0.3], [0.8, 2.9, 3.5, 4.1, 3.0, 1.1]).pValue
 * ```
 *
 * @category correlation
 * @since 0.3.0
 */
export const spearmanTest = (
  design: ArrayLike<number>,
  responses: ArrayLike<number>,
  options: { readonly alternative?: Alternative; readonly exact?: boolean } = {},
): Correlation => {
  const count = design.length;
  const rx = Kernel.ranks(design);
  const ry = Kernel.ranks(responses);
  const estimate = pearson(rx, ry);
  const scale = (count * count * count - count) / 6;
  const statistic = scale * (1 - estimate);
  // Without an estimate (a NaN in a sample) only the t approximation gives NaN.
  const exact =
    (options.exact ?? count < 1290) && !Number.isNaN(estimate) && !hasTies(rx) && !hasTies(ry);
  const univariate = Distribution.studentT(count - 2);
  const tStatistic = (quantile: number) => {
    const difference = 1 - quantile / scale;
    return difference / Math.sqrt((1 - difference * difference) / (count - 2));
  };
  // P(S ≥ q) and P(S ≤ q); a small S is a large ρ, so the t tails swap.
  const upper = (quantile: number) =>
    exact
      ? Kernel.spearmanUpper(count, Math.round(quantile))
      : univariate.cdf(tStatistic(quantile));
  const lower = (quantile: number) =>
    exact
      ? 1 - Kernel.spearmanUpper(count, Math.round(quantile) + 2)
      : univariate.survival(tStatistic(quantile));
  const alternative = options.alternative ?? "twoSided";
  const pValue =
    alternative === "greater"
      ? lower(statistic)
      : alternative === "less"
        ? upper(statistic)
        : Math.min(1, 2 * (statistic > scale ? upper(statistic) : lower(statistic)));
  return { statistic, estimate, pValue: clampP(pValue) };
};

/**
 * Kendall's rank correlation test, as R's `cor.test(method = "kendall")`.
 * Without ties and below 50 observations the statistic is `T`, the number
 * of concordant pairs, with its exact distribution; otherwise it is the z
 * of S with the tie-corrected variance, and the estimate is τ-b. A `NaN` in
 * either sample makes every field `NaN`.
 *
 * @example
 * ```ts
 * import * as Test from "@thomasfosterau/effect-statistics/Test"
 *
 * Test.kendallTest([1.2, 3.4, 2.2, 5.1, 4.0, 0.3], [0.8, 2.9, 3.5, 4.1, 3.0, 1.1]).estimate // 0.6
 * ```
 *
 * @category correlation
 * @since 0.3.0
 */
export const kendallTest = (
  design: ArrayLike<number>,
  responses: ArrayLike<number>,
  options: { readonly alternative?: Alternative; readonly exact?: boolean } = {},
): Correlation => {
  const count = design.length;
  const kendallSValue = Kernel.kendallS(design, responses);
  const pairs = (count * (count - 1)) / 2;
  const tx = Kernel.tieSizes(design);
  const ty = Kernel.tieSizes(responses);
  const t1 = sum(Array.map(tx, (value) => (value * (value - 1)) / 2));
  const t2 = sum(Array.map(ty, (value) => (value * (value - 1)) / 2));
  const estimate = kendallSValue / Math.sqrt((pairs - t1) * (pairs - t2));
  const alternative = options.alternative ?? "twoSided";
  if ((options.exact ?? count < 50) && t1 === 0 && t2 === 0) {
    const statistic = Math.round(((estimate + 1) * pairs) / 2);
    const pValue = exactTail(Kernel.inversionCounts(count), statistic, pairs / 2, alternative);
    return { statistic, estimate, pValue };
  }
  const moment = (ts: ReadonlyArray<number>, transform: (t: number) => number) =>
    sum(Array.map(ts, transform));
  const variance =
    (count * (count - 1) * (2 * count + 5) -
      moment(tx, (value) => value * (value - 1) * (2 * value + 5)) -
      moment(ty, (value) => value * (value - 1) * (2 * value + 5))) /
      18 +
    (moment(tx, (value) => value * (value - 1)) * moment(ty, (value) => value * (value - 1))) /
      (2 * count * (count - 1)) +
    (moment(tx, (value) => value * (value - 1) * (value - 2)) *
      moment(ty, (value) => value * (value - 1) * (value - 2))) /
      (9 * count * (count - 1) * (count - 2));
  const statistic = kendallSValue / Math.sqrt(variance);
  return { statistic, estimate, pValue: normalTail(statistic, alternative) };
};

/**
 * A multiple-testing adjustment: Bonferroni and Holm control the
 * family-wise error rate (Hochberg too, under independence);
 * Benjamini–Hochberg and Benjamini–Yekutieli the false discovery rate.
 *
 * @category models
 * @since 0.3.0
 */
export type Adjustment = Kernel.Adjustment;

/**
 * Adjusted p-values, in the order given, as R's `p.adjust`.
 *
 * @example
 * ```ts
 * import * as Test from "@thomasfosterau/effect-statistics/Test"
 *
 * Test.adjust([0.01, 0.04, 0.03, 0.2], "holm") // [0.04, 0.09, 0.09, 0.2]
 * ```
 *
 * @category corrections
 * @since 0.3.0
 */
export const adjust = (pValues: ArrayLike<number>, method: Adjustment): Float64Array =>
  Kernel.adjust(pValues, method);
