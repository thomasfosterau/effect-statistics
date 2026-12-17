/**
 * Classical tests and intervals, matching R: t-tests, χ² tests, rank tests,
 * ANOVA, proportion and exact tests, normality tests, correlation tests,
 * multiple-testing corrections, and intervals for a proportion.
 *
 * @since 0.2.0
 */
import * as Array from "effect/Array";
import * as Order from "effect/Order";
import * as Result from "effect/Result";
import * as Schema from "effect/Schema";
import * as Distribution from "./Distribution.ts";
import * as Kernel from "./internal/classical.ts";
import * as Ks from "./internal/ks.ts";
import * as Special from "./internal/special.ts";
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
  Array.reduce(globalThis.Array.from(xs), 0, (s, x) => s + x);

const meanVariance = (xs: ArrayLike<number>) => {
  const n = xs.length;
  const mean = sum(xs) / n;
  const variance =
    Array.reduce(globalThis.Array.from(xs), 0, (s, x) => s + (x - mean) ** 2) / (n - 1);
  return { n, mean, variance };
};

const tResult = (
  estimate: number,
  standardError: number,
  df: number,
  options: TTestOptions,
): TTest => {
  const alternative = options.alternative ?? "twoSided";
  const level = options.level ?? 0.95;
  const t = Distribution.studentT(df);
  const statistic = (estimate - (options.mu ?? 0)) / standardError;
  if (alternative === "less") {
    return {
      statistic,
      df,
      pValue: t.cdf(statistic),
      estimate,
      lower: Number.NEGATIVE_INFINITY,
      upper: estimate + t.quantile(level) * standardError,
    };
  }
  if (alternative === "greater") {
    return {
      statistic,
      df,
      pValue: t.survival(statistic),
      estimate,
      lower: estimate - t.quantile(level) * standardError,
      upper: Number.POSITIVE_INFINITY,
    };
  }
  const half = t.quantile((1 + level) / 2) * standardError;
  return {
    statistic,
    df,
    pValue: Math.min(1, 2 * t.survival(Math.abs(statistic))),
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
export const tTest = (x: ArrayLike<number>, options: TTestOptions = {}): TTest => {
  const { mean, n, variance } = meanVariance(x);
  return tResult(mean, Math.sqrt(variance / n), n - 1, options);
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
  x: ArrayLike<number>,
  y: ArrayLike<number>,
  options: TTestOptions & { readonly equalVariance?: boolean } = {},
): TTest => {
  const a = meanVariance(x);
  const b = meanVariance(y);
  const estimate = a.mean - b.mean;
  if (options.equalVariance === true) {
    const df = a.n + b.n - 2;
    const pooled = ((a.n - 1) * a.variance + (b.n - 1) * b.variance) / df;
    return tResult(estimate, Math.sqrt(pooled * (1 / a.n + 1 / b.n)), df, options);
  }
  const va = a.variance / a.n;
  const vb = b.variance / b.n;
  const df = (va + vb) ** 2 / (va ** 2 / (a.n - 1) + vb ** 2 / (b.n - 1));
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
  x: ArrayLike<number>,
  y: ArrayLike<number>,
  options: TTestOptions = {},
): TTest =>
  tTest(
    Float64Array.from(x, (v, i) => v - (y[i] ?? Number.NaN)),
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
  const k = observed.length;
  const total = sum(observed);
  const weights = probabilities ?? new Float64Array(k).fill(1);
  const scale = sum(weights);
  const expected = Float64Array.from(weights, (p) => (total * p) / scale);
  const statistic = Array.reduce(
    globalThis.Array.from(observed),
    0,
    (s, o, i) => s + (o - (expected[i] ?? 0)) ** 2 / (expected[i] ?? 1),
  );
  return { statistic, df: k - 1, pValue: chiSquaredSurvival(statistic, k - 1), expected };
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
  const r = rows.length;
  const c = rows[0]?.length ?? 0;
  const rowSums = Array.map(rows, sum);
  const colSums = Array.makeBy(Math.max(c, 1), (j) => sum(Array.map(rows, (row) => row[j] ?? 0)));
  const total = sum(rowSums);
  const expected = Float64Array.from(
    Array.flatMap(rows, (_, i) => Array.map(colSums, (cs) => ((rowSums[i] ?? 0) * cs) / total)),
  );
  const observed = Array.flatten(rows);
  const yates =
    r === 2 && c === 2 && options.correct !== false
      ? Math.min(0.5, ...Array.map(observed, (o, i) => Math.abs(o - (expected[i] ?? 0))))
      : 0;
  const statistic = Array.reduce(
    observed,
    0,
    (s, o, i) => s + (Math.abs(o - (expected[i] ?? 0)) - yates) ** 2 / (expected[i] ?? 1),
  );
  const df = (r - 1) * (c - 1);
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

const sorted = (xs: ArrayLike<number>): Float64Array =>
  Float64Array.from(Array.sort(globalThis.Array.from(xs), Order.Number));

const clampP = (p: number): number => Math.min(1, Math.max(0, p));

/**
 * The two-sided one-sample Kolmogorov–Smirnov test of `x` against a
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
  x: ArrayLike<number>,
  cdf: (x: number) => number,
  options: { readonly exact?: boolean } = {},
): KolmogorovSmirnov => {
  const n = x.length;
  const statistic = Ks.oneSampleStatistic(sorted(x), cdf);
  const exact = options.exact ?? n < 100;
  const below = exact
    ? Ks.kolmogorovExact(n, statistic)
    : Ks.kolmogorovLimit(Math.sqrt(n) * statistic);
  return { statistic, pValue: clampP(1 - below), exact };
};

/**
 * The two-sided two-sample Kolmogorov–Smirnov test, as R's `ks.test(x, y)`:
 * exact (by counting lattice paths) when `m · n < 10000` unless `exact`
 * says otherwise, Kolmogorov's limit above. Assumes no ties.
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
  x: ArrayLike<number>,
  y: ArrayLike<number>,
  options: { readonly exact?: boolean } = {},
): KolmogorovSmirnov => {
  const m = x.length;
  const n = y.length;
  const statistic = Ks.twoSampleStatistic(sorted(x), sorted(y));
  const exact = options.exact ?? m * n < 10_000;
  const below = exact
    ? Ks.smirnovExact(m, n, statistic)
    : Ks.kolmogorovLimit(Math.sqrt((m * n) / (m + n)) * statistic);
  return { statistic, pValue: clampP(1 - below), exact };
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
  const n = trials;
  const estimate = successes / n;
  const z = Special.normalQuantile((1 + (options.level ?? 0.95)) / 2);
  const yates = options.correct === true ? Math.min(0.5, Math.abs(successes - n / 2)) : 0;
  const z22n = (z * z) / (2 * n);
  const bound = (p: number, sign: number) =>
    (p + z22n + sign * z * Math.sqrt((p * (1 - p)) / n + z22n / (2 * n))) / (1 + 2 * z22n);
  const high = estimate + yates / n;
  const low = estimate - yates / n;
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

const normalTail = (z: number, alternative: Alternative): number =>
  alternative === "less"
    ? Special.normalCdf(z)
    : alternative === "greater"
      ? Special.normalCdf(-z)
      : 2 * Math.min(Special.normalCdf(z), Special.normalCdf(-z));

const correction = (z: number, options: RankTestOptions): number => {
  if (options.correct === false) return 0;
  const alternative = options.alternative ?? "twoSided";
  return alternative === "less" ? -0.5 : alternative === "greater" ? 0.5 : Math.sign(z) * 0.5;
};

/** An exact p-value from a symmetric discrete null with mean `centre`. */
const exactTail = (
  counts: Float64Array,
  statistic: number,
  centre: number,
  alternative: Alternative,
): number => {
  const below = (q: number) => Kernel.lowerTail(counts, q);
  if (alternative === "less") return below(statistic);
  if (alternative === "greater") return 1 - below(statistic - 1);
  const p = statistic > centre ? 1 - below(statistic - 1) : below(statistic);
  return Math.min(1, 2 * p);
};

const hasTies = (x: ArrayLike<number>): boolean => Array.some(Kernel.tieSizes(x), (t) => t > 1);

/**
 * The Mann–Whitney U (Wilcoxon rank-sum) test of a location shift between
 * `x` and `y`, as R's `wilcox.test(x, y)`. The statistic is R's `W`, the
 * U of `x`. Exact without ties when both samples are under 50, otherwise
 * the normal approximation with the tie correction.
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
  x: ArrayLike<number>,
  y: ArrayLike<number>,
  options: RankTestOptions = {},
): Outcome => {
  const m = x.length;
  const n = y.length;
  const mu = options.mu ?? 0;
  const pooled = Float64Array.from([
    ...globalThis.Array.from(x, (v) => v - mu),
    ...globalThis.Array.from(y),
  ]);
  const r = Kernel.ranks(pooled);
  const statistic = sum(r.subarray(0, m)) - (m * (m + 1)) / 2;
  const alternative = options.alternative ?? "twoSided";
  if ((options.exact ?? (m < 50 && n < 50)) && !hasTies(pooled)) {
    const pValue = exactTail(Kernel.mannWhitneyCounts(m, n), statistic, (m * n) / 2, alternative);
    return { statistic, pValue };
  }
  const z = statistic - (m * n) / 2;
  const sigma = Math.sqrt(
    ((m * n) / 12) * (m + n + 1 - Kernel.tieSum(r) / ((m + n) * (m + n - 1))),
  );
  return { statistic, pValue: normalTail((z - correction(z, options)) / sigma, alternative) };
};

/**
 * The Wilcoxon signed-rank test of `x` (or of differences) about `mu`, as
 * R's `wilcox.test(x)`. The statistic is `V`, the sum of the positive ranks;
 * zeros are dropped. Exact below 50 observations without ties or zeros,
 * otherwise the normal approximation with the tie correction.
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
  x: ArrayLike<number>,
  options: RankTestOptions = {},
): Outcome => {
  const mu = options.mu ?? 0;
  const shifted = Array.map(globalThis.Array.from(x), (v) => v - mu);
  const d = Array.filter(shifted, (v) => v !== 0);
  const n = d.length;
  const r = Kernel.ranks(Array.map(d, Math.abs));
  const statistic = Array.reduce(d, 0, (s, v, i) => (v > 0 ? s + (r[i] ?? 0) : s));
  const alternative = options.alternative ?? "twoSided";
  const centre = (n * (n + 1)) / 4;
  if ((options.exact ?? n < 50) && !hasTies(r) && d.length === shifted.length) {
    return {
      statistic,
      pValue: exactTail(Kernel.signedRankCounts(n), statistic, centre, alternative),
    };
  }
  const z = statistic - centre;
  const sigma = Math.sqrt((n * (n + 1) * (2 * n + 1)) / 24 - Kernel.tieSum(r) / 48);
  return { statistic, pValue: normalTail((z - correction(z, options)) / sigma, alternative) };
};

/**
 * The paired Wilcoxon signed-rank test of `x − y`, as R's
 * `wilcox.test(x, y, paired = TRUE)`.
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
  x: ArrayLike<number>,
  y: ArrayLike<number>,
  options: RankTestOptions = {},
): Outcome =>
  wilcoxonSignedRank(
    Array.map(globalThis.Array.from(x), (v, i) => v - (y[i] ?? 0)),
    options,
  );

/**
 * The Kruskal–Wallis rank-sum test that `groups` share a distribution, as
 * R's `kruskal.test`: H with the tie correction, against χ² with k − 1 df.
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
  const pooled = Array.flatMap(groups, (g) => globalThis.Array.from(g));
  const total = pooled.length;
  const r = Kernel.ranks(pooled);
  const { h } = Array.reduce(groups, { h: 0, start: 0 }, (acc, g) => ({
    h: acc.h + sum(r.subarray(acc.start, acc.start + g.length)) ** 2 / g.length,
    start: acc.start + g.length,
  }));
  const statistic =
    ((12 * h) / (total * (total + 1)) - 3 * (total + 1)) /
    (1 - Kernel.tieSum(r) / (total ** 3 - total));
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

const fSurvival = (f: number, d1: number, d2: number): number =>
  Special.betaI(d2 / 2, d1 / 2, d2 / (d2 + d1 * f));

const anovaTable = (
  terms: ReadonlyArray<{ readonly term: string; readonly df: number; readonly sumSq: number }>,
  df: number,
  sumSq: number,
): Anova => {
  const meanSq = sumSq / df;
  return {
    terms: Array.map(terms, (t) => {
      const statistic = t.sumSq / t.df / meanSq;
      return { ...t, meanSq: t.sumSq / t.df, statistic, pValue: fSurvival(statistic, t.df, df) };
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
  const pooled = Array.flatMap(groups, (g) => globalThis.Array.from(g));
  const grand = sum(pooled) / pooled.length;
  const between = Array.reduce(
    groups,
    0,
    (s, g) => s + g.length * (sum(g) / g.length - grand) ** 2,
  );
  const total = Array.reduce(pooled, 0, (s, v) => s + (v - grand) ** 2);
  return anovaTable(
    [{ term: "group", df: groups.length - 1, sumSq: between }],
    pooled.length - groups.length,
    total - between,
  );
};

const dummies = (factor: ReadonlyArray<string | number>) => {
  const levels = Array.dedupe(factor);
  return Array.map(factor, (v) => Array.map(levels.slice(1), (l) => (v === l ? 1 : 0)));
};

const residualSumOfSquares = (
  y: ArrayLike<number>,
  columns: ReadonlyArray<ReadonlyArray<number>>,
): Result.Result<{ readonly rss: number; readonly params: number }, Linalg.SingularMatrixError> =>
  Result.map(Linalg.leastSquares(Linalg.fromRows(columns), y), (fit) => ({
    rss: fit.residualSumOfSquares,
    params: columns[0]?.length ?? 0,
  }));

/**
 * Two-way analysis of variance of `y` on the factors `a` and `b`, with their
 * interaction unless `interaction` is false, as R's
 * `anova(lm(y ~ a * b))`: sequential (type I) sums of squares, so with
 * unbalanced data the order of `a` and `b` matters. Fails when a cell of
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
  y: ArrayLike<number>,
  a: ReadonlyArray<string | number>,
  b: ReadonlyArray<string | number>,
  options: { readonly interaction?: boolean } = {},
): Result.Result<Anova, Linalg.SingularMatrixError> => {
  const da = dummies(a);
  const db = dummies(b);
  const steps: ReadonlyArray<{
    readonly term: string;
    readonly row: (i: number) => ReadonlyArray<number>;
  }> = [
    { term: "a", row: (i) => da[i] ?? [] },
    { term: "b", row: (i) => db[i] ?? [] },
    ...(options.interaction === false
      ? []
      : [
          {
            term: "a:b",
            row: (i: number) =>
              Array.flatMap(da[i] ?? [], (u) => Array.map(db[i] ?? [], (v) => u * v)),
          },
        ]),
  ];
  const n = y.length;
  const design = Array.scan(
    steps,
    Array.makeBy(n, (): ReadonlyArray<number> => [1]),
    (rows, step) => Array.map(rows, (row, i) => [...row, ...step.row(i)]),
  );
  return Result.map(
    Result.all(Array.map(design, (columns) => residualSumOfSquares(y, columns))),
    (fits) => {
      const terms = Array.map(steps, (step, k) => ({
        term: step.term,
        df: (fits[k + 1]?.params ?? 0) - (fits[k]?.params ?? 0),
        sumSq: (fits[k]?.rss ?? 0) - (fits[k + 1]?.rss ?? 0),
      }));
      const last = fits[fits.length - 1];
      return anovaTable(terms, n - (last?.params ?? 0), last?.rss ?? 0);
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
  x: ReadonlyArray<number>,
  n: ReadonlyArray<number>,
  p: ReadonlyArray<number>,
  given: boolean,
): number => {
  if (x.length === 1) return Math.min(0.5, Math.abs((x[0] ?? 0) - (n[0] ?? 0) * (p[0] ?? 0)));
  if (given) return 0.5;
  const delta = (x[0] ?? 0) / (n[0] ?? 1) - (x[1] ?? 0) / (n[1] ?? 1);
  return Math.min(0.5, Math.abs(delta) / sum(Array.map(n, (ni) => 1 / ni)));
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
  const x = globalThis.Array.from(successes);
  const n = globalThis.Array.from(trials);
  const k = x.length;
  const estimate = Array.map(x, (xi, i) => xi / (n[i] ?? 1));
  const delta = (estimate[0] ?? 0) - (estimate[1] ?? 0);
  const given = options.p !== undefined || k === 1;
  const p = given
    ? globalThis.Array.from(options.p ?? [0.5])
    : Array.makeBy(k, () => sum(x) / sum(n));
  const yates = options.correct === false || k > 2 ? 0 : yatesCorrection(x, n, p, given);
  const statistic = Array.reduce(x, 0, (s, xi, i) => {
    const ni = n[i] ?? 0;
    const pi = p[i] ?? 0;
    const cell = (o: number, e: number) => (Math.abs(o - e) - yates) ** 2 / e;
    return s + cell(xi, ni * pi) + cell(ni - xi, ni * (1 - pi));
  });
  const df = given ? k : k - 1;
  const alternative = options.alternative ?? "twoSided";
  if (alternative === "twoSided")
    return { statistic, pValue: chiSquaredSurvival(statistic, df), df };
  const z = Math.sign(k === 1 ? (estimate[0] ?? 0) - (p[0] ?? 0) : delta) * Math.sqrt(statistic);
  return { statistic, pValue: normalTail(z, alternative), df };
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
  const [[a, b], [c, d]] = table;
  const m = a + c;
  const n = b + d;
  const k = a + b;
  const lo = Math.max(0, k - n);
  const support = Array.range(lo, Math.min(k, m));
  const logDensity = (x: number) =>
    Special.logChoose(m, x) + Special.logChoose(n, k - x) - Special.logChoose(m + n, k);
  const density = Array.map(support, (x) => Math.exp(logDensity(x)));
  const at = (pick: (x: number, dx: number) => boolean) =>
    clampP(
      Array.reduce(support, 0, (s, x, i) => (pick(x, density[i] ?? 0) ? s + (density[i] ?? 0) : s)),
    );
  const observed = Math.exp(logDensity(a));
  const alternative = options.alternative ?? "twoSided";
  const pValue =
    alternative === "less"
      ? at((x) => x <= a)
      : alternative === "greater"
        ? at((x) => x >= a)
        : at((_, dx) => dx <= observed * (1 + 1e-7));
  return { oddsRatio: (a * d) / (b * c), pValue };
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
export const andersonDarling = (x: ArrayLike<number>): Outcome => {
  const n = x.length;
  const statistic = Kernel.andersonDarling(sorted(x));
  const aa = (1 + 0.75 / n + 2.25 / (n * n)) * statistic;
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
export const shapiroWilk = (x: ArrayLike<number>): Outcome => {
  const result = Kernel.shapiroWilk(sorted(x));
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

const pearson = (x: ArrayLike<number>, y: ArrayLike<number>): number => {
  const mx = sum(x) / x.length;
  const my = sum(y) / y.length;
  const xs = globalThis.Array.from(x, (v) => v - mx);
  const ys = globalThis.Array.from(y, (v) => v - my);
  const sxy = Array.reduce(xs, 0, (s, v, i) => s + v * (ys[i] ?? 0));
  const sxx = Array.reduce(xs, 0, (s, v) => s + v * v);
  const syy = Array.reduce(ys, 0, (s, v) => s + v * v);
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
  x: ArrayLike<number>,
  y: ArrayLike<number>,
  options: { readonly alternative?: Alternative; readonly level?: number } = {},
): PearsonCorrelation => {
  const n = x.length;
  const estimate = pearson(x, y);
  const df = n - 2;
  const statistic = estimate * Math.sqrt(df / (1 - estimate * estimate));
  const alternative = options.alternative ?? "twoSided";
  const level = options.level ?? 0.95;
  const t = Distribution.studentT(df);
  const z = Math.atanh(estimate);
  const sigma = 1 / Math.sqrt(n - 3);
  const tail = (q: number) => Special.normalQuantile(q) * sigma;
  const interval =
    alternative === "less"
      ? { lower: -1, upper: Math.tanh(z + tail(level)), pValue: t.cdf(statistic) }
      : alternative === "greater"
        ? { lower: Math.tanh(z - tail(level)), upper: 1, pValue: t.survival(statistic) }
        : {
            lower: Math.tanh(z - tail((1 + level) / 2)),
            upper: Math.tanh(z + tail((1 + level) / 2)),
            pValue: Math.min(1, 2 * t.survival(Math.abs(statistic))),
          };
  return { statistic, estimate, df, ...interval };
};

/**
 * Spearman's rank correlation test, as R's `cor.test(method = "spearman")`.
 * The statistic is `S = (n³ − n)(1 − ρ)/6`. Without ties and below 1290
 * observations the p-value is exact up to 9 and from the Edgeworth series
 * (AS 89) above; with ties, or when `exact` is false, from the t
 * approximation.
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
  x: ArrayLike<number>,
  y: ArrayLike<number>,
  options: { readonly alternative?: Alternative; readonly exact?: boolean } = {},
): Correlation => {
  const n = x.length;
  const rx = Kernel.ranks(x);
  const ry = Kernel.ranks(y);
  const estimate = pearson(rx, ry);
  const scale = (n * n * n - n) / 6;
  const statistic = scale * (1 - estimate);
  const exact = (options.exact ?? n < 1290) && !hasTies(rx) && !hasTies(ry);
  const t = Distribution.studentT(n - 2);
  const tStatistic = (q: number) => {
    const r = 1 - q / scale;
    return r / Math.sqrt((1 - r * r) / (n - 2));
  };
  // P(S ≥ q) and P(S ≤ q); a small S is a large ρ, so the t tails swap.
  const upper = (q: number) =>
    exact ? Kernel.spearmanUpper(n, Math.round(q)) : t.cdf(tStatistic(q));
  const lower = (q: number) =>
    exact ? 1 - Kernel.spearmanUpper(n, Math.round(q) + 2) : t.survival(tStatistic(q));
  const alternative = options.alternative ?? "twoSided";
  const pValue =
    alternative === "greater"
      ? lower(statistic)
      : alternative === "less"
        ? upper(statistic)
        : Math.min(1, 2 * (statistic > scale ? upper(statistic - 1) : lower(statistic)));
  return { statistic, estimate, pValue: clampP(pValue) };
};

/**
 * Kendall's rank correlation test, as R's `cor.test(method = "kendall")`.
 * Without ties and below 50 observations the statistic is `T`, the number
 * of concordant pairs, with its exact distribution; otherwise it is the z
 * of S with the tie-corrected variance, and the estimate is τ-b.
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
  x: ArrayLike<number>,
  y: ArrayLike<number>,
  options: { readonly alternative?: Alternative; readonly exact?: boolean } = {},
): Correlation => {
  const n = x.length;
  const s = Kernel.kendallS(x, y);
  const pairs = (n * (n - 1)) / 2;
  const tx = Kernel.tieSizes(x);
  const ty = Kernel.tieSizes(y);
  const t1 = sum(Array.map(tx, (t) => (t * (t - 1)) / 2));
  const t2 = sum(Array.map(ty, (t) => (t * (t - 1)) / 2));
  const estimate = s / Math.sqrt((pairs - t1) * (pairs - t2));
  const alternative = options.alternative ?? "twoSided";
  if ((options.exact ?? n < 50) && t1 === 0 && t2 === 0) {
    const statistic = Math.round(((estimate + 1) * pairs) / 2);
    const pValue = exactTail(Kernel.inversionCounts(n), statistic, pairs / 2, alternative);
    return { statistic, estimate, pValue };
  }
  const moment = (ts: ReadonlyArray<number>, f: (t: number) => number) => sum(Array.map(ts, f));
  const variance =
    (n * (n - 1) * (2 * n + 5) -
      moment(tx, (t) => t * (t - 1) * (2 * t + 5)) -
      moment(ty, (t) => t * (t - 1) * (2 * t + 5))) /
      18 +
    (moment(tx, (t) => t * (t - 1)) * moment(ty, (t) => t * (t - 1))) / (2 * n * (n - 1)) +
    (moment(tx, (t) => t * (t - 1) * (t - 2)) * moment(ty, (t) => t * (t - 1) * (t - 2))) /
      (9 * n * (n - 1) * (n - 2));
  const statistic = s / Math.sqrt(variance);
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
