/**
 * A small core of classical tests and intervals, matching R: t-tests,
 * chi-squared tests, Kolmogorov–Smirnov tests, and the Wilson and
 * Clopper–Pearson intervals for a proportion.
 *
 * @since 0.2.0
 */
import * as Arr from "effect/Array";
import * as Order from "effect/Order";
import * as Distribution from "./Distribution.ts";
import * as Ks from "./internal/ks.ts";
import * as Special from "./internal/special.ts";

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

const sum = (xs: ArrayLike<number>): number => Arr.reduce(Array.from(xs), 0, (s, x) => s + x);

const meanVariance = (xs: ArrayLike<number>) => {
  const n = xs.length;
  const mean = sum(xs) / n;
  const variance = Arr.reduce(Array.from(xs), 0, (s, x) => s + (x - mean) ** 2) / (n - 1);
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
  const statistic = Arr.reduce(
    Array.from(observed),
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
  const rows = Arr.map(table, (row) => Array.from(row));
  const r = rows.length;
  const c = rows[0]?.length ?? 0;
  const rowSums = Arr.map(rows, sum);
  const colSums = Arr.makeBy(Math.max(c, 1), (j) => sum(Arr.map(rows, (row) => row[j] ?? 0)));
  const total = sum(rowSums);
  const expected = Float64Array.from(
    Arr.flatMap(rows, (_, i) => Arr.map(colSums, (cs) => ((rowSums[i] ?? 0) * cs) / total)),
  );
  const observed = Arr.flatten(rows);
  const yates =
    r === 2 && c === 2 && options.correct !== false
      ? Math.min(0.5, ...Arr.map(observed, (o, i) => Math.abs(o - (expected[i] ?? 0))))
      : 0;
  const statistic = Arr.reduce(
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
  Float64Array.from(Arr.sort(Array.from(xs), Order.Number));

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
