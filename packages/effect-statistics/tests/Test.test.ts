import { assert, describe, it } from "@effect/vitest";
import * as Array from "effect/Array";
import * as Distribution from "../src/Distribution.ts";
import * as Scoring from "../src/Scoring.ts";
import * as Test from "../src/Test.ts";
import fixtures from "./fixtures/tests.json" with { type: "json" };

const toNumber = (innerValue: number | string): number =>
  innerValue === "Inf" ? Infinity : innerValue === "-Inf" ? -Infinity : Number(innerValue);

const assertRelative = (actual: number, expected: number, tolerance: number, label: string) =>
  Number.isFinite(expected)
    ? assert.closeTo(actual, expected, tolerance * Math.max(1e-300, Math.abs(expected)), label)
    : assert.strictEqual(actual, expected, label);

const assertTTest = (
  actual: Test.TTest,
  expected: { [K in "statistic" | "df" | "pValue" | "lower" | "upper"]: number | string },
  label: string,
) =>
  Array.forEach(["statistic", "df", "pValue", "lower", "upper"] as const, (key) =>
    assertRelative(actual[key], toNumber(expected[key]), 1e-10, `${label} ${key}`),
  );

const { post, pre, ttests, x: value, y: response } = fixtures;

describe("Test", () => {
  it("t-tests match R's t.test", () => {
    assertTTest(Test.tTest(value, { mu: 0.5 }), ttests.one, "one-sample");
    assertTTest(
      Test.tTest(value, { mu: 0.5, alternative: "less", level: 0.9 }),
      ttests.oneLess,
      "one-sided",
    );
    assertTTest(Test.twoSampleTTest(value, response), ttests.welch, "Welch");
    assertTTest(
      Test.twoSampleTTest(value, response, { equalVariance: true, alternative: "greater" }),
      ttests.pooled,
      "pooled",
    );
    assertTTest(Test.pairedTTest(post, pre), ttests.paired, "paired");
  });

  it("chi-squared tests match R's chisq.test, with Yates's correction on 2 × 2", () => {
    const check = (actual: Test.ChiSquared, expected: typeof fixtures.gof, label: string) => {
      assertRelative(actual.statistic, expected.statistic, 1e-12, `${label} statistic`);
      assert.strictEqual(actual.df, expected.df);
      assertRelative(actual.pValue, expected.pValue, 1e-10, `${label} p`);
    };
    check(
      Test.chiSquaredGoodnessOfFit([18, 30, 25, 27], [0.2, 0.3, 0.25, 0.25]),
      fixtures.gof,
      "gof",
    );
    check(Test.chiSquaredIndependence(fixtures.independence.table), fixtures.independence, "3 × 2");
    check(Test.chiSquaredIndependence(fixtures.yates.table), fixtures.yates, "Yates");
    check(
      Test.chiSquaredIndependence(fixtures.yates.table, { correct: false }),
      fixtures.noYates,
      "uncorrected",
    );
  });

  it("Kolmogorov–Smirnov tests match R's ks.test, exact and asymptotic", () => {
    const check = (
      actual: Test.KolmogorovSmirnov,
      expected: typeof fixtures.ks1,
      exact: boolean,
      label: string,
    ) => {
      assert.strictEqual(actual.exact, exact, label);
      assertRelative(actual.statistic, expected.statistic, 1e-12, `${label} D`);
      assertRelative(actual.pValue, expected.pValue, 1e-8, `${label} p`);
    };
    check(
      Test.kolmogorovSmirnov(value, Distribution.normal(1, 2).cdf),
      fixtures.ks1,
      true,
      "one-sample exact",
    );
    check(
      Test.kolmogorovSmirnov(fixtures.big, Distribution.normal(0.1, 1).cdf),
      fixtures.ks1big,
      false,
      "one-sample limit",
    );
    check(Test.kolmogorovSmirnovTwoSample(value, response), fixtures.ks2, true, "two-sample exact");
    check(
      Test.kolmogorovSmirnovTwoSample(fixtures.ks2big.a, fixtures.ks2big.b),
      fixtures.ks2big,
      false,
      "two-sample limit",
    );
  });

  /** `count` values in (0, 1] whose statistic against the uniform is `distance`. */
  const strayingBy = (count: number, distance: number) =>
    Array.makeBy(count, (index) => ((1 - distance) * (index + 1)) / count);
  const uniformCdf = (quantile: number) => quantile;

  it("the one-sample Kolmogorov–Smirnov p-value keeps its precision in the far tail", () => {
    // Exact values: Marsaglia, Tsang and Wang's algorithm in 450-digit arithmetic.
    // The 30 at 0.3 and 0.4 lie either side of the change of formula at 1e-4.
    Array.forEach(
      [
        [5, 0.9, 2e-5],
        [10, 0.99, 2e-20],
        [30, 0.3, 0.006852243362912539],
        [30, 0.4, 7.621035572702771e-5],
        [30, 0.7, 2.9314301190865357e-15],
        [99, 0.4, 8.29345974966281e-15],
        [99, 0.9, 2.052595858615727e-99],
      ] as const,
      ([count, distance, expected]) => {
        const actual = Test.kolmogorovSmirnov(strayingBy(count, distance), uniformCdf);
        assert.isTrue(actual.exact);
        assertRelative(actual.pValue, expected, 1e-11, `n = ${count}, D = ${distance}`);
      },
    );
    // The limit: √n·D = 6.32, where the series is its leading term.
    const limit = Test.kolmogorovSmirnov(strayingBy(1000, 0.2), uniformCdf);
    assert.isFalse(limit.exact);
    assertRelative(limit.pValue, 2 * Math.exp(-80), 1e-11, "limit");
  });

  it("the two-sample Kolmogorov–Smirnov p-value keeps its precision in the far tail", () => {
    const low = Array.makeBy(90, (index) => index);
    const separated = Array.makeBy(100, (index) => 1000 + index);
    // Of the C(190, 90) orderings, only the two that separate the samples reach D = 1.
    const orderings = Array.reduce(low, 1, (total, index) => (total * (101 + index)) / (index + 1));
    const exact = Test.kolmogorovSmirnovTwoSample(low, separated);
    assert.isTrue(exact.exact);
    assertRelative(exact.pValue, 2 / orderings, 1e-12, "exact");
    const limit = Test.kolmogorovSmirnovTwoSample(low, separated, { exact: false });
    assertRelative(limit.pValue, 2 * Math.exp((-2 * 9000) / 190), 1e-12, "limit");
  });

  // A regression here hangs the run: the merge never advances past a NaN.
  it("a NaN in either sample makes the two-sample Kolmogorov–Smirnov test NaN", () =>
    Array.forEach(
      [
        [
          [1, Number.NaN],
          [2, 3],
        ],
        [
          [2, 3, 4],
          [Number.NaN, 1],
        ],
      ] as const,
      ([design, responses]) =>
        Array.forEach([true, false], (exact) => {
          const result = Test.kolmogorovSmirnovTwoSample(design, responses, { exact });
          assert.isNaN(result.statistic);
          assert.isNaN(result.pValue);
        }),
    ));

  it("Wilson and Clopper–Pearson intervals match prop.test and binom.test, at the edges too", () =>
    Array.forEach(fixtures.props, (prop) => {
      const label = `${prop.x}/${prop.n}`;
      const wilson = Test.wilson(prop.x, prop.n);
      const corrected = Test.wilson(prop.x, prop.n, { level: 0.9, correct: true });
      const exact = Test.clopperPearson(prop.x, prop.n);
      assertRelative(wilson.lower, prop.wilson[0] ?? 0, 1e-12, `${label} Wilson lower`);
      assertRelative(wilson.upper, prop.wilson[1] ?? 0, 1e-12, `${label} Wilson upper`);
      assertRelative(
        corrected.lower,
        prop.wilsonCorrected90[0] ?? 0,
        1e-12,
        `${label} corrected lower`,
      );
      assertRelative(
        corrected.upper,
        prop.wilsonCorrected90[1] ?? 0,
        1e-12,
        `${label} corrected upper`,
      );
      assertRelative(exact.lower, prop.clopperPearson[0] ?? 0, 1e-9, `${label} CP lower`);
      assertRelative(exact.upper, prop.clopperPearson[1] ?? 0, 1e-9, `${label} CP upper`);
    }));
});

describe("Scoring", () => {
  const { scores } = fixtures;

  it("Brier and log scores", () => {
    assertRelative(Scoring.brier(scores.p, scores.o), scores.brier, 1e-14, "Brier");
    assertRelative(Scoring.logScore(scores.p, scores.o), scores.log, 1e-14, "log");
    assert.strictEqual(Scoring.logScore([0], [1]), Infinity);
  });

  it("CRPS in closed form for the normal, and from draws", () => {
    Array.forEach(scores.crpsNormal, (expected, index) =>
      assertRelative(
        Scoring.crpsNormal(
          scores.mean[index] ?? 0,
          scores.sd[index] ?? 1,
          scores.observed[index] ?? 0,
        ),
        expected,
        1e-13,
        `normal ${index}`,
      ),
    );
    assertRelative(
      Scoring.crpsDraws(scores.draws, scores.target),
      scores.crpsDraws,
      1e-12,
      "draws",
    );
    // Many draws from the normal approach its closed form.
    const quantiles = Array.makeBy(4000, (row) =>
      Distribution.normal(1, 2).quantile((row + 0.5) / 4000),
    );
    assert.closeTo(Scoring.crpsDraws(quantiles, 0.3), Scoring.crpsNormal(1, 2, 0.3), 1e-3);
  });

  it("interval scores and calibration tables", () => {
    assert.strictEqual(Scoring.intervalScore(46, 54, 50, 0.1), 8);
    assert.strictEqual(Scoring.intervalScore(46, 54, 55, 0.1), 28);
    const table = Scoring.calibration([0.05, 0.1, 0.55, 0.95, 1], [0, 1, 1, 1, 1], 4);
    assert.deepStrictEqual(
      Array.map(table, (calibrationBin) => calibrationBin.count),
      [2, 0, 1, 2],
    );
    assert.strictEqual(table[0]?.observedRate, 0.5);
    assert.isNaN(table[1]?.meanForecast);
    assert.strictEqual(table[3]?.meanForecast, 0.975);
  });
});
