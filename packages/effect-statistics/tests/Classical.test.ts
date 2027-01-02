import { assert, describe, it } from "@effect/vitest";
import * as Array from "effect/Array";
import * as Record from "effect/Record";
import * as Result from "effect/Result";
import * as Schema from "effect/Schema";
import * as Test from "../src/Test.ts";
import { assertSuccess } from "./helpers/result.ts";
import fx from "./fixtures/tests2.json" with { type: "json" };

const assertClose = (actual: number, expected: number, tolerance: number, label: string) =>
  assert.closeTo(actual, expected, tolerance * Math.max(1e-300, Math.abs(expected)), label);

const assertOutcome = (
  actual: { readonly statistic: number; readonly pValue: number },
  expected: { readonly statistic: number; readonly pValue: number },
  label: string,
  tolerance = 1e-9,
) => {
  assertClose(actual.statistic, expected.statistic, tolerance, `${label} statistic`);
  assertClose(actual.pValue, expected.pValue, tolerance, `${label} p`);
};

describe("rank tests", () => {
  it("Mann–Whitney matches R, exact and approximate", () => {
    assertOutcome(Test.mannWhitney(fx.a, fx.b), fx.mwExact, "exact");
    assertOutcome(Test.mannWhitney(fx.a, fx.b, { alternative: "less" }), fx.mwLess, "less");
    assertOutcome(Test.mannWhitney(fx.ta, fx.tb), fx.mwTies, "ties");
    assertOutcome(Test.mannWhitney(fx.big1, fx.big2), fx.mwBig, "large");
    assertOutcome(
      Test.mannWhitney(fx.big1, fx.big2, { correct: false }),
      fx.mwNoCorrect,
      "no correction",
    );
  });

  it("exact upper tails keep their precision, mirroring the lower ones", () => {
    Array.forEach([30, 45], (count) => {
      const low = Array.makeBy(count, (index) => index);
      const high = Array.makeBy(count, (index) => 100 + index);
      // Of the C(2n, n) orderings, one separates the samples this way round.
      const orderings = Array.reduce(
        low,
        1,
        (total, index) => (total * (count + 1 + index)) / (index + 1),
      );
      assertClose(
        Test.mannWhitney(high, low, { alternative: "greater" }).pValue,
        1 / orderings,
        1e-12,
        `greater, ${count}`,
      );
      assertClose(
        Test.mannWhitney(low, high, { alternative: "less" }).pValue,
        1 / orderings,
        1e-12,
        `less, ${count}`,
      );
      assertClose(Test.mannWhitney(high, low).pValue, 2 / orderings, 1e-12, `two-sided, ${count}`);
      // Kendall's test shares the tail: one permutation of n! is fully concordant.
      const permutations = Array.reduce(low, 1, (total, index) => total * (index + 1));
      assertClose(
        Test.kendallTest(low, high, { alternative: "greater" }).pValue,
        1 / permutations,
        1e-12,
        `Kendall, ${count}`,
      );
    });
  });

  it("Wilcoxon signed-rank matches R", () => {
    assertOutcome(Test.wilcoxonSignedRank(fx.d), fx.srExact, "exact");
    assertOutcome(
      Test.wilcoxonSignedRank(fx.d, { mu: 0.2, alternative: "greater" }),
      fx.srGreater,
      "greater",
    );
    assertOutcome(Test.wilcoxonSignedRank(fx.dt), fx.srTies, "ties and zeros");
    assertOutcome(Test.pairedWilcoxon(fx.a.slice(0, 15), fx.b.slice(0, 15)), fx.srPaired, "paired");
  });

  it("Kruskal–Wallis matches R", () => {
    const kw = Test.kruskalWallis(fx.groups);
    assertOutcome(kw, fx.kw, "kw");
    assert.strictEqual(kw.df, 2);
    assertOutcome(
      Test.kruskalWallis(Array.map(fx.groups, (group) => Array.map(group, Math.round))),
      fx.kwTies,
      "ties",
    );
  });
});

const num = (value: number | string) => (value === "NA" ? Number.NaN : Number(value));

const assertAnova = (
  actual: Test.Anova,
  expected: {
    readonly df: ReadonlyArray<number>;
    readonly sumSq: ReadonlyArray<number>;
    readonly F: ReadonlyArray<number | string>;
    readonly pValue: ReadonlyArray<number | string>;
  },
  label: string,
) => {
  Array.forEach(actual.terms, (term, index) => {
    assert.strictEqual(term.df, expected.df[index], `${label} ${term.term} df`);
    assertClose(term.sumSq, expected.sumSq[index] ?? 0, 1e-9, `${label} ${term.term} SS`);
    assertClose(term.statistic, num(expected.F[index] ?? 0), 1e-9, `${label} ${term.term} F`);
    assertClose(term.pValue, num(expected.pValue[index] ?? 0), 1e-8, `${label} ${term.term} p`);
  });
  const length = actual.terms.length;
  assert.strictEqual(actual.residual.df, expected.df[length]);
  assertClose(actual.residual.sumSq, expected.sumSq[length] ?? 0, 1e-9, `${label} residual`);
};

describe("a NaN in the sample", () => {
  const xs = [5, Number.NaN, 1, 4, 2];
  const ys = [0, 2.5, 3, 7, 9];
  const cases = Array.cartesian(["less", "greater", "twoSided"] as const, [true, false]).map(
    ([alternative, exact]) => ({ alternative, exact }),
  );

  it.each(cases)("gives the rank tests a NaN p-value ($alternative, exact: $exact)", (options) => {
    assert.isNaN(Test.mannWhitney(xs, ys, options).pValue, "mannWhitney, first sample");
    assert.isNaN(Test.mannWhitney(ys, xs, options).pValue, "mannWhitney, second sample");
    assert.isNaN(Test.wilcoxonSignedRank(xs, options).pValue, "wilcoxonSignedRank");
    // No positive value, so no rank enters V.
    const negative = Test.wilcoxonSignedRank([-1, Number.NaN, -3], options);
    assert.isNaN(negative.pValue, "wilcoxonSignedRank, all negative");
    assert.isNaN(Test.pairedWilcoxon(ys, xs, options).pValue, "pairedWilcoxon");
    assert.isNaN(Test.spearmanTest(xs, ys, options).pValue, "spearmanTest, first sample");
    assert.isNaN(Test.spearmanTest(ys, xs, options).pValue, "spearmanTest, second sample");
    assert.isNaN(Test.kendallTest(xs, ys, options).pValue, "kendallTest, first sample");
    assert.isNaN(Test.kendallTest(ys, xs, options).pValue, "kendallTest, second sample");
  });

  it("gives Kruskal–Wallis a NaN statistic and p-value", () => {
    const outcome = Test.kruskalWallis([xs, ys]);
    assert.isNaN(outcome.statistic);
    assert.isNaN(outcome.pValue);
  });
});

describe("ANOVA", () => {
  it("one-way matches R", () => {
    const table = Test.oneWayAnova(fx.groups);
    const [term] = table.terms;
    assertClose(term?.statistic ?? 0, fx.oneWay.F, 1e-10, "F");
    assertClose(term?.pValue ?? 0, fx.oneWay.pValue, 1e-9, "p");
    assert.deepStrictEqual([term?.df, table.residual.df], fx.oneWay.df);
    assertClose(table.residual.sumSq, fx.oneWay.sumSq[1] ?? 0, 1e-10, "residual");
  });

  it("two-way matches R's sequential sums of squares", () => {
    const { a: first, b: second, y: response } = fx.twoWay;
    assertAnova(
      assertSuccess(Test.twoWayAnova(response, first, second)),
      fx.twoWay.table,
      "balanced",
    );
    assertAnova(
      assertSuccess(Test.twoWayAnova(response, first, second, { interaction: false })),
      fx.twoWay.additive,
      "additive",
    );
    const twoWayUnbalanced = fx.twoWayUnbalanced;
    assertAnova(
      assertSuccess(Test.twoWayAnova(twoWayUnbalanced.y, twoWayUnbalanced.a, twoWayUnbalanced.b)),
      twoWayUnbalanced.table,
      "unbalanced",
    );
  });

  it("fails on an empty cell", () => {
    assert.isTrue(
      Result.isFailure(Test.twoWayAnova([1, 2, 3, 4], ["x", "x", "y", "y"], [0, 1, 0, 0])),
    );
  });
});

describe("proportions and exact tests", () => {
  it("prop.test matches R", () => {
    assertOutcome(Test.proportionTest([37], [80]), fx.prop1, "one");
    assertOutcome(
      Test.proportionTest([37], [80], { p: [0.4], correct: false, alternative: "greater" }),
      fx.prop1p,
      "one, given p",
    );
    assertOutcome(Test.proportionTest([37, 52], [80, 90]), fx.prop2, "two");
    assertOutcome(Test.proportionTest([37, 52, 20], [80, 90, 60]), fx.prop3, "three");
    const given = Test.proportionTest([37, 52, 20], [80, 90, 60], { p: [0.5, 0.5, 0.4] });
    assertOutcome(given, fx.prop3p, "three, given p");
    assert.strictEqual(given.df, 3);
  });

  it("Fisher's exact test matches R", () => {
    const table = [
      [3, 9],
      [10, 4],
    ] as const;
    assertClose(Test.fisherExact(table).pValue, fx.fisher.two, 1e-9, "two-sided");
    assertClose(
      Test.fisherExact(table, { alternative: "less" }).pValue,
      fx.fisher.less,
      1e-9,
      "less",
    );
    assertClose(
      Test.fisherExact(table, { alternative: "greater" }).pValue,
      fx.fisher.greater,
      1e-9,
      "greater",
    );
  });
});

describe("normality", () => {
  it("Anderson–Darling matches nortest", () =>
    Array.forEach(fx.ad, (current) =>
      assertOutcome(Test.andersonDarling(current.x), current, `n = ${current.x.length}`),
    ));

  it("Shapiro–Wilk matches R across its p-value regimes", () =>
    Array.forEach(fx.sw, (current) =>
      assertOutcome(Test.shapiroWilk(current.x), current, `n = ${current.x.length}`, 1e-6),
    ));
});

const permutations = (items: ReadonlyArray<number>): ReadonlyArray<ReadonlyArray<number>> =>
  Array.isReadonlyArrayEmpty(items)
    ? [[]]
    : Array.flatMap(items, (item) =>
        Array.map(permutations(Array.filter(items, (other) => other !== item)), (rest) => [
          item,
          ...rest,
        ]),
      );

const squaredDistance = (left: ReadonlyArray<number>, right: ReadonlyArray<number>): number =>
  Array.reduce(left, 0, (total, value, index) => total + (value - (right[index] ?? 0)) ** 2);

describe("correlation", () => {
  it("Pearson matches R, with the interval", () => {
    const pearsonTestResult = Test.pearsonTest(fx.xs, fx.ys);
    assertOutcome(pearsonTestResult, fx.pearson, "pearson");
    assertClose(pearsonTestResult.estimate, fx.pearson.estimate, 1e-12, "estimate");
    assertClose(pearsonTestResult.lower, fx.pearson.lower, 1e-8, "lower");
    assertClose(pearsonTestResult.upper, fx.pearson.upper, 1e-9, "upper");
  });

  it("Pearson keeps its digits on very large and very small samples", () => {
    const expected = Test.pearsonTest(fx.xs, fx.ys);
    Array.forEach([2 ** 900, 2 ** -900], (scale) =>
      assert.deepStrictEqual(
        Test.pearsonTest(
          Array.map(fx.xs, (value) => value * scale),
          fx.ys,
        ),
        expected,
      ),
    );
  });

  it.each([
    { method: "exact", x: fx.xs9, y: fx.ys9, expected: fx.spearman9, tolerance: 1e-12 },
    { method: "Edgeworth", x: fx.xs, y: fx.ys, expected: fx.spearman, tolerance: 1e-9 },
    { method: "ties", x: fx.xt, y: fx.yt, expected: fx.spearmanTies, tolerance: 1e-9 },
  ])(
    "Spearman matches R for both signs of ρ ($method)",
    ({ x: value, y: response, expected, tolerance }) => {
      assertOutcome(Test.spearmanTest(value, response), expected, "positive", tolerance);
      const negative = Test.spearmanTest(
        value,
        Array.map(response, (variance) => -variance),
      );
      assertClose(negative.estimate, -expected.estimate, 1e-12, "negative estimate");
      assertClose(negative.pValue, expected.pValue, tolerance, "negative two-sided p");
    },
  );

  it("Spearman's exact p-value counts the permutations at least as extreme, whatever sizes came before", () => {
    const sizes = [4, 6, 3, 5, 6, 4];
    Array.forEach(sizes, (size) => {
      const identity = Array.makeBy(size, (index) => index);
      const all = permutations(identity);
      const spreads = Array.map(all, (permuted) => squaredDistance(identity, permuted));
      Array.forEach(all, (permuted, index) => {
        const spread = spreads[index] ?? Number.NaN;
        const atLeast = Array.filter(spreads, (other) => other >= spread).length;
        assertClose(
          Test.spearmanTest(identity, permuted, { alternative: "less" }).pValue,
          atLeast / all.length,
          1e-15,
          `n = ${size}, D = ${spread}`,
        );
      });
    });
  });

  it("Kendall matches R: exact and with ties", () => {
    const firstKendallTestResult = Test.kendallTest(fx.xs, fx.ys);
    assertOutcome(firstKendallTestResult, fx.kendall, "exact");
    assertClose(firstKendallTestResult.estimate, fx.kendall.estimate, 1e-12, "tau");
    assertOutcome(Test.kendallTest(fx.xs9, fx.ys9), fx.kendall9, "n = 9");
    const secondKendallTestResult = Test.kendallTest(fx.xt, fx.yt);
    assertOutcome(secondKendallTestResult, fx.kendallTies, "ties");
    assertClose(secondKendallTestResult.estimate, fx.kendallTies.estimate, 1e-12, "tau-b");
  });
});

describe("corrections", () => {
  it("matches p.adjust", () => {
    const methods = {
      bonferroni: "bonferroni",
      holm: "holm",
      hochberg: "hochberg",
      BH: "benjaminiHochberg",
      BY: "benjaminiYekutieli",
    } as const;
    Array.forEach(Record.keys(methods), (key) =>
      Array.forEach(globalThis.Array.from(Test.adjust(fx.p, methods[key])), (variance, index) =>
        assertClose(variance, fx.adjust[key][index] ?? 0, 1e-12, `${key} ${index}`),
      ),
    );
  });
});

it("results round-trip through their schemas", () => {
  const pearsonTestResult = Test.pearsonTest(fx.xs, fx.ys);
  assert.deepStrictEqual(
    Schema.decodeSync(Test.PearsonCorrelation)(
      Schema.encodeSync(Test.PearsonCorrelation)(pearsonTestResult),
    ),
    pearsonTestResult,
  );
});
