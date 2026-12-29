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
      Test.kruskalWallis(Array.map(fx.groups, (g) => Array.map(g, Math.round))),
      fx.kwTies,
      "ties",
    );
  });
});

const num = (v: number | string) => (v === "NA" ? Number.NaN : Number(v));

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
  Array.forEach(actual.terms, (term, i) => {
    assert.strictEqual(term.df, expected.df[i], `${label} ${term.term} df`);
    assertClose(term.sumSq, expected.sumSq[i] ?? 0, 1e-9, `${label} ${term.term} SS`);
    assertClose(term.statistic, num(expected.F[i] ?? 0), 1e-9, `${label} ${term.term} F`);
    assertClose(term.pValue, num(expected.pValue[i] ?? 0), 1e-8, `${label} ${term.term} p`);
  });
  const k = actual.terms.length;
  assert.strictEqual(actual.residual.df, expected.df[k]);
  assertClose(actual.residual.sumSq, expected.sumSq[k] ?? 0, 1e-9, `${label} residual`);
};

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
    const { a, b, y } = fx.twoWay;
    assertAnova(assertSuccess(Test.twoWayAnova(y, a, b)), fx.twoWay.table, "balanced");
    assertAnova(
      assertSuccess(Test.twoWayAnova(y, a, b, { interaction: false })),
      fx.twoWay.additive,
      "additive",
    );
    const u = fx.twoWayUnbalanced;
    assertAnova(assertSuccess(Test.twoWayAnova(u.y, u.a, u.b)), u.table, "unbalanced");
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
    Array.forEach(fx.ad, (c) => assertOutcome(Test.andersonDarling(c.x), c, `n = ${c.x.length}`)));

  it("Shapiro–Wilk matches R across its p-value regimes", () =>
    Array.forEach(fx.sw, (c) =>
      assertOutcome(Test.shapiroWilk(c.x), c, `n = ${c.x.length}`, 1e-6),
    ));
});

describe("correlation", () => {
  it("Pearson matches R, with the interval", () => {
    const r = Test.pearsonTest(fx.xs, fx.ys);
    assertOutcome(r, fx.pearson, "pearson");
    assertClose(r.estimate, fx.pearson.estimate, 1e-12, "estimate");
    assertClose(r.lower, fx.pearson.lower, 1e-8, "lower");
    assertClose(r.upper, fx.pearson.upper, 1e-9, "upper");
  });

  it.each([
    { method: "exact", x: fx.xs9, y: fx.ys9, expected: fx.spearman9, tolerance: 1e-12 },
    { method: "Edgeworth", x: fx.xs, y: fx.ys, expected: fx.spearman, tolerance: 1e-9 },
    { method: "ties", x: fx.xt, y: fx.yt, expected: fx.spearmanTies, tolerance: 1e-9 },
  ])("Spearman matches R for both signs of ρ ($method)", ({ x, y, expected, tolerance }) => {
    assertOutcome(Test.spearmanTest(x, y), expected, "positive", tolerance);
    const negative = Test.spearmanTest(
      x,
      Array.map(y, (v) => -v),
    );
    assertClose(negative.estimate, -expected.estimate, 1e-12, "negative estimate");
    assertClose(negative.pValue, expected.pValue, tolerance, "negative two-sided p");
  });

  it("Kendall matches R: exact and with ties", () => {
    const k = Test.kendallTest(fx.xs, fx.ys);
    assertOutcome(k, fx.kendall, "exact");
    assertClose(k.estimate, fx.kendall.estimate, 1e-12, "tau");
    assertOutcome(Test.kendallTest(fx.xs9, fx.ys9), fx.kendall9, "n = 9");
    const t = Test.kendallTest(fx.xt, fx.yt);
    assertOutcome(t, fx.kendallTies, "ties");
    assertClose(t.estimate, fx.kendallTies.estimate, 1e-12, "tau-b");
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
      Array.forEach(globalThis.Array.from(Test.adjust(fx.p, methods[key])), (v, i) =>
        assertClose(v, fx.adjust[key][i] ?? 0, 1e-12, `${key} ${i}`),
      ),
    );
  });
});

it("results round-trip through their schemas", () => {
  const r = Test.pearsonTest(fx.xs, fx.ys);
  assert.deepStrictEqual(
    Schema.decodeSync(Test.PearsonCorrelation)(Schema.encodeSync(Test.PearsonCorrelation)(r)),
    r,
  );
});
