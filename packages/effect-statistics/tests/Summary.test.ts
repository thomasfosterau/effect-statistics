import { assert, describe, it } from "@effect/vitest";
import * as Array from "effect/Array";
import * as Order from "effect/Order";
import * as Predicate from "effect/Predicate";
import * as Schema from "effect/Schema";
import * as Linalg from "../src/Linalg.ts";
import * as Summary from "../src/Summary.ts";
import fixtures from "./fixtures/summary.json" with { type: "json" };
import { seeded } from "./helpers/source.ts";

const samples: Record<string, ReadonlyArray<number>> = fixtures.samples;

const rules = ["sturges", "scott", "fd", "auto"] as const;

const isQuantileType = (t: number): t is Summary.QuantileType =>
  Number.isInteger(t) && t >= 1 && t <= 9;

const assertRelativeClose = (actual: number, expected: number, tolerance: number, label: string) =>
  assert.isAtMost(
    Math.abs(actual - expected),
    tolerance * Math.max(1, Math.abs(expected)),
    `${label}: ${actual} vs ${expected}`,
  );

describe("Summary", () => {
  it("quantiles of all nine Hyndman–Fan types match NumPy's methods", () =>
    Array.forEach(fixtures.quantiles, ({ sample, type, values }) => {
      if (!isQuantileType(type)) return assert.fail(`bad type ${type}`);
      const xs = samples[sample] ?? [];
      Array.forEach(fixtures.ps, (p, k) => {
        const expected = values[k] ?? Number.NaN;
        assertRelativeClose(
          Summary.quantile(xs, p, type),
          expected,
          1e-14,
          `${sample} type ${type} p=${p}`,
        );
      });
      const all = Summary.quantiles(xs, fixtures.ps, type);
      Array.forEach(fixtures.ps, (p, k) =>
        assertRelativeClose(
          all[k] ?? Number.NaN,
          values[k] ?? Number.NaN,
          1e-14,
          `${sample} type ${type} p=${p} (sorted)`,
        ),
      );
    }));

  it.prop(
    "a NaN anywhere in the sample propagates to all quantiles and the ECDF",
    {
      before: Schema.Array(Schema.Finite),
      after: Schema.Array(Schema.Finite),
      p: Schema.Literals([0, 0.1, 0.5, 0.9, 1]),
      type: Schema.Literals([1, 2, 3, 4, 5, 6, 7, 8, 9]),
      weight: Schema.Literals([0, 1]),
    },
    ({ before, after, p, type, weight }) => {
      const xs = [...before, Number.NaN, ...after];
      const weights = Array.map(xs, (_, i) => (i === before.length ? weight : 1));
      assert.isNaN(Summary.quantile(xs, p, type));
      assert.deepStrictEqual(globalThis.Array.from(Summary.quantiles(xs, [0, p, 1], type)), [
        Number.NaN,
        Number.NaN,
        Number.NaN,
      ]);
      assert.isNaN(Summary.median(xs));
      assert.isNaN(Summary.medianAbsoluteDeviation(xs));
      assert.isNaN(Summary.interquartileRange(xs));
      assert.isNaN(Summary.weightedQuantile(xs, weights, p));
      Array.forEach([Summary.ecdf(xs), Summary.ecdf(xs, weights)], (cdf) => {
        assert.isNaN(cdf(-Infinity));
        assert.isNaN(cdf(0));
        assert.isNaN(cdf(Infinity));
      });
    },
    { arbitrary: { seed: 5 } },
  );

  it("a NaN affects only its own group and empty groups still return NaN", () => {
    const keys = [0, 1, 0, 1, 0, 1, -1];
    const xs = new Float64Array([2, -Infinity, Number.NaN, 5, 1, Infinity, Number.NaN]);
    assert.deepStrictEqual(globalThis.Array.from(Summary.groupQuantile(keys, xs, 3, 0.5)), [
      Number.NaN,
      5,
      Number.NaN,
    ]);
  });

  it("invalid probabilities and weights still throw when the sample contains NaN", () => {
    const xs = [1, Number.NaN];
    assert.throws(() => Summary.quantiles(xs, [0.5, 2]), Summary.SummaryError);
    assert.throws(() => Summary.weightedQuantile(xs, [1, -1], 0.5), Summary.SummaryError);
    assert.throws(() => Summary.ecdf(xs, [1]), Summary.SummaryError);
  });

  it("selection leaves its input alone and agrees with sorting on large samples", () => {
    const source = seeded(1);
    const xs = Float64Array.from({ length: 10_001 }, () => source.nextDouble());
    const copy = xs.slice();
    const sorted = Array.sort(globalThis.Array.from(xs), Order.Number);
    assert.strictEqual(Summary.median(xs), sorted[5000]);
    assert.deepStrictEqual(globalThis.Array.from(xs), globalThis.Array.from(copy));
    assert.strictEqual(Summary.quantile([2, 2, 2, 2], 0.3), 2);
  });

  it("several quantiles by selection equal those of the sorted sample", () => {
    const source = seeded(3);
    // Large enough for Floyd–Rivest's sampling step, with ties and odd lengths.
    Array.forEach([100_003, 50_000], (n) => {
      const xs = Float64Array.from({ length: n }, () => Math.floor(source.nextDouble() * 5000));
      const sorted = Float64Array.from(Array.sort(globalThis.Array.from(xs), Order.Number));
      const ps = [0.9, 0, 0.1, 0.5, 0.50001, 1, 0.1];
      Array.forEach([1, 3, 6, 7, 9] as const, (type) => {
        const expected = Array.map(ps, (p) => Summary.quantiles(sorted, [p], type)[0]);
        assert.deepStrictEqual(globalThis.Array.from(Summary.quantiles(xs, ps, type)), expected);
        assert.strictEqual(
          Summary.quantile(xs, 0.37, type),
          Summary.quantiles(sorted, [0.37], type)[0],
        );
      });
    });
  });

  it("unweighted moments keep their digits at a large offset and odd length", () => {
    const source = seeded(4);
    const small = Float64Array.from({ length: 4001 }, () => source.nextDouble() * 10);
    // Adding 1e9 rounds each value; subtracting it again is exact, giving the reference.
    const xs = small.map((x) => 1e9 + x);
    const reference = Summary.moments(xs.map((x) => x - 1e9));
    const plain = Summary.moments(xs);
    assertRelativeClose(plain.mean - 1e9, reference.mean, 1e-6, "mean");
    assertRelativeClose(
      Summary.mean(globalThis.Array.from(xs)),
      plain.mean,
      1e-15,
      "mean of a plain array",
    );
    assertRelativeClose(plain.m2, reference.m2, 1e-12, "m2");
    assertRelativeClose(Summary.skewness(plain), Summary.skewness(reference), 1e-9, "skewness");
    assertRelativeClose(Summary.kurtosis(plain), Summary.kurtosis(reference), 1e-9, "kurtosis");
    assert.isNaN(Summary.mean([]));
  });

  it("weighted quantiles match NumPy's inverted CDF, and the ECDF", () => {
    Array.forEach(fixtures.weighted, ({ quantiles, values, weights }) =>
      Array.forEach(fixtures.ps.slice(1), (p, k) =>
        assert.strictEqual(
          Summary.weightedQuantile(values, weights, p),
          quantiles[k + 1],
          `p=${p}`,
        ),
      ),
    );
    const F = Summary.ecdf([3, 1, 2, 2]);
    assert.deepStrictEqual(Array.map([0, 1, 1.5, 2, 3, 9], F), [0, 0.25, 0.25, 0.75, 1, 1]);
    assert.strictEqual(Summary.ecdf([1, 2], [3, 1])(1), 0.75);
  });

  it("moments match NumPy and SciPy, for every weight kind", () => {
    const { values, weights } = fixtures.moments;
    const m = Summary.moments(values);
    assertRelativeClose(Summary.variance(m), fixtures.moments.var, 1e-12, "variance");
    assertRelativeClose(Summary.skewness(m), fixtures.moments.skew, 1e-10, "skewness");
    assertRelativeClose(Summary.kurtosis(m), fixtures.moments.kurtosis, 1e-10, "kurtosis");
    const w = Summary.moments(values, weights);
    assertRelativeClose(w.mean, fixtures.moments.mean, 1e-13, "weighted mean");
    assertRelativeClose(
      Summary.variance(w, { kind: "analytic" }),
      fixtures.moments.awVar,
      1e-12,
      "analytic",
    );
    // Integer frequency weights equal repeating the observations.
    const repeated = Summary.moments([1, 2, 2, 3, 3, 3]);
    const frequency = Summary.moments([1, 2, 3], [1, 2, 3]);
    assertRelativeClose(
      Summary.variance(frequency, { kind: "frequency" }),
      Summary.variance(repeated),
      1e-14,
      "frequency",
    );
    assertRelativeClose(
      Summary.skewness(frequency),
      Summary.skewness(repeated),
      1e-13,
      "frequency skewness",
    );
  });

  it("merging summaries equals summarising the concatenation, at a large offset too", () => {
    const source = seeded(2);
    Array.forEach([0, 1e9], (offset) => {
      const xs = Float64Array.from({ length: 3000 }, () => offset + source.nextDouble() * 10);
      const ws = Float64Array.from({ length: 3000 }, () => source.nextDouble() * 2);
      const whole = Summary.moments(xs, ws);
      const chunks = [0, 17, 1000, 1001, 2500, 3000];
      const merged = Array.reduce(
        Array.zip(chunks, chunks.slice(1)),
        Summary.empty,
        (acc, [a, b]) =>
          Summary.combine(acc, Summary.moments(xs.subarray(a, b), ws.subarray(a, b))),
      );
      assertRelativeClose(merged.mean, whole.mean, 1e-15, `mean at ${offset}`);
      assertRelativeClose(merged.m2, whole.m2, 1e-9, `m2 at ${offset}`);
      assertRelativeClose(
        Summary.skewness(merged),
        Summary.skewness(whole),
        1e-6,
        `skewness at ${offset}`,
      );
      assertRelativeClose(
        Summary.kurtosis(merged),
        Summary.kurtosis(whole),
        1e-6,
        `kurtosis at ${offset}`,
      );
      // The variance at an offset of 1e9 keeps its digits (a naive Σx² would lose them all).
      assertRelativeClose(
        Summary.variance(whole, { corrected: false }),
        100 / 12,
        0.05,
        `variance at ${offset}`,
      );
    });
    const one = Array.reduce([4, 8, 15, 16, 23, 42], Summary.empty, (m, x) => Summary.add(m, x));
    assertRelativeClose(one.mean, 18, 1e-15, "streamed mean");
    assertRelativeClose(
      Summary.variance(one),
      Summary.variance(Summary.moments([4, 8, 15, 16, 23, 42])),
      1e-14,
      "streamed variance",
    );
  });

  it("histograms match NumPy's bin rules", () => {
    Array.forEach(fixtures.histograms, ({ bins, counts, edges }) => {
      const h = Summary.histogram(fixtures.moments.values, {
        bins: Predicate.isNumber(bins) ? bins : (rules.find((rule) => rule === bins) ?? "auto"),
      });
      assert.strictEqual(h.counts.length, counts.length, `${bins} bin count`);
      Array.forEach(edges, (e, i) =>
        assertRelativeClose(h.edges[i] ?? Number.NaN, e, 1e-12, `${bins} edge ${i}`),
      );
      assert.deepStrictEqual(globalThis.Array.from(h.counts), counts, `${bins} counts`);
    });
    const weighted = Summary.histogram([0, 0.5, 1], { bins: [0, 0.5, 1], weights: [2, 3, 4] });
    assert.deepStrictEqual(globalThis.Array.from(weighted.counts), [2, 7]);
    assert.throws(() => Summary.histogram([1], { bins: [1, 0] }), Summary.SummaryError);
  });

  it("covariance and correlation", () => {
    assert.closeTo(Summary.covariance([1, 2, 3], [1, 2, 4]), 1.5, 1e-15);
    assert.closeTo(Summary.correlation([1, 2, 3], [-2, -4, -6]), -1, 1e-15);
    const m = Summary.covarianceMatrix([
      [1, 2, 3, 4],
      [2, 1, 4, 3],
      [0, 0, 1, 1],
    ]);
    assert.strictEqual(Linalg.get(m, 0, 1), Linalg.get(m, 1, 0));
    assert.closeTo(Linalg.get(m, 0, 0), 5 / 3, 1e-15);
    assert.closeTo(Linalg.get(m, 2, 1), Summary.covariance([2, 1, 4, 3], [0, 0, 1, 1]), 1e-15);
  });

  it("Gini and Lorenz, plain and grouped", () => {
    assert.strictEqual(Summary.gini([5, 5, 5]), 0);
    assert.closeTo(Summary.gini([0, 0, 0, 1]), 0.75, 1e-15);
    // A grouped table equals the same individuals listed out.
    assert.closeTo(
      Summary.gini([10, 20, 60], [3, 2, 1]),
      Summary.gini([10, 10, 10, 20, 20, 60]),
      1e-15,
    );
    const curve = Summary.lorenz([1, 1, 2]);
    assert.deepStrictEqual(globalThis.Array.from(curve.share), [0, 0.25, 0.5, 1]);
  });

  it("grouped reductions over an integer key column", () => {
    const keys = new Int32Array([2, 0, 1, 1, 0, 2, 2, 5]);
    const values = [9, 1, 4, 6, 3, 7, 8, 100];
    assert.deepStrictEqual(globalThis.Array.from(Summary.groupCount(keys, 3)), [2, 2, 3]);
    assert.deepStrictEqual(globalThis.Array.from(Summary.groupSum(keys, values, 3)), [4, 10, 24]);
    assert.deepStrictEqual(
      globalThis.Array.from(Summary.groupMean(keys, values, 4)).slice(0, 3),
      [2, 5, 8],
    );
    assert.isTrue(Number.isNaN(Summary.groupMean(keys, values, 4)[3] ?? 0));
    assert.deepStrictEqual(
      globalThis.Array.from(Summary.groupQuantile(keys, values, 3, 0.5)),
      [2, 5, 8],
    );
    assert.deepStrictEqual(
      globalThis.Array.from(Summary.groupMean(keys, values, 3, [1, 3, 1, 1, 1, 1, 1, 1])),
      [(1 * 3 + 3) / 4, 5, 8],
    );
  });
});
