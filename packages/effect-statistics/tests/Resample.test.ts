import { assert, describe, it } from "@effect/vitest";
import * as Array from "effect/Array";
import * as Resample from "../src/Resample.ts";
import fx from "./fixtures/resample.json" with { type: "json" };
import { seeded } from "./helpers/source.ts";

const assertClose = (actual: number, expected: number, tolerance: number, label: string) =>
  assert.closeTo(actual, expected, tolerance * Math.max(1, Math.abs(expected)), label);

const mean = (data: ReadonlyArray<number>) => (indices: ArrayLike<number>) =>
  Array.reduce(globalThis.Array.from(indices), 0, (s, i) => s + (data[i] ?? 0)) / indices.length;

const sd = (data: ReadonlyArray<number>) => (indices: ArrayLike<number>) => {
  const m = mean(data)(indices);
  const ss = Array.reduce(
    globalThis.Array.from(indices),
    0,
    (s, i) => s + ((data[i] ?? 0) - m) ** 2,
  );
  return Math.sqrt(ss / (indices.length - 1));
};

const stream = (i: number) => seeded(1000 + i);

describe("bootstrap intervals", () => {
  it("match SciPy on the same replicates", () =>
    Array.forEach(["mean", "sd"] as const, (name) => {
      const c = fx[name];
      Array.forEach([0.95, 0.9] as const, (level) => {
        const e = level === 0.95 ? c.l95 : c.l90;
        const check = (method: Resample.IntervalMethod, expected: ReadonlyArray<number>) => {
          const ci = Resample.interval(c.replicates, c.observed, method, { level });
          assertClose(ci.lower, expected[0] ?? 0, 1e-12, `${name} ${level} ${method.method} lower`);
          assertClose(ci.upper, expected[1] ?? 0, 1e-12, `${name} ${level} ${method.method} upper`);
        };
        check({ method: "percentile" }, e.percentile);
        check({ method: "basic" }, e.basic);
        check({ method: "bca", jackknife: c.jackknife }, e.bca);
      });
      const greater = Resample.interval(
        c.replicates,
        c.observed,
        { method: "bca", jackknife: c.jackknife },
        { alternative: "greater" },
      );
      assertClose(greater.lower, c.greater, 1e-12, `${name} one-sided`);
      assert.strictEqual(greater.upper, Number.POSITIVE_INFINITY);
    }));

  it("computes the jackknife values SciPy uses for BCa", () => {
    const j = Resample.jackknife(fx.x.length, sd(fx.x));
    Array.forEach(fx.sd.jackknife, (v, i) => assertClose(j.values[i] ?? 0, v, 1e-12, `${i}`));
  });

  it("gives the jackknife bias and standard error of the mean", () => {
    const x = fx.x;
    const j = Resample.jackknife(x.length, mean(x));
    assertClose(j.bias, 0, 1e-12, "unbiased");
    assertClose(
      j.standardError,
      sd(x)(Array.range(0, x.length - 1)) / Math.sqrt(x.length),
      1e-12,
      "se",
    );
  });

  it("is the same split into slices", () => {
    const options = { size: fx.x.length, statistic: mean(fx.x), stream };
    const whole = Resample.replicates({ ...options, resamples: 600 });
    const parts = [
      ...Resample.replicates({ ...options, resamples: 250 }),
      ...Resample.replicates({ ...options, resamples: 350, from: 250 }),
    ];
    assert.deepStrictEqual(globalThis.Array.from(whole), parts);
  });

  it("covers the mean of the data's distribution", () => {
    const result = Resample.bootstrap({
      size: fx.x.length,
      statistic: mean(fx.x),
      resamples: 4000,
      stream,
    });
    assert.isBelow(result.interval.lower, result.estimate);
    assert.isAbove(result.interval.upper, result.estimate);
    // The bootstrap standard error of a mean is close to s / √n.
    assertClose(result.standardError, sd(fx.x)(Array.range(0, 24)) / 5, 0.05, "se");
    assertClose(result.bias, 0, 0.01, "bias");
  });
});

describe("permutation tests", () => {
  const pooled = [...fx.a, ...fx.b];
  const difference = (indices: Int32Array) =>
    mean(pooled)(indices.subarray(0, fx.a.length)) - mean(pooled)(indices.subarray(fx.a.length));

  it("matches SciPy's exact independent test", () =>
    Array.forEach(
      [
        ["twoSided", "two-sided"],
        ["less", "less"],
        ["greater", "greater"],
      ] as const,
      ([alternative, key]) => {
        const r = Resample.permutationTest({
          groups: [fx.a.length, fx.b.length],
          statistic: difference,
          alternative,
          stream,
        });
        assert.isTrue(r.exact);
        assert.strictEqual(r.null.length, 1716);
        assertClose(r.statistic, fx.permStatistic, 1e-12, "statistic");
        assertClose(r.pValue, fx.perm[key], 1e-12, key);
      },
    ));

  it("approaches the exact p-value with random permutations", () => {
    const r = Resample.permutationTest({
      groups: [fx.a.length, fx.b.length],
      statistic: difference,
      permutations: 1000,
      stream,
    });
    assert.isFalse(r.exact);
    assertClose(r.pValue, fx.perm["two-sided"], 0.6, "two-sided");
  });

  it("matches SciPy's exact paired test", () => {
    const d = Array.map(fx.p, (v, i) => v - (fx.q[i] ?? 0));
    const statistic = (swapped: Uint8Array) =>
      Array.reduce(d, 0, (s, v, i) => s + (swapped[i] === 1 ? -v : v)) / d.length;
    Array.forEach(
      [
        ["twoSided", "two-sided"],
        ["less", "less"],
        ["greater", "greater"],
      ] as const,
      ([alternative, key]) =>
        assertClose(
          Resample.pairedPermutationTest({ size: d.length, statistic, alternative, stream }).pValue,
          fx.paired[key],
          1e-12,
          key,
        ),
    );
  });
});

it("Monte Carlo tests add one to both sides", () => {
  const r = Resample.monteCarloTest({
    observed: 2,
    simulate: () => 1,
    simulations: 99,
    alternative: "greater",
    stream,
  });
  assert.strictEqual(r.pValue, 1 / 100);
});
