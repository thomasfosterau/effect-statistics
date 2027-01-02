import { assert, describe, it } from "@effect/vitest";
import * as Array from "effect/Array";
import * as Schema from "effect/Schema";
import * as Resample from "../src/Resample.ts";
import fx from "./fixtures/resample.json" with { type: "json" };
import { seeded } from "./helpers/source.ts";

const assertClose = (actual: number, expected: number, tolerance: number, label: string) =>
  assert.closeTo(actual, expected, tolerance * Math.max(1, Math.abs(expected)), label);

const mean = (data: ReadonlyArray<number>) => (indices: ArrayLike<number>) =>
  Array.reduce(globalThis.Array.from(indices), 0, (total, row) => total + (data[row] ?? 0)) /
  indices.length;

const sd = (data: ReadonlyArray<number>) => (indices: ArrayLike<number>) => {
  const meanValue = mean(data)(indices);
  const ss = Array.reduce(
    globalThis.Array.from(indices),
    0,
    (total, row) => total + ((data[row] ?? 0) - meanValue) ** 2,
  );
  return Math.sqrt(ss / (indices.length - 1));
};

const stream = (row: number) => seeded(1000 + row);

describe("bootstrap intervals", () => {
  it("match SciPy on the same replicates", () =>
    Array.forEach(["mean", "sd"] as const, (name) => {
      const current = fx[name];
      Array.forEach([0.95, 0.9] as const, (level) => {
        const l95 = level === 0.95 ? current.l95 : current.l90;
        const check = (method: Resample.IntervalMethod, expected: ReadonlyArray<number>) => {
          const ci = Resample.interval(current.replicates, current.observed, method, { level });
          assertClose(ci.lower, expected[0] ?? 0, 1e-12, `${name} ${level} ${method.method} lower`);
          assertClose(ci.upper, expected[1] ?? 0, 1e-12, `${name} ${level} ${method.method} upper`);
        };
        check({ method: "percentile" }, l95.percentile);
        check({ method: "basic" }, l95.basic);
        check({ method: "bca", jackknife: current.jackknife }, l95.bca);
      });
      const greater = Resample.interval(
        current.replicates,
        current.observed,
        { method: "bca", jackknife: current.jackknife },
        { alternative: "greater" },
      );
      assertClose(greater.lower, current.greater, 1e-12, `${name} one-sided`);
      assert.strictEqual(greater.upper, Number.POSITIVE_INFINITY);
    }));

  it.prop(
    "a NaN replicate makes every bound computed from the replicates NaN",
    {
      before: Schema.Array(Schema.Finite),
      after: Schema.Array(Schema.Finite),
      level: Schema.Literals([0.5, 0.95]),
      method: Schema.Literals(["percentile", "basic", "bca"]),
    },
    ({ after, before, level, method: name }) => {
      const replicates = [...before, Number.NaN, ...after];
      const method: Resample.IntervalMethod =
        name === "bca" ? { method: name, jackknife: [1, 2, 4] } : { method: name };
      const bounds = (alternative: "twoSided" | "less" | "greater") =>
        Resample.interval(replicates, 3, method, { level, alternative });
      assert.deepStrictEqual(bounds("twoSided"), { lower: Number.NaN, upper: Number.NaN });
      assert.deepStrictEqual(bounds("less"), { lower: -Infinity, upper: Number.NaN });
      assert.deepStrictEqual(bounds("greater"), { lower: Number.NaN, upper: Infinity });
    },
    { arbitrary: { seed: 169 } },
  );

  it("computes the jackknife values SciPy uses for BCa", () => {
    const jackknife = Resample.jackknife(fx.x.length, sd(fx.x));
    Array.forEach(fx.sd.jackknife, (jackknifeEntry, index) =>
      assertClose(jackknife.values[index] ?? 0, jackknifeEntry, 1e-12, `${index}`),
    );
  });

  it("gives the jackknife bias and standard error of the mean", () => {
    const fxX = fx.x;
    const jackknife = Resample.jackknife(fxX.length, mean(fxX));
    assertClose(jackknife.bias, 0, 1e-12, "unbiased");
    assertClose(
      jackknife.standardError,
      sd(fxX)(Array.range(0, fxX.length - 1)) / Math.sqrt(fxX.length),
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
        const resamplingTest = Resample.permutationTest({
          groups: [fx.a.length, fx.b.length],
          statistic: difference,
          alternative,
          stream,
        });
        assert.isTrue(resamplingTest.exact);
        assert.strictEqual(resamplingTest.null.length, 1716);
        assertClose(resamplingTest.statistic, fx.permStatistic, 1e-12, "statistic");
        assertClose(resamplingTest.pValue, fx.perm[key], 1e-12, key);
      },
    ));

  it("approaches the exact p-value with random permutations", () => {
    const resamplingTest = Resample.permutationTest({
      groups: [fx.a.length, fx.b.length],
      statistic: difference,
      permutations: 1000,
      stream,
    });
    assert.isFalse(resamplingTest.exact);
    assertClose(resamplingTest.pValue, fx.perm["two-sided"], 0.6, "two-sided");
  });

  it("matches SciPy's exact paired test", () => {
    const dimensions = Array.map(fx.p, (pEntry, index) => pEntry - (fx.q[index] ?? 0));
    const statistic = (swapped: Uint8Array) =>
      Array.reduce(
        dimensions,
        0,
        (total, variance, index) => total + (swapped[index] === 1 ? -variance : variance),
      ) / dimensions.length;
    Array.forEach(
      [
        ["twoSided", "two-sided"],
        ["less", "less"],
        ["greater", "greater"],
      ] as const,
      ([alternative, key]) =>
        assertClose(
          Resample.pairedPermutationTest({
            size: dimensions.length,
            statistic,
            alternative,
            stream,
          }).pValue,
          fx.paired[key],
          1e-12,
          key,
        ),
    );
  });
});

it("Monte Carlo tests add one to both sides", () => {
  const resamplingTest = Resample.monteCarloTest({
    observed: 2,
    simulate: () => 1,
    simulations: 99,
    alternative: "greater",
    stream,
  });
  assert.strictEqual(resamplingTest.pValue, 1 / 100);
});
