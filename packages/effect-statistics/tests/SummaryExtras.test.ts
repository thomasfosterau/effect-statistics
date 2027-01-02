import { assert, describe, it } from "@effect/vitest";
import * as Array from "effect/Array";
import * as Schema from "effect/Schema";
import * as Result from "effect/Result";
import * as Kde from "../src/Kde.ts";
import * as Summary from "../src/Summary.ts";
import fixtures from "./fixtures/summary2.json" with { type: "json" };
import { between, integer, literal, oneOf } from "./helpers/arbitraries.ts";
import { assertSuccess } from "./helpers/result.ts";

const assertClose = (
  actual: ArrayLike<number>,
  expected: ReadonlyArray<number>,
  tolerance: number,
  label: string,
) => {
  assert.strictEqual(actual.length, expected.length, `${label} length`);
  Array.forEach(expected, (exponent, index) =>
    assert.closeTo(
      actual[index] ?? Number.NaN,
      exponent,
      tolerance * Math.max(1, Math.abs(exponent)),
      `${label}[${index}]`,
    ),
  );
};

const { x: value } = fixtures;

describe("Summary: ranks and robust statistics", () => {
  it("ranks match SciPy's rankdata for every tie method", () =>
    Array.forEach(["average", "min", "max", "dense", "ordinal"] as const, (method) =>
      assertClose(Summary.ranks(value, method), fixtures.ranks[method], 0, method),
    ));

  it("a NaN makes every rank NaN, for every tie method", () =>
    Array.forEach(["average", "min", "max", "dense", "ordinal"] as const, (method) =>
      assert.deepStrictEqual(
        Summary.ranks([3, Number.NaN, 1, 2], method),
        new Float64Array(4).fill(Number.NaN),
        method,
      ),
    ));

  it("frequencies, mode, MAD, IQR and trimmed and winsorised means match R and SciPy", () => {
    const frequencies = Summary.frequencies([2, 1, 2, 3, 2]);
    assert.deepStrictEqual(globalThis.Array.from(frequencies.values), [1, 2, 3]);
    assert.deepStrictEqual(globalThis.Array.from(frequencies.counts), [1, 3, 1]);
    assert.strictEqual(Summary.mode(value), fixtures.mode);
    assert.closeTo(Summary.medianAbsoluteDeviation(value), fixtures.mad, 1e-14);
    assert.closeTo(Summary.medianAbsoluteDeviation(value, 1), fixtures.madRaw, 1e-14);
    assert.closeTo(Summary.interquartileRange(value), fixtures.iqr, 1e-14);
    assert.closeTo(Summary.trimmedMean(value, 0.1), fixtures.trimmed, 1e-14);
    assert.closeTo(Summary.trimmedMean(value, 0.25), fixtures.trimmed25, 1e-14);
    assert.closeTo(Summary.winsorizedMean(value, 0.1), fixtures.winsorized, 1e-14);
    assert.strictEqual(Summary.trimmedMean([1, 2, 3, 4, 100], 0.5), 3);
  });

  it.prop(
    "a NaN anywhere makes the trimmed and winsorised means NaN",
    {
      before: Schema.Array(Schema.Finite),
      after: Schema.Array(Schema.Finite),
      proportion: Schema.Literals([0, 0.1, 0.25, 0.49, 0.5]),
    },
    ({ after, before, proportion }) => {
      const values = [...before, Number.NaN, ...after];
      assert.isNaN(Summary.trimmedMean(values, proportion));
      assert.isNaN(Summary.winsorizedMean(values, proportion));
    },
    { arbitrary: { seed: 174 } },
  );

  it("autocorrelations and partial autocorrelations match R's acf and pacf", () => {
    assertClose(Summary.autocorrelation(fixtures.ar, 10), fixtures.acf, 1e-12, "acf");
    assertClose(Summary.partialAutocorrelation(fixtures.ar, 10), fixtures.pacf, 1e-12, "pacf");
  });
});

describe("Kde", () => {
  const { y: response } = fixtures;

  it("bandwidths match R's bw.nrd0, bw.nrd and bw.SJ", () => {
    assert.closeTo(Kde.silverman(response), fixtures.nrd0, 1e-13);
    assert.closeTo(Kde.scott(response), fixtures.nrd, 1e-13);
    assert.closeTo(assertSuccess(Kde.sheatherJones(response)), fixtures.sj, 1e-10);
    assert.closeTo(assertSuccess(Kde.sheatherJones(response, "dpi")), fixtures.sjDpi, 1e-12);
  });

  it.prop(
    "silverman falls back to the first value's size, or 1, for constant data, as bw.nrd0",
    [oneOf([between(-10, 10), literal([0, -0, 0.1, 1e-300])]), integer(2, 40)],
    ([constant, count]) => {
      const sample = Array.replicate(constant, count);
      const bandwidth = 0.9 * (Math.abs(constant) || 1) * count ** -0.2;
      assert.strictEqual(Kde.silverman(sample), bandwidth);
      assert.isTrue(Number.isFinite(Kde.density(sample, [constant])[0]));
    },
    { arbitrary: { seed: 189 } },
  );

  it("densities match SciPy's gaussian_kde in one and two dimensions", () => {
    assertClose(
      Kde.density(response, fixtures.kdePoints, fixtures.nrd0),
      fixtures.kde,
      1e-12,
      "1D",
    );
    const xs = Array.map(fixtures.xy, ([amount = 0]) => amount);
    const ys = Array.map(fixtures.xy, ([, bound = 0]) => bound);
    const points = Array.map(
      fixtures.kde2Points,
      ([first = 0, second = 0]) => [first, second] as const,
    );
    assertClose(Kde.density2(xs, ys, points), fixtures.kde2, 1e-12, "2D");
  });

  it("a degenerate sample has no Sheather–Jones bandwidth", () =>
    assert.isTrue(Result.isFailure(Kde.sheatherJones([2, 2, 2]))));
});
