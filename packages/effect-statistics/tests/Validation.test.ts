import { assert, describe, it } from "@effect/vitest";
import * as Array from "effect/Array";
import * as Draws from "../src/Draws.ts";
import * as Special from "../src/Special.ts";
import * as Validation from "../src/Validation.ts";
import fx from "./fixtures/loo.json" with { type: "json" };

const assertClose = (actual: number, expected: number, tolerance: number, label: string) =>
  assert.closeTo(actual, expected, tolerance * Math.max(1, Math.abs(expected)), label);

const assertAll = (
  actual: ArrayLike<number>,
  expected: ReadonlyArray<number>,
  tolerance: number,
  label: string,
) =>
  Array.forEach(expected, (exponent, index) =>
    assertClose(actual[index] ?? Number.NaN, exponent, tolerance, `${label} ${index}`),
  );

// The fixture's deterministic posterior: the same draws R used.
const logLik = (() => {
  const rows = Array.makeBy(fx.S, (index) => {
    const sum = index + 1;
    const mu = 1 + 0.25 * Special.normalQuantile((sum * 0.6180339887498949) % 1);
    const sigma = Math.exp(0.15 * Special.normalQuantile((sum * 0.41421356237309515) % 1));
    return Array.map(
      fx.y,
      (yEntry) => -0.5 * ((yEntry - mu) / sigma) ** 2 - Math.log(sigma) - 0.9189385332046728,
    );
  });
  return Draws.fromRows(
    Array.map(fx.y, (_, index) => `y${index}`),
    rows,
  );
})();

const assertEstimates = (
  actual: Validation.Elpd,
  expected: {
    readonly elpd: ReadonlyArray<number>;
    readonly p: ReadonlyArray<number>;
    readonly ic: ReadonlyArray<number>;
  },
  label: string,
) => {
  assertClose(actual.elpd, expected.elpd[0] ?? 0, 1e-9, `${label} elpd`);
  assertClose(actual.standardError, expected.elpd[1] ?? 0, 1e-9, `${label} se`);
  assertClose(actual.parameters, expected.p[0] ?? 0, 1e-8, `${label} p`);
  assertClose(actual.informationCriterion, expected.ic[0] ?? 0, 1e-9, `${label} ic`);
};

describe("PSIS-LOO", () => {
  it("matches loo::loo, Pareto k included", () => {
    const result = Validation.loo(logLik);
    assertAll(result.pointwise, fx.loo.elpd, 1e-9, "elpd");
    assertAll(result.parametersPointwise, fx.loo.p, 1e-8, "p");
    assertAll(result.paretoK, fx.loo.k, 1e-8, "k");
    assertEstimates(result, fx.loo.estimates, "loo");
    assertClose(result.paretoKThreshold, 0.6666666666666667, 1e-12, "threshold");
  });

  it("uses each observation's relative efficiency for the tail length", () => {
    const result = Validation.loo(logLik, { relativeEfficiency: fx.reff });
    assertAll(result.pointwise, fx.looReff.elpd, 1e-9, "elpd");
    assertAll(result.paretoK, fx.looReff.k, 1e-8, "k");
  });

  it("psis matches loo::psis weights", () => {
    const column = Draws.values(logLik, "y19");
    const result = Validation.psis(column.map((variance) => -variance));
    assertAll(result.logWeights, fx.psis20.logWeights, 1e-9, "log weights");
    assertClose(result.paretoK, fx.psis20.k, 1e-8, "k");
  });
});

it("WAIC matches loo::waic", () => {
  const result = Validation.waic(logLik);
  assertAll(result.pointwise, fx.waic.elpd, 1e-10, "elpd");
  assertAll(result.parametersPointwise, fx.waic.p, 1e-10, "p");
  assertEstimates(result, fx.waic.estimates, "waic");
});

it("a model compared with itself differs by nothing", () => {
  const elpd = Validation.waic(logLik);
  assert.deepStrictEqual(Validation.difference(elpd, elpd), { difference: 0, standardError: 0 });
});

describe("cross-validation", () => {
  const fxY = fx.y;
  const normalFit = (train: Int32Array, test: Int32Array) => {
    const mean =
      Array.reduce(globalThis.Array.from(train), 0, (total, row) => total + (fxY[row] ?? 0)) /
      train.length;
    return globalThis.Array.from(
      test,
      (row) => -0.5 * ((fxY[row] ?? 0) - mean) ** 2 - 0.9189385332046728,
    );
  };

  it("leave-one-out by labels equals the closed form", () => {
    const count = fxY.length;
    const total = Array.reduce(fxY, 0, (spread, variance) => spread + variance);
    const expected = Array.reduce(
      fxY,
      0,
      (spread, variance) =>
        spread - 0.5 * (variance - (total - variance) / (count - 1)) ** 2 - 0.9189385332046728,
    );
    const result = Validation.crossValidate(
      Array.makeBy(count, (row) => row),
      normalFit,
    );
    assertClose(result.elpd, expected, 1e-12, "elpd");
  });

  it("holds out each fold once", () => {
    const seen = new Int32Array(fxY.length);
    Validation.crossValidate(Validation.systematicFolds(fxY.length, 4), (train, test) => {
      assert.strictEqual(train.length + test.length, fxY.length);
      test.forEach((row) => {
        seen[row] = (seen[row] ?? 0) + 1;
      });
      return normalFit(train, test);
    });
    assert.deepStrictEqual(
      globalThis.Array.from(seen),
      Array.makeBy(fxY.length, () => 1),
    );
  });
});

it("posterior predictive p counts ties as extreme", () =>
  assert.strictEqual(Validation.posteriorPredictiveP(2, [1, 2, 3, 4]), 0.75));

it("posterior predictive p is NaN when a statistic is", () => {
  assert.isNaN(Validation.posteriorPredictiveP(Number.NaN, [1, 2]));
  assert.isNaN(Validation.posteriorPredictiveP(1, [Number.NaN, 2]));
});
