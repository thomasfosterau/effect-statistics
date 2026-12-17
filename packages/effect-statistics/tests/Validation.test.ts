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
  Array.forEach(expected, (e, i) =>
    assertClose(actual[i] ?? Number.NaN, e, tolerance, `${label} ${i}`),
  );

// The fixture's deterministic posterior: the same draws R used.
const logLik = (() => {
  const rows = Array.makeBy(fx.S, (index) => {
    const s = index + 1;
    const mu = 1 + 0.25 * Special.normalQuantile((s * 0.6180339887498949) % 1);
    const sigma = Math.exp(0.15 * Special.normalQuantile((s * 0.41421356237309515) % 1));
    return Array.map(
      fx.y,
      (y) => -0.5 * ((y - mu) / sigma) ** 2 - Math.log(sigma) - 0.9189385332046728,
    );
  });
  return Draws.fromRows(
    Array.map(fx.y, (_, i) => `y${i}`),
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
    const result = Validation.psis(column.map((v) => -v));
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
  const a = Validation.waic(logLik);
  assert.deepStrictEqual(Validation.difference(a, a), { difference: 0, standardError: 0 });
});

describe("cross-validation", () => {
  const y = fx.y;
  const normalFit = (train: Int32Array, test: Int32Array) => {
    const mean =
      Array.reduce(globalThis.Array.from(train), 0, (s, i) => s + (y[i] ?? 0)) / train.length;
    return globalThis.Array.from(
      test,
      (i) => -0.5 * ((y[i] ?? 0) - mean) ** 2 - 0.9189385332046728,
    );
  };

  it("leave-one-out by labels equals the closed form", () => {
    const n = y.length;
    const total = Array.reduce(y, 0, (s, v) => s + v);
    const expected = Array.reduce(
      y,
      0,
      (s, v) => s - 0.5 * (v - (total - v) / (n - 1)) ** 2 - 0.9189385332046728,
    );
    const result = Validation.crossValidate(
      Array.makeBy(n, (i) => i),
      normalFit,
    );
    assertClose(result.elpd, expected, 1e-12, "elpd");
  });

  it("holds out each fold once", () => {
    const seen = new Int32Array(y.length);
    Validation.crossValidate(Validation.systematicFolds(y.length, 4), (train, test) => {
      assert.strictEqual(train.length + test.length, y.length);
      test.forEach((i) => {
        seen[i] = (seen[i] ?? 0) + 1;
      });
      return normalFit(train, test);
    });
    assert.deepStrictEqual(
      globalThis.Array.from(seen),
      Array.makeBy(y.length, () => 1),
    );
  });
});

it("posterior predictive p counts ties as extreme", () =>
  assert.strictEqual(Validation.posteriorPredictiveP(2, [1, 2, 3, 4]), 0.75));
