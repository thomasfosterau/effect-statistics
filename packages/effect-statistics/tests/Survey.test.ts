import { assert, describe, it } from "@effect/vitest";
import * as Array from "effect/Array";
import * as Result from "effect/Result";
import * as Draws from "../src/Draws.ts";
import * as Linalg from "../src/Linalg.ts";
import * as Survey from "../src/Survey.ts";
import fixtures from "./fixtures/survey.json" with { type: "json" };
import { assertSuccess } from "./helpers/result.ts";

const assertRelative = (
  actual: ArrayLike<number>,
  expected: ReadonlyArray<number>,
  tolerance: number,
  label: string,
) =>
  Array.forEach(expected, (exponent, index) =>
    assert.isAtMost(
      Math.abs((actual[index] ?? Number.NaN) - exponent),
      tolerance * Math.max(1, Math.abs(exponent)),
      `${label}[${index}]: ${actual[index]} vs ${exponent}`,
    ),
  );

const weightedMean = (values: ReadonlyArray<number>, weights: ArrayLike<number>) =>
  Array.reduce(values, 0, (total, value, index) => total + value * (weights[index] ?? 0)) /
  Array.reduce(globalThis.Array.from(weights), 0, (total, weight) => total + weight);

const { api00, api99, schwide, stype, weights } = fixtures;
const auxiliary = Linalg.fromRows(
  Array.map(stype, (statistic, index) => [
    1,
    statistic === 1 ? 1 : 0,
    statistic === 2 ? 1 : 0,
    api99[index] ?? 0,
  ]),
);
const auxiliaryTotals = [6194, 755, 1018, 3914069];

describe("Survey", () => {
  it("raking matches R's survey::rake on apistrat", () => {
    const raked = assertSuccess(
      Survey.rake(weights, [
        { categories: stype, targets: [4421, 755, 1018] },
        { categories: schwide, targets: [1072, 5122] },
      ]),
    );
    assertRelative(raked, fixtures.raked, 1e-9, "raked");
    assertRelative([weightedMean(api00, raked)], [fixtures.rakedMean], 1e-11, "mean");
  });

  it("linear, bounded and raking calibration match survey::calibrate", () => {
    const linear = assertSuccess(Survey.calibrate(weights, auxiliary, auxiliaryTotals));
    assertRelative(linear, fixtures.linear, 1e-9, "linear");
    const total = Array.reduce(
      api00,
      0,
      (result, variance, index) => result + variance * (linear[index] ?? 0),
    );
    assertRelative([total], [fixtures.linearTotal], 1e-11, "total");
    const raking = assertSuccess(
      Survey.calibrate(weights, auxiliary, auxiliaryTotals, { method: "raking" }),
    );
    assertRelative(raking, fixtures.raking, 1e-9, "raking");
    const bounded = assertSuccess(
      Survey.calibrate(weights, auxiliary, auxiliaryTotals, { bounds: [0.8, 1.3] }),
    );
    assertRelative(bounded, fixtures.bounded, 1e-9, "bounded");
    Array.forEach(globalThis.Array.from(bounded), (weight, index) => {
      const ratio = weight / (weights[index] ?? 1);
      assert.isTrue(ratio >= 0.8 - 1e-12 && ratio <= 1.3 + 1e-12);
    });
    // Bounds too tight to meet the totals.
    const impossible = Survey.calibrate(weights, auxiliary, auxiliaryTotals, {
      bounds: [0.99, 1.01],
      maxIterations: 50,
    });
    assert.isTrue(Result.isFailure(impossible));
  });

  it("post-stratification matches survey::postStratify", () => {
    assertRelative(
      Survey.postStratify(weights, stype, [4421, 755, 1018]),
      fixtures.poststratified,
      1e-12,
      "poststratified",
    );
  });

  it("an empty category with a target is a typed failure", () => {
    const failed = Survey.rake([1, 1], [{ categories: [0, 0], targets: [5, 5] }]);
    assert.isTrue(Result.isFailure(failed));
    if (Result.isFailure(failed)) assert.strictEqual(failed.failure._tag, "EmptyCategoryError");
    assert.throws(
      () => Survey.rake([1], [{ categories: [2], targets: [1, 1] }]),
      Survey.SurveyError,
    );
  });

  it("Kish's effective sample size and design effect", () => {
    assert.closeTo(Survey.effectiveSampleSize([1, 1, 2, 4]), 64 / 22, 1e-15);
    assert.closeTo(Survey.designEffect([1, 1, 2, 4]), (4 * 22) / 64, 1e-15);
    assert.strictEqual(Survey.effectiveSampleSize([3, 3, 3]), 3);
  });

  it("post-stratifies cell predictions by area, by hand", () => {
    // Area 0: (100·0.4 + 300·0.6) / 400 = 0.55; area 1: (200·0.5 + 200·0.7) / 400 = 0.6.
    const values = [0.4, 0.6, 0.5, 0.7];
    const counts = [100, 300, 200, 200];
    const groups = { index: [0, 0, 1, 1], count: 2 };
    assertRelative(Survey.poststratify(values, counts, groups), [0.55, 0.6], 1e-15, "areas");
    assertRelative(Survey.poststratify(values, counts), [0.575], 1e-15, "population");
    const draws = Draws.fromRows(["a", "b", "c", "d"], [values, [0.5, 0.5, 0.5, 0.5]]);
    const byArea = Survey.poststratifyDraws(draws, counts, {
      ...groups,
      names: ["north", "south"],
    });
    assert.deepStrictEqual(byArea.parameters, ["north", "south"]);
    assertRelative(Draws.values(byArea, "north"), [0.55, 0.5], 1e-15, "north draws");
  });
});
