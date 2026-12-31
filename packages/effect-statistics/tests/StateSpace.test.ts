import { assert, describe, it } from "@effect/vitest";
import * as Array from "effect/Array";
import * as Linalg from "../src/Linalg.ts";
import * as StateSpace from "../src/StateSpace.ts";
import fixtures from "./fixtures/statespace.json" with { type: "json" };
import { assertSuccess } from "./helpers/result.ts";

/** Each entry within `tolerance` of the reference, relative to its scale. */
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

// A local linear trend, seen through two series; the second carries a house effect.
const trend: StateSpace.Model = {
  transition: Linalg.fromRows([
    [1, 1, 0],
    [0, 1, 0],
    [0, 0, 1],
  ]),
  stateIntercept: [0.1, 0, 0],
  stateCovariance: Linalg.diagonal([0.3, 0.01, 0]),
  initialMean: [0, 0, 0],
  initialCovariance: Linalg.diagonal([10, 1, 4]),
};
const seriesOf = [
  { loading: [1, 0, 0], offset: 0, variance: 1 },
  { loading: [1, 0, 1], offset: 0.5, variance: 2 },
];
// Missing values are left out, except at step 3, which is given as NaN.
const observations = Array.flatMap(fixtures.y, (row, step) =>
  Array.flatMap(row, (value, index): Array<StateSpace.Observation> => {
    const seriesOfEntry = seriesOf[index] ?? { loading: [], offset: 0, variance: 0 };
    if (value === null && step !== 3) return [];
    return [{ step, value: value ?? Number.NaN, ...seriesOfEntry }];
  }),
);
const steps = fixtures.y.length;

describe("StateSpace", () => {
  it("the filter and smoother match statsmodels, with missing observations", () => {
    const result = StateSpace.smooth(trend, steps, observations);
    assert.closeTo(result.logLikelihood, fixtures.logLikelihood, 1e-10 * steps);
    assertClose(result.predicted.mean, Array.flatten(fixtures.predictedMean), 1e-10, "predicted");
    assertClose(result.filtered.mean, Array.flatten(fixtures.filteredMean), 1e-10, "filtered");
    assertClose(
      result.filtered.covariance,
      Array.flatten(fixtures.filteredCovariance),
      1e-10,
      "filtered covariance",
    );
    assertClose(result.smoothed.mean, Array.flatten(fixtures.smoothedMean), 1e-9, "smoothed");
    assertClose(
      result.smoothed.covariance,
      Array.flatten(fixtures.smoothedCovariance),
      1e-9,
      "smoothed covariance",
    );
  });

  it("observation order within a step doesn't matter", () => {
    const firstSmoothed = StateSpace.smooth(trend, steps, observations);
    const secondSmoothed = StateSpace.smooth(trend, steps, Array.reverse(observations));
    assert.closeTo(firstSmoothed.logLikelihood, secondSmoothed.logLikelihood, 1e-9);
    assertClose(
      secondSmoothed.smoothed.mean,
      globalThis.Array.from(firstSmoothed.smoothed.mean),
      1e-9,
      "smoothed",
    );
  });

  it("forecasts continue the last prediction", () => {
    const filtered = StateSpace.filter(trend, steps, observations);
    const ahead = StateSpace.forecast(trend, filtered, 3);
    const last = globalThis.Array.from(filtered.predicted.mean.subarray(steps * 3, steps * 3 + 3));
    assertClose(ahead.mean.subarray(0, 3), last, 1e-12, "first");
    // Level and slope move on by T; the slope and house effect stay.
    const [level = 0, slope = 0, house = 0] = last;
    assertClose(ahead.mean.subarray(6, 9), [level + 2 * slope + 0.2, slope, house], 1e-12, "third");
    const sd = StateSpace.series(ahead, 0).standardDeviation;
    assert.isTrue((sd[0] ?? 0) < (sd[1] ?? 0) && (sd[1] ?? 0) < (sd[2] ?? 0));
  });

  it("fits a local level's variances by maximum likelihood, as statsmodels", () => {
    const { local } = fixtures;
    const fitted = assertSuccess(
      StateSpace.fit(
        ([logNoise = 0, logLevel = 0]) => {
          const model = StateSpace.localLevel({
            levelVariance: Math.exp(logLevel),
            initialMean: 40,
            initialVariance: 100,
          });
          return {
            model,
            observations: Array.map(local.y, (value, step) =>
              StateSpace.poll(model, {
                step,
                value: value ?? Number.NaN,
                variance: Math.exp(logNoise),
              }),
            ),
          };
        },
        local.y.length,
        [0, 0],
      ),
    );
    assertClose(fitted.parameters, local.logVariances, 1e-4, "log variances");
    assert.closeTo(fitted.logLikelihood, local.logLikelihood, 1e-8);
  });

  it("house effects are learned from overlapping pollsters", () => {
    const model = StateSpace.localLevel({
      levelVariance: 0.05,
      initialMean: 40,
      initialVariance: 100,
      houses: 2,
      houseVariance: 9,
    });
    // House 1 reads 3 points high; the level is flat at 40.
    const polls = Array.flatMap(Array.range(0, 59), (step) => [
      StateSpace.poll(model, { step, value: 40 + Math.sin(step) * 0.5, variance: 1, house: 0 }),
      StateSpace.poll(model, { step, value: 43 + Math.cos(step) * 0.5, variance: 1, house: 1 }),
    ]);
    const { smoothed } = StateSpace.smooth(model, 60, polls);
    const level = StateSpace.series(smoothed, 0).mean[30] ?? 0;
    const house0 = StateSpace.series(smoothed, 1).mean[30] ?? 0;
    const house1 = StateSpace.series(smoothed, 2).mean[30] ?? 0;
    assert.closeTo(house1 - house0, 3, 0.1);
    assert.closeTo(level + house0, 40, 0.3);
  });

  it("rejects shapes that don't fit the model", () => {
    assert.throws(
      () => StateSpace.filter(trend, 2, [{ step: 0, loading: [1, 0], value: 1, variance: 1 }]),
      Linalg.DimensionError,
    );
    assert.throws(
      () => StateSpace.filter(trend, 2, [{ step: 2, loading: [1, 0, 0], value: 1, variance: 1 }]),
      Linalg.DimensionError,
    );
  });
});
