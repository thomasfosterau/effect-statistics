import { assert, describe, it } from "@effect/vitest";
import * as Array from "effect/Array";
import * as InterceptLogit from "../src/internal/interceptLogit.ts";

/** Repeated rows, several trials, two factors, and a row with no level of the first. */
const model: InterceptLogit.Model = {
  predictors: Float64Array.of(1, 0.5, 1, -1, 1, 0.5, 1, 2, 1, 0.5),
  n: 5,
  p: 2,
  successes: [3, 0, 1, 2, 4],
  trials: [5, 1, 1, 6, 4],
  factors: [
    { index: [0, 1, 0, -1, 0], start: 4, levels: 2 },
    { index: [2, 0, 2, 1, 1], start: 6, levels: 3 },
  ],
  priorSd: 1.5,
  rate: 0.7,
};
const position = Float64Array.of(0.3, -0.8, -0.4, 0.6, 1.1, -0.2, 0.5, -1.3, 0.9);

describe("the random-intercept logit's log density", () => {
  it("has the gradient that central differences give", () => {
    const logDensity = InterceptLogit.logDensity(model);
    const gradient = new Float64Array(position.length);
    logDensity(position, gradient);
    const scratch = new Float64Array(position.length);
    const step = 1e-5;
    Array.forEach(Array.fromIterable(position), (value, at) => {
      const up = logDensity(position.with(at, value + step), scratch);
      const down = logDensity(position.with(at, value - step), scratch);
      assert.closeTo(
        gradient[at] ?? Number.NaN,
        (up - down) / (2 * step),
        1e-7,
        `coordinate ${at}`,
      );
    });
  });

  it("is unchanged by adding repeated rows together", () => {
    const collapsed = InterceptLogit.collapse(model);
    assert.strictEqual(collapsed.n, 4);
    const before = new Float64Array(position.length);
    const after = new Float64Array(position.length);
    assert.closeTo(
      InterceptLogit.logDensity(collapsed)(position, after),
      InterceptLogit.logDensity(model)(position, before),
      1e-12,
    );
    Array.forEach(Array.fromIterable(before), (value, at) =>
      assert.closeTo(after[at] ?? Number.NaN, value, 1e-12),
    );
  });
});
