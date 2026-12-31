import { assert } from "@effect/vitest";
import * as Array from "effect/Array";

/** Each entry within `tolerance`, relative to the larger of 1 and the expected value. */
export const assertClose = (
  actual: ArrayLike<number>,
  expected: ArrayLike<number>,
  tolerance: number,
  label: string,
) => {
  assert.strictEqual(actual.length, expected.length, `${label} length`);
  Array.forEach(globalThis.Array.from(expected), (exponent, index) =>
    assert.isAtMost(
      Math.abs((actual[index] ?? Number.NaN) - exponent),
      tolerance * Math.max(1, Math.abs(exponent)),
      `${label}[${index}]: ${actual[index]} vs ${exponent}`,
    ),
  );
};
