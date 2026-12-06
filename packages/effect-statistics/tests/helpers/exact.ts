import { assert } from "@effect/vitest";
import * as Linalg from "../../src/Linalg.ts";
import { assertSuccess } from "./result.ts";

/**
 * A 37 × 37 determinant and solve, against the exact bits trunk's unblocked
 * JS LU gives: the WebAssembly and JS kernels must both reproduce them.
 */
export const assertExactLu = (): void => {
  const n = 37;
  const a = Linalg.make(
    n,
    n,
    Float64Array.from({ length: n * n }, (_, i) => {
      const x = Math.sin(i + 1) * 43758.5453;
      return x - Math.floor(x) - 0.5;
    }),
  );
  const x = assertSuccess(
    Linalg.solve(
      a,
      Float64Array.from({ length: n }, (_, i) => Math.cos(i)),
    ),
  );
  assert.strictEqual(Linalg.determinant(a), -199.29207215863266);
  assert.strictEqual(
    x.reduce((s, v) => s + v, 0),
    2.011110907329296,
  );
};
