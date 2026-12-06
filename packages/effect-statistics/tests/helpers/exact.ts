import { assert } from "@effect/vitest";
import * as Linalg from "../../src/Linalg.ts";
import { assertSuccess } from "./result.ts";

/** An `n × n` matrix of the peers harness's hashed entries: dense and well-conditioned. */
const hashed = (n: number) =>
  Linalg.make(
    n,
    n,
    Float64Array.from({ length: n * n }, (_, i) => {
      const x = Math.sin(i + 1) * 43758.5453;
      return x - Math.floor(x) - 0.5;
    }),
  );

/**
 * A 37 × 37 determinant and solve, against the exact bits trunk's unblocked
 * JS LU gives: the WebAssembly and JS kernels must both reproduce them.
 */
export const assertExactLu = (): void => {
  const n = 37;
  const a = hashed(n);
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

/**
 * A 53 × 53 Cholesky factor (large enough for the SIMD path), against the
 * exact bits trunk's unblocked JS factorisation gives.
 */
export const assertExactCholesky = (): void => {
  const n = 53;
  const a = hashed(n);
  const s = Linalg.multiply(Linalg.transpose(a), a);
  const spd = Linalg.make(
    n,
    n,
    s.data.map((v, k) => (k % (n + 1) === 0 ? v + 1 : v)),
  );
  const c = assertSuccess(Linalg.cholesky(spd));
  assert.strictEqual(
    c.lower.data.reduce((t, v) => t + v, 0),
    118.86418736875773,
  );
  assert.strictEqual(c.logDeterminant, 68.87666354776654);
};
