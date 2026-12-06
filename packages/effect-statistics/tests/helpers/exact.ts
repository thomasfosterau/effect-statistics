import { assert } from "@effect/vitest";
import * as Linalg from "../../src/Linalg.ts";
import { assertSuccess } from "./result.ts";

/** A `rows × cols` matrix of the peers harness's hashed entries: dense and well-conditioned. */
const hashed = (rows: number, cols = rows) =>
  Linalg.make(
    rows,
    cols,
    Float64Array.from({ length: rows * cols }, (_, i) => {
      const x = Math.sin(i + 1) * 43758.5453;
      return x - Math.floor(x) - 0.5;
    }),
  );

/**
 * A 37 × 37 determinant, solve and inverse, against pinned bits: the
 * WebAssembly and JS kernels must both reproduce them, and each column of the
 * inverse must equal the solve for that column of the identity.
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
    2.0111109073293028,
  );
  const inverse = assertSuccess(Linalg.inverse(a)).data;
  assert.strictEqual(
    inverse.reduce((s, v) => s + v, 0),
    -0.3173785254572062,
  );
  const column = assertSuccess(
    Linalg.solve(
      a,
      Float64Array.from({ length: n }, (_, i) => (i === 5 ? 1 : 0)),
    ),
  );
  assert.deepStrictEqual(
    column,
    Float64Array.from({ length: n }, (_, i) => inverse[i * n + 5] ?? Number.NaN),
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

const sum = (x: ArrayLike<number>) => Array.from(x).reduce((s, v) => s + v, 0);

/**
 * A 211 × 23 QR and least-squares fit (large enough for the SIMD path),
 * against the exact bits trunk's JS reflections give.
 */
export const assertExactQr = (): void => {
  const a = hashed(211, 23);
  const fit = assertSuccess(
    Linalg.leastSquares(
      a,
      Float64Array.from({ length: 211 }, (_, i) => Math.cos(i)),
    ),
  );
  const { q, r } = Linalg.qr(a);
  assert.deepStrictEqual(
    [sum(fit.solution), fit.residualSumOfSquares, sum(q.data), sum(r.data)],
    [0.9779548905260804, 91.98749894068787, 0.10705980554372578, -32.68418001792897],
  );
};

/**
 * A 37 × 37 symmetric eigendecomposition (large enough for the SIMD sweeps),
 * against the bits the row-by-row JS rotations give.
 */
export const assertExactEigen = (): void => {
  const n = 37;
  const h = hashed(n).data;
  const a = Linalg.make(
    n,
    n,
    Float64Array.from(
      { length: n * n },
      (_, k) => (h[k] ?? 0) + (h[(k % n) * n + Math.floor(k / n)] ?? 0),
    ),
  );
  const e = Linalg.eigenSymmetric(a);
  assert.deepStrictEqual(
    [sum(e.values), sum(e.vectors.data), sum(e.vectors.data.map(Math.abs))],
    [1.344573370508268, 2.408625484648364, 181.13281836932094],
  );
  // The same QL on the same tridiagonal form, without the rotations.
  assert.deepStrictEqual(Linalg.eigenvaluesSymmetric(a), e.values);
};
