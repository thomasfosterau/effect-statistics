import { assert } from "@effect/vitest";
import * as Linalg from "../../src/Linalg.ts";
import { assertSuccess } from "./result.ts";

/** A `rows × cols` matrix of the peers harness's hashed entries: dense and well-conditioned. */
const hashed = (rows: number, cols = rows) =>
  Linalg.make(
    rows,
    cols,
    Float64Array.from({ length: rows * cols }, (_, row) => {
      const product = Math.sin(row + 1) * 43758.5453;
      return product - Math.floor(product) - 0.5;
    }),
  );

/**
 * A 37 × 37 determinant, solve and inverse, against pinned bits: the
 * WebAssembly and JS kernels must both reproduce them, and each column of the
 * inverse must equal the solve for that column of the identity.
 */
export const assertExactLu = (): void => {
  const count = 37;
  const matrix = hashed(count);
  const assertSuccessResult = assertSuccess(
    Linalg.solve(
      matrix,
      Float64Array.from({ length: count }, (_, row) => Math.cos(row)),
    ),
  );
  assert.strictEqual(Linalg.determinant(matrix), -199.29207215863266);
  assert.strictEqual(
    assertSuccessResult.reduce((total, value) => total + value, 0),
    2.0111109073293028,
  );
  const inverse = assertSuccess(Linalg.inverse(matrix)).data;
  assert.strictEqual(
    inverse.reduce((total, value) => total + value, 0),
    -0.3173785254572062,
  );
  const column = assertSuccess(
    Linalg.solve(
      matrix,
      Float64Array.from({ length: count }, (_, row) => (row === 5 ? 1 : 0)),
    ),
  );
  assert.deepStrictEqual(
    column,
    Float64Array.from({ length: count }, (_, row) => inverse[row * count + 5] ?? Number.NaN),
  );
};

/**
 * A 53 × 53 Cholesky factor (large enough for the SIMD path), against the
 * exact bits trunk's unblocked JS factorisation gives.
 */
export const assertExactCholesky = (): void => {
  const count = 53;
  const firstMatrix = hashed(count);
  const secondMatrix = Linalg.multiply(Linalg.transpose(firstMatrix), firstMatrix);
  const spd = Linalg.make(
    count,
    count,
    secondMatrix.data.map((datum, index) => (index % (count + 1) === 0 ? datum + 1 : datum)),
  );
  const cholesky = assertSuccess(Linalg.cholesky(spd));
  assert.strictEqual(
    cholesky.lower.data.reduce((total, datum) => total + datum, 0),
    118.86418736875773,
  );
  assert.strictEqual(cholesky.logDeterminant, 68.87666354776654);
};

const sum = (design: ArrayLike<number>) =>
  Array.from(design).reduce((total, value) => total + value, 0);

/**
 * A 211 × 23 QR and least-squares fit (large enough for the SIMD path),
 * against the exact bits trunk's JS reflections give.
 */
export const assertExactQr = (): void => {
  const firstMatrix = hashed(211, 23);
  const fit = assertSuccess(
    Linalg.leastSquares(
      firstMatrix,
      Float64Array.from({ length: 211 }, (_, row) => Math.cos(row)),
    ),
  );
  const { q: secondMatrix, r: thirdMatrix } = Linalg.qr(firstMatrix);
  assert.deepStrictEqual(
    [sum(fit.solution), fit.residualSumOfSquares, sum(secondMatrix.data), sum(thirdMatrix.data)],
    [0.9779548905260804, 91.98749894068787, 0.10705980554372578, -32.68418001792897],
  );
};

/**
 * A 37 × 37 symmetric eigendecomposition (large enough for the SIMD sweeps),
 * against the bits the row-by-row JS rotations give.
 */
export const assertExactEigen = (): void => {
  const count = 37;
  const data = hashed(count).data;
  const linalg = Linalg.make(
    count,
    count,
    Float64Array.from(
      { length: count * count },
      (_, index) =>
        (data[index] ?? 0) + (data[(index % count) * count + Math.floor(index / count)] ?? 0),
    ),
  );
  const eigen = Linalg.eigenSymmetric(linalg);
  assert.deepStrictEqual(
    [sum(eigen.values), sum(eigen.vectors.data), sum(eigen.vectors.data.map(Math.abs))],
    [1.344573370508268, 2.408625484648364, 181.13281836932094],
  );
  // The same QL on the same tridiagonal form, without the rotations.
  assert.deepStrictEqual(Linalg.eigenvaluesSymmetric(linalg), eigen.values);
};
