import { assert, describe, it } from "@effect/vitest";
import * as Array from "effect/Array";
import * as Result from "effect/Result";
import * as Linalg from "../src/Linalg.ts";
import fixtures from "./fixtures/linalg.json" with { type: "json" };
import { assertSuccess } from "./helpers/result.ts";
import {
  assertExactCholesky,
  assertExactEigen,
  assertExactLu,
  assertExactQr,
} from "./helpers/exact.ts";
import { seeded } from "./helpers/source.ts";

const EPS = 2.220446049250313e-16;

/** `max |a − b|` over two equal-length arrays. */
const maxDiff = (left: ArrayLike<number>, right: ArrayLike<number>) =>
  Array.reduce(globalThis.Array.from(left), 0, (total, blockStart, index) =>
    Math.max(total, Math.abs(blockStart - (right[index] ?? Number.NaN))),
  );

const assertNear = (
  matrix: ArrayLike<number>,
  rightHandSide: ArrayLike<number>,
  tolerance: number,
  label: string,
) => assert.isAtMost(maxDiff(matrix, rightHandSide), tolerance, label);

const flat = (rows: ReadonlyArray<ReadonlyArray<number>>) => rows.flat();

const random = (rows: number, cols: number, seed: number) => {
  const source = seeded(seed);
  return Linalg.make(
    rows,
    cols,
    Float64Array.from({ length: rows * cols }, () => 2 * source.nextDouble() - 1),
  );
};

const symmetricPositiveDefinite = (columns: number, seed: number) => {
  const firstMatrix = random(columns, columns, seed);
  const secondMatrix = Linalg.multiply(firstMatrix, Linalg.transpose(firstMatrix));
  return Linalg.make(
    columns,
    columns,
    secondMatrix.data.map((datum, index) => (index % (columns + 1) === 0 ? datum + 0.5 : datum)),
  );
};

describe("Linalg", () => {
  it("solves, inverts and takes determinants as NumPy does, to the condition number", () =>
    Array.forEach(fixtures.square, (fixture) => {
      const rows = Linalg.fromRows(fixture.a);
      const tolerance = 64 * EPS * fixture.cond;
      const firstAssertSuccessResult = assertSuccess(Linalg.solve(rows, fixture.b));
      assertNear(
        firstAssertSuccessResult,
        fixture.x,
        tolerance * Math.max(1, ...fixture.x.map(Math.abs)),
        `${fixture.name} solve`,
      );
      const inverse = assertSuccess(Linalg.inverse(rows));
      assertNear(
        inverse.data,
        flat(fixture.inverse),
        tolerance * Math.max(1, ...flat(fixture.inverse).map(Math.abs)),
        `${fixture.name} inverse`,
      );
      assert.closeTo(Linalg.determinant(rows) / fixture.det, 1, tolerance, `${fixture.name} det`);
      const secondAssertSuccessResult = assertSuccess(Linalg.lu(rows));
      assert.closeTo(secondAssertSuccessResult.determinant / fixture.det, 1, tolerance);
      assertNear(
        secondAssertSuccessResult.solve(fixture.b),
        fixture.x,
        tolerance * Math.max(1, ...fixture.x.map(Math.abs)),
        `${fixture.name} lu.solve`,
      );
    }));

  it("multiplies every shape the blocked kernel splits, summing in order", () =>
    Array.forEach(
      [
        [1, 1, 1],
        [3, 5, 1],
        [4, 4, 4],
        [5, 3, 7],
        [7, 9, 6],
        [9, 2, 13],
        [13, 11, 10],
        [17, 33, 21],
        [40, 40, 40],
      ] as const,
      ([rows, inner, columns]) => {
        const firstMatrix = random(rows, inner, rows + 10 * inner);
        const secondMatrix = random(inner, columns, columns + 10 * inner);
        const expected = Float64Array.from({ length: rows * columns }, (_, ij) => {
          const whole = Math.floor(ij / columns);
          const remainder = ij % columns;
          return Array.reduce(
            Array.range(0, inner - 1),
            0,
            (total, value) =>
              total +
              (firstMatrix.data[whole * inner + value] ?? 0) *
                (secondMatrix.data[value * columns + remainder] ?? 0),
          );
        });
        assert.deepStrictEqual(
          Linalg.multiply(firstMatrix, secondMatrix).data,
          expected,
          `${rows} × ${inner} by ${inner} × ${columns}`,
        );
      },
    ));

  it("factors LU to the same bits as the unblocked algorithm", () => assertExactLu());

  it("factors Cholesky to the same bits as the unblocked algorithm", () => assertExactCholesky());

  it("factors QR to the same bits as the JS reflections", () => assertExactQr());

  it("finds symmetric eigenpairs to the same bits as row-by-row rotations", () =>
    assertExactEigen());

  it("decompositions reconstruct their input", () =>
    Array.forEach([2, 5, 17, 40], (columns, index) => {
      const firstMatrix = random(columns, columns, 100 + index);
      const assertSuccessResult = assertSuccess(Linalg.lu(firstMatrix));
      const pa = Linalg.make(
        columns,
        columns,
        Float64Array.from(
          { length: columns * columns },
          (_, inner) =>
            firstMatrix.data[
              (assertSuccessResult.permutation[Math.floor(inner / columns)] ?? 0) * columns +
                (inner % columns)
            ] ?? 0,
        ),
      );
      assertNear(
        Linalg.multiply(assertSuccessResult.lower, assertSuccessResult.upper).data,
        pa.data,
        1e3 * columns * EPS,
        `LU ${columns}`,
      );

      const spd = symmetricPositiveDefinite(columns, 200 + index);
      const cholesky = assertSuccess(Linalg.cholesky(spd));
      assertNear(
        Linalg.multiply(cholesky.lower, Linalg.transpose(cholesky.lower)).data,
        spd.data,
        1e3 * columns * EPS,
        `Cholesky ${columns}`,
      );
      const rightStart = globalThis.Array.from(
        { length: columns },
        (_, inner) => inner - columns / 2,
      );
      assertNear(
        Linalg.multiplyVector(spd, cholesky.solve(rightStart)),
        rightStart,
        1e6 * columns * EPS,
        `Cholesky solve ${columns}`,
      );

      const tall = random(columns + 3, columns, 300 + index);
      const { q: secondMatrix, r: thirdMatrix } = Linalg.qr(tall);
      assertNear(
        Linalg.multiply(secondMatrix, thirdMatrix).data,
        tall.data,
        1e3 * columns * EPS,
        `QR ${columns}`,
      );
      assertNear(
        Linalg.multiply(Linalg.transpose(secondMatrix), secondMatrix).data,
        Linalg.identity(columns).data,
        1e3 * columns * EPS,
        `QᵀQ ${columns}`,
      );
      assert.isTrue(
        Array.every(Linalg.toRows(thirdMatrix), (row, inner) =>
          row.slice(0, inner).every((vectorStart) => vectorStart === 0),
        ),
      );

      const eigen = Linalg.eigenSymmetric(spd);
      const vectors = eigen.vectors;
      const vlvt = Linalg.multiply(
        Linalg.multiply(vectors, Linalg.diagonal(eigen.values)),
        Linalg.transpose(vectors),
      );
      assertNear(vlvt.data, spd.data, 1e4 * columns * EPS, `eigen ${columns}`);
      assert.isTrue(
        Array.every(
          globalThis.Array.from(eigen.values),
          (blockStart, inner) =>
            inner === 0 || blockStart >= (eigen.values[inner - 1] ?? -Infinity),
        ),
      );
      assert.deepStrictEqual(
        Linalg.eigenvaluesSymmetric(spd),
        eigen.values,
        `eigenvalues ${columns}`,
      );
    }));

  it("decomposes already-tridiagonal, diagonal and repeated-eigenvalue matrices", () =>
    Array.forEach(
      [
        Linalg.fromRows([[5]]),
        Linalg.make(3, 3),
        Linalg.diagonal([3, -1, 2, 2]),
        Linalg.fromRows([
          [2, 1, 0, 0],
          [1, 2, 1, 0],
          [0, 1, 2, 1],
          [0, 0, 1, 2],
        ]),
        Linalg.fromRows([
          [1, 1, 1],
          [1, 1, 1],
          [1, 1, 1],
        ]),
      ],
      (matrix) => {
        const eigen = Linalg.eigenSymmetric(matrix);
        const vectors = eigen.vectors;
        assertNear(
          Linalg.multiply(
            Linalg.multiply(vectors, Linalg.diagonal(eigen.values)),
            Linalg.transpose(vectors),
          ).data,
          matrix.data,
          1e-14,
          `${matrix.rows} × ${matrix.rows}`,
        );
        assertNear(
          Linalg.multiply(Linalg.transpose(vectors), vectors).data,
          Linalg.identity(matrix.rows).data,
          1e-14,
          `VᵀV ${matrix.rows}`,
        );
        assert.deepStrictEqual(Linalg.eigenvaluesSymmetric(matrix), eigen.values);
      },
    ));

  it("symmetric factorisations match NumPy", () =>
    Array.forEach(fixtures.spd, (fixture) => {
      const rows = Linalg.fromRows(fixture.a);
      const cholesky = assertSuccess(Linalg.cholesky(rows));
      assertNear(cholesky.lower.data, flat(fixture.cholesky), 1e-12, `${fixture.name} Cholesky`);
      assert.closeTo(cholesky.logDeterminant, fixture.logDet, 1e-10);
      assertNear(
        Linalg.eigenSymmetric(rows).values,
        fixture.values,
        1e-13 * Math.max(...fixture.values),
        `${fixture.name} eigenvalues`,
      );
      assertNear(
        Linalg.eigenvaluesSymmetric(rows),
        fixture.values,
        1e-13 * Math.max(...fixture.values),
        `${fixture.name} eigenvalues only`,
      );
    }));

  it("least squares matches NumPy's lstsq", () =>
    Array.forEach(fixtures.leastSquares, (fixture) => {
      const fit = assertSuccess(Linalg.leastSquares(Linalg.fromRows(fixture.a), fixture.b));
      assertNear(fit.solution, fixture.x, 1e-12, `${fixture.name} solution`);
      assert.closeTo(fit.residualSumOfSquares, fixture.rss, 1e-10 * Math.max(1, fixture.rss));
    }));

  const determinantOf = (rows: ReadonlyArray<ReadonlyArray<number>>) =>
    Linalg.determinant(Linalg.fromRows(rows));

  it("the determinant of a matrix with a NaN or an infinity isn't finite", () => {
    const { Infinity: infinity, NaN: nan } = globalThis;
    assert.isNaN(
      determinantOf([
        [1, nan],
        [0, 2],
      ]),
    );
    assert.isNaN(
      determinantOf([
        [1, 0],
        [nan, 2],
      ]),
    );
    // A zero column stops the elimination before it meets the NaN or the infinity.
    assert.isNaN(
      determinantOf([
        [0, 1],
        [0, nan],
      ]),
    );
    assert.isNaN(
      determinantOf([
        [0, 1],
        [0, infinity],
      ]),
    );
    assert.isNaN(
      determinantOf([
        [0, 1],
        [nan, 1],
      ]),
    );
    assert.strictEqual(
      determinantOf([
        [infinity, 1],
        [1, 2],
      ]),
      infinity,
    );
    // Past the first panel of the blocked elimination.
    const wide = Linalg.identity(9);
    wide.data[8 * 9 + 7] = nan;
    assert.isNaN(Linalg.determinant(wide));
  });

  it("the determinant of a badly scaled matrix isn't taken for zero", () => {
    assert.strictEqual(
      determinantOf([
        [1, 0],
        [0, 1e-17],
      ]),
      1e-17,
    );
    assert.strictEqual(
      determinantOf([
        [1e-200, 0],
        [0, 1],
      ]),
      1e-200,
    );
    assert.strictEqual(
      determinantOf([
        [0, 1e-200],
        [1, 0],
      ]),
      -1e-200,
    );
    assert.strictEqual(
      determinantOf([
        [1, 2],
        [2, 4],
      ]),
      0,
    );
    // `solve` still refuses them.
    assert.isTrue(Result.isFailure(Linalg.solve(Linalg.diagonal([1, 1e-17]), [1, 1])));
    assert.isTrue(Result.isFailure(Linalg.inverse(Linalg.diagonal([1e-200, 1]))));
  });

  it("the determinant's running product neither overflows nor underflows", () => {
    const tiny = 2 ** -700;
    const huge = 2 ** 700;
    assert.strictEqual(Linalg.determinant(Linalg.diagonal([tiny, tiny, 3, huge, huge])), 3);
    assert.strictEqual(Linalg.determinant(Linalg.diagonal([huge, huge, -3, tiny, tiny])), -3);
    assert.strictEqual(
      Linalg.determinant(Linalg.diagonal([2 ** -1074, 2 ** -1074, 2 ** 1023, 2 ** 1023, 2 ** 102])),
      1,
    );
    assert.strictEqual(Linalg.determinant(Linalg.diagonal([tiny, tiny])), 0);
    assert.strictEqual(Linalg.determinant(Linalg.diagonal([huge, -huge])), -Infinity);
    const factors = assertSuccess(Linalg.lu(Linalg.diagonal([huge, huge, huge])));
    assert.strictEqual(factors.determinant, Infinity);
  });

  it("reports singular, rank-deficient and indefinite matrices as failures", () => {
    const singular = Linalg.fromRows([
      [1, 2, 3],
      [4, 5, 6],
      [7, 8, 9],
    ]);
    assert.isTrue(Result.isFailure(Linalg.solve(singular, [1, 2, 3])));
    assert.isTrue(Result.isFailure(Linalg.inverse(singular)));
    assert.isTrue(Result.isFailure(Linalg.lu(singular)));
    // Singular only up to rounding, so not exactly 0, as in NumPy.
    assert.closeTo(Linalg.determinant(singular), 0, 1e-14);
    const collinear = Linalg.fromRows([
      [1, 2],
      [2, 4],
      [3, 6],
    ]);
    assert.isTrue(Result.isFailure(Linalg.leastSquares(collinear, [1, 2, 3])));
    assert.isTrue(
      Result.isFailure(
        Linalg.cholesky(
          Linalg.fromRows([
            [1, 2],
            [2, 1],
          ]),
        ),
      ),
    );
    assert.throws(
      () => Linalg.multiply(Linalg.identity(2), Linalg.identity(3)),
      Linalg.DimensionError,
    );
    assert.throws(() => Linalg.qr(Linalg.make(2, 3)), Linalg.DimensionError);
    assert.throws(() => Linalg.fromRows([[1, 2], [3]]), Linalg.DimensionError);
  });
});
