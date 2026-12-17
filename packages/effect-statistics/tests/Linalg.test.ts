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
const maxDiff = (a: ArrayLike<number>, b: ArrayLike<number>) =>
  Array.reduce(globalThis.Array.from(a), 0, (m, x, i) =>
    Math.max(m, Math.abs(x - (b[i] ?? Number.NaN))),
  );

const assertNear = (a: ArrayLike<number>, b: ArrayLike<number>, tolerance: number, label: string) =>
  assert.isAtMost(maxDiff(a, b), tolerance, label);

const flat = (rows: ReadonlyArray<ReadonlyArray<number>>) => rows.flat();

const random = (rows: number, cols: number, seed: number) => {
  const source = seeded(seed);
  return Linalg.make(
    rows,
    cols,
    Float64Array.from({ length: rows * cols }, () => 2 * source.nextDouble() - 1),
  );
};

const symmetricPositiveDefinite = (n: number, seed: number) => {
  const a = random(n, n, seed);
  const m = Linalg.multiply(a, Linalg.transpose(a));
  return Linalg.make(
    n,
    n,
    m.data.map((v, k) => (k % (n + 1) === 0 ? v + 0.5 : v)),
  );
};

describe("Linalg", () => {
  it("solves, inverts and takes determinants as NumPy does, to the condition number", () =>
    Array.forEach(fixtures.square, (fixture) => {
      const a = Linalg.fromRows(fixture.a);
      const tolerance = 64 * EPS * fixture.cond;
      const x = assertSuccess(Linalg.solve(a, fixture.b));
      assertNear(
        x,
        fixture.x,
        tolerance * Math.max(1, ...fixture.x.map(Math.abs)),
        `${fixture.name} solve`,
      );
      const inverse = assertSuccess(Linalg.inverse(a));
      assertNear(
        inverse.data,
        flat(fixture.inverse),
        tolerance * Math.max(1, ...flat(fixture.inverse).map(Math.abs)),
        `${fixture.name} inverse`,
      );
      assert.closeTo(Linalg.determinant(a) / fixture.det, 1, tolerance, `${fixture.name} det`);
      const f = assertSuccess(Linalg.lu(a));
      assert.closeTo(f.determinant / fixture.det, 1, tolerance);
      assertNear(
        f.solve(fixture.b),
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
      ([m, k, n]) => {
        const a = random(m, k, m + 10 * k);
        const b = random(k, n, n + 10 * k);
        const expected = Float64Array.from({ length: m * n }, (_, ij) => {
          const i = Math.floor(ij / n);
          const j = ij % n;
          return Array.reduce(
            Array.range(0, k - 1),
            0,
            (s, p) => s + (a.data[i * k + p] ?? 0) * (b.data[p * n + j] ?? 0),
          );
        });
        assert.deepStrictEqual(Linalg.multiply(a, b).data, expected, `${m} × ${k} by ${k} × ${n}`);
      },
    ));

  it("factors LU to the same bits as the unblocked algorithm", () => assertExactLu());

  it("factors Cholesky to the same bits as the unblocked algorithm", () => assertExactCholesky());

  it("factors QR to the same bits as the JS reflections", () => assertExactQr());

  it("finds symmetric eigenpairs to the same bits as row-by-row rotations", () =>
    assertExactEigen());

  it("decompositions reconstruct their input", () =>
    Array.forEach([2, 5, 17, 40], (n, i) => {
      const a = random(n, n, 100 + i);
      const f = assertSuccess(Linalg.lu(a));
      const pa = Linalg.make(
        n,
        n,
        Float64Array.from(
          { length: n * n },
          (_, k) => a.data[(f.permutation[Math.floor(k / n)] ?? 0) * n + (k % n)] ?? 0,
        ),
      );
      assertNear(Linalg.multiply(f.lower, f.upper).data, pa.data, 1e3 * n * EPS, `LU ${n}`);

      const spd = symmetricPositiveDefinite(n, 200 + i);
      const c = assertSuccess(Linalg.cholesky(spd));
      assertNear(
        Linalg.multiply(c.lower, Linalg.transpose(c.lower)).data,
        spd.data,
        1e3 * n * EPS,
        `Cholesky ${n}`,
      );
      const b = globalThis.Array.from({ length: n }, (_, k) => k - n / 2);
      assertNear(Linalg.multiplyVector(spd, c.solve(b)), b, 1e6 * n * EPS, `Cholesky solve ${n}`);

      const tall = random(n + 3, n, 300 + i);
      const { q, r } = Linalg.qr(tall);
      assertNear(Linalg.multiply(q, r).data, tall.data, 1e3 * n * EPS, `QR ${n}`);
      assertNear(
        Linalg.multiply(Linalg.transpose(q), q).data,
        Linalg.identity(n).data,
        1e3 * n * EPS,
        `QᵀQ ${n}`,
      );
      assert.isTrue(
        Array.every(Linalg.toRows(r), (row, k) => row.slice(0, k).every((v) => v === 0)),
      );

      const e = Linalg.eigenSymmetric(spd);
      const v = e.vectors;
      const vlvt = Linalg.multiply(
        Linalg.multiply(v, Linalg.diagonal(e.values)),
        Linalg.transpose(v),
      );
      assertNear(vlvt.data, spd.data, 1e4 * n * EPS, `eigen ${n}`);
      assert.isTrue(
        Array.every(
          globalThis.Array.from(e.values),
          (x, k) => k === 0 || x >= (e.values[k - 1] ?? -Infinity),
        ),
      );
      assert.deepStrictEqual(Linalg.eigenvaluesSymmetric(spd), e.values, `eigenvalues ${n}`);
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
      (a) => {
        const e = Linalg.eigenSymmetric(a);
        const v = e.vectors;
        assertNear(
          Linalg.multiply(Linalg.multiply(v, Linalg.diagonal(e.values)), Linalg.transpose(v)).data,
          a.data,
          1e-14,
          `${a.rows} × ${a.rows}`,
        );
        assertNear(
          Linalg.multiply(Linalg.transpose(v), v).data,
          Linalg.identity(a.rows).data,
          1e-14,
          `VᵀV ${a.rows}`,
        );
        assert.deepStrictEqual(Linalg.eigenvaluesSymmetric(a), e.values);
      },
    ));

  it("symmetric factorisations match NumPy", () =>
    Array.forEach(fixtures.spd, (fixture) => {
      const a = Linalg.fromRows(fixture.a);
      const c = assertSuccess(Linalg.cholesky(a));
      assertNear(c.lower.data, flat(fixture.cholesky), 1e-12, `${fixture.name} Cholesky`);
      assert.closeTo(c.logDeterminant, fixture.logDet, 1e-10);
      assertNear(
        Linalg.eigenSymmetric(a).values,
        fixture.values,
        1e-13 * Math.max(...fixture.values),
        `${fixture.name} eigenvalues`,
      );
      assertNear(
        Linalg.eigenvaluesSymmetric(a),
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

  it("reports singular, rank-deficient and indefinite matrices as failures", () => {
    const singular = Linalg.fromRows([
      [1, 2, 3],
      [4, 5, 6],
      [7, 8, 9],
    ]);
    assert.isTrue(Result.isFailure(Linalg.solve(singular, [1, 2, 3])));
    assert.isTrue(Result.isFailure(Linalg.inverse(singular)));
    assert.isTrue(Result.isFailure(Linalg.lu(singular)));
    assert.strictEqual(Linalg.determinant(singular), 0);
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
