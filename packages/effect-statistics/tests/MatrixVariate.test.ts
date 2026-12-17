import { assert, describe, it } from "@effect/vitest";
import * as Array from "effect/Array";
import * as Distribution from "../src/Distribution.ts";
import * as Linalg from "../src/Linalg.ts";
import fixture from "./fixtures/matrixVariate.json" with { type: "json" };
import { moments, seeded } from "./helpers/source.ts";

const V = Linalg.fromRows(fixture.V);
const X = Linalg.fromRows(fixture.X);

/** Each entry's sample mean and variance over `n` draws. */
const entryMoments = (d: Distribution.MatrixVariate, n: number, seed: number) => {
  const source = seeded(seed);
  const draws = Array.makeBy(n, () => d.sample(source).data);
  return Array.makeBy(d.rows * d.cols, (i) =>
    moments(Float64Array.from(draws, (draw) => draw[i] ?? Number.NaN)),
  );
};

describe("Matrix-variate distributions", () => {
  it("match SciPy's log densities", () => {
    Array.forEach(fixture.wishart, ({ df, logDensity }) =>
      assert.closeTo(
        Distribution.wishart(df, V).logDensity(X),
        logDensity,
        1e-12,
        `wishart(${df})`,
      ),
    );
    Array.forEach(fixture.inverseWishart, ({ df, logDensity }) =>
      assert.closeTo(
        Distribution.inverseWishart(df, V).logDensity(X),
        logDensity,
        1e-12,
        `inverseWishart(${df})`,
      ),
    );
    const normal = Distribution.matrixNormal(
      Linalg.fromRows(fixture.M),
      Linalg.fromRows(fixture.U),
      V,
    );
    assert.closeTo(normal.logDensity(Linalg.fromRows(fixture.Y)), fixture.matrixNormal, 1e-12);
    assert.strictEqual(
      Distribution.wishart(5, V).logDensity(
        Linalg.fromRows([
          [1, 2, 0],
          [2, 1, 0],
          [0, 0, 1],
        ]),
      ),
      -Infinity,
    );
  });

  it("Wishart and inverse Wishart draws have the right moments", () => {
    const n = 40_000;
    const df = 7;
    const wishart = entryMoments(Distribution.wishart(df, V), n, 11);
    Array.forEach(wishart, ({ mean, variance }, k) => {
      const i = Math.floor(k / 3);
      const j = k % 3;
      const vij = Linalg.get(V, i, j);
      const expected = df * (vij * vij + Linalg.get(V, i, i) * Linalg.get(V, j, j));
      assert.isAtMost(Math.abs(mean - df * vij), 5 * Math.sqrt(expected / n), `W[${i}][${j}] mean`);
      assert.closeTo(variance, expected, 0.05 * expected, `W[${i}][${j}] variance`);
    });
    const inverse = Distribution.inverseWishart(12, V);
    Array.forEach(entryMoments(inverse, n, 12), ({ mean, variance }, k) =>
      assert.isAtMost(
        Math.abs(mean - (inverse.mean.data[k] ?? Number.NaN)),
        5 * Math.sqrt(variance / n),
        `IW entry ${k} mean`,
      ),
    );
  });

  it("matrix normal draws have covariance V ⊗ U", () => {
    const U = Linalg.fromRows(fixture.U);
    const M = Linalg.fromRows(fixture.M);
    const d = Distribution.matrixNormal(M, U, V);
    const n = 50_000;
    Array.forEach(entryMoments(d, n, 13), ({ mean, variance }, k) => {
      const i = Math.floor(k / 3);
      const j = k % 3;
      const expected = Linalg.get(U, i, i) * Linalg.get(V, j, j);
      assert.isAtMost(Math.abs(mean - Linalg.get(M, i, j)), 5 * Math.sqrt(expected / n));
      assert.closeTo(variance, expected, 0.04 * expected);
    });
  });

  it("LKJ is normalised and its correlations are beta on [−1, 1]", () => {
    // The volume of the d × d correlation matrices (the elliptope) is 2, π²/2, 32π²/27.
    assert.closeTo(
      Distribution.lkj(2, 1).logDensity(
        Linalg.fromRows([
          [1, 0.3],
          [0.3, 1],
        ]),
      ),
      -Math.LN2,
      1e-14,
    );
    const identity3 = Linalg.identity(3);
    assert.closeTo(
      Distribution.lkj(3, 1).logDensity(identity3),
      -Math.log(Math.PI ** 2 / 2),
      1e-13,
    );
    assert.closeTo(
      Distribution.lkj(4, 1).logDensity(Linalg.identity(4)),
      -Math.log((32 * Math.PI ** 2) / 27),
      1e-13,
    );
    // For η ≠ 1, integrate the density over the cube of off-diagonals by Monte Carlo.
    const d = Distribution.lkj(3, 2.5);
    const source = seeded(14);
    const n = 200_000;
    const values = Float64Array.from({ length: n }, () => {
      const [a, b, c] = [0, 1, 2].map(() => 2 * source.nextDouble() - 1);
      const r = Linalg.fromRows([
        [1, a ?? 0, b ?? 0],
        [a ?? 0, 1, c ?? 0],
        [b ?? 0, c ?? 0, 1],
      ]);
      return 8 * Math.exp(d.logDensity(r));
    });
    const integral = moments(values);
    assert.isAtMost(Math.abs(integral.mean - 1), 5 * Math.sqrt(integral.variance / n));
    assert.strictEqual(
      d.logDensity(
        Linalg.fromRows([
          [2, 0, 0],
          [0, 1, 0],
          [0, 0, 1],
        ]),
      ),
      -Infinity,
    );

    Array.forEach(
      [
        [4, 2],
        [6, 0.7],
      ] as const,
      ([dimension, eta], i) => {
        const lkj = Distribution.lkj(dimension, eta);
        const b = eta - 1 + dimension / 2;
        Array.forEach(entryMoments(lkj, 40_000, 15 + i), ({ mean, variance }, k) => {
          const row = Math.floor(k / dimension);
          const col = k % dimension;
          if (row === col) return assert.strictEqual(mean, 1);
          assert.isAtMost(Math.abs(mean), 5 * Math.sqrt(1 / (2 * b + 1) / 40_000));
          assert.closeTo(variance, 1 / (2 * b + 1), 0.05 / (2 * b + 1), `r[${row}][${col}]`);
        });
      },
    );
  });
});
