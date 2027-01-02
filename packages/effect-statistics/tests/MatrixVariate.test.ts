import { assert, describe, it } from "@effect/vitest";
import * as Array from "effect/Array";
import * as Distribution from "../src/Distribution.ts";
import * as Linalg from "../src/Linalg.ts";
import fixture from "./fixtures/matrixVariate.json" with { type: "json" };
import { moments, seeded } from "./helpers/source.ts";

const firstRows = Linalg.fromRows(fixture.V);
const secondRows = Linalg.fromRows(fixture.X);

/** Each entry's sample mean and variance over `n` draws. */
const entryMoments = (matrixVariate: Distribution.MatrixVariate, count: number, seed: number) => {
  const source = seeded(seed);
  const draws = Array.makeBy(count, () => matrixVariate.sample(source).data);
  return Array.makeBy(matrixVariate.rows * matrixVariate.cols, (row) =>
    moments(Float64Array.from(draws, (draw) => draw[row] ?? Number.NaN)),
  );
};

describe("Matrix-variate distributions", () => {
  it("match SciPy's log densities", () => {
    Array.forEach(fixture.wishart, ({ df, logDensity }) =>
      assert.closeTo(
        Distribution.wishart(df, firstRows).logDensity(secondRows),
        logDensity,
        1e-12,
        `wishart(${df})`,
      ),
    );
    Array.forEach(fixture.inverseWishart, ({ df, logDensity }) =>
      assert.closeTo(
        Distribution.inverseWishart(df, firstRows).logDensity(secondRows),
        logDensity,
        1e-12,
        `inverseWishart(${df})`,
      ),
    );
    const normal = Distribution.matrixNormal(
      Linalg.fromRows(fixture.M),
      Linalg.fromRows(fixture.U),
      firstRows,
    );
    assert.closeTo(normal.logDensity(Linalg.fromRows(fixture.Y)), fixture.matrixNormal, 1e-12);
    assert.strictEqual(
      Distribution.wishart(5, firstRows).logDensity(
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
    const count = 40_000;
    const df = 7;
    const wishart = entryMoments(Distribution.wishart(df, firstRows), count, 11);
    Array.forEach(wishart, ({ mean, variance }, index) => {
      const whole = Math.floor(index / 3);
      const remainder = index % 3;
      const vij = Linalg.get(firstRows, whole, remainder);
      const expected =
        df *
        (vij * vij +
          Linalg.get(firstRows, whole, whole) * Linalg.get(firstRows, remainder, remainder));
      assert.isAtMost(
        Math.abs(mean - df * vij),
        5 * Math.sqrt(expected / count),
        `W[${whole}][${remainder}] mean`,
      );
      assert.closeTo(variance, expected, 0.05 * expected, `W[${whole}][${remainder}] variance`);
    });
    const inverse = Distribution.inverseWishart(12, firstRows);
    Array.forEach(entryMoments(inverse, count, 12), ({ mean, variance }, index) =>
      assert.isAtMost(
        Math.abs(mean - (inverse.mean.data[index] ?? Number.NaN)),
        5 * Math.sqrt(variance / count),
        `IW entry ${index} mean`,
      ),
    );
  });

  it("matrix normal draws have covariance V ⊗ U", () => {
    const rows = Linalg.fromRows(fixture.U);
    const matrix = Linalg.fromRows(fixture.M);
    const matrixVariate = Distribution.matrixNormal(matrix, rows, firstRows);
    const count = 50_000;
    Array.forEach(entryMoments(matrixVariate, count, 13), ({ mean, variance }, index) => {
      const whole = Math.floor(index / 3);
      const remainder = index % 3;
      const expected = Linalg.get(rows, whole, whole) * Linalg.get(firstRows, remainder, remainder);
      assert.isAtMost(
        Math.abs(mean - Linalg.get(matrix, whole, remainder)),
        5 * Math.sqrt(expected / count),
      );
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
    const matrixVariate = Distribution.lkj(3, 2.5);
    const source = seeded(14);
    const count = 200_000;
    const values = Float64Array.from({ length: count }, () => {
      const [first, second, third] = [0, 1, 2].map(() => 2 * source.nextDouble() - 1);
      const rows = Linalg.fromRows([
        [1, first ?? 0, second ?? 0],
        [first ?? 0, 1, third ?? 0],
        [second ?? 0, third ?? 0, 1],
      ]);
      return 8 * Math.exp(matrixVariate.logDensity(rows));
    });
    const integral = moments(values);
    assert.isAtMost(Math.abs(integral.mean - 1), 5 * Math.sqrt(integral.variance / count));
    assert.strictEqual(
      matrixVariate.logDensity(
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
      ([dimension, eta], index) => {
        const lkj = Distribution.lkj(dimension, eta);
        const sum = eta - 1 + dimension / 2;
        Array.forEach(entryMoments(lkj, 40_000, 15 + index), ({ mean, variance }, component) => {
          const row = Math.floor(component / dimension);
          const col = component % dimension;
          if (row === col) {
            assert.strictEqual(mean, 1);
            return;
          }
          assert.isAtMost(Math.abs(mean), 5 * Math.sqrt(1 / (2 * sum + 1) / 40_000));
          assert.closeTo(variance, 1 / (2 * sum + 1), 0.05 / (2 * sum + 1), `r[${row}][${col}]`);
        });
      },
    );
  });
});
