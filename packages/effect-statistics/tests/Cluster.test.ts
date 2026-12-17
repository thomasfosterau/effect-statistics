import { assert, describe, it } from "@effect/vitest";
import * as Array from "effect/Array";
import * as Cluster from "../src/Cluster.ts";
import * as Linalg from "../src/Linalg.ts";
import fixtures from "./fixtures/multivariate.json" with { type: "json" };
import { assertClose } from "./helpers/close.ts";
import { assertSuccess } from "./helpers/result.ts";
import { seeded } from "./helpers/source.ts";

const { sklearn } = fixtures;
const iris = Linalg.fromRows(sklearn.x);

/** The least within sum of squares over every split of sorted `xs` into `k` runs, by the O(k n²) recurrence. */
const bruteForce = (xs: ReadonlyArray<number>, k: number): number => {
  const sorted = Array.sort(xs, (a: number, b: number) => (a < b ? -1 : a > b ? 1 : 0));
  const ssq = (j: number, i: number) => {
    const run = sorted.slice(j, i + 1);
    const mean = Array.reduce(run, 0, (s, v) => s + v) / run.length;
    return Array.reduce(run, 0, (s, v) => s + (v - mean) ** 2);
  };
  const n = sorted.length;
  const first = Array.makeBy(n, (i) => ssq(0, i));
  if (k === 1) return first[n - 1] ?? Number.NaN;
  const last = Array.reduce(Array.range(1, k - 1), first, (previous, c) =>
    Array.makeBy(n, (i) =>
      i < c
        ? Number.POSITIVE_INFINITY
        : Math.min(
            ...Array.makeBy(i - c + 1, (t) => (previous[c + t - 1] ?? Number.NaN) + ssq(c + t, i)),
          ),
    ),
  );
  return last[n - 1] ?? Number.NaN;
};

describe("Cluster.kMeans", () => {
  it("matches scikit-learn's Lloyd iterations from the same start", () => {
    const fit = assertSuccess(
      Cluster.kMeans(iris, 3, { init: Linalg.fromRows(sklearn.kmeans.init) }),
    );
    assertClose(fit.centres.data, sklearn.kmeans.centres.flat(), 1e-12, "centres");
    assert.deepStrictEqual(globalThis.Array.from(fit.labels), sklearn.kmeans.labels);
    assertClose([fit.inertia], [sklearn.kmeans.inertia], 1e-12, "inertia");
  });

  it("reaches the same local optimum from a poor start", () => {
    const fit = assertSuccess(
      Cluster.kMeans(iris, 3, { init: Linalg.fromRows(sklearn.kmeansPoor.init) }),
    );
    assertClose(fit.centres.data, sklearn.kmeansPoor.centres.flat(), 1e-12, "centres");
    assertClose([fit.inertia], [sklearn.kmeansPoor.inertia], 1e-12, "inertia");
  });

  it("finds the best of 50 scikit-learn runs with k-means++ restarts", () => {
    const fit = assertSuccess(Cluster.kMeans(iris, 3, { source: seeded(7), restarts: 20 }));
    assertClose([fit.inertia], [sklearn.kmeansBest], 1e-10, "inertia");
    assert.strictEqual(
      Array.reduce(globalThis.Array.from(fit.sizes), 0, (s, v) => s + v),
      150,
    );
  });

  it("needs a start or a source", () => {
    assert.throws(() => Cluster.kMeans(iris, 3));
  });
});

describe("Cluster.ckmeans", () => {
  it("matches simple-statistics' example", () => {
    const fit = Cluster.ckmeans([-1, 2, -1, 2, 4, 5, 6, -1, 2, -1], 3);
    assertClose(fit.centres, [-1, 2, 5], 1e-15, "centres");
    assert.deepStrictEqual(globalThis.Array.from(fit.labels), [0, 1, 0, 1, 2, 2, 2, 0, 1, 0]);
    assert.deepStrictEqual(fit.bounds, [
      [-1, -1],
      [2, 2],
      [4, 6],
    ]);
  });

  it("is optimal against the exhaustive recurrence", () => {
    const source = seeded(11);
    Array.forEach(Array.range(1, 6), (k) => {
      const xs = Array.makeBy(60, (i) => (i % 3) * 4 + source.nextDouble() ** 2 * 5);
      const fit = Cluster.ckmeans(xs, k);
      const total = Array.reduce(globalThis.Array.from(fit.withinSumOfSquares), 0, (s, v) => s + v);
      assertClose([total], [bruteForce(xs, k)], 1e-10, `k = ${k}`);
    });
  });

  it("gives fewer clusters than asked when there are fewer distinct values", () => {
    const fit = Cluster.ckmeans([3, 3, 1, 1, 3], 4);
    assertClose(fit.centres, [1, 3], 0, "centres");
    assertClose(fit.sizes, [2, 3], 0, "sizes");
  });
});

describe("Cluster.gaussianMixture", () => {
  // The fixture holds scikit-learn's covariances expanded to full matrices, whatever their form.
  const { gmm } = sklearn;
  const start = (d: number) => ({
    weights: gmm.weights,
    means: Linalg.fromRows(gmm.means),
    covariances: Array.makeBy(3, () => Linalg.diagonal(Array.makeBy(d, () => 1 / gmm.precision))),
  });

  Array.forEach(["full", "tied", "diag", "spherical"] as const, (type) =>
    it(`matches scikit-learn's ${type} covariance`, () => {
      const fit = assertSuccess(
        Cluster.gaussianMixture(iris, 3, {
          covariance: type,
          init: start(4),
          tolerance: 1e-12,
          maxIterations: 5000,
        }),
      );
      const expected = gmm.fits[type];
      assertClose(fit.weights, expected.weights, 1e-6, "weights");
      assertClose(fit.means.data, expected.means.flat(), 1e-6, "means");
      assertClose(
        fit.covariances.flatMap((c) => globalThis.Array.from(c.data)),
        expected.covariances.flat(2),
        1e-6,
        "covariances",
      );
      assertClose(
        [fit.logLikelihood, fit.aic, fit.bic],
        [expected.logLikelihood, expected.aic, expected.bic],
        1e-9,
        "criteria",
      );
      assert.deepStrictEqual(globalThis.Array.from(fit.labels), expected.labels);
      assertClose(
        Linalg.toRows(fit.responsibilities).slice(0, 5).flat(),
        expected.responsibilities.flat(),
        1e-6,
        "responsibilities",
      );
    }),
  );

  it("starts from k-means without an init", () => {
    const fit = assertSuccess(
      Cluster.gaussianMixture(iris, 3, { source: seeded(3), tolerance: 1e-12 }),
    );
    assert.isAtLeast(fit.logLikelihood, gmm.fits.full.logLikelihood - 1e-6);
  });
});
