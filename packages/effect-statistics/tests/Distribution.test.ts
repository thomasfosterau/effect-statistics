import { assert, describe, it } from "@effect/vitest";
import * as Array from "effect/Array";
import * as Effect from "effect/Effect";
import * as Exit from "effect/Exit";
import * as Random from "effect/Random";
import * as Distribution from "../src/Distribution.ts";
import { moments, seeded } from "./helpers/source.ts";

const N = 200_000;

/** The sample moments of `n` draws are within `z` standard errors of the distribution's. */
const assertMoments = (d: Distribution.Univariate, seed: number, n = N, z = 5) => {
  const xs = globalThis.Array.from(d.fill(seeded(seed), new Float64Array(n)));
  const { mean, variance } = moments(xs);
  assert.isAtMost(
    Math.abs(mean - d.mean),
    z * Math.sqrt(d.variance / n) + 1e-12,
    `mean of ${d._tag}`,
  );
  // The variance's standard error, with a generous allowance for heavy tails.
  assert.isAtMost(
    Math.abs(variance - d.variance),
    z * d.variance * Math.sqrt(8 / n) + 1e-12,
    `variance of ${d._tag}`,
  );
  return xs;
};

const assertAll = (xs: ReadonlyArray<number>, predicate: (x: number) => boolean) =>
  assert.isTrue(Array.every(xs, predicate));

describe("Distribution", () => {
  it("normal: moments, odd-length fills and single draws agree", () => {
    assertMoments(Distribution.normal(3, 2), 1);
    assertAll(
      globalThis.Array.from(Distribution.normal().fill(seeded(2), new Float32Array(7))),
      Number.isFinite,
    );
    assert.strictEqual(Distribution.normal(5, 0).sample(seeded(3)), 5);
  });

  it("normal: the ziggurat's frequencies match Φ in fine bins, wedges and tail included", () => {
    const n = 2_000_000;
    const draws = Distribution.normal().fill(seeded(4), new Float64Array(n));
    // 400 bins of width 0.02 over [−4, 4], each spanning a few of the 256 layers' wedges.
    const edges = Array.makeBy(401, (i) => -4 + i * 0.02);
    const counts = new Float64Array(402);
    Array.forEach(globalThis.Array.from(draws), (x) => {
      const bin = x < -4 ? 0 : x >= 4 ? 401 : 1 + Math.floor((x + 4) / 0.02);
      counts[bin] = (counts[bin] ?? 0) + 1;
    });
    const cdf = Distribution.normal().cdf;
    const expected = Array.makeBy(402, (bin) =>
      bin === 0 ? cdf(-4) : bin === 401 ? cdf(-4) : cdf(edges[bin] ?? 0) - cdf(edges[bin - 1] ?? 0),
    );
    const chi2 = Array.reduce(
      expected,
      0,
      (s, p, bin) => s + ((counts[bin] ?? 0) - n * p) ** 2 / (n * p),
    );
    assert.isAtMost(chi2, 401 + 5 * Math.sqrt(2 * 401), "χ² over 402 cells");
    // Beyond the base layer's edge r ≈ 3.654 the tail algorithm takes over.
    const r = 3.6541528853610088;
    const tail = Array.map(
      Array.filter(globalThis.Array.from(draws), (x) => Math.abs(x) > r),
      Math.abs,
    );
    const p = 2 * cdf(-r);
    assert.isAtMost(Math.abs(tail.length - n * p), 5 * Math.sqrt(n * p), "tail count");
    // The mean beyond r is the inverse Mills ratio λ = φ(r) / Q(r).
    const lambda = Math.exp(Distribution.normal().logDensity(r)) / cdf(-r);
    const sd = Math.sqrt(1 + r * lambda - lambda * lambda);
    const mean = Array.reduce(tail, 0, (s, x) => s + x) / tail.length;
    assert.isAtMost(Math.abs(mean - lambda), (5 * sd) / Math.sqrt(tail.length), "tail mean");
  });

  it("gamma: moments above and below shape 1", () => {
    Array.forEach([0.3, 1, 2.5, 40], (shape, i) =>
      assertAll(assertMoments(Distribution.gamma(shape, 2), 10 + i), (x) => x >= 0),
    );
    assert.strictEqual(Distribution.gamma(2, 3).mean, 6);
  });

  it("beta: moments, and no NaN for tiny shapes", () => {
    const shapes = [
      [2, 5],
      [0.5, 0.5],
      [0.9, 3],
      [30, 12],
    ] as const;
    Array.forEach(shapes, ([a, b], i) =>
      assertAll(assertMoments(Distribution.beta(a, b), 20 + i), (x) => x >= 0 && x <= 1),
    );
    const tiny = Distribution.beta(1e-3, 1e-3).fill(seeded(29), new Float64Array(10_000));
    assertAll(globalThis.Array.from(tiny), (x) => x >= 0 && x <= 1);
  });

  it("binomial: moments for small and very large n, and the edges", () => {
    const cases = [
      [10, 0.3],
      [50, 0.9],
      [1_000, 0.5],
      [5_000_000, 0.0001],
      [1_000_000_000, 0.52],
    ] as const;
    Array.forEach(cases, ([n, p], i) =>
      assertAll(
        assertMoments(Distribution.binomial(n, p), 30 + i, 20_000),
        (x) => Number.isInteger(x) && x >= 0 && x <= n,
      ),
    );
    assert.strictEqual(Distribution.binomial(0, 0.5).sample(seeded(1)), 0);
    assert.strictEqual(Distribution.binomial(7, 0).sample(seeded(1)), 0);
    assert.strictEqual(Distribution.binomial(7, 1).sample(seeded(1)), 7);
  });

  it("binomial: BTPE's frequencies match the mass function, through every region of its hat", () => {
    // The hat's triangle, parallelograms and tails all propose here, and the
    // squeezes and the exact test both decide; p > ½ is drawn by symmetry.
    Array.forEach(
      [
        [1_000, 0.3],
        [61, 0.5],
        [400, 0.85],
        [100_000, 0.5],
      ] as const,
      ([n, p], i) => {
        const d = Distribution.binomial(n, p);
        const draws = d.fill(seeded(60 + i), new Int32Array(400_000));
        const counts = new Float64Array(n + 1);
        Array.forEach(globalThis.Array.from(draws), (k) => (counts[k] = (counts[k] ?? 0) + 1));
        // Pearson's χ² over the cells expected to hold at least 30 draws.
        const cells = Array.filter(
          Array.makeBy(n + 1, (k) => [k, draws.length * Math.exp(d.logDensity(k))] as const),
          ([, e]) => e >= 30,
        );
        const chi2 = Array.reduce(cells, 0, (s, [k, e]) => s + ((counts[k] ?? 0) - e) ** 2 / e);
        // χ² with ν degrees of freedom has mean ν and sd √(2ν): allow 5 sd.
        assert.isAtMost(
          chi2,
          cells.length + 5 * Math.sqrt(2 * cells.length),
          `binomial(${n}, ${p})`,
        );
      },
    );
  });

  it("poisson: moments on both sides of the method switch", () => {
    Array.forEach([0.5, 4, 9.9, 10, 75, 1e6], (lambda, i) =>
      assertAll(
        assertMoments(Distribution.poisson(lambda), 40 + i),
        (x) => Number.isInteger(x) && x >= 0,
      ),
    );
    assert.strictEqual(Distribution.poisson(0).sample(seeded(1)), 0);
  });

  it("categorical: frequencies follow the weights, zero weights never drawn", () => {
    const weights = [5, 0, 1, 3, 1];
    const d = Distribution.categorical(weights);
    const xs = globalThis.Array.from(d.fill(seeded(50), new Uint8Array(N)));
    const shares = Array.map(weights, (_, k) => Array.filter(xs, (x) => x === k).length / N);
    assert.isTrue(
      Array.every(shares, (share, k) => Math.abs(share - (weights[k] ?? 0) / 10) < 0.005),
    );
    assert.strictEqual(shares[1], 0);
    assert.closeTo(d.mean, (2 * 1 + 3 * 3 + 4 * 1) / 10, 1e-12);
    assert.strictEqual(Distribution.categorical([2]).sample(seeded(1)), 0);
  });

  it("dirichlet: draws are probability vectors with the right mean", () => {
    const alphas = [
      [40, 35, 25],
      [1, 1, 1, 1],
      [0.01, 0.05, 0.02],
    ];
    Array.forEach(alphas, (alpha, i) => {
      const d = Distribution.dirichlet(alpha);
      const source = seeded(60 + i);
      const draws = Array.makeBy(20_000, () => globalThis.Array.from(d.sample(source)));
      assert.isTrue(
        Array.every(
          draws,
          (x) =>
            Math.abs(x.reduce((s, v) => s + v, 0) - 1) < 1e-9 && x.every((v) => v >= 0 && v <= 1),
        ),
      );
      const means = Array.map(
        alpha,
        (_, k) => draws.reduce((s, x) => s + (x[k] ?? 0), 0) / draws.length,
      );
      assert.isTrue(Array.every(means, (m, k) => Math.abs(m - (d.mean[k] ?? 0)) < 0.02));
    });
    const out = new Float32Array(3);
    assert.strictEqual(Distribution.dirichlet([1, 2, 3]).sampleInto(seeded(1), out), out);
  });

  it("rejects parameters outside the domain", () => {
    const cases: ReadonlyArray<() => object> = [
      () => Distribution.normal(0, -1),
      () => Distribution.normal(Number.NaN),
      () => Distribution.gamma(0),
      () => Distribution.gamma(1, Infinity),
      () => Distribution.beta(1, -2),
      () => Distribution.beta(0, 1),
      () => Distribution.binomial(2.5, 0.5),
      () => Distribution.binomial(10, 1.5),
      () => Distribution.poisson(-1),
      () => Distribution.categorical([]),
      () => Distribution.categorical([1, -1]),
      () => Distribution.categorical([0, 0]),
      () => Distribution.dirichlet([1]),
      () => Distribution.dirichlet([1, 0]),
    ];
    Array.forEach(cases, (make) => assert.throws(make, Distribution.ParameterError));
    assert.throws(() => Distribution.normal(0, -1), "Normal: sd must be finite and >= 0, got -1");
  });

  it.effect("samples from Effect's Random service, reproducibly", () =>
    Effect.gen(function* () {
      const d = Distribution.gamma(3, 1);
      const a = yield* Distribution.samples(d, 5).pipe(Random.withSeed("seed"));
      const b = yield* Distribution.samples(d, 5).pipe(Random.withSeed("seed"));
      assert.deepStrictEqual(globalThis.Array.from(a), globalThis.Array.from(b));
      const one = yield* Distribution.sample(Distribution.dirichlet([1, 1])).pipe(
        Random.withSeed(1),
      );
      assert.strictEqual(one.length, 2);
      assert.isTrue(Exit.isFailure(yield* Effect.exit(Distribution.samples(d, -1))));
    }),
  );
});
