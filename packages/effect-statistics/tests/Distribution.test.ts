import { assert, describe, it } from "@effect/vitest";
import * as Array from "effect/Array";
import * as Effect from "effect/Effect";
import * as Exit from "effect/Exit";
import * as Random from "effect/Random";
import * as Distribution from "../src/Distribution.ts";
import { moments, seeded } from "./helpers/source.ts";

const total = 200_000;

/** The sample moments of `n` draws are within `z` standard errors of the distribution's. */
const assertMoments = (
  univariate: Distribution.Univariate,
  seed: number,
  count = total,
  zScore = 5,
) => {
  const xs = globalThis.Array.from(univariate.fill(seeded(seed), new Float64Array(count)));
  const { mean, variance } = moments(xs);
  assert.isAtMost(
    Math.abs(mean - univariate.mean),
    zScore * Math.sqrt(univariate.variance / count) + 1e-12,
    `mean of ${univariate._tag}`,
  );
  // The variance's standard error, with a generous allowance for heavy tails.
  assert.isAtMost(
    Math.abs(variance - univariate.variance),
    zScore * univariate.variance * Math.sqrt(8 / count) + 1e-12,
    `variance of ${univariate._tag}`,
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
    const count = 2_000_000;
    const draws = Distribution.normal().fill(seeded(4), new Float64Array(count));
    // 400 bins of width 0.02 over [−4, 4], each spanning a few of the 256 layers' wedges.
    const edges = Array.makeBy(401, (row) => -4 + row * 0.02);
    const counts = new Float64Array(402);
    Array.forEach(globalThis.Array.from(draws), (value) => {
      const bin = value < -4 ? 0 : value >= 4 ? 401 : 1 + Math.floor((value + 4) / 0.02);
      counts[bin] = (counts[bin] ?? 0) + 1;
    });
    const cdf = Distribution.normal().cdf;
    const expected = Array.makeBy(402, (bin) =>
      bin === 0 ? cdf(-4) : bin === 401 ? cdf(-4) : cdf(edges[bin] ?? 0) - cdf(edges[bin - 1] ?? 0),
    );
    const chi2 = Array.reduce(
      expected,
      0,
      (result, probability, bin) =>
        result + ((counts[bin] ?? 0) - count * probability) ** 2 / (count * probability),
    );
    assert.isAtMost(chi2, 401 + 5 * Math.sqrt(2 * 401), "χ² over 402 cells");
    // Beyond the base layer's edge r ≈ 3.654 the tail algorithm takes over.
    const correlation = 3.6541528853610088;
    const tail = Array.map(
      Array.filter(globalThis.Array.from(draws), (value) => Math.abs(value) > correlation),
      Math.abs,
    );
    const product = 2 * cdf(-correlation);
    assert.isAtMost(
      Math.abs(tail.length - count * product),
      5 * Math.sqrt(count * product),
      "tail count",
    );
    // The mean beyond r is the inverse Mills ratio λ = φ(r) / Q(r).
    const lambda = Math.exp(Distribution.normal().logDensity(correlation)) / cdf(-correlation);
    const sd = Math.sqrt(1 + correlation * lambda - lambda * lambda);
    const mean = Array.reduce(tail, 0, (result, value) => result + value) / tail.length;
    assert.isAtMost(Math.abs(mean - lambda), (5 * sd) / Math.sqrt(tail.length), "tail mean");
  });

  it("gamma: moments above and below shape 1", () => {
    Array.forEach([0.3, 1, 2.5, 40], (shape, index) =>
      assertAll(assertMoments(Distribution.gamma(shape, 2), 10 + index), (value) => value >= 0),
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
    Array.forEach(shapes, ([first, second], index) =>
      assertAll(
        assertMoments(Distribution.beta(first, second), 20 + index),
        (value) => value >= 0 && value <= 1,
      ),
    );
    const tiny = Distribution.beta(1e-3, 1e-3).fill(seeded(29), new Float64Array(10_000));
    assertAll(globalThis.Array.from(tiny), (value) => value >= 0 && value <= 1);
  });

  it("binomial: moments for small and very large n, and the edges", () => {
    const cases = [
      [10, 0.3],
      [50, 0.9],
      [1_000, 0.5],
      [5_000_000, 0.0001],
      [1_000_000_000, 0.52],
    ] as const;
    Array.forEach(cases, ([count, probability], index) =>
      assertAll(
        assertMoments(Distribution.binomial(count, probability), 30 + index, 20_000),
        (value) => Number.isInteger(value) && value >= 0 && value <= count,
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
      ([count, probability], index) => {
        const univariate = Distribution.binomial(count, probability);
        const draws = univariate.fill(seeded(60 + index), new Int32Array(400_000));
        const counts = new Float64Array(count + 1);
        Array.forEach(
          globalThis.Array.from(draws),
          (component) => (counts[component] = (counts[component] ?? 0) + 1),
        );
        // Pearson's χ² over the cells expected to hold at least 30 draws.
        const cells = Array.filter(
          Array.makeBy(
            count + 1,
            (component) =>
              [component, draws.length * Math.exp(univariate.logDensity(component))] as const,
          ),
          ([, exponent]) => exponent >= 30,
        );
        const chi2 = Array.reduce(
          cells,
          0,
          (result, [key, exponent]) => result + ((counts[key] ?? 0) - exponent) ** 2 / exponent,
        );
        // χ² with ν degrees of freedom has mean ν and sd √(2ν): allow 5 sd.
        assert.isAtMost(
          chi2,
          cells.length + 5 * Math.sqrt(2 * cells.length),
          `binomial(${count}, ${probability})`,
        );
      },
    );
  });

  it("poisson: moments on both sides of the method switch", () => {
    Array.forEach([0.5, 4, 9.9, 10, 75, 1e6], (lambda, index) =>
      assertAll(
        assertMoments(Distribution.poisson(lambda), 40 + index),
        (value) => Number.isInteger(value) && value >= 0,
      ),
    );
    assert.strictEqual(Distribution.poisson(0).sample(seeded(1)), 0);
  });

  it("categorical: frequencies follow the weights, zero weights never drawn", () => {
    const weights = [5, 0, 1, 3, 1];
    const univariate = Distribution.categorical(weights);
    const xs = globalThis.Array.from(univariate.fill(seeded(50), new Uint8Array(total)));
    const shares = Array.map(
      weights,
      (_, index) => Array.filter(xs, (value) => value === index).length / total,
    );
    assert.isTrue(
      Array.every(shares, (share, index) => Math.abs(share - (weights[index] ?? 0) / 10) < 0.005),
    );
    assert.strictEqual(shares[1], 0);
    assert.closeTo(univariate.mean, (2 * 1 + 3 * 3 + 4 * 1) / 10, 1e-12);
    assert.strictEqual(Distribution.categorical([2]).sample(seeded(1)), 0);
  });

  it("dirichlet: draws are probability vectors with the right mean", () => {
    const alphas = [
      [40, 35, 25],
      [1, 1, 1, 1],
      [0.01, 0.05, 0.02],
    ];
    Array.forEach(alphas, (alpha, index) => {
      const dirichlet = Distribution.dirichlet(alpha);
      const source = seeded(60 + index);
      const draws = Array.makeBy(20_000, () => globalThis.Array.from(dirichlet.sample(source)));
      assert.isTrue(
        Array.every(
          draws,
          (draw) =>
            Math.abs(draw.reduce((result, variance) => result + variance, 0) - 1) < 1e-9 &&
            draw.every((variance) => variance >= 0 && variance <= 1),
        ),
      );
      const means = Array.map(
        alpha,
        (_, component) =>
          draws.reduce((result, draw) => result + (draw[component] ?? 0), 0) / draws.length,
      );
      assert.isTrue(
        Array.every(
          means,
          (mean, component) => Math.abs(mean - (dirichlet.mean[component] ?? 0)) < 0.02,
        ),
      );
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
      const univariate = Distribution.gamma(3, 1);
      const matrix = yield* Distribution.samples(univariate, 5).pipe(Random.withSeed("seed"));
      const rightHandSide = yield* Distribution.samples(univariate, 5).pipe(
        Random.withSeed("seed"),
      );
      assert.deepStrictEqual(globalThis.Array.from(matrix), globalThis.Array.from(rightHandSide));
      const one = yield* Distribution.sample(Distribution.dirichlet([1, 1])).pipe(
        Random.withSeed(1),
      );
      assert.strictEqual(one.length, 2);
      assert.isTrue(Exit.isFailure(yield* Effect.exit(Distribution.samples(univariate, -1))));
    }),
  );
});
