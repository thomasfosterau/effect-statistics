import { assert, describe, it } from "@effect/vitest";
import * as Array from "effect/Array";
import * as Distribution from "../src/Distribution.ts";
import * as Linalg from "../src/Linalg.ts";
import fixtures from "./fixtures/distributions.json" with { type: "json" };
import studentTQuantiles from "./fixtures/student-t-quantiles.json" with { type: "json" };
import { moments, seeded } from "./helpers/source.ts";

const at = (params: ReadonlyArray<number>, i: number) => params[i] ?? Number.NaN;

const constructors = {
  normal: (p) => Distribution.normal(at(p, 0), at(p, 1)),
  lognormal: (p) => Distribution.lognormal(at(p, 0), at(p, 1)),
  uniform: (p) => Distribution.uniform(at(p, 0), at(p, 1)),
  exponential: (p) => Distribution.exponential(at(p, 0)),
  gamma: (p) => Distribution.gamma(at(p, 0), at(p, 1)),
  beta: (p) => Distribution.beta(at(p, 0), at(p, 1)),
  studentT: (p) => Distribution.studentT(at(p, 0), p[1] ?? 0, p[2] ?? 1),
  pareto: (p) => Distribution.pareto(at(p, 0), at(p, 1)),
  binomial: (p) => Distribution.binomial(at(p, 0), at(p, 1)),
  poisson: (p) => Distribution.poisson(at(p, 0)),
  negativeBinomial: (p) => Distribution.negativeBinomial(at(p, 0), at(p, 1)),
  hypergeometric: (p) => Distribution.hypergeometric(at(p, 0), at(p, 1), at(p, 2)),
} satisfies Record<string, (params: ReadonlyArray<number>) => Distribution.Univariate>;

const isFamily = (name: string): name is keyof typeof constructors => name in constructors;

const relative = (actual: number, expected: number) =>
  actual === expected ? 0 : Math.abs(actual - expected) / Math.max(Math.abs(expected), 1e-300);

const assertClose = (actual: number, expected: number, tolerance: number, label: string) =>
  assert.isAtMost(relative(actual, expected), tolerance, `${label}: ${actual} vs ${expected}`);

/** `∫ f` over `[a, b]` by composite Simpson's rule. */
const simpson = (f: (x: number) => number, a: number, b: number, n = 20_000) => {
  const h = (b - a) / n;
  return (
    (h / 3) *
    Array.makeBy(
      n + 1,
      (i) => (i === 0 || i === n ? 1 : i % 2 === 1 ? 4 : 2) * f(a + i * h),
    ).reduce((s, x) => s + x, 0)
  );
};

describe("Distribution densities, CDFs and quantiles", () => {
  it("Student t quantiles match mpmath, deep tails and the centre included", () =>
    Array.forEach(studentTQuantiles, ({ df, r, t }) => {
      const d = Distribution.studentT(df);
      // At ν = 1e8 the tail itself is good to only about 1e-9.
      const tolerance = df > 1e6 ? 1e-9 : 1e-14;
      assertClose(d.inverseSurvival(r), t, tolerance, `t(${df}) inverseSurvival(${r})`);
      assertClose(d.quantile(r), -t, tolerance, `t(${df}) quantile(${r})`);
    }));

  it("match SciPy on every family, tails included", () =>
    Array.forEach(fixtures, (fixture) => {
      if (!isFamily(fixture.name)) return assert.fail(`unknown family ${fixture.name}`);
      const d = constructors[fixture.name](fixture.params);
      const label = `${fixture.name}(${fixture.params.join(", ")})`;
      if (fixture.mean !== null) assertClose(d.mean, fixture.mean, 1e-12, `${label} mean`);
      if (fixture.variance !== null)
        assertClose(d.variance, fixture.variance, 1e-12, `${label} variance`);
      Array.forEach(fixture.points, ({ cdf, logDensity, survival, x }) => {
        assertClose(d.logDensity(x), logDensity, 1e-11, `${label} logDensity(${x})`);
        assertClose(d.cdf(x), cdf, 1e-10, `${label} cdf(${x})`);
        assertClose(d.survival(x), survival, 1e-10, `${label} survival(${x})`);
      });
      Array.forEach(fixture.quantiles, ({ inverseSurvival, p, quantile }) => {
        assertClose(d.quantile(p), quantile, 1e-10, `${label} quantile(${p})`);
        assertClose(d.inverseSurvival(p), inverseSurvival, 1e-10, `${label} inverseSurvival(${p})`);
      });
    }));

  it("continuous quantiles invert the CDF and densities integrate to one", () => {
    const cases = [
      [Distribution.normal(-2, 0.5), -6, 2],
      [Distribution.gamma(3, 2), 0, 80],
      [Distribution.beta(2.5, 4), 0, 1],
      [Distribution.studentT(5, 0, 1), -400, 400],
      [Distribution.lognormal(0, 0.5), 0, 30],
      [Distribution.pareto(4, 1), 1, 200],
    ] as const;
    Array.forEach(cases, ([d, lo, hi]) => {
      assert.closeTo(simpson(d.density, lo, hi), 1, 2e-4, `${d._tag} integrates to one`);
      Array.forEach([1e-8, 0.01, 0.3, 0.5, 0.8, 0.999], (p) =>
        assert.closeTo(
          d.cdf(d.quantile(p)),
          p,
          1e-11 * Math.max(1, p),
          `${d._tag} cdf(quantile(${p}))`,
        ),
      );
    });
  });

  it("discrete quantiles are the smallest value reaching p, and masses sum to one", () => {
    const cases = [
      Distribution.binomial(30, 0.4),
      Distribution.poisson(7.5),
      Distribution.negativeBinomial(3, 0.4),
      Distribution.hypergeometric(50, 20, 15),
      Distribution.categorical([1, 0, 3, 2]),
    ];
    Array.forEach(cases, (d) => {
      const ks = Array.range(0, 200);
      assert.closeTo(
        Array.reduce(ks, 0, (s, k) => s + d.density(k)),
        1,
        1e-12,
        `${d._tag} sums to one`,
      );
      Array.forEach(ks.slice(0, 40), (k) => {
        const p = d.cdf(k);
        // Within 64 ulps of 1 the CDF cannot tell neighbours apart; R's quantiles share the fuzz.
        if (p > 0 && p < 1 - 1e-10 && d.density(k) > 0)
          assert.strictEqual(d.quantile(p), k, `${d._tag} quantile(cdf(${k}))`);
        assert.closeTo(d.cdf(k) + d.survival(k), 1, 1e-13);
      });
      assert.strictEqual(d.density(1.5), 0);
    });
  });

  it("new families sample with the right moments", () => {
    const cases = [
      Distribution.lognormal(0.2, 0.4),
      Distribution.uniform(-3, 5),
      Distribution.exponential(0.5),
      Distribution.studentT(8, 2, 3),
      Distribution.pareto(12, 2),
      Distribution.negativeBinomial(2.5, 0.3),
      Distribution.hypergeometric(2_000, 1_100, 200),
      Distribution.hypergeometric(30, 29, 10),
    ];
    Array.forEach(cases, (d, i) => {
      const n = 100_000;
      const { mean, variance } = moments(d.fill(seeded(700 + i), new Float64Array(n)));
      assert.isAtMost(
        Math.abs(mean - d.mean),
        5 * Math.sqrt(d.variance / n) + 1e-12,
        `${d._tag} mean`,
      );
      assert.isAtMost(
        Math.abs(variance - d.variance),
        0.05 * d.variance + 1e-12,
        `${d._tag} variance`,
      );
    });
  });

  it("truncation conditions on the interval, deep into a tail too", () => {
    const tail = Distribution.truncated(Distribution.normal(), 10, Infinity);
    assert.isAbove(tail.mean, 10);
    assert.closeTo(tail.mean, 10.0981, 1e-3);
    const draws = tail.fill(seeded(1), new Float64Array(1000));
    assert.isTrue(Array.every(globalThis.Array.from(draws), (x) => x >= 10 && x < 12));
    assert.closeTo(tail.cdf(tail.quantile(0.4)), 0.4, 1e-9);

    const swing = Distribution.truncated(Distribution.normal(0, 8), -20, 20);
    assert.strictEqual(swing.cdf(20), 1);
    assert.closeTo(swing.mean, 0, 1e-12);
    const { variance } = moments(swing.fill(seeded(2), new Float64Array(100_000)));
    assert.closeTo(variance, swing.variance, 0.02 * swing.variance);

    const gamma = Distribution.truncated(Distribution.gamma(2, 1), 1, 4);
    const sample = moments(gamma.fill(seeded(3), new Float64Array(100_000)));
    assert.closeTo(sample.mean, gamma.mean, 0.01);
    assert.closeTo(gamma.quantile(gamma.cdf(2.5)), 2.5, 1e-10);
    assert.closeTo(
      gamma.density(2) * (Distribution.gamma(2, 1).cdf(4) - Distribution.gamma(2, 1).cdf(1)),
      Distribution.gamma(2, 1).density(2),
      1e-14,
    );

    const counts = Distribution.truncated(Distribution.poisson(3), 1, Infinity);
    assert.closeTo(counts.mean, 3 / (1 - Math.exp(-3)), 1e-12);
    assert.strictEqual(counts.density(0), 0);
    assert.throws(
      () => Distribution.truncated(Distribution.normal(), 2, 1),
      Distribution.ParameterError,
    );
  });

  it("mixtures combine their components", () => {
    const d = Distribution.mixture(
      [Distribution.normal(1, 2), Distribution.normal(6, 3)],
      [0.7, 0.3],
    );
    assert.closeTo(d.mean, 2.5, 1e-12);
    assert.closeTo(d.variance, 0.7 * 4 + 0.3 * 9 + 0.7 * 1.5 ** 2 + 0.3 * 3.5 ** 2, 1e-12);
    assert.closeTo(d.cdf(d.quantile(0.9)), 0.9, 1e-12);
    assert.closeTo(
      Math.exp(d.logDensity(2)),
      0.7 * Distribution.normal(1, 2).density(2) + 0.3 * Distribution.normal(6, 3).density(2),
      1e-15,
    );
    const sample = moments(d.fill(seeded(4), new Float64Array(100_000)));
    assert.closeTo(sample.mean, d.mean, 0.05);

    const counts = Distribution.mixture(
      [Distribution.poisson(1), Distribution.poisson(10)],
      [1, 1],
    );
    assert.isTrue(counts.discrete);
    assert.strictEqual(counts.quantile(counts.cdf(5)), 5);
    assert.throws(
      () => Distribution.mixture([Distribution.normal(), Distribution.poisson(1)], [1, 1]),
      Distribution.ParameterError,
    );
  });

  it("multivariate counts: multinomial and Dirichlet-multinomial", () => {
    const m = Distribution.multinomial(10, [1, 2, 7]);
    assert.closeTo(
      Math.exp(m.logDensity([1, 2, 7])),
      (3628800 / (1 * 2 * 5040)) * 0.1 * 0.04 * 0.7 ** 7,
      1e-12,
    );
    assert.strictEqual(m.logDensity([1, 2, 6]), -Infinity);
    const source = seeded(5);
    const draws = Array.makeBy(20_000, () => m.sample(source));
    assert.isTrue(Array.every(draws, (x) => x.reduce((s, v) => s + v, 0) === 10));
    assert.closeTo(draws.reduce((s, x) => s + (x[2] ?? 0), 0) / draws.length, 7, 0.05);

    const dm = Distribution.dirichletMultinomial(4, [1, 1]);
    // With unit concentrations every split of 4 is equally likely.
    Array.forEach([0, 1, 2, 3, 4], (k) =>
      assert.closeTo(Math.exp(dm.logDensity([k, 4 - k])), 0.2, 1e-12),
    );
    const spread = Array.makeBy(20_000, () => dm.sample(source)[0] ?? 0);
    assert.closeTo(spread.reduce((s, x) => s + x, 0) / spread.length, 2, 0.05);

    const dirichlet = Distribution.dirichlet([2, 3]);
    assert.closeTo(
      Math.exp(dirichlet.logDensity([0.4, 0.6])),
      Distribution.beta(2, 3).density(0.4),
      1e-12,
    );
  });

  it("multivariate normal and t: sample covariance and densities", () => {
    const covariance = Linalg.fromRows([
      [4, 3, -1],
      [3, 9, 2],
      [-1, 2, 2],
    ]);
    const mvn = Distribution.multivariateNormal([1, -2, 0.5], covariance);
    const source = seeded(6);
    const n = 100_000;
    const draws = Array.makeBy(n, () => mvn.sample(source));
    const mean = Array.map([0, 1, 2], (j) => draws.reduce((s, x) => s + (x[j] ?? 0), 0) / n);
    Array.forEach([0, 1, 2], (i) => {
      assert.closeTo(
        mean[i] ?? 0,
        mvn.mean[i] ?? 0,
        5 * Math.sqrt(Linalg.get(covariance, i, i) / n),
      );
      Array.forEach([0, 1, 2], (j) => {
        const c =
          draws.reduce(
            (s, x) => s + ((x[i] ?? 0) - (mean[i] ?? 0)) * ((x[j] ?? 0) - (mean[j] ?? 0)),
            0,
          ) /
          (n - 1);
        const sii = Linalg.get(covariance, i, i);
        const sjj = Linalg.get(covariance, j, j);
        const sij = Linalg.get(covariance, i, j);
        // The standard error of a sample covariance.
        const se = Math.sqrt((sii * sjj + sij * sij) / n);
        assert.closeTo(c, sij, 5 * se, `cov(${i}, ${j})`);
      });
    });
    // With a diagonal covariance the density factorises into normals.
    const diagonal = Distribution.multivariateNormal([1, 2], Linalg.diagonal([4, 9]));
    assert.closeTo(
      diagonal.logDensity([0, 4]),
      Distribution.normal(1, 2).logDensity(0) + Distribution.normal(2, 3).logDensity(4),
      1e-13,
    );
    // A one-dimensional t matches the univariate Student-t.
    const t = Distribution.multivariateT(4, [1], Linalg.fromRows([[9]]));
    assert.closeTo(t.logDensity([2.5]), Distribution.studentT(4, 1, 3).logDensity(2.5), 1e-13);
    const tDraws = Array.makeBy(50_000, () => t.sample(source)[0] ?? 0);
    const tMean = tDraws.reduce((s, x) => s + x, 0) / tDraws.length;
    assert.closeTo(tMean, 1, 5 * Math.sqrt(18 / tDraws.length));
    assert.throws(
      () =>
        Distribution.multivariateNormal(
          [0, 0],
          Linalg.fromRows([
            [1, 2],
            [2, 1],
          ]),
        ),
      Distribution.ParameterError,
    );
    assert.throws(
      () => Distribution.multivariateNormal([0], Linalg.identity(2)),
      Distribution.ParameterError,
    );
  });
});
