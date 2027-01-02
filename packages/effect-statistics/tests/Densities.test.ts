import { assert, describe, it } from "@effect/vitest";
import * as Array from "effect/Array";
import * as Distribution from "../src/Distribution.ts";
import * as Linalg from "../src/Linalg.ts";
import fixtures from "./fixtures/distributions.json" with { type: "json" };
import studentTQuantiles from "./fixtures/student-t-quantiles.json" with { type: "json" };
import { moments, seeded } from "./helpers/source.ts";

const at = (params: ReadonlyArray<number>, row: number) => params[row] ?? Number.NaN;

const constructors = {
  normal: (probability) => Distribution.normal(at(probability, 0), at(probability, 1)),
  lognormal: (probability) => Distribution.lognormal(at(probability, 0), at(probability, 1)),
  uniform: (probability) => Distribution.uniform(at(probability, 0), at(probability, 1)),
  exponential: (probability) => Distribution.exponential(at(probability, 0)),
  gamma: (probability) => Distribution.gamma(at(probability, 0), at(probability, 1)),
  beta: (probability) => Distribution.beta(at(probability, 0), at(probability, 1)),
  studentT: (probability) =>
    Distribution.studentT(at(probability, 0), probability[1] ?? 0, probability[2] ?? 1),
  pareto: (probability) => Distribution.pareto(at(probability, 0), at(probability, 1)),
  binomial: (probability) => Distribution.binomial(at(probability, 0), at(probability, 1)),
  poisson: (probability) => Distribution.poisson(at(probability, 0)),
  negativeBinomial: (probability) =>
    Distribution.negativeBinomial(at(probability, 0), at(probability, 1)),
  hypergeometric: (probability) =>
    Distribution.hypergeometric(at(probability, 0), at(probability, 1), at(probability, 2)),
} satisfies Record<string, (params: ReadonlyArray<number>) => Distribution.Univariate>;

const isFamily = (name: string): name is keyof typeof constructors => name in constructors;

const relative = (actual: number, expected: number) =>
  actual === expected ? 0 : Math.abs(actual - expected) / Math.max(Math.abs(expected), 1e-300);

const assertClose = (actual: number, expected: number, tolerance: number, label: string) =>
  assert.isAtMost(relative(actual, expected), tolerance, `${label}: ${actual} vs ${expected}`);

/** `∫ f` over `[a, b]` by composite Simpson's rule. */
const simpson = (
  transform: (x: number) => number,
  first: number,
  second: number,
  count = 20_000,
) => {
  const quotient = (second - first) / count;
  return (
    (quotient / 3) *
    Array.makeBy(
      count + 1,
      (row) =>
        (row === 0 || row === count ? 1 : row % 2 === 1 ? 4 : 2) *
        transform(first + row * quotient),
    ).reduce((total, value) => total + value, 0)
  );
};

describe("Distribution densities, CDFs and quantiles", () => {
  it("Student t quantiles match mpmath, deep tails and the centre included", () =>
    Array.forEach(studentTQuantiles, ({ df, r: correlation, t: statistic }) => {
      const univariate = Distribution.studentT(df);
      // At ν = 1e8 the tail itself is good to only about 1e-9.
      const tolerance = df > 1e6 ? 1e-9 : 1e-14;
      assertClose(
        univariate.inverseSurvival(correlation),
        statistic,
        tolerance,
        `t(${df}) inverseSurvival(${correlation})`,
      );
      assertClose(
        univariate.quantile(correlation),
        -statistic,
        tolerance,
        `t(${df}) quantile(${correlation})`,
      );
    }));

  it("match SciPy on every family, tails included", () =>
    Array.forEach(fixtures, (fixture) => {
      if (!isFamily(fixture.name)) {
        assert.fail(`unknown family ${fixture.name}`);
        return;
      }
      const univariate = constructors[fixture.name](fixture.params);
      const label = `${fixture.name}(${fixture.params.join(", ")})`;
      if (fixture.mean !== null) assertClose(univariate.mean, fixture.mean, 1e-12, `${label} mean`);
      if (fixture.variance !== null)
        assertClose(univariate.variance, fixture.variance, 1e-12, `${label} variance`);
      Array.forEach(fixture.points, ({ cdf, logDensity, survival, x: value }) => {
        assertClose(
          univariate.logDensity(value),
          logDensity,
          1e-11,
          `${label} logDensity(${value})`,
        );
        assertClose(univariate.cdf(value), cdf, 1e-10, `${label} cdf(${value})`);
        assertClose(univariate.survival(value), survival, 1e-10, `${label} survival(${value})`);
      });
      Array.forEach(fixture.quantiles, ({ inverseSurvival, p: probability, quantile }) => {
        assertClose(
          univariate.quantile(probability),
          quantile,
          1e-10,
          `${label} quantile(${probability})`,
        );
        assertClose(
          univariate.inverseSurvival(probability),
          inverseSurvival,
          1e-10,
          `${label} inverseSurvival(${probability})`,
        );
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
    Array.forEach(cases, ([univariate, lo, hi]) => {
      assert.closeTo(
        simpson(univariate.density, lo, hi),
        1,
        2e-4,
        `${univariate._tag} integrates to one`,
      );
      Array.forEach([1e-8, 0.01, 0.3, 0.5, 0.8, 0.999], (probability) =>
        assert.closeTo(
          univariate.cdf(univariate.quantile(probability)),
          probability,
          1e-11 * Math.max(1, probability),
          `${univariate._tag} cdf(quantile(${probability}))`,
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
    Array.forEach(cases, (univariate) => {
      const ks = Array.range(0, 200);
      assert.closeTo(
        Array.reduce(ks, 0, (total, component) => total + univariate.density(component)),
        1,
        1e-12,
        `${univariate._tag} sums to one`,
      );
      Array.forEach(ks.slice(0, 40), (component) => {
        const cdfValue = univariate.cdf(component);
        // Within 64 ulps of 1 the CDF cannot tell neighbours apart; R's quantiles share the fuzz.
        if (cdfValue > 0 && cdfValue < 1 - 1e-10 && univariate.density(component) > 0)
          assert.strictEqual(
            univariate.quantile(cdfValue),
            component,
            `${univariate._tag} quantile(cdf(${component}))`,
          );
        assert.closeTo(univariate.cdf(component) + univariate.survival(component), 1, 1e-13);
      });
      assert.strictEqual(univariate.density(1.5), 0);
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
    Array.forEach(cases, (univariate, index) => {
      const count = 100_000;
      const { mean, variance } = moments(
        univariate.fill(seeded(700 + index), new Float64Array(count)),
      );
      assert.isAtMost(
        Math.abs(mean - univariate.mean),
        5 * Math.sqrt(univariate.variance / count) + 1e-12,
        `${univariate._tag} mean`,
      );
      assert.isAtMost(
        Math.abs(variance - univariate.variance),
        0.05 * univariate.variance + 1e-12,
        `${univariate._tag} variance`,
      );
    });
  });

  it("truncation conditions on the interval, deep into a tail too", () => {
    const tail = Distribution.truncated(Distribution.normal(), 10, Infinity);
    assert.isAbove(tail.mean, 10);
    assert.closeTo(tail.mean, 10.0981, 1e-3);
    const draws = tail.fill(seeded(1), new Float64Array(1000));
    assert.isTrue(Array.every(globalThis.Array.from(draws), (value) => value >= 10 && value < 12));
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
    const univariate = Distribution.mixture(
      [Distribution.normal(1, 2), Distribution.normal(6, 3)],
      [0.7, 0.3],
    );
    assert.closeTo(univariate.mean, 2.5, 1e-12);
    assert.closeTo(univariate.variance, 0.7 * 4 + 0.3 * 9 + 0.7 * 1.5 ** 2 + 0.3 * 3.5 ** 2, 1e-12);
    assert.closeTo(univariate.cdf(univariate.quantile(0.9)), 0.9, 1e-12);
    assert.closeTo(
      Math.exp(univariate.logDensity(2)),
      0.7 * Distribution.normal(1, 2).density(2) + 0.3 * Distribution.normal(6, 3).density(2),
      1e-15,
    );
    const sample = moments(univariate.fill(seeded(4), new Float64Array(100_000)));
    assert.closeTo(sample.mean, univariate.mean, 0.05);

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
    const multivariate = Distribution.multinomial(10, [1, 2, 7]);
    assert.closeTo(
      Math.exp(multivariate.logDensity([1, 2, 7])),
      (3628800 / (1 * 2 * 5040)) * 0.1 * 0.04 * 0.7 ** 7,
      1e-12,
    );
    assert.strictEqual(multivariate.logDensity([1, 2, 6]), -Infinity);
    const source = seeded(5);
    const draws = Array.makeBy(20_000, () => multivariate.sample(source));
    assert.isTrue(
      Array.every(draws, (draw) => draw.reduce((total, variance) => total + variance, 0) === 10),
    );
    assert.closeTo(
      draws.reduce((total, draw) => total + (draw[2] ?? 0), 0) / draws.length,
      7,
      0.05,
    );

    const dm = Distribution.dirichletMultinomial(4, [1, 1]);
    // With unit concentrations every split of 4 is equally likely.
    Array.forEach([0, 1, 2, 3, 4], (component) =>
      assert.closeTo(Math.exp(dm.logDensity([component, 4 - component])), 0.2, 1e-12),
    );
    const spread = Array.makeBy(20_000, () => dm.sample(source)[0] ?? 0);
    assert.closeTo(spread.reduce((total, value) => total + value, 0) / spread.length, 2, 0.05);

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
    const count = 100_000;
    const draws = Array.makeBy(count, () => mvn.sample(source));
    const mean = Array.map(
      [0, 1, 2],
      (column) => draws.reduce((total, draw) => total + (draw[column] ?? 0), 0) / count,
    );
    Array.forEach([0, 1, 2], (row) => {
      assert.closeTo(
        mean[row] ?? 0,
        mvn.mean[row] ?? 0,
        5 * Math.sqrt(Linalg.get(covariance, row, row) / count),
      );
      Array.forEach([0, 1, 2], (column) => {
        const quotient =
          draws.reduce(
            (total, draw) =>
              total +
              ((draw[row] ?? 0) - (mean[row] ?? 0)) * ((draw[column] ?? 0) - (mean[column] ?? 0)),
            0,
          ) /
          (count - 1);
        const sii = Linalg.get(covariance, row, row);
        const sjj = Linalg.get(covariance, column, column);
        const sij = Linalg.get(covariance, row, column);
        // The standard error of a sample covariance.
        const se = Math.sqrt((sii * sjj + sij * sij) / count);
        assert.closeTo(quotient, sij, 5 * se, `cov(${row}, ${column})`);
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
    const multivariate = Distribution.multivariateT(4, [1], Linalg.fromRows([[9]]));
    assert.closeTo(
      multivariate.logDensity([2.5]),
      Distribution.studentT(4, 1, 3).logDensity(2.5),
      1e-13,
    );
    const tDraws = Array.makeBy(50_000, () => multivariate.sample(source)[0] ?? 0);
    const tMean = tDraws.reduce((total, tDraw) => total + tDraw, 0) / tDraws.length;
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
