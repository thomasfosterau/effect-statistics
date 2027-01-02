/** Quantiles, CDFs and densities at the ends of a distribution's support, where rounding bites. */
import { assert, describe, it } from "@effect/vitest";
import * as Array from "effect/Array";
import * as Distribution from "../src/Distribution.ts";

const assertRelative = (actual: number, expected: number, tolerance: number, label: string) =>
  assert.closeTo(actual, expected, tolerance * Math.abs(expected), label);

describe("quantiles", () => {
  it("search a binomial correctly when p is close to 1", () => {
    assert.strictEqual(Distribution.binomial(1, 0.999).quantile(0.0005), 0);
    assert.strictEqual(Distribution.binomial(9, 0.999).quantile(0.003), 8);
    assert.strictEqual(Distribution.binomial(9, 0.999).inverseSurvival(0.9999), 8);
    assert.strictEqual(Distribution.binomial(9, 1).quantile(0.003), 9);
    assert.strictEqual(Distribution.binomial(9, 1).inverseSurvival(0.9999), 9);
  });

  it("keep small upper-tail probabilities of a family without a closed form", () => {
    const normal = Distribution.normal();
    const skewNormal = Distribution.skewNormal(0, 1, 0);
    const skewed = Distribution.skewNormal(2, 3, 4);
    const vonMises = Distribution.vonMises(0, 10);
    Array.forEach([0.5, 1e-3, 1e-10, 1e-14, 1e-20, 1e-100, 1e-200, 1e-300], (probability) => {
      const expected = normal.inverseSurvival(probability);
      assert.closeTo(skewNormal.inverseSurvival(probability), expected, 1e-9, `${probability}`);
      assert.closeTo(skewNormal.quantile(probability), -expected, 1e-9, `${probability}`);
      assertRelative(
        skewed.survival(skewed.inverseSurvival(probability)),
        probability,
        1e-9,
        `skewed ${probability}`,
      );
    });
    Array.forEach([0.3, 1e-3, 1e-10, 1e-13], (probability) =>
      assert.closeTo(
        vonMises.inverseSurvival(probability),
        -vonMises.quantile(probability),
        1e-9,
        `${probability}`,
      ),
    );
  });

  it("keep small upper-tail probabilities of a gamma with shape at most 1", () =>
    Array.forEach([1e-15, 1e-17, 1e-20, 1e-100, 1e-300], (probability) => {
      const expected = -Math.log(probability);
      assertRelative(Distribution.gamma(1).inverseSurvival(probability), expected, 1e-13, "gamma");
      assertRelative(
        Distribution.inverseGamma(1, 2).quantile(probability),
        2 / expected,
        1e-13,
        "inverse gamma",
      );
      // A chi-squared with one degree of freedom is a squared normal.
      assertRelative(
        Distribution.chiSquared(1).inverseSurvival(probability),
        Distribution.normal().inverseSurvival(probability / 2) ** 2,
        1e-13,
        "chi-squared",
      );
    }));

  it("stay inside the support", () => {
    const cases = [
      Distribution.uniform(7.764837274422889, 19.0931546941638),
      Distribution.generalisedExtremeValue(-0.3, 1.1, 0.7),
      Distribution.generalisedExtremeValue(0.3, 1.1, 0.7),
      Distribution.generalisedPareto(-0.3, 1.1, 0.7),
      Distribution.triangular(0.1, 0.3, 0.7),
      Distribution.vonMises(0.3, 2),
      Distribution.affine(Distribution.beta(2, 3), 0.1, -0.7),
      Distribution.truncated(Distribution.normal(), 0.1, 0.7),
    ];
    Array.forEach(cases, (univariate) => {
      const [lower, upper] = univariate.support;
      assert.strictEqual(univariate.quantile(0), lower, `${univariate._tag} quantile(0)`);
      assert.strictEqual(univariate.quantile(1), upper, `${univariate._tag} quantile(1)`);
      assert.strictEqual(univariate.inverseSurvival(0), upper, `${univariate._tag} at 0`);
      assert.strictEqual(univariate.inverseSurvival(1), lower, `${univariate._tag} at 1`);
      Array.forEach([1e-300, 1e-17, 1 - Number.EPSILON / 2], (probability) =>
        Array.forEach(
          [univariate.quantile(probability), univariate.inverseSurvival(probability)],
          (point) => {
            assert.isAtLeast(point, lower, `${univariate._tag} at ${probability}`);
            assert.isAtMost(point, upper, `${univariate._tag} at ${probability}`);
          },
        ),
      );
    });
  });

  it("of a mixture are never NaN when they lie at an end of the bracket", () => {
    const pair = [Distribution.normal(0, 0.5), Distribution.logistic()];
    const cases = [
      Distribution.mixture(pair, [0, 1]),
      Distribution.mixture(pair, [1e-17, 1]),
      Distribution.mixture(pair, [1, 0]),
      Distribution.mixture([Distribution.normal(), Distribution.normal(1e-16, 1)], [0.3, 0.7]),
    ];
    Array.forEach(cases, (mixture, index) =>
      Array.forEach(Array.range(1, 1999), (numerator) => {
        const probability = numerator / 2000;
        const label = `mixture ${index} at ${probability}`;
        assert.closeTo(mixture.cdf(mixture.quantile(probability)), probability, 1e-14, label);
        assert.closeTo(
          mixture.survival(mixture.inverseSurvival(probability)),
          probability,
          1e-14,
          label,
        );
      }),
    );
  });

  it("of a mixture ignore a component of zero weight", () => {
    const mixture = Distribution.mixture(
      [Distribution.uniform(0, 1), Distribution.uniform(5, 6)],
      [1, 0],
    );
    assert.deepStrictEqual(mixture.support, [0, 1]);
    assert.strictEqual(mixture.quantile(1), 1);
    assert.strictEqual(mixture.inverseSurvival(0), 1);
  });
});

describe("CDFs", () => {
  it("stay inside [0, 1]", () => {
    const cases = [
      ...Array.makeBy(50, (index) =>
        Distribution.hurdle(Distribution.poisson((index + 1) / 100), 0.001),
      ),
      Distribution.mixture(
        Array.makeBy(10, (index) => Distribution.normal(index)),
        Array.makeBy(10, (index) => index + 0.1),
      ),
      Distribution.vonMises(0, 10),
    ];
    Array.forEach(cases, (univariate) =>
      Array.forEach([-1000, -Math.PI + 1e-9, 0, 1, Math.PI - 1e-9, 50, 1000], (point) =>
        Array.forEach([univariate.cdf(point), univariate.survival(point)], (probability) => {
          assert.isAtLeast(probability, 0, `${univariate._tag} at ${point}`);
          assert.isAtMost(probability, 1, `${univariate._tag} at ${point}`);
        }),
      ),
    );
  });
});

describe("densities", () => {
  it("are zero at an infinite argument", () =>
    Array.forEach(
      [
        Distribution.weibull(2),
        Distribution.chi(3),
        Distribution.betaPrime(2, 3),
        Distribution.f(3, 4),
        Distribution.gumbel(),
        Distribution.generalisedExtremeValue(0.2),
        Distribution.generalisedExtremeValue(-0.2),
        Distribution.inverseGamma(2, 3),
        Distribution.skewNormal(0, 1, 2),
        Distribution.mixture([Distribution.gumbel(), Distribution.weibull(2)], [1, 1]),
      ],
      (univariate) =>
        Array.forEach([-Infinity, Infinity], (point) => {
          assert.strictEqual(univariate.density(point), 0, `${univariate._tag} at ${point}`);
          assert.strictEqual(univariate.logDensity(point), -Infinity, `${univariate._tag}`);
        }),
    ));
});
