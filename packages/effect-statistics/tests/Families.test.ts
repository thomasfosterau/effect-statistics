import { assert, describe, it } from "@effect/vitest";
import * as Array from "effect/Array";
import * as Option from "effect/Option";
import * as Order from "effect/Order";
import * as Predicate from "effect/Predicate";
import * as Distribution from "../src/Distribution.ts";
import * as Linalg from "../src/Linalg.ts";
import * as Special from "../src/Special.ts";
import fixtures from "./fixtures/families.json" with { type: "json" };
import { moments, seeded } from "./helpers/source.ts";

const at = (params: ReadonlyArray<number>, row: number) => params[row] ?? Number.NaN;

const constructors = {
  weibull: (probability) => Distribution.weibull(at(probability, 0), at(probability, 1)),
  gumbel: (probability) => Distribution.gumbel(at(probability, 0), at(probability, 1)),
  generalisedExtremeValue: (probability) =>
    Distribution.generalisedExtremeValue(
      at(probability, 0),
      at(probability, 1),
      at(probability, 2),
    ),
  generalisedPareto: (probability) =>
    Distribution.generalisedPareto(at(probability, 0), at(probability, 1), at(probability, 2)),
  logistic: (probability) => Distribution.logistic(at(probability, 0), at(probability, 1)),
  cauchy: (probability) => Distribution.cauchy(at(probability, 0), at(probability, 1)),
  laplace: (probability) => Distribution.laplace(at(probability, 0), at(probability, 1)),
  chiSquared: (probability) => Distribution.chiSquared(at(probability, 0)),
  chi: (probability) => Distribution.chi(at(probability, 0)),
  inverseGamma: (probability) => Distribution.inverseGamma(at(probability, 0), at(probability, 1)),
  betaPrime: (probability) =>
    Distribution.betaPrime(at(probability, 0), at(probability, 1), at(probability, 2)),
  f: (probability) => Distribution.f(at(probability, 0), at(probability, 1)),
  triangular: (probability) =>
    Distribution.triangular(at(probability, 0), at(probability, 1), at(probability, 2)),
  geometric: (probability) => Distribution.geometric(at(probability, 0)),
  betaBinomial: (probability) =>
    Distribution.betaBinomial(at(probability, 0), at(probability, 1), at(probability, 2)),
  vonMises: (probability) => Distribution.vonMises(at(probability, 0), at(probability, 1)),
  skewNormal: (probability) =>
    Distribution.skewNormal(at(probability, 0), at(probability, 1), at(probability, 2)),
  zeroInflatedPoisson: (probability) =>
    Distribution.zeroInflated(Distribution.poisson(at(probability, 0)), at(probability, 1)),
  hurdleNegativeBinomial: (probability) =>
    Distribution.hurdle(
      Distribution.negativeBinomial(at(probability, 0), at(probability, 1)),
      at(probability, 2),
    ),
} satisfies Record<string, (params: ReadonlyArray<number>) => Distribution.Univariate>;

const isFamily = (name: string): name is keyof typeof constructors => name in constructors;

/** A fixture value: JSON has no infinities, so they arrive as strings, and a missing moment as null. */
type Fixture = (typeof fixtures)[number];
type Raw = Fixture["mean"] | Fixture["points"][number]["cdf"];

const fixtureValue = (innerValue: Raw): Option.Option<number> =>
  Predicate.isNumber(innerValue)
    ? Option.some(innerValue)
    : innerValue === "Infinity"
      ? Option.some(Infinity)
      : innerValue === "-Infinity"
        ? Option.some(-Infinity)
        : Option.none();

const value = (innerValue: Raw): number =>
  Option.getOrElse(fixtureValue(innerValue), () => Number.NaN);

const relative = (actual: number, expected: number) =>
  actual === expected ? 0 : Math.abs(actual - expected) / Math.max(Math.abs(expected), 1e-300);

const assertClose = (actual: number, expected: number, tolerance: number, label: string) =>
  assert.isAtMost(relative(actual, expected), tolerance, `${label}: ${actual} vs ${expected}`);

const assertMoment = (actual: number, expected: Raw, tolerance: number, label: string) => {
  const parsed = fixtureValue(expected);
  if (Option.isNone(parsed)) return;
  const valueValue = parsed.value;
  if (Number.isFinite(valueValue)) {
    assert.isAtMost(
      Math.abs(actual - valueValue),
      tolerance * Math.max(1, Math.abs(valueValue)),
      `${label}: ${actual} vs ${valueValue}`,
    );
  } else {
    assert.strictEqual(actual, valueValue, label);
  }
};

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
    ).reduce((total, amount) => total + amount, 0)
  );
};

describe("Distribution families (long tail)", () => {
  it("match SciPy on every family, tails included", () =>
    Array.forEach(fixtures, (fixture) => {
      if (!isFamily(fixture.name)) {
        assert.fail(`unknown family ${fixture.name}`);
        return;
      }
      const univariate = constructors[fixture.name](fixture.params);
      const label = `${fixture.name}(${fixture.params.join(", ")})`;
      assertMoment(univariate.mean, fixture.mean, 1e-12, `${label} mean`);
      assertMoment(univariate.variance, fixture.variance, 1e-11, `${label} variance`);
      assertMoment(univariate.skewness, fixture.skewness, 1e-9, `${label} skewness`);
      assertMoment(univariate.kurtosis, fixture.kurtosis, 1e-8, `${label} kurtosis`);
      assertMoment(univariate.entropy, fixture.entropy, 1e-9, `${label} entropy`);
      Array.forEach(fixture.points, ({ cdf, logDensity, survival, x: amount }) => {
        assertClose(
          univariate.logDensity(amount),
          value(logDensity),
          1e-11,
          `${label} logDensity(${amount})`,
        );
        assertClose(univariate.cdf(amount), value(cdf), 1e-10, `${label} cdf(${amount})`);
        assertClose(
          univariate.survival(amount),
          value(survival),
          1e-10,
          `${label} survival(${amount})`,
        );
      });
      Array.forEach(fixture.quantiles, ({ inverseSurvival, p: probability, quantile }) => {
        assertClose(
          univariate.quantile(probability),
          value(quantile),
          1e-10,
          `${label} quantile(${probability})`,
        );
        assertClose(
          univariate.inverseSurvival(probability),
          value(inverseSurvival),
          1e-10,
          `${label} inverseSurvival(${probability})`,
        );
      });
    }));

  it("densities integrate to one and quantiles invert the CDF", () => {
    const cases = [
      [Distribution.weibull(1.7, 2), 0, 40],
      [Distribution.gumbel(1, 2), -20, 80],
      [Distribution.generalisedExtremeValue(-0.4, 0, 1), -40, 2.5],
      [Distribution.generalisedPareto(-0.25, 0, 1), 0, 4],
      [Distribution.logistic(0, 2), -120, 120],
      [Distribution.laplace(1, 0.5), -40, 40],
      [Distribution.chi(4), 0, 20],
      [Distribution.inverseGamma(4, 3), 0, 200],
      [Distribution.f(6, 30), 0, 200],
      [Distribution.vonMises(1, 3), 1 - Math.PI, 1 + Math.PI],
      [Distribution.skewNormal(0, 1.5, -3), -20, 10],
      [Distribution.triangular(-1, 2, 3), -1, 3],
    ] as const;
    Array.forEach(cases, ([univariate, lo, hi]) => {
      assert.closeTo(
        simpson(univariate.density, lo, hi, 200_000),
        1,
        2e-5,
        `${univariate._tag} integrates to one`,
      );
      Array.forEach([1e-8, 0.01, 0.3, 0.5, 0.8, 0.999], (probability) =>
        assert.closeTo(
          univariate.cdf(univariate.quantile(probability)),
          probability,
          1e-10 * Math.max(1, probability),
          `${univariate._tag} cdf(quantile(${probability}))`,
        ),
      );
    });
    const counts = [
      Distribution.geometric(0.3),
      Distribution.betaBinomial(25, 0.7, 1.4),
      Distribution.zeroInflated(Distribution.negativeBinomial(3, 0.4), 0.2),
      Distribution.hurdle(Distribution.poisson(0.4), 0.5),
    ];
    Array.forEach(counts, (count) => {
      const ks = Array.range(0, 300);
      assert.closeTo(
        Array.reduce(ks, 0, (total, component) => total + count.density(component)),
        1,
        1e-12,
        `${count._tag} sums to one`,
      );
      Array.forEach(ks.slice(0, 30), (component) => {
        const cdfValue = count.cdf(component);
        if (cdfValue > 0 && cdfValue < 1 - 1e-10 && count.density(component) > 0)
          assert.strictEqual(
            count.quantile(cdfValue),
            component,
            `${count._tag} quantile(cdf(${component}))`,
          );
      });
    });
  });

  it("sample with the right moments", () => {
    const cases = [
      Distribution.weibull(0.8, 2),
      Distribution.gumbel(1, 2),
      Distribution.generalisedExtremeValue(0.1, 5, 2),
      Distribution.generalisedPareto(0.2, 0, 1),
      Distribution.logistic(3, 1),
      Distribution.laplace(-2, 1.5),
      Distribution.chiSquared(4),
      Distribution.chi(2.5),
      Distribution.inverseGamma(9, 4),
      Distribution.betaPrime(3, 9),
      Distribution.f(5, 40),
      Distribution.vonMises(0.3, 0.8),
      Distribution.vonMises(2, 40),
      Distribution.skewNormal(1, 2, 5),
      Distribution.skewNormal(0, 1, -1.5),
      Distribution.triangular(0, 1, 4),
      Distribution.geometric(0.2),
      Distribution.betaBinomial(30, 2, 5),
      Distribution.zeroInflated(Distribution.poisson(4), 0.35),
      Distribution.hurdle(Distribution.poisson(3), 0.4),
      Distribution.hurdle(Distribution.poisson(0.2), 0.4),
    ];
    Array.forEach(cases, (univariate, index) => {
      const count = 100_000;
      const { mean, variance } = moments(
        univariate.fill(seeded(900 + index), new Float64Array(count)),
      );
      assert.isAtMost(
        Math.abs(mean - univariate.mean),
        5 * Math.sqrt(univariate.variance / count),
        `${univariate._tag} mean`,
      );
      assert.isAtMost(
        Math.abs(variance - univariate.variance),
        0.05 * univariate.variance,
        `${univariate._tag} variance`,
      );
    });
    const draws = Distribution.cauchy(2, 1).fill(seeded(5), new Float64Array(20_001));
    const sorted = Array.sort(globalThis.Array.from(draws), Order.Number);
    assert.closeTo(sorted[10_000] ?? Number.NaN, 2, 0.05);
  });

  it("special-case to their neighbours", () => {
    const amount = 1.7;
    assert.closeTo(
      Distribution.weibull(1, 2).logDensity(amount),
      Distribution.exponential(0.5).logDensity(amount),
      1e-15,
    );
    assert.closeTo(
      Distribution.generalisedExtremeValue(0, 1, 2).cdf(amount),
      Distribution.gumbel(1, 2).cdf(amount),
      1e-15,
    );
    assert.closeTo(
      Distribution.generalisedPareto(0, 0, 2).survival(amount),
      Distribution.exponential(0.5).survival(amount),
      1e-15,
    );
    assert.closeTo(Distribution.chi(2).cdf(amount), -Math.expm1(-(amount * amount) / 2), 1e-15);
    assert.closeTo(
      Distribution.cauchy(0, 1).cdf(amount),
      Distribution.studentT(1).cdf(amount),
      1e-14,
    );
    assert.closeTo(
      Distribution.skewNormal(0, 1, 0).cdf(amount),
      Distribution.normal().cdf(amount),
      1e-15,
    );
    assert.closeTo(Distribution.vonMises(0, 0).cdf(1), (1 + Math.PI) / (2 * Math.PI), 1e-15);
    assert.closeTo(
      Distribution.f(4, 7).cdf(amount),
      Distribution.betaPrime(2, 3.5, 7 / 4).cdf(amount),
      1e-15,
    );
    assert.closeTo(
      Distribution.zeroInflated(Distribution.poisson(2), 0).cdf(3),
      Distribution.poisson(2).cdf(3),
      1e-15,
    );
    assert.closeTo(
      Distribution.geometric(0.3).cdf(4),
      Distribution.negativeBinomial(1, 0.3).cdf(4),
      1e-14,
    );
  });

  it("reject parameters outside the domain", () =>
    Array.forEach(
      [
        () => Distribution.weibull(0, 1),
        () => Distribution.gumbel(0, -1),
        () => Distribution.generalisedPareto(Number.NaN),
        () => Distribution.vonMises(0, -1),
        () => Distribution.triangular(0, 2, 1),
        () => Distribution.geometric(0),
        () => Distribution.betaBinomial(2.5, 1, 1),
        () => Distribution.zeroInflated(Distribution.normal(), 0.1),
        () => Distribution.hurdle(Distribution.poisson(1), 1.5),
        () => Distribution.wishart(1, Linalg.identity(3)),
        () => Distribution.lkj(3, 0),
      ],
      (make) => assert.throws(make, Distribution.ParameterError),
    ));
});

describe("Special functions behind the families", () => {
  it("match SciPy", () => {
    assertClose(Special.owensT(0.5, 0.3), 0.040786707344250106, 1e-15, "owensT");
    assertClose(Special.owensT(3, 20), 0.0006749490158150479, 1e-13, "owensT, a > 1");
    assertClose(Special.owensT(25, 0.2), 1.5283475118349408e-138, 1e-13, "owensT, deep");
    assertClose(Special.besselI0e(29.9), 0.07326921904600191, 1e-15, "i0e series");
    assertClose(Special.besselI1e(50), 0.055993123892895395, 1e-15, "i1e asymptotic");
    assertClose(Special.logNormalCdf(-40), -804.6084420137539, 1e-15, "log Φ");
    assertClose(Special.logMultivariateGamma(3, 2.5), 1.8809954616117743, 1e-14, "ln Γ₃");
  });
});
