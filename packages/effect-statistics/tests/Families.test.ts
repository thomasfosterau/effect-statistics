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

const at = (params: ReadonlyArray<number>, i: number) => params[i] ?? Number.NaN;

const constructors = {
  weibull: (p) => Distribution.weibull(at(p, 0), at(p, 1)),
  gumbel: (p) => Distribution.gumbel(at(p, 0), at(p, 1)),
  generalisedExtremeValue: (p) =>
    Distribution.generalisedExtremeValue(at(p, 0), at(p, 1), at(p, 2)),
  generalisedPareto: (p) => Distribution.generalisedPareto(at(p, 0), at(p, 1), at(p, 2)),
  logistic: (p) => Distribution.logistic(at(p, 0), at(p, 1)),
  cauchy: (p) => Distribution.cauchy(at(p, 0), at(p, 1)),
  laplace: (p) => Distribution.laplace(at(p, 0), at(p, 1)),
  chiSquared: (p) => Distribution.chiSquared(at(p, 0)),
  chi: (p) => Distribution.chi(at(p, 0)),
  inverseGamma: (p) => Distribution.inverseGamma(at(p, 0), at(p, 1)),
  betaPrime: (p) => Distribution.betaPrime(at(p, 0), at(p, 1), at(p, 2)),
  f: (p) => Distribution.f(at(p, 0), at(p, 1)),
  triangular: (p) => Distribution.triangular(at(p, 0), at(p, 1), at(p, 2)),
  geometric: (p) => Distribution.geometric(at(p, 0)),
  betaBinomial: (p) => Distribution.betaBinomial(at(p, 0), at(p, 1), at(p, 2)),
  vonMises: (p) => Distribution.vonMises(at(p, 0), at(p, 1)),
  skewNormal: (p) => Distribution.skewNormal(at(p, 0), at(p, 1), at(p, 2)),
  zeroInflatedPoisson: (p) => Distribution.zeroInflated(Distribution.poisson(at(p, 0)), at(p, 1)),
  hurdleNegativeBinomial: (p) =>
    Distribution.hurdle(Distribution.negativeBinomial(at(p, 0), at(p, 1)), at(p, 2)),
} satisfies Record<string, (params: ReadonlyArray<number>) => Distribution.Univariate>;

const isFamily = (name: string): name is keyof typeof constructors => name in constructors;

/** A fixture value: JSON has no infinities, so they arrive as strings, and a missing moment as null. */
type Fixture = (typeof fixtures)[number];
type Raw = Fixture["mean"] | Fixture["points"][number]["cdf"];

const fixtureValue = (v: Raw): Option.Option<number> =>
  Predicate.isNumber(v)
    ? Option.some(v)
    : v === "Infinity"
      ? Option.some(Infinity)
      : v === "-Infinity"
        ? Option.some(-Infinity)
        : Option.none();

const value = (v: Raw): number => Option.getOrElse(fixtureValue(v), () => Number.NaN);

const relative = (actual: number, expected: number) =>
  actual === expected ? 0 : Math.abs(actual - expected) / Math.max(Math.abs(expected), 1e-300);

const assertClose = (actual: number, expected: number, tolerance: number, label: string) =>
  assert.isAtMost(relative(actual, expected), tolerance, `${label}: ${actual} vs ${expected}`);

const assertMoment = (actual: number, expected: Raw, tolerance: number, label: string) =>
  Option.match(fixtureValue(expected), {
    onNone: () => undefined,
    onSome: (e) =>
      Number.isFinite(e)
        ? assert.isAtMost(
            Math.abs(actual - e),
            tolerance * Math.max(1, Math.abs(e)),
            `${label}: ${actual} vs ${e}`,
          )
        : assert.strictEqual(actual, e, label),
  });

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

describe("Distribution families (long tail)", () => {
  it("match SciPy on every family, tails included", () =>
    Array.forEach(fixtures, (fixture) => {
      if (!isFamily(fixture.name)) return assert.fail(`unknown family ${fixture.name}`);
      const d = constructors[fixture.name](fixture.params);
      const label = `${fixture.name}(${fixture.params.join(", ")})`;
      assertMoment(d.mean, fixture.mean, 1e-12, `${label} mean`);
      assertMoment(d.variance, fixture.variance, 1e-11, `${label} variance`);
      assertMoment(d.skewness, fixture.skewness, 1e-9, `${label} skewness`);
      assertMoment(d.kurtosis, fixture.kurtosis, 1e-8, `${label} kurtosis`);
      assertMoment(d.entropy, fixture.entropy, 1e-9, `${label} entropy`);
      Array.forEach(fixture.points, ({ cdf, logDensity, survival, x }) => {
        assertClose(d.logDensity(x), value(logDensity), 1e-11, `${label} logDensity(${x})`);
        assertClose(d.cdf(x), value(cdf), 1e-10, `${label} cdf(${x})`);
        assertClose(d.survival(x), value(survival), 1e-10, `${label} survival(${x})`);
      });
      Array.forEach(fixture.quantiles, ({ inverseSurvival, p, quantile }) => {
        assertClose(d.quantile(p), value(quantile), 1e-10, `${label} quantile(${p})`);
        assertClose(
          d.inverseSurvival(p),
          value(inverseSurvival),
          1e-10,
          `${label} inverseSurvival(${p})`,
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
    Array.forEach(cases, ([d, lo, hi]) => {
      assert.closeTo(simpson(d.density, lo, hi, 200_000), 1, 2e-5, `${d._tag} integrates to one`);
      Array.forEach([1e-8, 0.01, 0.3, 0.5, 0.8, 0.999], (p) =>
        assert.closeTo(
          d.cdf(d.quantile(p)),
          p,
          1e-10 * Math.max(1, p),
          `${d._tag} cdf(quantile(${p}))`,
        ),
      );
    });
    const counts = [
      Distribution.geometric(0.3),
      Distribution.betaBinomial(25, 0.7, 1.4),
      Distribution.zeroInflated(Distribution.negativeBinomial(3, 0.4), 0.2),
      Distribution.hurdle(Distribution.poisson(0.4), 0.5),
    ];
    Array.forEach(counts, (d) => {
      const ks = Array.range(0, 300);
      assert.closeTo(
        Array.reduce(ks, 0, (s, k) => s + d.density(k)),
        1,
        1e-12,
        `${d._tag} sums to one`,
      );
      Array.forEach(ks.slice(0, 30), (k) => {
        const p = d.cdf(k);
        if (p > 0 && p < 1 - 1e-10 && d.density(k) > 0)
          assert.strictEqual(d.quantile(p), k, `${d._tag} quantile(cdf(${k}))`);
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
    Array.forEach(cases, (d, i) => {
      const n = 100_000;
      const { mean, variance } = moments(d.fill(seeded(900 + i), new Float64Array(n)));
      assert.isAtMost(Math.abs(mean - d.mean), 5 * Math.sqrt(d.variance / n), `${d._tag} mean`);
      assert.isAtMost(Math.abs(variance - d.variance), 0.05 * d.variance, `${d._tag} variance`);
    });
    const draws = Distribution.cauchy(2, 1).fill(seeded(5), new Float64Array(20_001));
    const sorted = Array.sort(globalThis.Array.from(draws), Order.Number);
    assert.closeTo(sorted[10_000] ?? Number.NaN, 2, 0.05);
  });

  it("special-case to their neighbours", () => {
    const x = 1.7;
    assert.closeTo(
      Distribution.weibull(1, 2).logDensity(x),
      Distribution.exponential(0.5).logDensity(x),
      1e-15,
    );
    assert.closeTo(
      Distribution.generalisedExtremeValue(0, 1, 2).cdf(x),
      Distribution.gumbel(1, 2).cdf(x),
      1e-15,
    );
    assert.closeTo(
      Distribution.generalisedPareto(0, 0, 2).survival(x),
      Distribution.exponential(0.5).survival(x),
      1e-15,
    );
    assert.closeTo(Distribution.chi(2).cdf(x), -Math.expm1(-(x * x) / 2), 1e-15);
    assert.closeTo(Distribution.cauchy(0, 1).cdf(x), Distribution.studentT(1).cdf(x), 1e-14);
    assert.closeTo(Distribution.skewNormal(0, 1, 0).cdf(x), Distribution.normal().cdf(x), 1e-15);
    assert.closeTo(Distribution.vonMises(0, 0).cdf(1), (1 + Math.PI) / (2 * Math.PI), 1e-15);
    assert.closeTo(
      Distribution.f(4, 7).cdf(x),
      Distribution.betaPrime(2, 3.5, 7 / 4).cdf(x),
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
