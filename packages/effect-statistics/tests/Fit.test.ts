import { assert, describe, it } from "@effect/vitest";
import * as Array from "effect/Array";
import * as Option from "effect/Option";
import * as Record from "effect/Record";
import * as Result from "effect/Result";
import * as Distribution from "../src/Distribution.ts";
import * as Fit from "../src/Fit.ts";
import fixtures from "./fixtures/describe.json" with { type: "json" };
import { assertSuccess } from "./helpers/result.ts";

const close = (actual: number, expected: number, tolerance: number, label: string) =>
  Number.isFinite(expected)
    ? assert.closeTo(actual, expected, tolerance * Math.max(1, Math.abs(expected)), label)
    : assert.isNaN(actual, label);

type Builder = (args: ReadonlyArray<number>) => Distribution.Univariate;

const families = {
  normal: ([m = 0, s = 1]) => Distribution.normal(m, s),
  lognormal: ([m = 0, s = 1]) => Distribution.lognormal(m, s),
  uniform: ([a = 0, b = 1]) => Distribution.uniform(a, b),
  exponential: ([r = 1]) => Distribution.exponential(r),
  gamma: ([k = 1, s = 1]) => Distribution.gamma(k, s),
  gammaSmall: ([k = 1, s = 1]) => Distribution.gamma(k, s),
  beta: ([a = 1, b = 1]) => Distribution.beta(a, b),
  studentT: ([df = 1, l = 0, s = 1]) => Distribution.studentT(df, l, s),
  pareto: ([a = 1, s = 1]) => Distribution.pareto(a, s),
  binomial: ([n = 1, p = 0.5]) => Distribution.binomial(n, p),
  poisson: ([l = 1]) => Distribution.poisson(l),
  negativeBinomial: ([r = 1, p = 0.5]) => Distribution.negativeBinomial(r, p),
  hypergeometric: ([n = 1, k = 1, d = 1]) => Distribution.hypergeometric(n, k, d),
} satisfies Record<string, Builder>;

type Shape = Record<"mean" | "variance" | "skewness" | "kurtosis" | "entropy", number>;

const assertShape = (
  d: Distribution.Univariate,
  expected: Shape,
  tolerance: number,
  label: string,
) =>
  Array.forEach(["mean", "variance", "skewness", "kurtosis", "entropy"] as const, (key) =>
    close(d[key], expected[key], tolerance, `${label} ${key}`),
  );

describe("Distribution descriptors", () => {
  it("moments, entropy and median match SciPy for every family", () =>
    Array.forEach(Record.toEntries(fixtures.describe), ([name, expected]) => {
      const d = Option.match(Record.get(families, name), {
        onNone: () => assert.fail(`no family ${name}`),
        onSome: (build) => build(expected.args),
      });
      assertShape(d, expected, 1e-10, name);
      close(d.median, expected.median, 1e-10, `${name} median`);
    }));

  it("modes sit where the density peaks", () => {
    assert.strictEqual(Distribution.gamma(3, 2).mode, 4);
    assert.closeTo(Distribution.beta(2.5, 4).mode, 1.5 / 4.5, 1e-15);
    assert.isNaN(Distribution.beta(0.5, 0.5).mode);
    assert.strictEqual(Distribution.poisson(6.5).mode, 6);
    assert.strictEqual(Distribution.binomial(40, 0.3).mode, 12);
    assert.strictEqual(Distribution.hypergeometric(50, 20, 12).mode, 5);
    // Numerically, for families without a closed form.
    const exp = Distribution.exp(Distribution.normal(0.3, 0.6));
    assert.closeTo(exp.mode, Math.exp(0.3 - 0.36), 1e-7);
  });

  it("truncations and mixtures are described numerically or exactly", () => {
    assertShape(
      Distribution.truncated(Distribution.normal(0.5, 1.5), -1, 4.25),
      fixtures.truncated,
      1e-9,
      "truncated",
    );
    // Moments are exact; the entropy is by quadrature across the gamma's kink at 0.
    const mixture = Distribution.mixture(
      [Distribution.normal(1, 2), Distribution.gamma(3, 2)],
      [0.7, 0.3],
    );
    assertShape(mixture, { ...fixtures.mixture, entropy: mixture.entropy }, 1e-12, "mixture");
    close(mixture.entropy, fixtures.mixture.entropy, 1e-6, "mixture entropy");
  });

  it("transforms match their closed forms", () => {
    const lognormal = Distribution.lognormal(0.3, 0.6);
    const exp = Distribution.exp(Distribution.normal(0.3, 0.6));
    assertShape(exp, { ...lognormal }, 1e-9, "exp(normal)");
    close(exp.median, lognormal.median, 1e-14, "exp median");
    close(exp.cdf(1.7), lognormal.cdf(1.7), 1e-14, "exp cdf");
    close(exp.logDensity(1.7), lognormal.logDensity(1.7), 1e-14, "exp density");

    // a + bX for a gamma, both ways round.
    const g = Distribution.gamma(3.5, 2);
    Array.forEach([2.5, -2.5], (b) => {
      const y = Distribution.affine(g, 1, b);
      close(y.mean, 1 + b * g.mean, 1e-14, "mean");
      close(y.variance, b * b * g.variance, 1e-14, "variance");
      close(y.skewness, Math.sign(b) * g.skewness, 1e-14, "skewness");
      close(y.entropy, g.entropy + Math.log(Math.abs(b)), 1e-14, "entropy");
      close(y.cdf(1 + b * 6), b > 0 ? g.cdf(6) : g.survival(6), 1e-14, "cdf");
      close(
        y.quantile(0.3),
        1 + b * (b > 0 ? g.quantile(0.3) : g.quantile(0.7)),
        1e-12,
        "quantile",
      );
      close(y.logDensity(1 + b * 6), g.logDensity(6) - Math.log(Math.abs(b)), 1e-14, "density");
    });
    // A normal scaled is a normal.
    assertShape(
      Distribution.affine(Distribution.normal(), 2, 3),
      { ...Distribution.normal(2, 3) },
      1e-14,
      "affine normal",
    );

    // A reflected Poisson.
    const p = Distribution.poisson(4);
    const r = Distribution.affine(p, 10, -1);
    close(r.cdf(7), p.survival(2), 1e-15, "reflected cdf");
    close(r.quantile(0.4), 10 - p.inverseSurvival(0.4), 0, "reflected quantile");
    close(r.skewness, -p.skewness, 1e-15, "reflected skewness");
  });

  it("product distributions sum their log densities", () => {
    const a = Distribution.normal(0, 2);
    const b = Distribution.exponential(1.5);
    const joint = Distribution.product([a, b]);
    close(
      joint.logDensity([0.4, 0.7]),
      a.logDensity(0.4) + b.logDensity(0.7),
      1e-15,
      "log density",
    );
    assert.deepStrictEqual(globalThis.Array.from(joint.mean), [0, 1 / 1.5]);
  });
});

describe("Fit", () => {
  const { fits } = fixtures;
  const expectParams = (
    f: Fit.Fitted,
    keys: ReadonlyArray<string>,
    expected: ReadonlyArray<number>,
    tolerance: number,
  ) =>
    Array.forEach(keys, (k, i) =>
      close(f.parameters[k] ?? Number.NaN, expected[i] ?? 0, tolerance, k),
    );

  it("closed-form maximum likelihood matches SciPy", () => {
    const [m = 0, s = 1] = fits.normal.params;
    expectParams(assertSuccess(Fit.normal(fits.normal.data)), ["mean", "sd"], [m, s], 1e-12);
    const [sigma = 1, , scale = 1] = fits.lognormal.params;
    expectParams(
      assertSuccess(Fit.lognormal(fits.lognormal.data)),
      ["mu", "sigma"],
      [Math.log(scale), sigma],
      1e-12,
    );
    expectParams(
      assertSuccess(Fit.exponential(fits.exponential.data)),
      ["rate"],
      [1 / (fits.exponential.params[1] ?? 1)],
      1e-12,
    );
    const [lo = 0, width = 1] = fits.uniform.params;
    expectParams(
      assertSuccess(Fit.uniform(fits.uniform.data)),
      ["lower", "upper"],
      [lo, lo + width],
      1e-12,
    );
    const [shape = 1, , pScale = 1] = fits.pareto.params;
    expectParams(
      assertSuccess(Fit.pareto(fits.pareto.data)),
      ["shape", "scale"],
      [shape, pScale],
      1e-10,
    );
  });

  it("iterative maximum likelihood matches SciPy and R, or beats their likelihood", () => {
    const [k = 1, , theta = 1] = fits.gamma.params;
    expectParams(assertSuccess(Fit.gamma(fits.gamma.data)), ["shape", "scale"], [k, theta], 1e-6);
    const [a = 1, b = 1] = fits.beta.params;
    expectParams(assertSuccess(Fit.beta(fits.beta.data)), ["a", "b"], [a, b], 1e-6);

    const [df = 1, loc = 0, scale = 1] = fits.studentT.params;
    const t = assertSuccess(Fit.studentT(fits.studentT.data));
    expectParams(t, ["df", "location", "scale"], [df, loc, scale], 1e-3);
    const theirs = Array.reduce(
      fits.studentT.data,
      0,
      (s, x) => s + Distribution.studentT(df, loc, scale).logDensity(x),
    );
    assert.isAtLeast(t.logLikelihood, theirs - 1e-8);

    const nb = assertSuccess(Fit.negativeBinomial(fixtures.counts));
    const { loglik, mu, size } = fixtures.negativeBinomial;
    close(nb.parameters["r"] ?? 0, size, 1e-6, "size");
    close(nb.distribution.mean, mu, 1e-7, "mu");
    close(nb.logLikelihood, loglik, 1e-9, "log-likelihood");
  });

  it("the method of moments recovers the sample moments", () => {
    const data = fits.gamma.data;
    const f = assertSuccess(Fit.gammaMoments(data));
    const m = Array.reduce(data, 0, (s, x) => s + x) / data.length;
    close(f.distribution.mean, m, 1e-12, "mean");
    const b = assertSuccess(Fit.betaMoments(fits.beta.data));
    close(
      b.distribution.mean,
      Array.reduce(fits.beta.data, 0, (s, x) => s + x) / fits.beta.data.length,
      1e-12,
      "beta mean",
    );
  });

  it("data outside the family's support is a FitError", () => {
    const failure = (r: Result.Result<Fit.Fitted, unknown>) => {
      assert.isTrue(Result.isFailure(r));
      if (Result.isFailure(r)) assert.instanceOf(r.failure, Fit.FitError);
    };
    failure(Fit.exponential([1, -1]));
    failure(Fit.beta([0.2, 1.4]));
    failure(Fit.poisson([1, 2.5]));
    failure(Fit.negativeBinomial([3, 3, 3, 4]));
    failure(Fit.normal([1]));
  });
});
