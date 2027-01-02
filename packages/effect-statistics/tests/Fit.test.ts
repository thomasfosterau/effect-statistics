import { assert, describe, it } from "@effect/vitest";
import * as Arbitrary from "effect/Arbitrary";
import * as Array from "effect/Array";
import * as Option from "effect/Option";
import * as Record from "effect/Record";
import * as Result from "effect/Result";
import * as Distribution from "../src/Distribution.ts";
import * as Fit from "../src/Fit.ts";
import fixtures from "./fixtures/describe.json" with { type: "json" };
import { extremeSample, integer, literal, logBetween, oneOf } from "./helpers/arbitraries.ts";
import { assertSuccess } from "./helpers/result.ts";

const close = (actual: number, expected: number, tolerance: number, label: string) =>
  Number.isFinite(expected)
    ? assert.closeTo(actual, expected, tolerance * Math.max(1, Math.abs(expected)), label)
    : assert.isNaN(actual, label);

type Builder = (args: ReadonlyArray<number>) => Distribution.Univariate;

const families = {
  normal: ([mean = 0, spread = 1]) => Distribution.normal(mean, spread),
  lognormal: ([mean = 0, spread = 1]) => Distribution.lognormal(mean, spread),
  uniform: ([first = 0, second = 1]) => Distribution.uniform(first, second),
  exponential: ([correlation = 1]) => Distribution.exponential(correlation),
  gamma: ([key = 1, spread = 1]) => Distribution.gamma(key, spread),
  gammaSmall: ([key = 1, spread = 1]) => Distribution.gamma(key, spread),
  beta: ([first = 1, second = 1]) => Distribution.beta(first, second),
  studentT: ([df = 1, level = 0, spread = 1]) => Distribution.studentT(df, level, spread),
  pareto: ([amount = 1, spread = 1]) => Distribution.pareto(amount, spread),
  binomial: ([count = 1, probability = 0.5]) => Distribution.binomial(count, probability),
  poisson: ([level = 1]) => Distribution.poisson(level),
  negativeBinomial: ([correlation = 1, probability = 0.5]) =>
    Distribution.negativeBinomial(correlation, probability),
  hypergeometric: ([count = 1, component = 1, dimensions = 1]) =>
    Distribution.hypergeometric(count, component, dimensions),
} satisfies Record<string, Builder>;

type Shape = Record<"mean" | "variance" | "skewness" | "kurtosis" | "entropy", number>;

const assertShape = (
  univariate: Distribution.Univariate,
  expected: Shape,
  tolerance: number,
  label: string,
) =>
  Array.forEach(["mean", "variance", "skewness", "kurtosis", "entropy"] as const, (key) =>
    close(univariate[key], expected[key], tolerance, `${label} ${key}`),
  );

describe("Distribution descriptors", () => {
  it("moments, entropy and median match SciPy for every family", () =>
    Array.forEach(Record.toEntries(fixtures.describe), ([name, expected]) => {
      const match = Option.match(Record.get(families, name), {
        onNone: () => assert.fail(`no family ${name}`),
        onSome: (build) => build(expected.args),
      });
      assertShape(match, expected, 1e-10, name);
      close(match.median, expected.median, 1e-10, `${name} median`);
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
    const firstUnivariate = Distribution.gamma(3.5, 2);
    Array.forEach([2.5, -2.5], (bound) => {
      const univariate = Distribution.affine(firstUnivariate, 1, bound);
      close(univariate.mean, 1 + bound * firstUnivariate.mean, 1e-14, "mean");
      close(univariate.variance, bound * bound * firstUnivariate.variance, 1e-14, "variance");
      close(univariate.skewness, Math.sign(bound) * firstUnivariate.skewness, 1e-14, "skewness");
      close(
        univariate.entropy,
        firstUnivariate.entropy + Math.log(Math.abs(bound)),
        1e-14,
        "entropy",
      );
      close(
        univariate.cdf(1 + bound * 6),
        bound > 0 ? firstUnivariate.cdf(6) : firstUnivariate.survival(6),
        1e-14,
        "cdf",
      );
      close(
        univariate.quantile(0.3),
        1 + bound * (bound > 0 ? firstUnivariate.quantile(0.3) : firstUnivariate.quantile(0.7)),
        1e-12,
        "quantile",
      );
      close(
        univariate.logDensity(1 + bound * 6),
        firstUnivariate.logDensity(6) - Math.log(Math.abs(bound)),
        1e-14,
        "density",
      );
    });
    // A normal scaled is a normal.
    assertShape(
      Distribution.affine(Distribution.normal(), 2, 3),
      { ...Distribution.normal(2, 3) },
      1e-14,
      "affine normal",
    );

    // A reflected Poisson.
    const secondUnivariate = Distribution.poisson(4);
    const thirdUnivariate = Distribution.affine(secondUnivariate, 10, -1);
    close(thirdUnivariate.cdf(7), secondUnivariate.survival(2), 1e-15, "reflected cdf");
    close(
      thirdUnivariate.quantile(0.4),
      10 - secondUnivariate.inverseSurvival(0.4),
      0,
      "reflected quantile",
    );
    close(thirdUnivariate.skewness, -secondUnivariate.skewness, 1e-15, "reflected skewness");
  });

  it("product distributions sum their log densities", () => {
    const firstUnivariate = Distribution.normal(0, 2);
    const secondUnivariate = Distribution.exponential(1.5);
    const joint = Distribution.product([firstUnivariate, secondUnivariate]);
    close(
      joint.logDensity([0.4, 0.7]),
      firstUnivariate.logDensity(0.4) + secondUnivariate.logDensity(0.7),
      1e-15,
      "log density",
    );
    assert.deepStrictEqual(globalThis.Array.from(joint.mean), [0, 1 / 1.5]);
  });
});

describe("Fit", () => {
  const { fits } = fixtures;
  const expectParams = (
    fitted: Fit.Fitted,
    keys: ReadonlyArray<string>,
    expected: ReadonlyArray<number>,
    tolerance: number,
  ) =>
    Array.forEach(keys, (key, index) =>
      close(fitted.parameters[key] ?? Number.NaN, expected[index] ?? 0, tolerance, key),
    );

  it("closed-form maximum likelihood matches SciPy", () => {
    const [mean = 0, spread = 1] = fits.normal.params;
    expectParams(
      assertSuccess(Fit.normal(fits.normal.data)),
      ["mean", "sd"],
      [mean, spread],
      1e-12,
    );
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
    const [key = 1, , theta = 1] = fits.gamma.params;
    expectParams(assertSuccess(Fit.gamma(fits.gamma.data)), ["shape", "scale"], [key, theta], 1e-6);
    const [first = 1, second = 1] = fits.beta.params;
    expectParams(assertSuccess(Fit.beta(fits.beta.data)), ["a", "b"], [first, second], 1e-6);

    const [df = 1, loc = 0, scale = 1] = fits.studentT.params;
    const fitted = assertSuccess(Fit.studentT(fits.studentT.data));
    expectParams(fitted, ["df", "location", "scale"], [df, loc, scale], 1e-3);
    const theirs = Array.reduce(
      fits.studentT.data,
      0,
      (total, datum) => total + Distribution.studentT(df, loc, scale).logDensity(datum),
    );
    assert.isAtLeast(fitted.logLikelihood, theirs - 1e-8);

    const nb = assertSuccess(Fit.negativeBinomial(fixtures.counts));
    const { loglik, mu, size } = fixtures.negativeBinomial;
    close(nb.parameters["r"] ?? 0, size, 1e-6, "size");
    close(nb.distribution.mean, mu, 1e-7, "mu");
    close(nb.logLikelihood, loglik, 1e-9, "log-likelihood");
  });

  it("a Student-t fit without heavy tails is the normal's fit, with a very large df", () =>
    Array.forEach([1, 5, 20], (times) => {
      const data = Array.flatten(Array.replicate([-1, 0, 2, 0], times));
      const fitted = assertSuccess(Fit.studentT(data));
      const normal = assertSuccess(Fit.normal(data));
      assert.strictEqual(fitted.parameters["df"], 1e8);
      close(fitted.parameters["location"] ?? 0, normal.distribution.mean, 1e-6, "location");
      close(fitted.parameters["scale"] ?? 0, normal.parameters["sd"] ?? 0, 1e-6, "scale");
      close(fitted.distribution.cdf(-3), normal.distribution.cdf(-3), 1e-7, "cdf");
    }));

  it.prop(
    "a Student-t fit never throws on finite values, and is as likely as the normal's",
    {
      xs: oneOf([
        extremeSample(3, 30),
        Arbitrary.array(literal([Number.MAX_VALUE, -Number.MAX_VALUE, 1e308, 0]), {
          minLength: 3,
          maxLength: 30,
        }),
        Arbitrary.array(literal([Number.MIN_VALUE, 1e-320, 0]), { minLength: 3, maxLength: 30 }),
      ]),
    },
    ({ xs }) => {
      const result = Fit.studentT(xs);
      if (Result.isFailure(result)) return;
      const spread = Math.max(...xs) - Math.min(...xs);
      assert.isAbove(spread, 0);
      // Outside this range the normal's own variance overflows or underflows.
      if (spread < 1e-100 || spread > 1e100) return;
      const normal = assertSuccess(Fit.normal(xs));
      assert.isAtLeast(result.success.logLikelihood, normal.logLikelihood - 1e-4);
    },
    { arbitrary: { seed: 165, runs: 100 } },
  );

  it("the method of moments recovers the sample moments", () => {
    const data = fits.gamma.data;
    const firstFitted = assertSuccess(Fit.gammaMoments(data));
    const quotient = Array.reduce(data, 0, (total, datum) => total + datum) / data.length;
    close(firstFitted.distribution.mean, quotient, 1e-12, "mean");
    const secondFitted = assertSuccess(Fit.betaMoments(fits.beta.data));
    close(
      secondFitted.distribution.mean,
      Array.reduce(fits.beta.data, 0, (total, datum) => total + datum) / fits.beta.data.length,
      1e-12,
      "beta mean",
    );
  });

  it("data outside the family's support is a FitError", () => {
    const failure = (result: Result.Result<Fit.Fitted, unknown>) => {
      assert.isTrue(Result.isFailure(result));
      if (Result.isFailure(result)) assert.instanceOf(result.failure, Fit.FitError);
    };
    failure(Fit.exponential([1, -1]));
    failure(Fit.beta([0.2, 1.4]));
    failure(Fit.poisson([1, 2.5]));
    failure(Fit.negativeBinomial([3, 3, 3, 4]));
    failure(Fit.normal([1]));
  });

  it.prop(
    "lognormal and exponential fits return a result for any sample in their support",
    {
      value: oneOf([logBetween(1e-300, 1e300), literal([Number.MIN_VALUE, 1, Number.MAX_VALUE])]),
      copies: integer(2, 30),
      other: logBetween(1e-300, 1e300),
    },
    ({ copies, other, value }) => {
      const same = Array.makeBy(copies, () => value);
      const [lognormal, exponential] = [Fit.lognormal(same), Fit.exponential(same)];
      assert.isTrue(Result.isFailure(lognormal));
      if (Result.isFailure(lognormal)) assert.instanceOf(lognormal.failure, Fit.FitError);
      assert.strictEqual(Result.isFailure(exponential), !Number.isFinite(1 / value));
      const mixed = [...same, other];
      // Close values can share a logarithm, so all this asks is that it returns.
      assert.isTrue(Result.isResult(Fit.lognormal(mixed)));
      assert.isTrue(Result.isSuccess(Fit.exponential(mixed)) || Result.isFailure(exponential));
    },
    { arbitrary: { runs: 200, seed: 198 } },
  );

  it("an exponential fit to zeros is a FitError", () => {
    const fit = Fit.exponential([0, 0, 0]);
    assert.isTrue(Result.isFailure(fit));
    if (Result.isFailure(fit)) assert.instanceOf(fit.failure, Fit.FitError);
  });
});
