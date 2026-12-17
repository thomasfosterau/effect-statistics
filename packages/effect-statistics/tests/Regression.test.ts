import { assert, describe, it } from "@effect/vitest";
import * as Array from "effect/Array";
import * as Glm from "../src/Glm.ts";
import * as Linalg from "../src/Linalg.ts";
import * as Nls from "../src/Nls.ts";
import * as Penalised from "../src/Penalised.ts";
import fx from "./fixtures/regression2.json" with { type: "json" };
import { assertSuccess } from "./helpers/result.ts";

const assertClose = (actual: number, expected: number, tolerance: number, label: string) =>
  assert.closeTo(actual, expected, tolerance * Math.max(1, Math.abs(expected)), label);

const assertAll = (
  actual: ArrayLike<number>,
  expected: ReadonlyArray<number>,
  tolerance: number,
  label: string,
) => {
  assert.strictEqual(actual.length, expected.length, `${label} length`);
  Array.forEach(expected, (e, i) =>
    assertClose(actual[i] ?? Number.NaN, e, tolerance, `${label} ${i}`),
  );
};

const design = Linalg.fromRows(Array.map(fx.x1, (x, i) => [1, x, fx.x2[i] ?? 0]));

interface Expected {
  readonly coefficients: ReadonlyArray<number>;
  readonly standardErrors: ReadonlyArray<number>;
  readonly deviance: number;
  readonly nullDeviance: number;
  readonly dispersion: number;
  readonly logLik: number;
  readonly aic: number;
}

const assertFit = (fit: Glm.Fit, expected: Expected, label: string, tolerance = 1e-8) => {
  assertAll(fit.coefficients, expected.coefficients, tolerance, `${label} coefficients`);
  assertAll(fit.standardErrors, expected.standardErrors, tolerance * 10, `${label} se`);
  assertClose(fit.deviance, expected.deviance, tolerance, `${label} deviance`);
  assertClose(fit.nullDeviance, expected.nullDeviance, tolerance, `${label} null deviance`);
  assertClose(fit.dispersion, expected.dispersion, tolerance * 10, `${label} dispersion`);
  assertClose(fit.logLikelihood, expected.logLik, tolerance, `${label} logLik`);
  assertClose(fit.aic, expected.aic, tolerance, `${label} aic`);
};

const tolerance = 1e-14;

describe("more families and links", () => {
  it("gamma, with log and inverse links, matches R", () => {
    assertFit(
      assertSuccess(Glm.fit(design, fx.yg, { family: "gamma", link: "log", tolerance })),
      fx.gamma,
      "gamma log",
    );
    assertFit(
      assertSuccess(Glm.fit(design, fx.yg, { family: "gamma", tolerance })),
      fx.gammaInverse,
      "gamma inverse",
    );
  });

  it("inverse Gaussian matches R", () =>
    assertFit(
      assertSuccess(Glm.fit(design, fx.yig, { family: "inverseGaussian", tolerance })),
      fx.inverseGaussian,
      "inverse Gaussian",
    ));

  it("negative binomial with known θ matches MASS's negative.binomial", () =>
    assertFit(
      assertSuccess(Glm.fit(design, fx.ynb, { family: "negativeBinomial", theta: 2, tolerance })),
      fx.negbinKnown,
      "negative binomial",
    ));

  it("Poisson with a square-root link matches R", () =>
    assertFit(
      assertSuccess(Glm.fit(design, fx.ynb, { family: "poisson", link: "sqrt", tolerance })),
      fx.poissonSqrt,
      "poisson sqrt",
    ));

  it("fitNegativeBinomial estimates θ as glm.nb", () => {
    const fit = assertSuccess(Glm.fitNegativeBinomial(design, fx.ynb, { tolerance }));
    assertClose(fit.theta, fx.negbin.theta, 1e-7, "theta");
    // glm.nb takes θ's standard error at the previous iteration's means.
    assertClose(fit.thetaStandardError, fx.negbin.thetaSe, 1e-4, "theta se");
    assertAll(fit.coefficients, fx.negbin.coefficients, 1e-7, "coefficients");
    assertAll(fit.standardErrors, fx.negbin.standardErrors, 1e-6, "se");
    assertClose(2 * fit.logLikelihood, fx.negbin.twoLogLik, 1e-9, "2 logLik");
    assertClose(fit.aic, fx.negbin.aic, 1e-9, "aic");
  });
});

describe("prediction intervals", () => {
  const newX = Linalg.fromRows(fx.newX);
  const ols = assertSuccess(Glm.fit(design, fx.yl));

  it("match predict.lm, confidence and prediction", () => {
    const confidence = Glm.predictInterval(ols, newX, { level: 0.9 });
    assertAll(confidence.fit, fx.predictPrediction.fit, 1e-10, "fit");
    assertAll(confidence.lower, fx.predictConfidence.lower, 1e-10, "confidence lower");
    assertAll(confidence.upper, fx.predictConfidence.upper, 1e-10, "confidence upper");
    const prediction = Glm.predictInterval(ols, newX, { level: 0.9, interval: "prediction" });
    assertAll(prediction.lower, fx.predictPrediction.lower, 1e-10, "prediction lower");
    assertAll(prediction.upper, fx.predictPrediction.upper, 1e-10, "prediction upper");
  });

  it("give predict.glm's link-scale standard errors", () => {
    const gamma = assertSuccess(
      Glm.fit(design, fx.yg, { family: "gamma", link: "log", tolerance }),
    );
    const p = Glm.predictInterval(gamma, newX);
    assertAll(p.standardError, fx.predictGamma.se, 1e-8, "se");
    assertAll(Array.map(globalThis.Array.from(p.fit), Math.log), fx.predictGamma.fit, 1e-10, "fit");
    Array.forEach(globalThis.Array.from(p.fit), (f, i) => {
      assert.isBelow(p.lower[i] ?? 0, f);
      assert.isAbove(p.upper[i] ?? 0, f);
    });
  });
});

describe("influence", () => {
  const check = (
    fit: Glm.Fit,
    y: ReadonlyArray<number>,
    options: Glm.Options,
    expected: typeof fx.influenceGaussian,
    label: string,
  ) => {
    const result = Glm.influence(fit, design, y, options);
    // R keeps the working weights of IRLS's last step, a step behind the estimates.
    assertAll(result.hat, expected.hat, 1e-7, `${label} hat`);
    assertAll(result.deviance, expected.deviance, 1e-9, `${label} deviance`);
    assertAll(result.pearson, expected.pearson, 1e-9, `${label} pearson`);
    assertAll(result.standardized, expected.rstandard, 1e-7, `${label} rstandard`);
    assertAll(result.studentized, expected.rstudent, 1e-7, `${label} rstudent`);
    assertAll(result.cooksDistance, expected.cooks, 1e-6, `${label} cooks`);
  };

  it("matches R for Gaussian, gamma and Poisson fits", () => {
    check(assertSuccess(Glm.fit(design, fx.yl)), fx.yl, {}, fx.influenceGaussian, "gaussian");
    const gamma = { family: "gamma", link: "log", tolerance } as const;
    check(assertSuccess(Glm.fit(design, fx.yg, gamma)), fx.yg, gamma, fx.influenceGamma, "gamma");
    const poisson = { family: "poisson", tolerance } as const;
    check(
      assertSuccess(Glm.fit(design, fx.ynb, poisson)),
      fx.ynb,
      poisson,
      fx.influencePoisson,
      "poisson",
    );
  });
});

it("generalised least squares matches nlme::gls with a fixed AR(1)", () => {
  const n = fx.x1.length;
  const ar1 = Linalg.fromRows(
    Array.makeBy(n, (i) => Array.makeBy(n, (j) => fx.gls.rho ** Math.abs(i - j))),
  );
  const fit = assertSuccess(Glm.generalisedLeastSquares(design, fx.yl, ar1));
  assertAll(fit.coefficients, fx.gls.coefficients, 1e-9, "coefficients");
  assertAll(fit.standardErrors, fx.gls.standardErrors, 1e-8, "se");
  assertClose(fit.sigma, fx.gls.sigma, 1e-9, "sigma");
});

describe("non-linear least squares", () => {
  it("matches nls on Puromycin's Michaelis–Menten fit", () => {
    const { conc, fit: expected, rate } = fx.puromycin;
    const fit = assertSuccess(
      Nls.fit({
        model: ([vm = 0, k = 0], i) => (vm * (conc[i] ?? 0)) / (k + (conc[i] ?? 0)),
        y: rate,
        start: [200, 0.1],
      }),
    );
    assertAll(fit.coefficients, expected.coefficients, 1e-6, "coefficients");
    assertAll(fit.standardErrors, expected.standardErrors, 1e-5, "se");
    assertClose(fit.sigma, expected.sigma, 1e-8, "sigma");
    assert.strictEqual(fit.residualDf, expected.df);
  });

  it("matches nls on an exponential decay, with an analytic gradient", () => {
    const { fit: expected, t, y } = fx.decay;
    const fit = assertSuccess(
      Nls.fit({
        model: ([a = 0, b = 0, c = 0], i) => a * Math.exp(-b * (t[i] ?? 0)) + c,
        gradient: ([a = 0, b = 0], i, out) => {
          const e = Math.exp(-b * (t[i] ?? 0));
          out[0] = e;
          out[1] = -a * (t[i] ?? 0) * e;
          out[2] = 1;
        },
        y,
        start: [2, 0.2, 0],
      }),
    );
    assertAll(fit.coefficients, expected.coefficients, 1e-6, "coefficients");
    assertAll(fit.standardErrors, expected.standardErrors, 1e-5, "se");
    assertClose(fit.residualSumOfSquares, expected.rss, 1e-9, "rss");
  });
});

describe("penalised regression", () => {
  const n = fx.x1.length;
  const centred = (j: number) => {
    const column = Array.map(fx.x1, (_, i) => Linalg.get(design, i, j));
    const mean = Array.reduce(column, 0, (s, v) => s + v) / n;
    return Array.map(column, (v) => v - mean);
  };

  // The KKT conditions: at the optimum each coefficient's gradient balances its penalty.
  const assertOptimal = (fit: Penalised.Penalised, label: string) => {
    const r = Array.map(fx.yl, (y, i) => {
      const xi = [Linalg.get(design, i, 1), Linalg.get(design, i, 2)];
      return (
        y -
        fit.intercept -
        (fit.coefficients[1] ?? 0) * (xi[0] ?? 0) -
        (fit.coefficients[2] ?? 0) * (xi[1] ?? 0)
      );
    });
    assertClose(
      Array.reduce(r, 0, (s, v) => s + v),
      0,
      1e-9,
      `${label} intercept`,
    );
    Array.forEach([1, 2], (j) => {
      const g = Array.reduce(centred(j), 0, (s, v, i) => s + v * (r[i] ?? 0)) / n;
      const w = fit.coefficients[j] ?? 0;
      const l1 = fit.alpha * fit.l1Ratio;
      const l2 = fit.alpha * (1 - fit.l1Ratio);
      if (w === 0) assert.isAtMost(Math.abs(g), l1 + 1e-9, `${label} ${j} inactive`);
      else assertClose(g, l1 * Math.sign(w) + l2 * w, 1e-8, `${label} ${j} active`);
    });
  };

  it("the lasso and elastic net satisfy the optimality conditions", () =>
    Array.forEach(
      [
        [0.05, 1],
        [0.5, 1],
        [0.3, 0.5],
        [2, 0.2],
      ] as const,
      ([alpha, l1Ratio]) =>
        assertOptimal(
          assertSuccess(Penalised.elasticNet(design, fx.yl, { alpha, l1Ratio })),
          `α ${alpha} ρ ${l1Ratio}`,
        ),
    ));

  it("ridge's closed form agrees with coordinate descent", () => {
    const closed = assertSuccess(Penalised.ridge(design, fx.yl, { alpha: 0.7 }));
    const descent = assertSuccess(Penalised.elasticNet(design, fx.yl, { alpha: 0.7, l1Ratio: 0 }));
    assertAll(
      closed.coefficients,
      globalThis.Array.from(descent.coefficients),
      1e-9,
      "coefficients",
    );
    assertClose(closed.intercept, descent.intercept, 1e-9, "intercept");
  });

  it("the path starts at all zeros and ends near least squares", () => {
    const fits = assertSuccess(Penalised.path(design, fx.yl, { l1Ratio: 1, eps: 1e-6, count: 40 }));
    const first = fits[0];
    assert.deepStrictEqual(globalThis.Array.from(first?.coefficients ?? []), [0, 0, 0]);
    const ols = assertSuccess(Glm.fit(design, fx.yl));
    const last = fits[fits.length - 1];
    assertAll(
      globalThis.Array.from(last?.coefficients ?? []).slice(1),
      ols.coefficients.slice(1),
      1e-4,
      "near OLS",
    );
    Array.forEach(fits, (f, k) => assertOptimal(f, `step ${k}`));
  });

  it("standardising matches fitting scaled columns by hand", () => {
    const scaledFit = assertSuccess(
      Penalised.elasticNet(design, fx.yl, { alpha: 0.2, l1Ratio: 1, standardize: true }),
    );
    const sd = (j: number) => Math.sqrt(Array.reduce(centred(j), 0, (s, v) => s + v * v) / n);
    const scaled = Linalg.fromRows(
      Array.map(fx.x1, (_, i) => [
        1,
        Linalg.get(design, i, 1) / sd(1),
        Linalg.get(design, i, 2) / sd(2),
      ]),
    );
    const byHand = assertSuccess(Penalised.elasticNet(scaled, fx.yl, { alpha: 0.2, l1Ratio: 1 }));
    assertClose(scaledFit.coefficients[1] ?? 0, (byHand.coefficients[1] ?? 0) / sd(1), 1e-9, "x1");
    assertClose(scaledFit.coefficients[2] ?? 0, (byHand.coefficients[2] ?? 0) / sd(2), 1e-9, "x2");
  });
});
