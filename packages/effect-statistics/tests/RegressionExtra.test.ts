import { assert, describe, it } from "@effect/vitest";
import * as Array from "effect/Array";
import * as Glm from "../src/Glm.ts";
import * as Kernel from "../src/internal/glm.ts";
import * as Linalg from "../src/Linalg.ts";
import * as Ordinal from "../src/Ordinal.ts";
import * as QuantileRegression from "../src/QuantileRegression.ts";
import fixtures from "./fixtures/regression-extra.json" with { type: "json" };
import { assertSuccess } from "./helpers/result.ts";

const assertNear = (
  actual: ArrayLike<number>,
  expected: ReadonlyArray<number>,
  tolerance: number,
  label: string,
) => {
  assert.strictEqual(actual.length, expected.length, `${label} length`);
  Array.forEach(expected, (exponent, index) =>
    assert.isAtMost(
      Math.abs((actual[index] ?? Number.NaN) - exponent),
      tolerance * Math.max(1, Math.abs(exponent)),
      `${label}[${index}]: ${actual[index]} vs ${exponent}`,
    ),
  );
};

describe("Ordinal.fit", () => {
  const { housing } = fixtures;
  const rows = Linalg.fromRows(housing.x);
  Array.forEach(["logistic", "probit", "cloglog"] as const, (method) =>
    it(`matches polr's ${method} fit on housing`, () => {
      const link = method === "logistic" ? "logit" : method;
      const fit = assertSuccess(Ordinal.fit(rows, housing.y, { link, weights: housing.weights }));
      const expected = housing[method];
      // polr stops at optim's default tolerance, so its estimates are good to about 1e-5 and its deviance is no lower.
      assertNear(fit.coefficients, expected.coefficients, 5e-5, "coefficients");
      assertNear(fit.thresholds, expected.zeta, 5e-5, "thresholds");
      assertNear(fit.standardErrors, expected.standardErrors, 1e-4, "standard errors");
      assertNear([fit.deviance, fit.aic], [expected.deviance, expected.aic], 1e-8, "deviance");
      assert.isAtMost(fit.deviance, expected.deviance + 1e-9);
    }),
  );

  it("gives each row a probability distribution over the categories", () => {
    const fit = assertSuccess(Ordinal.fit(rows, housing.y, { weights: housing.weights }));
    Array.forEach(Linalg.toRows(fit.probabilities), (row) =>
      assert.closeTo(
        Array.reduce(row, 0, (total, variance) => total + variance),
        1,
        1e-12,
      ),
    );
  });
});

describe("Glm Tweedie family", () => {
  const { tweedie } = fixtures;
  const design = Linalg.fromRows(
    Array.makeBy(tweedie.y.length, (row) => [1, tweedie.x1[row] ?? 0, tweedie.x2[row] ?? 0]),
  );

  it("matches glm with statmod's tweedie(1.5, log)", () => {
    const fit = assertSuccess(
      Glm.fit(design, tweedie.y, { family: "tweedie", variancePower: 1.5 }),
    );
    assertNear(fit.coefficients, tweedie.coefficients, 1e-8, "coefficients");
    assertNear(fit.standardErrors, tweedie.standardErrors, 1e-7, "standard errors");
    assertNear(
      [fit.deviance, fit.nullDeviance],
      [tweedie.deviance, tweedie.nullDeviance],
      1e-8,
      "deviance",
    );
    // R's Pearson dispersion uses the working weights from one iteration before convergence.
    assertNear([fit.dispersion], [tweedie.dispersion], 1e-6, "dispersion");
  });

  it("has the compound Poisson–gamma log-likelihood", () => {
    const fit = assertSuccess(
      Glm.fit(design, tweedie.y, { family: "tweedie", variancePower: 1.5 }),
    );
    const atReference = Array.reduce(
      Array.fromIterable(fit.fitted),
      0,
      (sum, mu, index) =>
        sum + Kernel.tweedieLogDensity(tweedie.y[index] ?? 0, mu, tweedie.dispersion, 1.5),
    );
    assertNear([atReference], [tweedie.logLikelihood], 1e-9, "log-likelihood at R's dispersion");
    assertNear([fit.logLikelihood], [tweedie.logLikelihood], 1e-7, "log-likelihood");
  });

  it("sums Dunn and Smyth's series to the direct compound sum", () => {
    Array.forEach(fixtures.tweedieDensity, ({ y: response, mu, phi, logDensity }) =>
      assertNear(
        [Kernel.tweedieLogDensity(response, mu, phi, 1.5)],
        [logDensity],
        1e-11,
        `y = ${response}`,
      ),
    );
  });
});

describe("QuantileRegression.fit", () => {
  const { stackloss, hetero } = fixtures;
  const stack = Linalg.fromRows(Array.map(stackloss.x, (row) => [1, ...row]));

  it("matches the exact LP solution for the stackloss median", () => {
    const fit = assertSuccess(QuantileRegression.fit(stack, stackloss.y, { tau: 0.5 }));
    const expected = fixtures.quantile.stackloss["0.5"];
    assertNear(fit.coefficients, expected.coefficients, 1e-10, "coefficients");
    assertNear([fit.objective], [expected.objective], 1e-10, "objective");
  });

  it("reaches the LP optimum at other quantiles, where the solution may not be unique", () => {
    Array.forEach(["0.25", "0.75"] as const, (tau) => {
      const fit = assertSuccess(QuantileRegression.fit(stack, stackloss.y, { tau: Number(tau) }));
      assertNear(
        [fit.objective],
        [fixtures.quantile.stackloss[tau].objective],
        1e-10,
        `tau ${tau}`,
      );
    });
  });

  it("matches the exact LP solution on heteroskedastic data", () => {
    const rows = Linalg.fromRows(Array.map(hetero.x, (xEntry) => [1, xEntry]));
    Array.forEach(["0.1", "0.5", "0.9"] as const, (tau) => {
      const fit = assertSuccess(QuantileRegression.fit(rows, hetero.y, { tau: Number(tau) }));
      const expected = fixtures.quantile.hetero[tau];
      assertNear(fit.coefficients, expected.coefficients, 1e-9, `tau ${tau} coefficients`);
      assertNear([fit.objective], [expected.objective], 1e-10, `tau ${tau} objective`);
    });
  });

  it("gives the sample quantile for an intercept alone", () => {
    const ones = Linalg.fromRows([[1], [1], [1], [1], [1]]);
    const fit = assertSuccess(QuantileRegression.fit(ones, [3, 1, 4, 1, 5]));
    assertNear(fit.coefficients, [3], 1e-12, "median");
  });
});
