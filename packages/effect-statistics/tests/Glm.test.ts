import { assert, describe, it } from "@effect/vitest";
import * as Array from "effect/Array";
import * as Result from "effect/Result";
import * as Schema from "effect/Schema";
import * as Glm from "../src/Glm.ts";
import * as Linalg from "../src/Linalg.ts";
import fixtures from "./fixtures/glm.json" with { type: "json" };
import { assertSuccess } from "./helpers/result.ts";

const design = Linalg.fromRows(fixtures.design);

// The fixtures were fitted with R's `epsilon = 1e-14`; probit and cloglog converge only linearly.
const tolerance = 1e-14;

const assertRelative = (
  actual: ArrayLike<number>,
  expected: ReadonlyArray<number>,
  tolerance: number,
  label: string,
) =>
  Array.forEach(expected, (exponent, index) =>
    assert.isAtMost(
      Math.abs((actual[index] ?? Number.NaN) - exponent),
      tolerance * Math.max(1, Math.abs(exponent)),
      `${label}[${index}]: ${actual[index]} vs ${exponent}`,
    ),
  );

interface Case {
  readonly name: string;
  readonly coefficients: ReadonlyArray<number>;
  readonly standardErrors: ReadonlyArray<number>;
  readonly covariance: ReadonlyArray<ReadonlyArray<number>>;
  readonly deviance: number;
  readonly nullDeviance: number;
  readonly dispersion: number;
  readonly residualDf: number;
  readonly nullDf: number;
  readonly logLikelihood: number;
  readonly aic: number;
  readonly hc0: ReadonlyArray<number>;
  readonly hc1: ReadonlyArray<number>;
  readonly hc3: ReadonlyArray<number>;
}

const assertMatchesR = (fit: Glm.Fit, expected: Case) => {
  const label = expected.name;
  assertRelative(fit.coefficients, expected.coefficients, 1e-8, `${label} coefficients`);
  assertRelative(fit.standardErrors, expected.standardErrors, 1e-7, `${label} standard errors`);
  assertRelative(fit.covariance.flat(), expected.covariance.flat(), 1e-7, `${label} covariance`);
  assertRelative(
    [fit.deviance, fit.nullDeviance, fit.dispersion, fit.logLikelihood, fit.aic],
    [
      expected.deviance,
      expected.nullDeviance,
      expected.dispersion,
      expected.logLikelihood,
      expected.aic,
    ],
    1e-9,
    `${label} deviance, null deviance, dispersion, log-likelihood, AIC`,
  );
  assert.strictEqual(fit.residualDf, expected.residualDf);
  assert.strictEqual(fit.nullDf, expected.nullDf);
  assertRelative(Glm.robustStandardErrors(fit, design, "HC0"), expected.hc0, 1e-7, `${label} HC0`);
  assertRelative(Glm.robustStandardErrors(fit, design, "HC1"), expected.hc1, 1e-7, `${label} HC1`);
  assertRelative(Glm.robustStandardErrors(fit, design, "HC3"), expected.hc3, 1e-7, `${label} HC3`);
};

describe("Glm", () => {
  it("weighted least squares matches R's glm and sandwich", () => {
    const { weights, y: response } = fixtures.wls;
    assertMatchesR(assertSuccess(Glm.fit(design, response, { weights, tolerance })), fixtures.wls);
  });

  it("binomial counts out of trials, with prior weights, match R", () => {
    const { trials, weights, y: response } = fixtures.logitTrials;
    const fit = assertSuccess(
      Glm.fit(design, response, { family: "binomial", trials, weights, tolerance }),
    );
    assertMatchesR(fit, fixtures.logitTrials);
  });

  it("probit and complementary log-log links match R", () => {
    Array.forEach([fixtures.probit, fixtures.cloglog] as const, (expected) => {
      const link = expected.link === "probit" ? "probit" : "cloglog";
      assertMatchesR(
        assertSuccess(Glm.fit(design, expected.y, { family: "binomial", link, tolerance })),
        expected,
      );
    });
  });

  it("Poisson with an exposure offset matches R", () => {
    const { offset, y: response } = fixtures.poisson;
    const fit = assertSuccess(Glm.fit(design, response, { family: "poisson", offset, tolerance }));
    assertMatchesR(fit, fixtures.poisson);
    // Predicting with the same offset reproduces the fitted means.
    assertRelative(
      Glm.predict(fit, design, offset),
      globalThis.Array.from(fit.fitted),
      1e-12,
      "predict",
    );
  });

  it("the summary round-trips through its schema", () => {
    const fit = assertSuccess(Glm.fit(design, fixtures.probit.y, { family: "binomial" }));
    const encoded = Schema.encodeSync(Glm.Summary)(fit);
    assert.deepStrictEqual(Schema.decodeSync(Glm.Summary)(structuredClone(encoded)), encoded);
    assert.notProperty(encoded, "fitted");
  });

  it("separation is a typed error, quasi-complete included", () => {
    const rows = Linalg.fromRows(Array.map([1, 2, 3, 4, 5, 6], (variance) => [1, variance]));
    const complete = Glm.fit(rows, [0, 0, 0, 1, 1, 1], { family: "binomial" });
    assert.isTrue(Result.isFailure(complete));
    if (Result.isFailure(complete)) assert.strictEqual(complete.failure._tag, "SeparationError");
    // Ties at the boundary: x = 3 has both outcomes.
    const xq = Linalg.fromRows(Array.map([1, 2, 3, 3, 4, 5], (variance) => [1, variance]));
    const quasi = Glm.fit(xq, [0, 0, 0, 1, 1, 1], { family: "binomial" });
    assert.isTrue(Result.isFailure(quasi));
    // A Poisson group with only zero counts.
    const xp = Linalg.fromRows([
      [1, 0],
      [1, 0],
      [1, 1],
      [1, 1],
    ]);
    assert.isTrue(Result.isFailure(Glm.fit(xp, [0, 0, 3, 5], { family: "poisson" })));
    // Overlapping data fits.
    assert.isTrue(Result.isSuccess(Glm.fit(rows, [0, 1, 0, 1, 0, 1], { family: "binomial" })));
  });

  it("a rank-deficient design is a singular-matrix failure", () => {
    const rows = Linalg.fromRows([
      [1, 1, 2],
      [1, 2, 4],
      [1, 3, 6],
      [1, 4, 8],
    ]);
    const fit = Glm.fit(rows, [1, 2, 2, 3]);
    assert.isTrue(Result.isFailure(fit));
    if (Result.isFailure(fit)) assert.strictEqual(fit.failure._tag, "SingularMatrixError");
  });

  it("multinomial logit matches R's multinom", () => {
    const fit = assertSuccess(Glm.multinomialLogit(design, fixtures.multinomial.y));
    assertRelative(
      fit.coefficients.flat(),
      fixtures.multinomial.coefficients.flat(),
      1e-6,
      "coefficients",
    );
    assertRelative(
      fit.standardErrors.flat(),
      fixtures.multinomial.standardErrors.flat(),
      1e-5,
      "standard errors",
    );
    assertRelative(
      [fit.deviance, fit.aic],
      [fixtures.multinomial.deviance, fixtures.multinomial.aic],
      1e-9,
      "deviance",
    );
  });
});
