import { assert, describe, it } from "@effect/vitest";
import * as Array from "effect/Array";
import * as Predicate from "effect/Predicate";
import * as Draws from "../src/Draws.ts";
import * as Linalg from "../src/Linalg.ts";
import * as Multilevel from "../src/Multilevel.ts";
import fixtures from "./fixtures/multilevel.json" with { type: "json" };
import { assertSuccess } from "./helpers/result.ts";
import { seeded } from "./helpers/source.ts";

/** R's JSON writer unboxes length-one vectors; box them again. */
const list = (variance: number | ReadonlyArray<number>): ReadonlyArray<number> =>
  Predicate.isNumber(variance) ? [variance] : variance;

const rowsOf = (
  variance: ReadonlyArray<number | ReadonlyArray<number>>,
): ReadonlyArray<ReadonlyArray<number>> => Array.map(variance, list);

const assertRelative = (
  actual: ReadonlyArray<number>,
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

interface Expected {
  readonly coefficients: ReadonlyArray<number>;
  readonly standardErrors: ReadonlyArray<number>;
  readonly theta: number | ReadonlyArray<number>;
  readonly logLikelihood: number;
  readonly aic: number;
  readonly sds: ReadonlyArray<number | ReadonlyArray<number>>;
  readonly modes: ReadonlyArray<ReadonlyArray<number | ReadonlyArray<number>>>;
}

const assertMatchesLme4 = (fit: Multilevel.Fit, expected: Expected, label: string) => {
  assertRelative(fit.coefficients, expected.coefficients, 1e-5, `${label} coefficients`);
  assertRelative(fit.theta, list(expected.theta), 1e-5, `${label} theta`);
  assertRelative(fit.standardErrors, expected.standardErrors, 1e-3, `${label} standard errors`);
  assertRelative(
    [fit.logLikelihood, fit.aic],
    [expected.logLikelihood, expected.aic],
    1e-8,
    `${label} log-likelihood`,
  );
  Array.forEach(fit.random, (result, index) => {
    assertRelative(
      result.standardDeviations,
      list(expected.sds[index] ?? []),
      1e-4,
      `${label} sd ${index}`,
    );
    assertRelative(
      result.modes.flat(),
      rowsOf(expected.modes[index] ?? []).flat(),
      1e-3,
      `${label} modes ${index}`,
    );
  });
};

describe("Multilevel", () => {
  it("random intercepts on lme4's cbpp data match glmer", () => {
    const { cbpp } = fixtures;
    const fit = assertSuccess(
      Multilevel.fit(
        Linalg.fromRows(cbpp.design),
        cbpp.y,
        [{ name: "herd", levels: list(cbpp.levels[0] ?? []) }],
        { family: "binomial", trials: cbpp.trials },
      ),
    );
    assertMatchesLme4(fit, cbpp, "cbpp");
  });

  it("correlated random slopes match glmer", () => {
    const { slopes } = fixtures;
    const count = slopes.y.length;
    const rows = Linalg.fromRows(Array.makeBy(count, (row) => [1, slopes.x[row] ?? 0]));
    const fit = assertSuccess(
      Multilevel.fit(
        Linalg.fromRows(slopes.design),
        slopes.y,
        [
          {
            name: "g",
            levels: list(slopes.levels[0] ?? []),
            design: rows,
            terms: ["(Intercept)", "x"],
          },
        ],
        { family: "binomial" },
      ),
    );
    assertMatchesLme4(fit, slopes, "slopes");
    assert.strictEqual(fit.random[0]?.correlations.length, 2);
  });

  it("two crossed factors match glmer", () => {
    const { crossed } = fixtures;
    const fit = assertSuccess(
      Multilevel.fit(
        Linalg.fromRows(crossed.design),
        crossed.y,
        [
          { name: "state", levels: list(crossed.levels[0] ?? []) },
          { name: "age", levels: list(crossed.levels[1] ?? []) },
        ],
        { family: "binomial" },
      ),
    );
    assertMatchesLme4(fit, crossed, "crossed");
  });

  const { poisson } = fixtures;
  const poissonDesign = Linalg.fromRows(poisson.design);
  const poissonLevels = list(poisson.levels[0] ?? []);
  const fitPoisson = () =>
    assertSuccess(
      Multilevel.fit(poissonDesign, poisson.y, [{ name: "g", levels: poissonLevels }], {
        family: "poisson",
        offset: poisson.offset,
      }),
    );

  it("Poisson with an offset matches glmer", () =>
    assertMatchesLme4(fitPoisson(), poisson, "poisson"));

  it("predictions reproduce the fit, and draws centre on it", () => {
    const fit = fitPoisson();
    const design = poissonDesign;
    const levels = poissonLevels;
    // Predicting the fitted rows reproduces the fitted means.
    assertRelative(
      globalThis.Array.from(Multilevel.predict(fit, design, [{ levels }], poisson.offset)),
      globalThis.Array.from(fit.fitted),
      1e-10,
      "predict",
    );
    const draws = fit.draws(seeded(4), 4000);
    const [intercept = 0, slope = 0] = fit.coefficients;
    const [, slopeSe = 0] = fit.standardErrors;
    const meanOf = Draws.summarise(draws).map((source) => [
      source.mean,
      source.standardDeviation,
      source.mcseMean,
    ]);
    const [[mean0 = 0, , mcse0 = 1] = [], [, sd1 = 0] = []] = meanOf;
    assert.closeTo(mean0, intercept, 4 * mcse0);
    assert.closeTo(sd1, slopeSe, 0.1 * slopeSe);
    assert.isFinite(slope);
    assert.strictEqual(draws.parameters[2], "g[0]");
  });
});
