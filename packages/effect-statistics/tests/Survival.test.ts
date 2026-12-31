import { assert, describe, it } from "@effect/vitest";
import * as Array from "effect/Array";
import * as Option from "effect/Option";
import * as Predicate from "effect/Predicate";
import * as Linalg from "../src/Linalg.ts";
import * as Survival from "../src/Survival.ts";
import fixtures from "./fixtures/survival.json" with { type: "json" };
import { assertClose } from "./helpers/close.ts";
import { assertSuccess } from "./helpers/result.ts";

const { lung } = fixtures;

/** R writes `NA` as a string; read it as `NaN`. */
const numbers = (values: ReadonlyArray<number | string>): Array<number> =>
  Array.map(values, (value) => (Predicate.isNumber(value) ? value : Number.NaN));

/** Like `assertClose`, but `NaN` must meet `NaN`. */
const assertCloseOrMissing = (
  actual: ArrayLike<number>,
  expected: ReadonlyArray<number | string>,
  tolerance: number,
  label: string,
) => {
  const wanted = numbers(expected);
  Array.forEach(wanted, (exponent, index) =>
    assert.strictEqual(
      Number.isNaN(actual[index] ?? 0),
      Number.isNaN(exponent),
      `${label}[${index}] missing`,
    ),
  );
  const present = Array.filter(
    Array.makeBy(wanted.length, (row) => row),
    (row) => !Number.isNaN(wanted[row] ?? 0),
  );
  assertClose(
    Array.map(present, (row) => actual[row] ?? Number.NaN),
    Array.map(present, (row) => wanted[row] ?? Number.NaN),
    tolerance,
    label,
  );
};

const design = Linalg.fromRows(
  Array.makeBy(lung.time.length, (row) => [
    lung.age[row] ?? 0,
    lung.sex[row] ?? 0,
    lung.ecog[row] ?? 0,
  ]),
);

describe("Survival.kaplanMeier", () => {
  const km = Survival.kaplanMeier(lung.time, lung.status);

  it("matches survfit on lung", () => {
    const expected = fixtures.km;
    assertClose(km.time, expected.time, 0, "time");
    assertClose(km.atRisk, expected.nRisk, 0, "at risk");
    assertClose(km.events, expected.nEvent, 0, "events");
    assertClose(km.censored, expected.nCensor, 0, "censored");
    assertClose(km.survival, expected.surv, 1e-13, "survival");
    assertClose(km.standardError, expected.stdErr, 1e-12, "standard error");
    assertCloseOrMissing(km.lower, expected.lower, 1e-12, "lower");
    assertCloseOrMissing(km.upper, expected.upper, 1e-12, "upper");
    assertClose(km.cumulativeHazard, expected.cumhaz, 1e-13, "cumulative hazard");
    assertClose(km.cumulativeHazardStandardError, expected.stdChaz, 1e-12, "hazard standard error");
    assert.deepStrictEqual(km.median, Option.some(expected.median));
  });

  it("matches survfit's plain and log-log intervals", () => {
    const plain = Survival.kaplanMeier(lung.time, lung.status, { confidence: "plain" });
    assertCloseOrMissing(plain.lower, fixtures.kmPlain.lower, 1e-12, "plain lower");
    assertCloseOrMissing(plain.upper, fixtures.kmPlain.upper, 1e-12, "plain upper");
    const logLog = Survival.kaplanMeier(lung.time, lung.status, { confidence: "log-log" });
    assertCloseOrMissing(logLog.lower, fixtures.kmLogLog.lower, 1e-12, "log-log lower");
    assertCloseOrMissing(logLog.upper, fixtures.kmLogLog.upper, 1e-12, "log-log upper");
  });

  it("takes the midpoint when the curve sits at one half", () => {
    const km2 = Survival.kaplanMeier([1, 2, 3, 4], [1, 1, 1, 1]);
    assert.deepStrictEqual(km2.median, Option.some(2.5));
    assert.isTrue(Option.isNone(Survival.kaplanMeier([1, 2, 3], [1, 0, 0]).median));
  });
});

describe("Survival.logRank", () => {
  it("matches survdiff by sex", () => {
    const test = assertSuccess(
      Survival.logRank(
        lung.time,
        lung.status,
        Array.map(lung.sex, (sexEntry) => sexEntry - 1),
      ),
    );
    const expected = fixtures.logrank;
    assertClose(test.observed, expected.observed, 0, "observed");
    assertClose(test.expected, expected.expected, 1e-12, "expected");
    assertClose(test.variance.data, expected.variance.flat(), 1e-12, "variance");
    assertClose([test.statistic, test.pValue], [expected.chisq, expected.pValue], 1e-10, "test");
  });

  it("matches survdiff across three groups", () => {
    const keep = Array.filter(
      Array.makeBy(lung.time.length, (row) => row),
      (row) => (lung.ecog[row] ?? 3) < 3,
    );
    const test = assertSuccess(
      Survival.logRank(
        Array.map(keep, (row) => lung.time[row] ?? 0),
        Array.map(keep, (row) => lung.status[row] ?? 0),
        Array.map(keep, (row) => lung.ecog[row] ?? 0),
      ),
    );
    assertClose(test.expected, fixtures.logrank3.expected, 1e-12, "expected");
    assertClose([test.statistic], [fixtures.logrank3.chisq], 1e-10, "statistic");
    assert.strictEqual(test.degreesOfFreedom, 2);
  });

  it("matches survdiff's Peto–Peto weights", () => {
    const test = assertSuccess(
      Survival.logRank(
        lung.time,
        lung.status,
        Array.map(lung.sex, (sexEntry) => sexEntry - 1),
        { rho: 1 },
      ),
    );
    const expected = fixtures.petoPeto;
    assertClose(test.observed, expected.observed, 1e-12, "observed");
    assertClose(test.expected, expected.expected, 1e-12, "expected");
    assertClose([test.statistic], [expected.chisq], 1e-10, "statistic");
  });

  it("handles more rows than a call can take arguments", () => {
    // Two groups taking turns to fail, in runs of ties, so neither does better.
    const count = 200_000;
    const test = assertSuccess(
      Survival.logRank(
        Array.makeBy(count, (row) => Math.floor(row / 4)),
        Array.makeBy(count, () => 1),
        Array.makeBy(count, (row) => row % 2),
      ),
    );
    assertClose(test.observed, [count / 2, count / 2], 0, "observed");
    assertClose(test.expected, [count / 2, count / 2], 1e-9, "expected");
    assert.closeTo(test.pValue, 1, 1e-9);
  });
});

describe("Survival.cox", () => {
  const assertMatchesCoxph = (
    fit: Survival.Cox,
    expected: (typeof fixtures)["coxBreslow"],
    label: string,
  ) => {
    assertClose(fit.coefficients, expected.coefficients, 1e-6, `${label} coefficients`);
    assertClose(fit.standardErrors, expected.standardErrors, 1e-6, `${label} standard errors`);
    assertClose(fit.logLikelihood, expected.logLikelihood, 1e-10, `${label} log-likelihood`);
    assertClose(
      [fit.likelihoodRatio, fit.score],
      [expected.lr, expected.score],
      1e-7,
      `${label} tests`,
    );
    // summary.coxph rounds the Wald statistic to two places.
    assertClose([fit.wald], [expected.wald], 1e-3, `${label} wald`);
  };

  it("matches coxph with Efron ties, and its baseline hazard", () => {
    const fit = assertSuccess(Survival.cox(design, lung.time, lung.status));
    assertMatchesCoxph(fit, fixtures.coxEfron, "Efron");
    const baseline = fit.baseline[0];
    assert.isDefined(baseline);
    assertClose(baseline?.time ?? [], fixtures.coxEfron.baseline.time, 0, "baseline time");
    assertClose(
      baseline?.cumulativeHazard ?? [],
      fixtures.coxEfron.baseline.hazard,
      1e-6,
      "baseline hazard",
    );
  });

  it("matches coxph with Breslow ties", () => {
    const fit = assertSuccess(Survival.cox(design, lung.time, lung.status, { ties: "breslow" }));
    assertMatchesCoxph(fit, fixtures.coxBreslow, "Breslow");
  });

  it("matches coxph with strata", () => {
    const rows = Linalg.fromRows(
      Array.makeBy(lung.time.length, (row) => [lung.age[row] ?? 0, lung.ecog[row] ?? 0]),
    );
    const fit = assertSuccess(
      Survival.cox(rows, lung.time, lung.status, {
        strata: Array.map(lung.sex, (sexEntry) => sexEntry - 1),
      }),
    );
    const expected = fixtures.coxStrata;
    assertClose(fit.coefficients, expected.coefficients, 1e-6, "coefficients");
    assertClose(fit.standardErrors, expected.standardErrors, 1e-6, "standard errors");
    assertClose(fit.logLikelihood, expected.logLikelihood, 1e-10, "log-likelihood");
    assert.strictEqual(fit.baseline.length, 2);
  });
});

describe("Survival.parametric", () => {
  const withIntercept = Linalg.fromRows(
    Array.makeBy(lung.time.length, (row) => [
      1,
      lung.age[row] ?? 0,
      lung.sex[row] ?? 0,
      lung.ecog[row] ?? 0,
    ]),
  );
  Array.forEach(["weibull", "exponential", "lognormal", "loglogistic"] as const, (distribution) =>
    it(`matches survreg's ${distribution}`, () => {
      const fit = assertSuccess(
        Survival.parametric(withIntercept, lung.time, lung.status, { distribution }),
      );
      const expected = fixtures.survreg[distribution];
      assertClose(fit.coefficients, expected.coefficients, 1e-5, "coefficients");
      assertClose([fit.scale], [expected.scale], 1e-5, "scale");
      assertClose([fit.logLikelihood], [expected.logLikelihood], 1e-9, "log-likelihood");
      assertClose(fit.standardErrors, expected.standardErrors, 1e-4, "standard errors");
    }),
  );
});
