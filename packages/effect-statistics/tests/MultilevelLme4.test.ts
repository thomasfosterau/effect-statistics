import { assert, describe, it } from "@effect/vitest";
import * as Array from "effect/Array";
import * as Predicate from "effect/Predicate";
import * as Linalg from "../src/Linalg.ts";
import * as Multilevel from "../src/Multilevel.ts";
import { logGamma } from "../src/Special.ts";
import fixtures from "./fixtures/multilevel-lme4.json" with { type: "json" };
import { assertSuccess } from "./helpers/result.ts";

/** R's JSON writer unboxes length-one vectors; box them again. */
const list = (variance: number | ReadonlyArray<number>): ReadonlyArray<number> =>
  Predicate.isNumber(variance) ? [variance] : variance;

const assertRelative = (
  actual: ReadonlyArray<number>,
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

interface Expected {
  readonly coefficients: number | ReadonlyArray<number>;
  readonly standardErrors: number | ReadonlyArray<number>;
  readonly theta: number | ReadonlyArray<number>;
  readonly sigma: number;
  readonly logLikelihood: number;
  readonly deviance: number;
  readonly sds: ReadonlyArray<number>;
  readonly modes: Readonly<Record<string, ReadonlyArray<ReadonlyArray<number>>>>;
}

const assertMatchesLmer = (
  fit: Multilevel.LinearFit,
  expected: Expected,
  order: ReadonlyArray<string>,
  label: string,
) => {
  assertRelative(fit.coefficients, list(expected.coefficients), 1e-6, `${label} coefficients`);
  assertRelative(fit.theta, list(expected.theta), 1e-4, `${label} theta`);
  assertRelative(
    fit.standardErrors,
    list(expected.standardErrors),
    1e-4,
    `${label} standard errors`,
  );
  assertRelative(
    [fit.sigma, fit.logLikelihood, fit.deviance],
    [expected.sigma, expected.logLikelihood, expected.deviance],
    1e-6,
    `${label} sigma and log-likelihood`,
  );
  assertRelative(
    [...fit.random.flatMap((result) => result.standardDeviations), fit.sigma],
    expected.sds,
    1e-4,
    `${label} standard deviations`,
  );
  Array.forEach(order, (name, index) =>
    assertRelative(
      fit.random[index]?.modes.flat() ?? [],
      (expected.modes[name] ?? []).flat(),
      1e-4,
      `${label} ${name} modes`,
    ),
  );
};

const xlogx = (left: number, right: number) => (left === 0 ? 0 : left * Math.log(right));

/**
 * The saturated model's log-likelihood, which lme4 leaves out of its
 * log-likelihood under adaptive quadrature.
 */
const saturated = {
  binomial: (response: ReadonlyArray<number>, count: ReadonlyArray<number>) =>
    Array.reduce(response, 0, (total, yi, index) => {
      const ni = count[index] ?? 0;
      return (
        total +
        logGamma(ni + 1) -
        logGamma(yi + 1) -
        logGamma(ni - yi + 1) +
        xlogx(yi, yi / ni) +
        xlogx(ni - yi, 1 - yi / ni)
      );
    }),
  poisson: (response: ReadonlyArray<number>) =>
    Array.reduce(response, 0, (total, yi) => total + xlogx(yi, yi) - yi - logGamma(yi + 1)),
};

/** A treatment-coded factor's columns after the intercept. */
const dummies = (levels: ReadonlyArray<number>, count: number) =>
  Array.map(levels, (level) => [
    1,
    ...Array.makeBy(count - 1, (innerIndex) => (level === innerIndex + 1 ? 1 : 0)),
  ]);

describe("Multilevel.fitLinear", () => {
  const { sleepstudy } = fixtures;
  const sleep = (reml: boolean) =>
    assertSuccess(
      Multilevel.fitLinear(
        Linalg.fromRows(Array.map(sleepstudy.days, (day) => [1, day])),
        sleepstudy.reaction,
        [
          {
            name: "Subject",
            levels: sleepstudy.subject,
            design: Linalg.fromRows(Array.map(sleepstudy.days, (day) => [1, day])),
            terms: ["(Intercept)", "Days"],
          },
        ],
        { reml },
      ),
    );

  it("correlated random slopes on sleepstudy match lmer by REML", () => {
    assertMatchesLmer(sleep(true), sleepstudy.reml, ["Subject"], "sleepstudy REML");
  });

  it("and by maximum likelihood", () => {
    const fit = sleep(false);
    assertMatchesLmer(fit, sleepstudy.ml, ["Subject"], "sleepstudy ML");
    assert.isFalse(fit.isReml);
  });

  it("crossed factors on Penicillin match lmer", () => {
    const { penicillin } = fixtures;
    const fit = assertSuccess(
      Multilevel.fitLinear(
        Linalg.fromRows(Array.map(penicillin.diameter, () => [1])),
        penicillin.diameter,
        [
          { name: "plate", levels: penicillin.plate },
          { name: "sample", levels: penicillin.sample },
        ],
      ),
    );
    assertMatchesLmer(fit, penicillin.reml, ["plate", "sample"], "Penicillin");
  });

  it("nested factors on Pastes match lmer", () => {
    const { pastes } = fixtures;
    const fit = assertSuccess(
      Multilevel.fitLinear(
        Linalg.fromRows(Array.map(pastes.strength, () => [1])),
        pastes.strength,
        [
          { name: "cask:batch", levels: pastes.cask },
          { name: "batch", levels: pastes.batch },
        ],
      ),
    );
    // lme4 sorts "cask:batch" by cask letter, then batch; ours is batch-major.
    const lme4 = pastes.reml.modes["cask:batch"];
    const expected = {
      ...pastes.reml,
      modes: {
        ...pastes.reml.modes,
        "cask:batch": Array.makeBy(
          lme4.length,
          (index) => lme4[(index % 3) * 10 + Math.floor(index / 3)] ?? [],
        ),
      },
    };
    assertMatchesLmer(fit, expected, pastes.order, "Pastes");
  });
});

describe("Multilevel.fit with adaptive quadrature", () => {
  it("matches glmer's nAGQ = 9 on cbpp", () => {
    const { cbppAgq } = fixtures;
    const fit = assertSuccess(
      Multilevel.fit(
        Linalg.fromRows(dummies(cbppAgq.period, 4)),
        cbppAgq.incidence,
        [{ name: "herd", levels: cbppAgq.herd }],
        { family: "binomial", trials: cbppAgq.size, quadraturePoints: 9 },
      ),
    );
    assertRelative(fit.coefficients, cbppAgq.fit.coefficients, 1e-4, "coefficients");
    assertRelative(fit.theta, [cbppAgq.fit.theta], 1e-4, "theta");
    assertRelative(
      [fit.logLikelihood],
      [cbppAgq.fit.logLikelihood + saturated.binomial(cbppAgq.incidence, cbppAgq.size)],
      1e-7,
      "log-likelihood",
    );
  });

  it("matches glmer's nAGQ = 5 on grouseticks", () => {
    const { ticks } = fixtures;
    const fit = assertSuccess(
      Multilevel.fit(
        Linalg.fromRows(dummies(ticks.year, 3)),
        ticks.ticks,
        [{ name: "brood", levels: ticks.brood }],
        { family: "poisson", quadraturePoints: 5 },
      ),
    );
    assertRelative(fit.coefficients, ticks.fit.coefficients, 1e-4, "coefficients");
    assertRelative(fit.theta, [ticks.fit.theta], 1e-4, "theta");
    assertRelative(
      [fit.logLikelihood],
      [ticks.fit.logLikelihood + saturated.poisson(ticks.ticks)],
      1e-7,
      "log-likelihood",
    );
  });

  it("refuses more than one grouping factor", () => {
    const { penicillin } = fixtures;
    assert.throws(() =>
      Multilevel.fit(
        Linalg.fromRows(Array.map(penicillin.diameter, () => [1])),
        penicillin.diameter,
        [
          { name: "plate", levels: penicillin.plate },
          { name: "sample", levels: penicillin.sample },
        ],
        { family: "poisson", quadraturePoints: 3 },
      ),
    );
  });
});
