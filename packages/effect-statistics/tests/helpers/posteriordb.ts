/**
 * posteriordb's reference posteriors (`fixtures/posteriordb.json`): each
 * model's unconstrained log density on the tape, the map back to the
 * reference parameters, and the comparison with the reference draws.
 */
import { assert } from "@effect/vitest";
import * as Array from "effect/Array";
import * as Record from "effect/Record";
import * as Autodiff from "../../src/Autodiff.ts";
import * as Draws from "../../src/Draws.ts";
import type * as Mcmc from "../../src/Mcmc.ts";
import fixtures from "../fixtures/posteriordb.json" with { type: "json" };

export type Recorded = (t: Autodiff.Tape, x: ReadonlyArray<Autodiff.Var>) => Autodiff.Var;

/** The `i`-th coordinate. */
export const at = (tape: Autodiff.Tape, vars: ReadonlyArray<Autodiff.Var>, row: number) =>
  vars[row] ?? tape.constant(Number.NaN);

export const halfCauchy = (tape: Autodiff.Tape, logScale: Autodiff.Var, scale: number) =>
  tape.add(tape.neg(tape.log1p(tape.square(tape.scale(tape.exp(logScale), 1 / scale)))), logScale);

interface Moments {
  readonly mean: number;
  readonly sd: number;
}

export interface Posterior {
  readonly name: keyof typeof fixtures;
  readonly metric?: Mcmc.Metric;
  readonly parameters: ReadonlyArray<string>;
  readonly logDensity: Recorded;
  /** Each reference parameter from a row of unconstrained draws. */
  readonly constrained: Readonly<Record<string, (row: Float64Array) => number>>;
}

const LN_SQRT_2PI = 0.5 * Math.log(2 * Math.PI);

const col = (column: number) => (row: Float64Array) => row[column] ?? Number.NaN;
const exp = (column: number) => (row: Float64Array) => Math.exp(row[column] ?? Number.NaN);

const { arK, dogs, gaussMix, kidiq } = fixtures;

export const { eightSchools } = fixtures;

export const eightSchoolsLogDensity: Recorded = (tape, vars) => {
  const mu = at(tape, vars, 8);
  const logTau = at(tape, vars, 9);
  const tau = tape.exp(logTau);
  const terms = Array.map(eightSchools.data.y, (yEntry, index) => {
    const tt = at(tape, vars, index);
    const theta = tape.add(mu, tape.mul(tau, tt));
    return tape.add(
      tape.scale(tape.square(tt), -0.5),
      Autodiff.normalLogDensity(
        tape,
        tape.constant(yEntry),
        theta,
        tape.constant(eightSchools.data.sigma[index] ?? 1),
      ),
    );
  });
  return tape.add(
    tape.sum(terms),
    tape.add(
      Autodiff.normalLogDensity(tape, mu, tape.constant(0), tape.constant(5)),
      halfCauchy(tape, logTau, 5),
    ),
  );
};

type Column = (row: Float64Array) => number;

const eightSchoolsConstrained: Posterior["constrained"] = {
  ...Record.fromEntries(
    Array.makeBy(8, (innerIndex): readonly [string, Column] => [
      `theta[${innerIndex + 1}]`,
      (row) => (row[8] ?? 0) + Math.exp(row[9] ?? 0) * (row[innerIndex] ?? 0),
    ]),
  ),
  mu: col(8),
  tau: exp(9),
};

export const eightSchoolsParameters = [
  ...Array.makeBy(8, (innerIndex) => `tt[${innerIndex}]`),
  "mu",
  "logTau",
];

const ark: Posterior = {
  name: "arK",
  metric: "dense",
  parameters: ["alpha", "beta[1]", "beta[2]", "beta[3]", "beta[4]", "beta[5]", "logSigma"],
  logDensity: (tape, vars) => {
    const { K: order, y: response } = arK.data;
    const alpha = at(tape, vars, 0);
    const logSigma = at(tape, vars, order + 1);
    const sigma = tape.exp(logSigma);
    const betas = Array.makeBy(order, (index) => at(tape, vars, index + 1));
    const ten = tape.constant(10);
    const zero = tape.constant(0);
    const priors = tape.sum(
      Array.map([alpha, ...betas], (other) => Autodiff.normalLogDensity(tape, other, zero, ten)),
    );
    const likelihood = Array.map(response.slice(order), (yt, index) => {
      const lags = Array.map(betas, (_, count) =>
        tape.constant(response[index + order - count - 1] ?? 0),
      );
      const mu = tape.add(alpha, tape.dot(betas, lags));
      return Autodiff.normalLogDensity(tape, tape.constant(yt), mu, sigma);
    });
    return tape.add(tape.add(priors, halfCauchy(tape, logSigma, 2.5)), tape.sum(likelihood));
  },
  constrained: {
    alpha: col(0),
    "beta[1]": col(1),
    "beta[2]": col(2),
    "beta[3]": col(3),
    "beta[4]": col(4),
    "beta[5]": col(5),
    sigma: exp(6),
  },
};

export const kidScore: Posterior = {
  name: "kidiq",
  metric: "dense",
  parameters: ["beta[1]", "beta[2]", "logSigma"],
  logDensity: (tape, vars) => {
    const b0 = at(tape, vars, 0);
    const b1 = at(tape, vars, 1);
    const logSigma = at(tape, vars, 2);
    const sigma = tape.exp(logSigma);
    const likelihood = Array.map(kidiq.data.kid_score, (score, index) =>
      Autodiff.normalLogDensity(
        tape,
        tape.constant(score),
        tape.add(b0, tape.scale(b1, kidiq.data.mom_iq[index] ?? 0)),
        sigma,
      ),
    );
    return tape.add(halfCauchy(tape, logSigma, 2.5), tape.sum(likelihood));
  },
  constrained: { "beta[1]": col(0), "beta[2]": col(1), sigma: exp(2) },
};

/** Each dog's avoidances and shocks before each trial, from its outcomes. */
const dogHistory = Array.map(dogs.data.y, (outcomes) =>
  Array.map(outcomes, (_, trial) => {
    const before = outcomes.slice(0, trial);
    const shocks = Array.reduce(before, 0, (total, response) => total + response);
    return { avoid: before.length - shocks, shock: shocks };
  }),
);

export const dogsPosterior: Posterior = {
  name: "dogs",
  parameters: ["beta[1]", "beta[2]", "beta[3]"],
  logDensity: (tape, vars) => {
    const b0 = at(tape, vars, 0);
    const b1 = at(tape, vars, 1);
    const b2 = at(tape, vars, 2);
    const prior = tape.sum(
      Array.map(vars, (other) =>
        Autodiff.normalLogDensity(tape, other, tape.constant(0), tape.constant(100)),
      ),
    );
    const likelihood = dogs.data.y.flatMap((outcomes, dog) =>
      Array.map(outcomes, (outcome, trial) => {
        const handle = dogHistory[dog]?.[trial] ?? { avoid: 0, shock: 0 };
        const eta = tape.add(
          tape.add(b0, tape.scale(b1, handle.avoid)),
          tape.scale(b2, handle.shock),
        );
        return Autodiff.bernoulliLogitLogDensity(tape, outcome === 1 ? 1 : 0, eta);
      }),
    );
    return tape.add(prior, tape.sum(likelihood));
  },
  constrained: { "beta[1]": col(0), "beta[2]": col(1), "beta[3]": col(2) },
};

const mixture: Posterior = {
  name: "gaussMix",
  parameters: ["mu[1]", "logGap", "logSigma[1]", "logSigma[2]", "logitTheta"],
  logDensity: (tape, vars) => {
    const mu1 = at(tape, vars, 0);
    const logGap = at(tape, vars, 1);
    const mu2 = tape.add(mu1, tape.exp(logGap));
    const logS1 = at(tape, vars, 2);
    const logS2 = at(tape, vars, 3);
    const last = at(tape, vars, 4);
    const s1 = tape.exp(logS1);
    const s2 = tape.exp(logS2);
    const logTheta = tape.neg(tape.log1pExp(tape.neg(last)));
    const log1mTheta = tape.neg(tape.log1pExp(last));
    const zero = tape.constant(0);
    const two = tape.constant(2);
    const priors = tape.sum([
      Autodiff.normalLogDensity(tape, s1, zero, two),
      Autodiff.normalLogDensity(tape, s2, zero, two),
      Autodiff.normalLogDensity(tape, mu1, zero, two),
      Autodiff.normalLogDensity(tape, mu2, zero, two),
      tape.scale(tape.add(logTheta, log1mTheta), 4),
      // Jacobians: the gap, both scales and the logit.
      logGap,
      logS1,
      logS2,
      logTheta,
      log1mTheta,
    ]);
    // Each component's log weight less its log scale, and inverse scale, are shared by every point.
    const offset1 = tape.sub(logTheta, logS1);
    const offset2 = tape.sub(log1mTheta, logS2);
    const inverse1 = tape.exp(tape.neg(logS1));
    const inverse2 = tape.exp(tape.neg(logS2));
    const component = (
      current: Autodiff.Var,
      mu: Autodiff.Var,
      inverse: Autodiff.Var,
      offset: Autodiff.Var,
    ) => tape.add(offset, tape.scale(tape.square(tape.mul(tape.sub(current, mu), inverse)), -0.5));
    const likelihood = Array.map(gaussMix.data.y, (yEntry) => {
      const constantResult = tape.constant(yEntry);
      return tape.logSumExp([
        component(constantResult, mu1, inverse1, offset1),
        component(constantResult, mu2, inverse2, offset2),
      ]);
    });
    return tape.add(priors, tape.addConstant(tape.sum(likelihood), -gaussMix.data.N * LN_SQRT_2PI));
  },
  constrained: {
    "mu[1]": col(0),
    "mu[2]": (residuals) => (residuals[0] ?? 0) + Math.exp(residuals[1] ?? 0),
    "sigma[1]": exp(2),
    "sigma[2]": exp(3),
    theta: (residuals) => 1 / (1 + Math.exp(-(residuals[4] ?? 0))),
  },
};

export const eightSchoolsPosterior: Posterior = {
  name: "eightSchools",
  parameters: eightSchoolsParameters,
  logDensity: eightSchoolsLogDensity,
  constrained: eightSchoolsConstrained,
};

export const posteriors: ReadonlyArray<Posterior> = [
  eightSchoolsPosterior,
  ark,
  kidScore,
  dogsPosterior,
  mixture,
];

/**
 * Each reference parameter's mean lies within 4 combined Monte Carlo standard
 * errors of posteriordb's, its standard deviation within 10%, and R-hat is
 * below 1.01.
 */
export const assertMatchesReference = (
  name: keyof typeof fixtures,
  run: Draws.Draws,
  posterior: Posterior,
) => {
  const referenceDraws = fixtures[name].draws;
  const reference: Readonly<Record<string, Moments>> = fixtures[name].reference;
  Array.forEach(Record.toEntries(reference), ([parameter, expected]) => {
    const constrainedEntry = posterior.constrained[parameter];
    assert.isDefined(constrainedEntry, parameter);
    if (constrainedEntry !== undefined)
      assertSummary(
        `${name} ${parameter}`,
        Draws.derive(run, parameter, constrainedEntry),
        expected,
        referenceDraws,
      );
  });
};

const assertSummary = (
  label: string,
  draws: Draws.Draws,
  expected: Moments,
  referenceDraws: number,
) => {
  const [source] = Draws.summarise(draws);
  assert.isDefined(source, label);
  if (source === undefined) return;
  const error = Math.hypot(source.mcseMean, expected.sd / Math.sqrt(referenceDraws));
  const detail = `${label}: ${source.mean} ± ${error} vs ${expected.mean}`;
  assert.isAtMost(Math.abs(source.mean - expected.mean), 4 * error, detail);
  assert.closeTo(source.standardDeviation, expected.sd, 0.1 * expected.sd, `${detail} sd`);
  assert.isBelow(source.rhat, 1.01, `${detail} R-hat`);
};
