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
export const at = (t: Autodiff.Tape, x: ReadonlyArray<Autodiff.Var>, i: number) =>
  x[i] ?? t.constant(Number.NaN);

export const halfCauchy = (t: Autodiff.Tape, logScale: Autodiff.Var, scale: number) =>
  t.add(t.neg(t.log1p(t.square(t.scale(t.exp(logScale), 1 / scale)))), logScale);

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

const col = (j: number) => (row: Float64Array) => row[j] ?? Number.NaN;
const exp = (j: number) => (row: Float64Array) => Math.exp(row[j] ?? Number.NaN);

const { arK, dogs, gaussMix, kidiq } = fixtures;

export const { eightSchools } = fixtures;

export const eightSchoolsLogDensity: Recorded = (t, x) => {
  const mu = at(t, x, 8);
  const logTau = at(t, x, 9);
  const tau = t.exp(logTau);
  const terms = Array.map(eightSchools.data.y, (y, j) => {
    const tt = at(t, x, j);
    const theta = t.add(mu, t.mul(tau, tt));
    return t.add(
      t.scale(t.square(tt), -0.5),
      Autodiff.normalLogDensity(
        t,
        t.constant(y),
        theta,
        t.constant(eightSchools.data.sigma[j] ?? 1),
      ),
    );
  });
  return t.add(
    t.sum(terms),
    t.add(Autodiff.normalLogDensity(t, mu, t.constant(0), t.constant(5)), halfCauchy(t, logTau, 5)),
  );
};

type Column = (row: Float64Array) => number;

const eightSchoolsConstrained: Posterior["constrained"] = {
  ...Record.fromEntries(
    Array.makeBy(8, (j): readonly [string, Column] => [
      `theta[${j + 1}]`,
      (row) => (row[8] ?? 0) + Math.exp(row[9] ?? 0) * (row[j] ?? 0),
    ]),
  ),
  mu: col(8),
  tau: exp(9),
};

export const eightSchoolsParameters = [...Array.makeBy(8, (j) => `tt[${j}]`), "mu", "logTau"];

const ark: Posterior = {
  name: "arK",
  metric: "dense",
  parameters: ["alpha", "beta[1]", "beta[2]", "beta[3]", "beta[4]", "beta[5]", "logSigma"],
  logDensity: (t, x) => {
    const { K, y } = arK.data;
    const alpha = at(t, x, 0);
    const logSigma = at(t, x, K + 1);
    const sigma = t.exp(logSigma);
    const betas = Array.makeBy(K, (k) => at(t, x, k + 1));
    const ten = t.constant(10);
    const zero = t.constant(0);
    const priors = t.sum(
      Array.map([alpha, ...betas], (b) => Autodiff.normalLogDensity(t, b, zero, ten)),
    );
    const likelihood = Array.map(y.slice(K), (yt, i) => {
      const lags = Array.map(betas, (_, k) => t.constant(y[i + K - k - 1] ?? 0));
      const mu = t.add(alpha, t.dot(betas, lags));
      return Autodiff.normalLogDensity(t, t.constant(yt), mu, sigma);
    });
    return t.add(t.add(priors, halfCauchy(t, logSigma, 2.5)), t.sum(likelihood));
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
  logDensity: (t, x) => {
    const b0 = at(t, x, 0);
    const b1 = at(t, x, 1);
    const logSigma = at(t, x, 2);
    const sigma = t.exp(logSigma);
    const likelihood = Array.map(kidiq.data.kid_score, (score, i) =>
      Autodiff.normalLogDensity(
        t,
        t.constant(score),
        t.add(b0, t.scale(b1, kidiq.data.mom_iq[i] ?? 0)),
        sigma,
      ),
    );
    return t.add(halfCauchy(t, logSigma, 2.5), t.sum(likelihood));
  },
  constrained: { "beta[1]": col(0), "beta[2]": col(1), sigma: exp(2) },
};

/** Each dog's avoidances and shocks before each trial, from its outcomes. */
const dogHistory = Array.map(dogs.data.y, (outcomes) =>
  Array.map(outcomes, (_, trial) => {
    const before = outcomes.slice(0, trial);
    const shocks = Array.reduce(before, 0, (s, y) => s + y);
    return { avoid: before.length - shocks, shock: shocks };
  }),
);

export const dogsPosterior: Posterior = {
  name: "dogs",
  parameters: ["beta[1]", "beta[2]", "beta[3]"],
  logDensity: (t, x) => {
    const b0 = at(t, x, 0);
    const b1 = at(t, x, 1);
    const b2 = at(t, x, 2);
    const prior = t.sum(
      Array.map(x, (b) => Autodiff.normalLogDensity(t, b, t.constant(0), t.constant(100))),
    );
    const likelihood = dogs.data.y.flatMap((outcomes, dog) =>
      Array.map(outcomes, (y, trial) => {
        const h = dogHistory[dog]?.[trial] ?? { avoid: 0, shock: 0 };
        const eta = t.add(t.add(b0, t.scale(b1, h.avoid)), t.scale(b2, h.shock));
        return Autodiff.bernoulliLogitLogDensity(t, y === 1 ? 1 : 0, eta);
      }),
    );
    return t.add(prior, t.sum(likelihood));
  },
  constrained: { "beta[1]": col(0), "beta[2]": col(1), "beta[3]": col(2) },
};

const mixture: Posterior = {
  name: "gaussMix",
  parameters: ["mu[1]", "logGap", "logSigma[1]", "logSigma[2]", "logitTheta"],
  logDensity: (t, x) => {
    const mu1 = at(t, x, 0);
    const logGap = at(t, x, 1);
    const mu2 = t.add(mu1, t.exp(logGap));
    const logS1 = at(t, x, 2);
    const logS2 = at(t, x, 3);
    const z = at(t, x, 4);
    const s1 = t.exp(logS1);
    const s2 = t.exp(logS2);
    const logTheta = t.neg(t.log1pExp(t.neg(z)));
    const log1mTheta = t.neg(t.log1pExp(z));
    const zero = t.constant(0);
    const two = t.constant(2);
    const priors = t.sum([
      Autodiff.normalLogDensity(t, s1, zero, two),
      Autodiff.normalLogDensity(t, s2, zero, two),
      Autodiff.normalLogDensity(t, mu1, zero, two),
      Autodiff.normalLogDensity(t, mu2, zero, two),
      t.scale(t.add(logTheta, log1mTheta), 4),
      // Jacobians: the gap, both scales and the logit.
      logGap,
      logS1,
      logS2,
      logTheta,
      log1mTheta,
    ]);
    // Each component's log weight less its log scale, and inverse scale, are shared by every point.
    const offset1 = t.sub(logTheta, logS1);
    const offset2 = t.sub(log1mTheta, logS2);
    const inverse1 = t.exp(t.neg(logS1));
    const inverse2 = t.exp(t.neg(logS2));
    const component = (
      c: Autodiff.Var,
      mu: Autodiff.Var,
      inverse: Autodiff.Var,
      offset: Autodiff.Var,
    ) => t.add(offset, t.scale(t.square(t.mul(t.sub(c, mu), inverse)), -0.5));
    const likelihood = Array.map(gaussMix.data.y, (y) => {
      const c = t.constant(y);
      return t.logSumExp([
        component(c, mu1, inverse1, offset1),
        component(c, mu2, inverse2, offset2),
      ]);
    });
    return t.add(priors, t.addConstant(t.sum(likelihood), -gaussMix.data.N * LN_SQRT_2PI));
  },
  constrained: {
    "mu[1]": col(0),
    "mu[2]": (r) => (r[0] ?? 0) + Math.exp(r[1] ?? 0),
    "sigma[1]": exp(2),
    "sigma[2]": exp(3),
    theta: (r) => 1 / (1 + Math.exp(-(r[4] ?? 0))),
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
    const f = posterior.constrained[parameter];
    assert.isDefined(f, parameter);
    if (f !== undefined)
      assertSummary(
        `${name} ${parameter}`,
        Draws.derive(run, parameter, f),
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
  const [s] = Draws.summarise(draws);
  assert.isDefined(s, label);
  if (s === undefined) return;
  const error = Math.hypot(s.mcseMean, expected.sd / Math.sqrt(referenceDraws));
  const detail = `${label}: ${s.mean} ± ${error} vs ${expected.mean}`;
  assert.isAtMost(Math.abs(s.mean - expected.mean), 4 * error, detail);
  assert.closeTo(s.standardDeviation, expected.sd, 0.1 * expected.sd, `${detail} sd`);
  assert.isBelow(s.rhat, 1.01, `${detail} R-hat`);
};
