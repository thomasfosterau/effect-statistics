import { assert, describe, it } from "@effect/vitest";
import * as Array from "effect/Array";
import * as Record from "effect/Record";
import * as Distribution from "../src/Distribution.ts";
import * as Draws from "../src/Draws.ts";
import * as Smc from "../src/Smc.ts";
import * as StateSpace from "../src/StateSpace.ts";
import { eightSchools, eightSchoolsPosterior } from "./helpers/posteriordb.ts";
import { seeded } from "./helpers/source.ts";

const LN_2PI = Math.log(2 * Math.PI);

const assertClose = (label: string, actual: number, expected: number, tolerance: number) =>
  assert.closeTo(actual, expected, tolerance, `${label}: ${actual} vs ${expected}`);

describe("Smc", { timeout: 60_000 }, () => {
  it("tempered SMC gets a conjugate normal's posterior and evidence", () => {
    // Two independent means with N(0, 10²) priors, ten unit-variance observations of each.
    const source = seeded(1);
    const ys = Array.makeBy(2, (j) =>
      Array.makeBy(10, () => 3 * j - 1 + Distribution.normal(0, 1).sample(source)),
    );
    const prior = Distribution.normal(0, 10);
    const run = Smc.tempered(
      {
        logPrior: (x) => prior.logDensity(x[0] ?? 0) + prior.logDensity(x[1] ?? 0),
        logLikelihood: (x) =>
          Array.reduce(ys, 0, (s, yj, j) =>
            Array.reduce(yj, s, (t, y) => t + Distribution.normal(x[j] ?? 0, 1).logDensity(y)),
          ),
        samplePrior: (source, out) => {
          out[0] = prior.sample(source);
          out[1] = prior.sample(source);
        },
      },
      { parameters: ["a", "b"], source: seeded(2) },
    );
    // y ~ N(0, I + 100·11ᵀ) for each mean: |Σ| = 1 + 100n, Σ⁻¹ = I − 100/(1 + 100n)·11ᵀ.
    const n = 10;
    const logEvidence = Array.reduce(ys, 0, (s, yj) => {
      const sum = Array.reduce(yj, 0, (t, y) => t + y);
      const squares = Array.reduce(yj, 0, (t, y) => t + y * y);
      return (
        s - 0.5 * (n * LN_2PI + Math.log(1 + 100 * n) + squares - (100 * sum * sum) / (1 + 100 * n))
      );
    });
    assertClose("log evidence", run.logEvidence, logEvidence, 0.1);
    const summaries = Draws.summarise(run.draws);
    Array.forEach(ys, (yj, j) => {
      const precision = 1 / 100 + n;
      const mean = Array.reduce(yj, 0, (t, y) => t + y) / precision;
      const sd = 1 / Math.sqrt(precision);
      assertClose(`mean ${j}`, summaries[j]?.mean ?? 0, mean, 0.1 * sd);
      assertClose(`sd ${j}`, summaries[j]?.standardDeviation ?? 0, sd, 0.1 * sd);
    });
    assert.strictEqual(run.temperatures.at(-1), 1);
  });

  it("tempered SMC finds both modes of a bimodal posterior", () => {
    const prior = Distribution.normal(0, 5);
    const mode = Distribution.normal(0, 0.3);
    const run = Smc.tempered(
      {
        logPrior: (x) => prior.logDensity(x[0] ?? 0),
        logLikelihood: (x) => {
          const a = mode.logDensity((x[0] ?? 0) + 3);
          const b = mode.logDensity((x[0] ?? 0) - 3);
          return Math.max(a, b) + Math.log1p(Math.exp(-Math.abs(a - b)));
        },
        samplePrior: (source, out) => {
          out[0] = prior.sample(source);
        },
      },
      { parameters: ["x"], source: seeded(3) },
    );
    const right = Draws.probability(run.draws, (r) => (r[0] ?? 0) > 0);
    assertClose("mass on the right mode", right, 0.5, 0.06);
  });

  it("tempered SMC matches posteriordb's eight schools posterior", () => {
    const { sigma, y } = eightSchools.data;
    const standard = Distribution.normal(0, 1);
    const muPrior = Distribution.normal(0, 5);
    // x: the eight standardised effects, mu, log tau.
    const run = Smc.tempered(
      {
        logPrior: (x) => {
          const logTau = x[9] ?? 0;
          const tau = Math.exp(logTau);
          return (
            Array.reduce(Array.range(0, 7), 0, (s, j) => s + standard.logDensity(x[j] ?? 0)) +
            muPrior.logDensity(x[8] ?? 0) +
            Math.log(2 / (Math.PI * 5)) -
            Math.log1p((tau / 5) ** 2) +
            logTau
          );
        },
        logLikelihood: (x) => {
          const tau = Math.exp(x[9] ?? 0);
          return Array.reduce(
            y,
            0,
            (s, yj, j) =>
              s +
              Distribution.normal((x[8] ?? 0) + tau * (x[j] ?? 0), sigma[j] ?? 1).logDensity(yj),
          );
        },
        samplePrior: (source, out) => {
          Array.forEach(Array.range(0, 7), (j) => {
            out[j] = standard.sample(source);
          });
          out[8] = muPrior.sample(source);
          out[9] = Math.log(5 * Math.abs(Math.tan(Math.PI * (source.nextDouble() - 0.5))));
        },
      },
      {
        parameters: eightSchoolsPosterior.parameters,
        particles: 4000,
        source: seeded(4),
      },
    );
    Array.forEach(Record.toEntries(eightSchools.reference), ([name, expected]) => {
      const f = eightSchoolsPosterior.constrained[name];
      assert.isDefined(f, name);
      if (f === undefined) return;
      const [s] = Draws.summarise(Draws.derive(run.draws, name, f));
      assertClose(`${name} mean`, s?.mean ?? 0, expected.mean, 0.1 * expected.sd);
      assertClose(`${name} sd`, s?.standardDeviation ?? 0, expected.sd, 0.1 * expected.sd);
    });
  });

  it("the particle filter matches the Kalman filter on a linear Gaussian model", () => {
    const source = seeded(5);
    const steps = 40;
    let level = 0;
    const ys = Array.makeBy(steps, (t) => {
      if (t > 0) level += Distribution.normal(0, Math.sqrt(0.5)).sample(source);
      return level + Distribution.normal(0, 1).sample(source);
    });
    const model = StateSpace.localLevel({ levelVariance: 0.5, initialMean: 0, initialVariance: 4 });
    const kalman = StateSpace.filter(
      model,
      steps,
      Array.map(ys, (value, step) => StateSpace.poll(model, { step, value, variance: 1 })),
    );
    const step = Distribution.normal(0, Math.sqrt(0.5));
    const filter = Smc.particleFilter(
      {
        dimension: 1,
        initial: (source, out) => {
          out[0] = Distribution.normal(0, 2).sample(source);
        },
        transition: (from, to, _t, source) => {
          to[0] = (from[0] ?? 0) + step.sample(source);
        },
        logObservation: (state, t) => Distribution.normal(state[0] ?? 0, 1).logDensity(ys[t] ?? 0),
      },
      steps,
      { particles: 5000, source: seeded(6) },
    );
    assertClose("log-likelihood", filter.logLikelihood, kalman.logLikelihood, 0.15);
    const kalmanMean = StateSpace.series(kalman.filtered, 0);
    Array.forEach(Array.range(0, steps - 1), (t) => {
      const sd = kalmanMean.standardDeviation[t] ?? 0;
      assertClose(`mean ${t}`, filter.mean[t] ?? 0, kalmanMean.mean[t] ?? 0, 0.1 * sd);
      assertClose(`variance ${t}`, filter.variance[t] ?? 0, sd * sd, 0.15 * sd * sd);
    });
  });
});
