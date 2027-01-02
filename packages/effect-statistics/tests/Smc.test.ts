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
    const ys = Array.makeBy(2, (innerIndex) =>
      Array.makeBy(10, () => 3 * innerIndex - 1 + Distribution.normal(0, 1).sample(source)),
    );
    const prior = Distribution.normal(0, 10);
    const run = Smc.tempered(
      {
        logPrior: (position) =>
          prior.logDensity(position[0] ?? 0) + prior.logDensity(position[1] ?? 0),
        logLikelihood: (position) =>
          Array.reduce(ys, 0, (total, yj, index) =>
            Array.reduce(
              yj,
              total,
              (result, response) =>
                result + Distribution.normal(position[index] ?? 0, 1).logDensity(response),
            ),
          ),
        samplePrior: (uniform, out) => {
          out[0] = prior.sample(uniform);
          out[1] = prior.sample(uniform);
        },
      },
      { parameters: ["a", "b"], source: seeded(2) },
    );
    // y ~ N(0, I + 100·11ᵀ) for each mean: |Σ| = 1 + 100n, Σ⁻¹ = I − 100/(1 + 100n)·11ᵀ.
    const count = 10;
    const logEvidence = Array.reduce(ys, 0, (total, yj) => {
      const sum = Array.reduce(yj, 0, (result, response) => result + response);
      const squares = Array.reduce(yj, 0, (result, response) => result + response * response);
      return (
        total -
        0.5 *
          (count * LN_2PI +
            Math.log(1 + 100 * count) +
            squares -
            (100 * sum * sum) / (1 + 100 * count))
      );
    });
    assertClose("log evidence", run.logEvidence, logEvidence, 0.1);
    const summaries = Draws.summarise(run.draws);
    Array.forEach(ys, (yj, index) => {
      const precision = 1 / 100 + count;
      const mean = Array.reduce(yj, 0, (total, response) => total + response) / precision;
      const sd = 1 / Math.sqrt(precision);
      assertClose(`mean ${index}`, summaries[index]?.mean ?? 0, mean, 0.1 * sd);
      assertClose(`sd ${index}`, summaries[index]?.standardDeviation ?? 0, sd, 0.1 * sd);
    });
    assert.strictEqual(run.temperatures.at(-1), 1);
  });

  it("tempered SMC finds both modes of a bimodal posterior", () => {
    const prior = Distribution.normal(0, 5);
    const mode = Distribution.normal(0, 0.3);
    const run = Smc.tempered(
      {
        logPrior: (position) => prior.logDensity(position[0] ?? 0),
        logLikelihood: (position) => {
          const firstLogDensityValue = mode.logDensity((position[0] ?? 0) + 3);
          const secondLogDensityValue = mode.logDensity((position[0] ?? 0) - 3);
          return (
            Math.max(firstLogDensityValue, secondLogDensityValue) +
            Math.log1p(Math.exp(-Math.abs(firstLogDensityValue - secondLogDensityValue)))
          );
        },
        samplePrior: (source, out) => {
          out[0] = prior.sample(source);
        },
      },
      { parameters: ["x"], source: seeded(3) },
    );
    const right = Draws.probability(run.draws, (momentum) => (momentum[0] ?? 0) > 0);
    assertClose("mass on the right mode", right, 0.5, 0.06);
  });

  it("tempered SMC matches posteriordb's eight schools posterior", () => {
    const { sigma, y: response } = eightSchools.data;
    const standard = Distribution.normal(0, 1);
    const muPrior = Distribution.normal(0, 5);
    // x: the eight standardised effects, mu, log tau.
    const run = Smc.tempered(
      {
        logPrior: (position) => {
          const logTau = position[9] ?? 0;
          const tau = Math.exp(logTau);
          return (
            Array.reduce(
              Array.range(0, 7),
              0,
              (total, column) => total + standard.logDensity(position[column] ?? 0),
            ) +
            muPrior.logDensity(position[8] ?? 0) +
            Math.log(2 / (Math.PI * 5)) -
            Math.log1p((tau / 5) ** 2) +
            logTau
          );
        },
        logLikelihood: (position) => {
          const tau = Math.exp(position[9] ?? 0);
          return Array.reduce(
            response,
            0,
            (total, yj, index) =>
              total +
              Distribution.normal(
                (position[8] ?? 0) + tau * (position[index] ?? 0),
                sigma[index] ?? 1,
              ).logDensity(yj),
          );
        },
        samplePrior: (source, out) => {
          Array.forEach(Array.range(0, 7), (column) => {
            out[column] = standard.sample(source);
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
      const constrainedEntry = eightSchoolsPosterior.constrained[name];
      assert.isDefined(constrainedEntry, name);
      if (constrainedEntry === undefined) return;
      const [source] = Draws.summarise(Draws.derive(run.draws, name, constrainedEntry));
      assertClose(`${name} mean`, source?.mean ?? 0, expected.mean, 0.1 * expected.sd);
      assertClose(`${name} sd`, source?.standardDeviation ?? 0, expected.sd, 0.1 * expected.sd);
    });
  });

  it("the particle filter matches the Kalman filter on a linear Gaussian model", () => {
    const source = seeded(5);
    const steps = 40;
    let level = 0;
    const ys = Array.makeBy(steps, (index) => {
      if (index > 0) level += Distribution.normal(0, Math.sqrt(0.5)).sample(source);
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
        initial: (uniform, out) => {
          out[0] = Distribution.normal(0, 2).sample(uniform);
        },
        transition: (from, to, _t, uniform) => {
          to[0] = (from[0] ?? 0) + step.sample(uniform);
        },
        logObservation: (state, time) =>
          Distribution.normal(state[0] ?? 0, 1).logDensity(ys[time] ?? 0),
      },
      steps,
      { particles: 5000, source: seeded(6) },
    );
    assertClose("log-likelihood", filter.logLikelihood, kalman.logLikelihood, 0.15);
    const kalmanMean = StateSpace.series(kalman.filtered, 0);
    Array.forEach(Array.range(0, steps - 1), (time) => {
      const sd = kalmanMean.standardDeviation[time] ?? 0;
      assertClose(`mean ${time}`, filter.mean[time] ?? 0, kalmanMean.mean[time] ?? 0, 0.1 * sd);
      assertClose(`variance ${time}`, filter.variance[time] ?? 0, sd * sd, 0.15 * sd * sd);
    });
  });
});
