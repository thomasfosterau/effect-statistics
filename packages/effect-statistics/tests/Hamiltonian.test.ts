import { assert, describe, it } from "@effect/vitest";
import * as Array from "effect/Array";
import * as Autodiff from "../src/Autodiff.ts";
import * as Distribution from "../src/Distribution.ts";
import * as Draws from "../src/Draws.ts";
import * as Linalg from "../src/Linalg.ts";
import * as Mcmc from "../src/Mcmc.ts";
import {
  assertMatchesReference,
  at,
  eightSchools,
  eightSchoolsLogDensity,
  eightSchoolsParameters,
  eightSchoolsPosterior,
  halfCauchy,
  kidScore,
  posteriors,
} from "./helpers/posteriordb.ts";
import { seeded } from "./helpers/source.ts";

const stream = (chain: number) => seeded(7_919 * chain + 11);

/** Enough draws for the comparisons, and quick enough for a unit test. */
const short = { chains: 2, warmup: 500, draws: 1000 };

describe("Mcmc Hamiltonian samplers", { timeout: 120_000 }, () => {
  it.each(posteriors)("NUTS matches posteriordb's $name posterior", (posterior) => {
    const run = Mcmc.nuts(
      Autodiff.objective(posterior.logDensity),
      Array.makeBy(posterior.parameters.length, () => 0.1),
      {
        parameters: posterior.parameters,
        metric: posterior.metric ?? "diagonal",
        stream,
        ...short,
      },
    );
    assertMatchesReference(posterior.name, run.draws, posterior);
    // A well-conditioned posterior may still diverge once in a while (Stan
    // sees the odd one on the non-centred eight schools too): allow 0.2%.
    Array.forEach(run.divergences, (divergence) => assert.isAtMost(divergence, 2, "divergences"));
    Array.forEach(run.acceptance, (acceptanceEntry) =>
      assert.isAbove(acceptanceEntry, 0.7, "acceptance"),
    );
  });

  it("flags divergences in the centred eight schools' funnel", () => {
    const { sigma, y: response } = eightSchools.data;
    // theta (8), mu, log tau.
    const centred = Autodiff.objective((tape, vars) => {
      const mu = at(tape, vars, 8);
      const logTau = at(tape, vars, 9);
      const tau = tape.exp(logTau);
      const terms = Array.map(response, (yj, index) => {
        const theta = at(tape, vars, index);
        return tape.add(
          Autodiff.normalLogDensity(tape, theta, mu, tau),
          Autodiff.normalLogDensity(
            tape,
            tape.constant(yj),
            theta,
            tape.constant(sigma[index] ?? 1),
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
    });
    const run = Mcmc.nuts(
      centred,
      Array.makeBy(10, () => 0.1),
      {
        parameters: [...Array.makeBy(8, (innerIndex) => `theta[${innerIndex}]`), "mu", "logTau"],
        stream,
      },
    );
    assert.isAbove(
      Array.reduce(run.divergences, 0, (total, divergence) => total + divergence),
      0,
    );
  });

  it("a dense metric learns a correlated posterior's covariance and shortens trajectories", () => {
    // A normal with standard deviations 1, 10 and 0.1 and correlations 0.95.
    const sd = [1, 10, 0.1];
    const rho = 0.95;
    const covariance = Array.makeBy(3, (row) =>
      Array.makeBy(
        3,
        (innerIndex) => (sd[row] ?? 0) * (sd[innerIndex] ?? 0) * (row === innerIndex ? 1 : rho),
      ),
    );
    const target = Distribution.multivariateNormal([1, -2, 3], Linalg.fromRows(covariance));
    const logDensity: Mcmc.GradientLogDensity = (design, gradient) => {
      // ∇ log p = −Σ⁻¹(x − μ), by finite differences of the reference.
      const step = 1e-6;
      Array.forEach(Array.range(0, 2), (row) => {
        const up = Float64Array.from(design);
        const down = Float64Array.from(design);
        up[row] = (up[row] ?? 0) + step;
        down[row] = (down[row] ?? 0) - step;
        gradient[row] = (target.logDensity(up) - target.logDensity(down)) / (2 * step);
      });
      return target.logDensity(design);
    };
    const options = { parameters: ["a", "b", "c"], stream };
    const dense = Mcmc.nuts(logDensity, [0, 0, 0], { ...options, metric: "dense" });
    const diagonal = Mcmc.nuts(logDensity, [0, 0, 0], options);
    const learnt = dense.inverseMetric[0] ?? new Float64Array(9);
    Array.forEach(Array.range(0, 8), (component) => {
      const expected = covariance[Math.floor(component / 3)]?.[component % 3] ?? 0;
      assert.closeTo(
        learnt[component] ?? 0,
        expected,
        0.25 * Math.abs(expected),
        `Σ[${component}]`,
      );
    });
    const mean = (hamiltonianSampled: Mcmc.HamiltonianSampled) =>
      Array.reduce(hamiltonianSampled.leapfrogs, 0, (total, leapfrog) => total + leapfrog) /
      hamiltonianSampled.leapfrogs.length;
    assert.isBelow(mean(dense), mean(diagonal) / 2);
    Array.forEach([dense, diagonal], (run) =>
      Array.forEach(Draws.summarise(run.draws), (source, index) => {
        const expected = [1, -2, 3][index] ?? 0;
        assert.isAtMost(
          Math.abs(source.mean - expected),
          4 * source.mcseMean,
          `${source.parameter} mean`,
        );
        assert.closeTo(
          source.standardDeviation,
          sd[index] ?? 0,
          0.1 * (sd[index] ?? 0),
          `${source.parameter} sd`,
        );
      }),
    );
  });

  it("static HMC reaches the target acceptance and the right moments", () => {
    const run = Mcmc.hmc(Autodiff.objective(kidScore.logDensity), [0.1, 0.1, 0.1], {
      parameters: kidScore.parameters,
      metric: "dense",
      steps: 6,
      warmup: 500,
      targetAcceptance: 0.8,
      stream,
    });
    assertMatchesReference("kidiq", run.draws, kidScore);
    // Dual averaging's final step size is an average, so the realised rate runs above the target, as in Stan.
    Array.forEach(run.acceptance, (acceptanceEntry) =>
      assert.isTrue(
        acceptanceEntry > 0.75 && acceptanceEntry < 0.98,
        `acceptance ${acceptanceEntry}`,
      ),
    );
  });

  it("Gibbs composes an exact conditional, slice sampling and NUTS by block", () => {
    const { sigma, y: response } = eightSchools.data;
    const joint = Autodiff.objective(eightSchoolsLogDensity);
    const scratch = new Float64Array(10);
    const logDensity = (design: Float64Array) => joint(design, scratch);
    // mu | rest is normal: y_j − τ·tt_j ~ N(mu, σ_j²) with a N(0, 5²) prior.
    const precision = 1 / 25 + Array.reduce(sigma, 0, (total, sj) => total + 1 / (sj * sj));
    const mu = Mcmc.conditionalUpdate((design, source) => {
      const tau = Math.exp(design[9] ?? 0);
      const weighted = Array.reduce(
        response,
        0,
        (total, yj, index) => total + (yj - tau * (design[index] ?? 0)) / (sigma[index] ?? 1) ** 2,
      );
      design[8] = Distribution.normal(weighted / precision, 1 / Math.sqrt(precision)).sample(
        source,
      );
    });
    const run = Mcmc.gibbs(
      [
        { parameters: eightSchoolsParameters.slice(0, 8), update: Mcmc.nutsUpdate(joint) },
        { parameters: ["mu"], update: mu },
        { parameters: ["logTau"], update: Mcmc.sliceUpdate(logDensity) },
      ],
      Array.makeBy(10, () => 0.1),
      { parameters: eightSchoolsParameters, stream, warmup: 500, draws: 2000 },
    );
    assertMatchesReference("eightSchools", run.draws, eightSchoolsPosterior);
  });
});
