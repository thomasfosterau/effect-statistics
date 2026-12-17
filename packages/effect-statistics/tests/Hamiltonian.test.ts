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
    Array.forEach(run.divergences, (d) => assert.isAtMost(d, 2, "divergences"));
    Array.forEach(run.acceptance, (a) => assert.isAbove(a, 0.7, "acceptance"));
  });

  it("flags divergences in the centred eight schools' funnel", () => {
    const { sigma, y } = eightSchools.data;
    // theta (8), mu, log tau.
    const centred = Autodiff.objective((t, x) => {
      const mu = at(t, x, 8);
      const logTau = at(t, x, 9);
      const tau = t.exp(logTau);
      const terms = Array.map(y, (yj, j) => {
        const theta = at(t, x, j);
        return t.add(
          Autodiff.normalLogDensity(t, theta, mu, tau),
          Autodiff.normalLogDensity(t, t.constant(yj), theta, t.constant(sigma[j] ?? 1)),
        );
      });
      return t.add(
        t.sum(terms),
        t.add(
          Autodiff.normalLogDensity(t, mu, t.constant(0), t.constant(5)),
          halfCauchy(t, logTau, 5),
        ),
      );
    });
    const run = Mcmc.nuts(
      centred,
      Array.makeBy(10, () => 0.1),
      {
        parameters: [...Array.makeBy(8, (j) => `theta[${j}]`), "mu", "logTau"],
        stream,
      },
    );
    assert.isAbove(
      Array.reduce(run.divergences, 0, (s, n) => s + n),
      0,
    );
  });

  it("a dense metric learns a correlated posterior's covariance and shortens trajectories", () => {
    // A normal with standard deviations 1, 10 and 0.1 and correlations 0.95.
    const sd = [1, 10, 0.1];
    const rho = 0.95;
    const covariance = Array.makeBy(3, (i) =>
      Array.makeBy(3, (j) => (sd[i] ?? 0) * (sd[j] ?? 0) * (i === j ? 1 : rho)),
    );
    const target = Distribution.multivariateNormal([1, -2, 3], Linalg.fromRows(covariance));
    const logDensity: Mcmc.GradientLogDensity = (x, g) => {
      // ∇ log p = −Σ⁻¹(x − μ), by finite differences of the reference.
      const h = 1e-6;
      Array.forEach(Array.range(0, 2), (i) => {
        const up = Float64Array.from(x);
        const down = Float64Array.from(x);
        up[i] = (up[i] ?? 0) + h;
        down[i] = (down[i] ?? 0) - h;
        g[i] = (target.logDensity(up) - target.logDensity(down)) / (2 * h);
      });
      return target.logDensity(x);
    };
    const options = { parameters: ["a", "b", "c"], stream };
    const dense = Mcmc.nuts(logDensity, [0, 0, 0], { ...options, metric: "dense" });
    const diagonal = Mcmc.nuts(logDensity, [0, 0, 0], options);
    const learnt = dense.inverseMetric[0] ?? new Float64Array(9);
    Array.forEach(Array.range(0, 8), (k) => {
      const expected = covariance[Math.floor(k / 3)]?.[k % 3] ?? 0;
      assert.closeTo(learnt[k] ?? 0, expected, 0.25 * Math.abs(expected), `Σ[${k}]`);
    });
    const mean = (r: Mcmc.HamiltonianSampled) =>
      Array.reduce(r.leapfrogs, 0, (s, n) => s + n) / r.leapfrogs.length;
    assert.isBelow(mean(dense), mean(diagonal) / 2);
    Array.forEach([dense, diagonal], (run) =>
      Array.forEach(Draws.summarise(run.draws), (s, i) => {
        const expected = [1, -2, 3][i] ?? 0;
        assert.isAtMost(Math.abs(s.mean - expected), 4 * s.mcseMean, `${s.parameter} mean`);
        assert.closeTo(s.standardDeviation, sd[i] ?? 0, 0.1 * (sd[i] ?? 0), `${s.parameter} sd`);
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
    Array.forEach(run.acceptance, (a) => assert.isTrue(a > 0.75 && a < 0.98, `acceptance ${a}`));
  });

  it("Gibbs composes an exact conditional, slice sampling and NUTS by block", () => {
    const { sigma, y } = eightSchools.data;
    const joint = Autodiff.objective(eightSchoolsLogDensity);
    const scratch = new Float64Array(10);
    const logDensity = (x: Float64Array) => joint(x, scratch);
    // mu | rest is normal: y_j − τ·tt_j ~ N(mu, σ_j²) with a N(0, 5²) prior.
    const precision = 1 / 25 + Array.reduce(sigma, 0, (s, sj) => s + 1 / (sj * sj));
    const mu = Mcmc.conditionalUpdate((x, source) => {
      const tau = Math.exp(x[9] ?? 0);
      const weighted = Array.reduce(
        y,
        0,
        (s, yj, j) => s + (yj - tau * (x[j] ?? 0)) / (sigma[j] ?? 1) ** 2,
      );
      x[8] = Distribution.normal(weighted / precision, 1 / Math.sqrt(precision)).sample(source);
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
