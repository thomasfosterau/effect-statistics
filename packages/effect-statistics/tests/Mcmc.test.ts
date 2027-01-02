import { assert, describe, it } from "@effect/vitest";
import * as Array from "effect/Array";
import * as Draws from "../src/Draws.ts";
import * as Kernel from "../src/internal/mcmc.ts";
import * as Linalg from "../src/Linalg.ts";
import * as Mcmc from "../src/Mcmc.ts";
import fixtures from "./fixtures/mcmc.json" with { type: "json" };
import { seeded } from "./helpers/source.ts";

const stream = (chain: number) => seeded(9_973 * chain + 5);

/** Within `k` Monte Carlo standard errors of the reference (plus its own small error). */
const assertWithinMcse = (
  draws: Draws.Draws,
  parameter: string,
  expected: number,
  count: number,
  floor = 0,
) => {
  const [source] = Draws.summarise(
    Draws.derive(
      draws,
      parameter,
      (momentum) => momentum[draws.parameters.indexOf(parameter)] ?? 0,
    ),
  );
  const mean = source?.mean ?? Number.NaN;
  const mcse = source?.mcseMean ?? Number.NaN;
  assert.isAtMost(
    Math.abs(mean - expected),
    count * mcse + floor,
    `${parameter}: ${mean} vs ${expected} (mcse ${mcse})`,
  );
};

const assertConverged = (draws: Draws.Draws) =>
  Array.forEach(draws.parameters, (parameter) => {
    assert.isBelow(Draws.rhat(draws, parameter), 1.01, `${parameter} R-hat`);
    assert.isAbove(Draws.essBulk(draws, parameter), 400, `${parameter} bulk ESS`);
  });

const { exact, multilevel, multinomialExact, multinomialMultilevel } = fixtures;
const exactDesign = Linalg.fromRows(Array.map(exact.x, (xEntry) => [1, xEntry]));

describe("Mcmc", () => {
  it("Pólya-Gamma draws have the right mean", () => {
    const source = seeded(1);
    Array.forEach([0, 0.5, 2, 7], (standard) => {
      const count = 20_000;
      const xs = Array.makeBy(count, () => Kernel.polyaGamma(source, 1, standard));
      const mean = Array.reduce(xs, 0, (total, value) => total + value) / count;
      const sd = Math.sqrt(
        Array.reduce(xs, 0, (total, value) => total + (value - mean) ** 2) / (count - 1),
      );
      const expected = standard === 0 ? 0.25 : Math.tanh(standard / 2) / (2 * standard);
      assert.isAtMost(Math.abs(mean - expected), (4 * sd) / Math.sqrt(count), `z = ${standard}`);
    });
    // PG(3, z) is the sum of three PG(1, z).
    const three = Array.makeBy(20_000, () => Kernel.polyaGamma(source, 3, 1));
    assert.closeTo(
      Array.reduce(three, 0, (total, value) => total + value) / 20_000,
      (3 * Math.tanh(0.5)) / 2,
      0.01,
    );
  });

  it("Metropolis, slice and Pólya-Gamma Gibbs recover an exact logistic posterior", () => {
    const logDensity = Mcmc.logisticLogDensity(exactDesign, exact.y);
    const parameters = ["beta[0]", "beta[1]"];
    const runs = [
      Mcmc.metropolis(logDensity, [0, 0], { parameters, stream, draws: 3000 }).draws,
      Mcmc.slice(logDensity, [0, 0], { parameters, stream }).draws,
      Mcmc.logistic(exactDesign, exact.y, { stream }).draws,
    ];
    Array.forEach(runs, (draws) => {
      assertConverged(draws);
      Array.forEach(parameters, (parameter, index) =>
        assertWithinMcse(draws, parameter, exact.mean[index] ?? 0, 4),
      );
      const [s0, s1] = Draws.summarise(draws);
      assert.closeTo(s0?.standardDeviation ?? 0, exact.sd[0] ?? 0, 0.06 * (exact.sd[0] ?? 0));
      assert.closeTo(s1?.standardDeviation ?? 0, exact.sd[1] ?? 0, 0.06 * (exact.sd[1] ?? 0));
    });
  });

  it("Metropolis adapts to an acceptance rate near 0.234 in two dimensions", () => {
    const logDensity = (position: Float64Array) => {
      const acceptance = position[0] ?? 0;
      const second = position[1] ?? 0;
      return -(acceptance * acceptance - 1.8 * acceptance * second + second * second) / (2 * 0.19);
    };
    const run = Mcmc.metropolis(logDensity, [2, -2], {
      parameters: ["a", "b"],
      stream,
      draws: 4000,
    });
    Array.forEach(run.acceptance, (rate) => assert.isTrue(rate > 0.15 && rate < 0.45, `${rate}`));
    assertConverged(run.draws);
  });

  it("Pólya-Gamma Gibbs with random intercepts matches rstanarm's stan_glmer", () => {
    const design = Linalg.fromRows(Array.map(multilevel.x, (xEntry) => [1, xEntry]));
    const run = Mcmc.logistic(design, multilevel.y, {
      stream,
      random: [{ name: "g", levels: multilevel.g, count: 15 }],
      warmup: 500,
      draws: 1500,
    });
    const { draws } = run;
    assertConverged(
      Draws.make(
        draws.chains,
        draws.draws,
        draws.parameters.slice(0, 3),
        Float64Array.from(
          Array.flatMap(Array.range(0, draws.chains * draws.draws - 1), (row) =>
            globalThis.Array.from(
              draws.data.subarray(row * draws.parameters.length, row * draws.parameters.length + 3),
            ),
          ),
        ),
      ),
    );
    // The reference has 20,000 draws; allow for its error and ours.
    assertWithinMcse(draws, "beta[0]", multilevel.beta[0] ?? 0, 4, 0.01);
    assertWithinMcse(draws, "beta[1]", multilevel.beta[1] ?? 0, 4, 0.005);
    assertWithinMcse(draws, "sigma[g]", multilevel.sigma, 4, 0.01);
    Array.forEach(multilevel.effects, (effect, index) =>
      assertWithinMcse(draws, `g[${index}]`, effect, 4, 0.01),
    );
  });

  it("the multinomial logit with two categories is the logistic model, draw for draw", () => {
    const options = {
      stream,
      random: [{ name: "g", levels: multilevel.g, count: 15 }],
      warmup: 20,
      draws: 20,
      chains: 2,
    };
    const design = Linalg.fromRows(Array.map(multilevel.x, (xEntry) => [1, xEntry]));
    const binary = Mcmc.logistic(design, multilevel.y, options);
    const multinomial = Mcmc.multinomialLogit(design, multilevel.y, options);
    assert.deepStrictEqual(multinomial.draws.data, binary.draws.data);
    assert.deepStrictEqual(multinomial.draws.parameters.slice(0, 4), [
      "beta[1,0]",
      "beta[1,1]",
      "sigma[1,g]",
      "g[1,0]",
    ]);
  });

  it("the multinomial logit recovers an exact posterior from weighted categories", () => {
    const { counts, mean, sd, x: covariates } = multinomialExact;
    const design = Linalg.fromRows(
      Array.flatMap(covariates, (value) => Array.makeBy(3, () => [1, value])),
    );
    const { draws } = Mcmc.multinomialLogit(
      design,
      Array.flatMap(covariates, () => [0, 1, 2]),
      { stream, weights: Array.flatten(counts), warmup: 500, draws: 2000 },
    );
    assertConverged(draws);
    Array.forEach(Draws.summarise(draws), (summary, index) => {
      const expected = sd[index] ?? 0;
      assertWithinMcse(draws, summary.parameter, mean[index] ?? 0, 4);
      assert.closeTo(summary.standardDeviation, expected, 0.06 * expected, summary.parameter);
    });
  });

  it("the multinomial logit with random intercepts matches PyMC's NUTS", () => {
    const reference = multinomialMultilevel;
    const { draws } = Mcmc.multinomialLogit(
      Linalg.fromRows(Array.map(reference.x, (value) => [1, value])),
      reference.y,
      {
        stream,
        random: [{ name: "g", levels: reference.g }],
        warmup: 500,
        draws: 2000,
      },
    );
    const expected = [
      ...Array.zip(Array.flatten(reference.beta), Array.flatten(reference.betaSd)),
      ...Array.zip(reference.sigma, reference.sigmaSd),
      ...Array.zip(Array.flatten(reference.effects), Array.flatten(reference.effectsSd)),
    ];
    assert.strictEqual(draws.parameters.length, expected.length);
    Array.forEach(Draws.summarise(draws), (summary, index) => {
      const [mean, sd] = expected[index] ?? [Number.NaN, Number.NaN];
      assert.isBelow(summary.rhat, 1.02, `${summary.parameter} R-hat`);
      // The reference has 20,000 draws, whose own Monte Carlo error is up to 0.014 standard deviations.
      assertWithinMcse(draws, summary.parameter, mean, 4, 4 * 0.014 * sd);
      assert.closeTo(summary.standardDeviation, sd, 0.1 * sd, summary.parameter);
    });
  }, 60_000);

  it("the multinomial logit rejects outcomes and weights it can't count", () => {
    const design = Linalg.fromRows([[1], [1]]);
    Array.forEach([[0, -1], [0, 1.5], [0, 3], [0, Number.NaN], [0]], (responses) =>
      assert.throws(
        () => Mcmc.multinomialLogit(design, responses, { stream, categories: 3 }),
        Draws.DrawsError,
      ),
    );
    Array.forEach([[1, 0.5], [1, -1], [1]], (weights) =>
      assert.throws(
        () => Mcmc.multinomialLogit(design, [0, 1], { stream, weights }),
        Draws.DrawsError,
      ),
    );
  });
});
