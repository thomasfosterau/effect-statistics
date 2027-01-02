import { assert, describe, it } from "@effect/vitest";
import * as Array from "effect/Array";
import * as Schema from "effect/Schema";
import * as Linalg from "../src/Linalg.ts";
import * as Mrp from "../src/Mrp.ts";
import * as Multilevel from "../src/Multilevel.ts";
import fixtures from "./fixtures/mrp.json" with { type: "json" };
import { assertSuccess } from "./helpers/result.ts";
import { seeded } from "./helpers/source.ts";

const stream = (chain: number) => seeded(31 * chain + 7);
const { cells, sample } = fixtures;

const base = {
  outcome: { column: "vote" },
  fixed: ["female"],
  random: ["state", "age", "eth"],
  cells: { count: "n", area: "state" },
} as const;

const laplace: Mrp.Config = { ...base, method: { _tag: "laplace", draws: 2000 } };
const mcmc: Mrp.Config = {
  ...base,
  method: { _tag: "mcmc", chains: 4, warmup: 500, draws: 750, priorSd: 2.5, sigmaRate: 1 },
};

/** Every state's mean within `mean` posterior standard deviations of rstanarm's, and its own within `sd`. */
const assertMatches = (run: Mrp.Run, mean: number, sd: number) =>
  Array.forEach(run.estimates, (estimate, index) => {
    const expected = fixtures.bayesSd[index] ?? 0;
    assert.closeTo(
      estimate.mean,
      fixtures.bayesMean[index] ?? 0,
      mean * expected + 0.002,
      `state ${index} mean`,
    );
    assert.closeTo(estimate.standardDeviation, expected, sd * expected, `state ${index} sd`);
    assert.isTrue(estimate.lower < estimate.mean && estimate.mean < estimate.upper);
  });

describe("Mrp", () => {
  it("the Laplace fit's plug-in estimates match lme4's", () => {
    const count = sample.vote.length;
    const design = Linalg.fromRows(Array.makeBy(count, (row) => [1, sample.female[row] ?? 0]));
    const fit = assertSuccess(
      Multilevel.fit(
        design,
        sample.vote,
        Array.map(["state", "age", "eth"] as const, (name) => ({ name, levels: sample[name] })),
        { family: "binomial" },
      ),
    );
    const cellDesign = Linalg.fromRows(Array.map(cells.female, (femaleEntry) => [1, femaleEntry]));
    const predictResult = Multilevel.predict(
      fit,
      cellDesign,
      Array.map(["state", "age", "eth"] as const, (name) => ({ levels: cells[name] })),
    );
    Array.forEach(fixtures.plugin, (expected, index) => {
      const component = Array.filter(
        Array.range(0, cells.n.length - 1),
        (code) => cells.state[code] === index,
      );
      const total = Array.reduce(component, 0, (result, code) => result + (cells.n[code] ?? 0));
      const estimate =
        Array.reduce(
          component,
          0,
          (result, code) => result + (cells.n[code] ?? 0) * (predictResult[code] ?? 0),
        ) / total;
      assert.closeTo(estimate, expected, 1e-5, `state ${index}`);
    });
  });

  it("the MCMC method matches rstanarm's posterior by state", () => {
    const run = assertSuccess(Mrp.run(mcmc, sample, cells, stream));
    assert.strictEqual(run.method, "mcmc");
    assertMatches(run, 0.25, 0.2);
  }, 60_000);

  it("the NUTS method matches rstanarm's posterior as closely, with the same parameters", () => {
    const method = { _tag: "nuts", chains: 4, warmup: 300, draws: 500 } as const;
    const run = assertSuccess(Mrp.run({ ...base, method }, sample, cells, stream));
    assert.strictEqual(run.method, "nuts");
    assertMatches(run, 0.25, 0.2);
    const gibbs = Mrp.run(
      { ...base, method: { _tag: "mcmc", chains: 1, warmup: 1, draws: 1 } },
      sample,
      cells,
      stream,
    );
    assert.deepStrictEqual(
      run.parameterDraws.parameters,
      assertSuccess(gibbs).parameterDraws.parameters,
    );
  }, 60_000);

  // The errors documented on `Mrp.Method`, with a little room.
  it.each([
    { method: { _tag: "advi", draws: 2000 }, mean: 0.2, sd: 0.3 },
    { method: { _tag: "advi", draws: 2000, family: "fullRank" }, mean: 0.45, sd: 0.1 },
    { method: { _tag: "pathfinder", draws: 2000 }, mean: 0.5, sd: 0.45 },
  ] as const)(
    "$method._tag approximates rstanarm's posterior",
    ({ mean, method, sd }) => {
      const run = assertSuccess(Mrp.run({ ...base, method }, sample, cells, stream));
      assert.strictEqual(run.method, method._tag);
      assertMatches(run, mean, sd);
    },
    60_000,
  );

  it("fits balanced data, whose mode is at 0, by Pathfinder", () => {
    const run = Mrp.run(
      {
        ...base,
        outcome: { column: "won", trials: "played" },
        fixed: [],
        random: [],
        method: { _tag: "pathfinder", draws: 1000 },
      },
      { won: [5, 5], played: [10, 10] },
      { state: [0, 1], n: [1, 1] },
      stream,
    );
    assert.closeTo(assertSuccess(run).overall.mean, 0.5, 0.02);
  });

  it("the Laplace method agrees with the full posterior, changing only the config", () => {
    const run = assertSuccess(Mrp.run(laplace, sample, cells, stream));
    assert.strictEqual(run.method, "laplace");
    Array.forEach(run.estimates, (estimate, index) => {
      const sd = fixtures.bayesSd[index] ?? 0;
      assert.closeTo(
        estimate.mean,
        fixtures.bayesMean[index] ?? 0,
        0.5 * sd + 0.005,
        `state ${index} mean`,
      );
    });
    assert.isTrue(run.overall.lower < run.overall.upper);
    // Results are data.
    const encoded = Schema.encodeSync(Mrp.Estimates)(run);
    assert.notProperty(encoded, "areaDraws");
    assert.strictEqual(encoded.estimates.length, fixtures.plugin.length);
  });

  it("configs decode from JSON-shaped data, and missing columns are config errors", () => {
    const decoded = Schema.decodeSync(Mrp.Config)({
      ...base,
      method: { _tag: "mcmc", chains: 2, warmup: 100, draws: 100 },
      raking: [{ column: "age", targets: [1, 1, 1, 1, 1] }],
    });
    assert.strictEqual(decoded.method._tag, "mcmc");
    assert.throws(
      () => Mrp.run({ ...laplace, random: ["region"] }, sample, cells, stream),
      Mrp.ConfigError,
    );
  });

  it("rakes rows of several trials as the respondents they stand for", () => {
    const config: Mrp.Config = {
      outcome: { column: "yes", trials: "asked" },
      fixed: [],
      random: ["state"],
      method: { _tag: "mcmc", chains: 1, warmup: 5, draws: 5 },
      raking: [{ column: "age", targets: [50, 50] }],
      cells: { count: "n", area: "state" },
    };
    // 9 of 10 in one age group and 1 of 2 in the other, each half the population, and a row of nobody.
    const run = assertSuccess(
      Mrp.run(
        config,
        { yes: [9, 1, 0], asked: [10, 2, 0], age: [0, 1, 1], state: [0, 0, 0] },
        { state: [0], n: [100] },
        stream,
      ),
    );
    assert.closeTo(run.estimates[0]?.direct ?? Number.NaN, (0.9 + 0.5) / 2, 1e-9);
  });

  it("raking targets add weighted direct estimates", () => {
    const totals = Array.makeBy(5, (age) =>
      Array.reduce(Array.range(0, cells.n.length - 1), 0, (total, code) =>
        cells.age[code] === age ? total + (cells.n[code] ?? 0) : total,
      ),
    );
    const run = assertSuccess(
      Mrp.run(
        {
          ...laplace,
          method: { _tag: "laplace", draws: 200 },
          raking: [{ column: "age", targets: totals }],
        },
        sample,
        cells,
        stream,
      ),
    );
    Array.forEach(run.estimates, (estimate) => {
      assert.isDefined(estimate.direct);
      assert.isTrue((estimate.direct ?? -1) >= 0 && (estimate.direct ?? 2) <= 1);
    });
  });
});
