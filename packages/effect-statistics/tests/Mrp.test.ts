import { assert, describe, it } from "@effect/vitest";
import * as Array from "effect/Array";
import * as Schema from "effect/Schema";
import * as Draws from "../src/Draws.ts";
import * as Linalg from "../src/Linalg.ts";
import * as Mrp from "../src/Mrp.ts";
import * as Multilevel from "../src/Multilevel.ts";
import fixtures from "./fixtures/mrp.json" with { type: "json" };
import multinomial from "./fixtures/mrp-multinomial.json" with { type: "json" };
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

describe("Mrp.runMultinomial", () => {
  const config: Mrp.MultinomialConfig = {
    outcome: { column: "party" },
    fixed: ["female"],
    random: ["state", "age"],
    method: { _tag: "mcmc", chains: 4, warmup: 500, draws: 1500 },
    cells: { count: "n", area: "state" },
  };
  const quick: Mrp.MultinomialConfig = {
    ...config,
    method: { _tag: "mcmc", chains: 1, warmup: 5, draws: 20 },
  };

  it("matches PyMC's posterior by state and overall", () => {
    const run = assertSuccess(
      Mrp.runMultinomial(config, multinomial.sample, multinomial.cells, stream),
    );
    const check = (
      area: Mrp.AreaShares,
      means: ReadonlyArray<number>,
      sds: ReadonlyArray<number>,
    ) => {
      assert.strictEqual(area.shares.length, 3);
      Array.forEach(area.shares, (share, category) => {
        const sd = sds[category] ?? 0;
        const name = `area ${area.area}, category ${category}`;
        assert.strictEqual(share.category, category);
        assert.closeTo(share.mean, means[category] ?? 0, 0.1 * sd, `${name} mean`);
        assert.closeTo(share.standardDeviation, sd, 0.1 * sd, `${name} sd`);
        assert.isTrue(share.lower < share.mean && share.mean < share.upper, `${name} interval`);
      });
    };
    assert.strictEqual(run.estimates.length, multinomial.mean.length);
    Array.forEach(run.estimates, (area, index) =>
      check(area, multinomial.mean[index] ?? [], multinomial.sd[index] ?? []),
    );
    check(run.overall, multinomial.overallMean, multinomial.overallSd);
  }, 60_000);

  it("gives shares that sum to 1 in every draw of every area, as data", () => {
    const run = assertSuccess(
      Mrp.runMultinomial(quick, multinomial.sample, multinomial.cells, stream),
    );
    const areas = run.estimates.length;
    assert.deepStrictEqual(run.areaDraws.parameters.slice(2, 4), ["area[0,2]", "area[1,0]"]);
    Array.forEach(Array.range(0, areas - 1), (area) =>
      assert.strictEqual(
        Draws.probability(
          run.areaDraws,
          (row) =>
            Math.abs(
              row.subarray(3 * area, 3 * area + 3).reduce((total, share) => total + share, 0) - 1,
            ) < 1e-12,
        ),
        1,
      ),
    );
    const encoded = Schema.encodeSync(Mrp.MultinomialEstimates)(run);
    assert.notProperty(encoded, "areaDraws");
    assert.strictEqual(encoded.estimates.length, areas);
  });

  it("rakes counted rows as the respondents they stand for", () => {
    // Party, age, state and respondents.
    const rows = [
      [0, 0, 0, 3],
      [1, 0, 0, 2],
      [2, 1, 0, 4],
      [0, 1, 1, 5],
      [1, 0, 1, 1],
    ] as const;
    const columns = (of: ReadonlyArray<ReadonlyArray<number>>) => ({
      party: Array.map(of, (row) => row[0] ?? 0),
      age: Array.map(of, (row) => row[1] ?? 0),
      state: Array.map(of, (row) => row[2] ?? 0),
      votes: Array.map(of, (row) => row[3] ?? 0),
    });
    const raked: Mrp.MultinomialConfig = {
      ...quick,
      fixed: [],
      random: ["state"],
      raking: [{ column: "age", targets: [60, 40] }],
    };
    // State 2 is in the population but not in the sample.
    const census = { state: [0, 1, 2], n: [10, 20, 30] };
    const direct = (of: Mrp.MultinomialConfig, sampled: Mrp.Columns) =>
      Array.map(
        assertSuccess(Mrp.runMultinomial(of, sampled, census, stream)).estimates,
        ({ shares }) => Array.map(shares, (share) => share.direct ?? Number.NaN),
      );
    const counted = direct(
      { ...raked, outcome: { column: "party", weights: "votes" } },
      columns(rows),
    );
    const listed = direct(
      raked,
      columns(Array.flatMap(rows, (row) => Array.replicate(row, row[3]))),
    );
    // Raking gives each of the 6 in age 0 a weight of 10, and each of the 9 in age 1 a weight of 40/9.
    const second = [200 / 9, 10, 0].map((weight) => weight / (200 / 9 + 10));
    Array.forEach([0, 1, 2], (category) => {
      assert.closeTo(counted[1]?.[category] ?? -1, second[category] ?? 0, 1e-9);
      assert.closeTo(counted[0]?.[category] ?? -1, listed[0]?.[category] ?? 0, 1e-9);
      assert.isNaN(counted[2]?.[category]);
    });
  });

  it("decodes configs, keeps a category nobody chose, and rejects bad codes", () => {
    const decoded = Schema.decodeSync(Mrp.MultinomialConfig)({
      ...quick,
      outcome: { column: "party", categories: 4 },
    });
    const run = assertSuccess(
      Mrp.runMultinomial(decoded, multinomial.sample, multinomial.cells, stream),
    );
    assert.strictEqual(run.overall.shares.length, 4);
    Array.forEach(
      [
        { ...quick, outcome: { column: "region" } },
        { ...quick, outcome: { column: "party", categories: 2 } },
        { ...quick, outcome: { column: "party", weights: "missing" } },
      ],
      (bad) =>
        assert.throws(
          () => Mrp.runMultinomial(bad, multinomial.sample, multinomial.cells, stream),
          Mrp.ConfigError,
        ),
    );
    const state = Array.map(multinomial.sample.state, (code, row) => (row === 0 ? -1 : code));
    assert.throws(
      () => Mrp.runMultinomial(quick, { ...multinomial.sample, state }, multinomial.cells, stream),
      Mrp.ConfigError,
    );
  });
});
