import { assert, describe, it } from "@effect/vitest";
import * as Array from "effect/Array";
import * as Draws from "../src/Draws.ts";
import * as Fit from "../src/Fit.ts";
import * as Glm from "../src/Glm.ts";
import * as Codes from "../src/internal/codes.ts";
import * as Linalg from "../src/Linalg.ts";
import * as Mcmc from "../src/Mcmc.ts";
import * as Mrp from "../src/Mrp.ts";
import * as Multilevel from "../src/Multilevel.ts";
import * as Ordinal from "../src/Ordinal.ts";
import * as SurveyDesign from "../src/SurveyDesign.ts";
import * as Survival from "../src/Survival.ts";
import { assertSuccess } from "./helpers/result.ts";
import { seeded } from "./helpers/source.ts";

const stream = (chain: number) => seeded(chain + 1);
const ones = (rows: number) => Linalg.make(rows, 1, new Float64Array(rows).fill(1));

const config: Mrp.Config = {
  outcome: { column: "vote" },
  fixed: [],
  random: ["area"],
  method: { _tag: "laplace", draws: 2 },
  cells: { count: "n", area: "area" },
};
const methods: ReadonlyArray<Mrp.Method> = [
  { _tag: "laplace", draws: 2 },
  { _tag: "mcmc", chains: 1, warmup: 1, draws: 2 },
  { _tag: "nuts", chains: 1, warmup: 1, draws: 2 },
];

describe("codes", () => {
  it("counts from 0 to the largest, however many there are", () => {
    const codes = new Float64Array(300_000).fill(1);
    codes[299_999] = 6;
    assert.strictEqual(Codes.countOf(codes), 7);
    assert.strictEqual(Codes.countOf([]), -Infinity);
  });
});

describe("invalid codes", () => {
  const votes = [0, 1, 1, 0, 1, 0];
  const withLevel = (level: number) => [0, 0, 1, 1, 2, level];

  it("the multinomial logit rejects outcomes that aren't categories", () => {
    Array.forEach([-1, 0.5, Number.NaN], (code) =>
      assert.throws(
        () => Glm.multinomialLogit(ones(6), [0, 1, 2, 1, 2, code]),
        Linalg.DimensionError,
        "outcomes",
      ),
    );
    assert.throws(
      () => Glm.multinomialLogit(ones(6), [0, 1, 2, 1, 2, 3], { categories: 3 }),
      Linalg.DimensionError,
    );
  });

  it("the ordinal model rejects categories beyond the count", () => {
    const design = Linalg.fromRows([[1], [2], [3], [4], [5], [6]]);
    assert.throws(
      () => Ordinal.fit(design, [0, 1, 0, 1, 2, 0], { categories: 2 }),
      Linalg.DimensionError,
      "categories",
    );
  });

  it("multilevel models and samplers reject levels that aren't integers below the count", () => {
    Array.forEach([1.5, Number.NaN, Infinity, 7], (level) => {
      const random = [{ name: "area", levels: withLevel(level), count: 3 }];
      assert.throws(
        () => Multilevel.fit(ones(6), votes, random, { family: "binomial" }),
        Linalg.DimensionError,
        "area",
      );
      assert.throws(
        () => Multilevel.fitLinear(ones(6), votes, random),
        Linalg.DimensionError,
        "area",
      );
      assert.throws(
        () => Mcmc.logistic(ones(6), votes, { stream, random }),
        Draws.DrawsError,
        "area",
      );
      assert.throws(
        () => Mcmc.multinomialLogit(ones(6), votes, { stream, random }),
        Draws.DrawsError,
        "area",
      );
    });
  });

  it("MRP rejects them in the sample and the cells, whatever the method", () => {
    const sample = { vote: votes, area: withLevel(2) };
    const cells = { area: [0, 1, 2], n: [5, 5, 5] };
    Array.forEach(methods, (method) =>
      Array.forEach([1.5, Number.NaN], (code) => {
        assert.throws(
          () => Mrp.run({ ...config, method }, { ...sample, area: withLevel(code) }, cells, stream),
          Mrp.ConfigError,
          "area must hold integer codes in the sample",
        );
        assert.throws(
          () => Mrp.run({ ...config, method }, sample, { ...cells, area: [0, 1, code] }, stream),
          Mrp.ConfigError,
          "area",
        );
      }),
    );
    assert.throws(
      () => Mrp.run(config, sample, { ...cells, area: [0, 1, -1] }, stream),
      Mrp.ConfigError,
      "area must hold integers from 0 in the cells",
    );
  });

  it("a negative level is a row without a group, in every model", () => {
    const random = [{ name: "area", levels: withLevel(-1) }];
    const fit = assertSuccess(Multilevel.fit(ones(6), votes, random, { family: "binomial" }));
    assert.strictEqual(fit.random[0]?.modes.length, 3);
    const { draws } = Mcmc.logistic(ones(6), votes, { stream, random, warmup: 1, draws: 2 });
    assert.deepStrictEqual(draws.parameters, [
      "beta[0]",
      "sigma[area]",
      "area[0]",
      "area[1]",
      "area[2]",
    ]);
    Array.forEach(methods, (method) => {
      const run = Mrp.run(
        { ...config, method },
        { vote: votes, area: withLevel(-1) },
        { area: [0, 1, 2], n: [5, 5, 5] },
        stream,
      );
      assert.strictEqual(assertSuccess(run).estimates.length, 3);
    });
  });

  it("the Cox model rejects strata it would leave out", () => {
    Array.forEach([-1, 1.5, Number.NaN], (stratum) =>
      assert.throws(
        () =>
          Survival.cox(Linalg.fromRows([[0], [1], [0], [1]]), [1, 2, 3, 4], [1, 1, 1, 1], {
            strata: [0, 0, 0, stratum],
          }),
        Linalg.DimensionError,
        "strata",
      ),
    );
  });
});

// The fits take seconds on a shared runner.
describe("more rows than a call can take arguments", { timeout: 60_000 }, () => {
  const count = 150_000;
  const alternating = Array.makeBy(count, (row) => row % 2);
  const thirds = Array.makeBy(count, (row) => row % 3);

  it("the multinomial and ordinal models fit", () => {
    const multinomial = assertSuccess(Glm.multinomialLogit(ones(count), thirds));
    assert.closeTo(multinomial.coefficients[1]?.[0] ?? Number.NaN, 0, 1e-9);
    const ordinal = assertSuccess(
      Ordinal.fit(Linalg.make(count, 1, Float64Array.from(alternating)), thirds),
    );
    assert.closeTo(ordinal.coefficients[0] ?? Number.NaN, 0, 1e-6);
  });

  it("multilevel models and samplers fit", () => {
    const random = [{ name: "area", levels: thirds }];
    const fit = Multilevel.fit(ones(count), alternating, random, { family: "binomial" });
    assert.closeTo(assertSuccess(fit).coefficients[0] ?? Number.NaN, 0, 1e-4);
    const options = { stream, random, chains: 1, warmup: 0, draws: 1 };
    const { draws } = Mcmc.logistic(ones(count), alternating, options);
    assert.strictEqual(draws.parameters.length, 5);
  });

  it("MRP predicts every cell", () => {
    const run = Mrp.run(
      config,
      { vote: [0, 1, 1, 0, 1, 0], area: [0, 0, 1, 1, 2, 2] },
      { area: thirds, n: new Float64Array(count).fill(1) },
      stream,
    );
    assert.strictEqual(assertSuccess(run).estimates.length, 3);
  });

  it("stratified Cox models and survey designs are built", () => {
    const fit = Survival.cox(
      Linalg.make(count, 1, Float64Array.from(alternating)),
      Array.makeBy(count, (row) => 1 + Math.floor(row / 6)),
      new Float64Array(count).fill(1),
      { strata: thirds },
    );
    assert.closeTo(assertSuccess(fit).coefficients[0] ?? Number.NaN, 0, 1e-6);
    const design = SurveyDesign.make({ weights: new Float64Array(count).fill(1), strata: thirds });
    assert.strictEqual(design.degreesOfFreedom, count - 3);
  });

  it("the uniform and Pareto fits and count distributions find the extremes", () => {
    const data = Array.makeBy(count, (row) => 1 + row);
    assert.deepStrictEqual(assertSuccess(Fit.uniform(data)).parameters, { lower: 1, upper: count });
    assert.strictEqual(assertSuccess(Fit.pareto(data)).parameters["scale"], 1);
    const draws = Draws.make(1, count, ["seats"], Float64Array.from(alternating));
    const distribution = Draws.countDistribution(draws, (row) => row[0] ?? 0);
    assert.strictEqual(distribution.length, 2);
  });
});
