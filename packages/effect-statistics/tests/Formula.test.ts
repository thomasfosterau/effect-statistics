import { assert, describe, it } from "@effect/vitest";
import * as Array from "effect/Array";
import * as Option from "effect/Option";
import * as Result from "effect/Result";
import * as Formula from "../src/Formula.ts";
import * as Linalg from "../src/Linalg.ts";
import * as Multilevel from "../src/Multilevel.ts";
import fixtures from "./fixtures/formula.json" with { type: "json" };
import { assertSuccess } from "./helpers/result.ts";

const { data } = fixtures;

const assertMatrix = (
  actual: Linalg.Matrix,
  expected: ReadonlyArray<ReadonlyArray<number>>,
  label: string,
) => {
  assert.deepStrictEqual(
    Linalg.toRows(actual),
    Array.map(expected, (row) => [...row]),
    label,
  );
};

describe("Formula.design", () => {
  Array.forEach(fixtures.models, (model) =>
    it(`matches model.matrix for ${model.formula}`, () => {
      const design = assertSuccess(Formula.design(model.formula, data));
      assert.deepStrictEqual(design.columns, model.columns);
      assert.deepStrictEqual(design.assign, model.assign);
      Linalg.toRows(design.x).forEach((row, index) =>
        row.forEach((variance, column) =>
          assert.closeTo(
            variance,
            model.matrix[index]?.[column] ?? Number.NaN,
            1e-12,
            `${model.formula} [${index}, ${column}]`,
          ),
        ),
      );
      Option.match(design.response, {
        onNone: () => assert.isNull(model.response),
        onSome: (responses) =>
          Array.forEach(model.response ?? [], (variance, index) =>
            assert.closeTo(responses[index] ?? Number.NaN, variance, 1e-12),
          ),
      });
    }),
  );

  it("matches model.matrix with sum contrasts", () => {
    const design = assertSuccess(
      Formula.design("y ~ a * b", data, { contrasts: { a: "sum", b: "sum" } }),
    );
    assert.deepStrictEqual(design.columns, fixtures.sumContrasts.columns);
    assertMatrix(design.x, fixtures.sumContrasts.matrix, "sum contrasts");
  });

  it("takes the reference level from the levels given", () => {
    const design = assertSuccess(
      Formula.design("y ~ a + x", data, { levels: { a: fixtures.relevelled.levels } }),
    );
    assert.deepStrictEqual(design.columns, fixtures.relevelled.columns);
    assertMatrix(design.x, fixtures.relevelled.matrix, "relevelled");
  });

  it("drops rows with a missing value, as na.omit", () => {
    const design = assertSuccess(
      Formula.design("y ~ x + a", {
        y: [1, 2, Number.NaN, 4],
        x: [1, Number.NaN, 3, 4],
        a: ["p", "q", "p", "q"],
      }),
    );
    assert.deepStrictEqual(globalThis.Array.from(design.rows), [0, 3]);
    assert.strictEqual(design.x.rows, 2);
  });
});

describe("Formula random terms", () => {
  Array.forEach(fixtures.random, (model) =>
    it(`match lme4's lFormula for ${model.formula}`, () => {
      const design = assertSuccess(Formula.design(model.formula, data));
      assert.deepStrictEqual(design.columns, model.fixedColumns);
      assertMatrix(design.x, model.fixed, "fixed");
      assert.deepStrictEqual(
        Array.map(design.random, (randomTerm) => [
          randomTerm.name,
          [...randomTerm.terms],
          [...randomTerm.labels],
        ]),
        Array.map(model.groups, (group) => [group.name, [...group.terms], [...group.levels]]),
      );
      Array.forEach(model.groups, (group, index) =>
        assert.deepStrictEqual(
          globalThis.Array.from(design.random[index]?.levels ?? []),
          group.index,
        ),
      );
    }),
  );

  it("feeds Multilevel.fit directly", () => {
    const design = assertSuccess(Formula.design("round(y) ~ x + (1 | g)", data));
    const fit = Option.match(design.response, {
      onNone: () => assert.fail("no response"),
      onSome: (responses) =>
        Multilevel.fit(design.x, responses, design.random, { family: "poisson" }),
    });
    assert.isTrue(Result.isSuccess(fit));
  });
});

describe("Formula.parse", () => {
  it("orders terms by degree, as R's terms", () => {
    const formula = assertSuccess(Formula.parse("y ~ a:b + x + a"));
    assert.deepStrictEqual(formula.terms, ["x", "a", "a:b"]);
    assert.deepStrictEqual(formula.response, Option.some("y"));
  });

  it("expands random terms as lme4 does", () => {
    const formula = assertSuccess(Formula.parse("y ~ x + (x || g) + (1 | a/b/c)"));
    assert.deepStrictEqual(formula.random, ["1 | g", "0 + x | g", "1 | c:b:a", "1 | b:a", "1 | a"]);
  });

  it("fails on bad syntax and bad data", () => {
    Array.forEach(["y ~ x +", "y ~ (x", "y ~ x $ z", "y ~ x + 2"], (text) =>
      assert.isTrue(Result.isFailure(Formula.parse(text)), text),
    );
    assert.isTrue(Result.isFailure(Formula.design("y ~ missing", data)));
    assert.isTrue(Result.isFailure(Formula.design("y ~ log(a)", data)));
  });
});
