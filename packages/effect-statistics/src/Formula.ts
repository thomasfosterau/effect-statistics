/**
 * Model formulas, as R and lme4 read them: `y ~ x * region + log(income) +
 * (1 | electorate)` to a response, a fixed-effects design matrix as R's
 * `model.matrix` builds it, and random-effect terms ready for `Multilevel`.
 * Data are columns by name: numbers, or strings and booleans as factors.
 *
 * @example
 * ```ts
 * import { Result } from "effect"
 * import * as Formula from "@thomasfosterau/effect-statistics/Formula"
 *
 * const data = { y: [1.2, 2.3, 3.1, 4.8], x: [1, 2, 3, 4], region: ["north", "south", "north", "south"] }
 * const design = Result.getOrThrow(Formula.design("y ~ x + region", data))
 * design.columns // ["(Intercept)", "x", "regionsouth"]
 * ```
 *
 * @since 0.3.0
 */
import * as Array from "effect/Array";
import * as Option from "effect/Option";
import * as Predicate from "effect/Predicate";
import * as MutableHashMap from "effect/MutableHashMap";
import * as Order from "effect/Order";
import * as Record from "effect/Record";
import * as Result from "effect/Result";
import * as Schema from "effect/Schema";
import * as Kernel from "./internal/formula.ts";
import * as Linalg from "./Linalg.ts";
import type { RandomEffect } from "./Multilevel.ts";

/**
 * A formula that does not parse, or does not fit the data: an unknown
 * column, a categorical variable in arithmetic, or a factor with one level.
 *
 * @example
 * ```ts
 * import { Result } from "effect"
 * import * as Formula from "@thomasfosterau/effect-statistics/Formula"
 *
 * Result.isFailure(Formula.parse("y ~ x +")) // true
 * ```
 *
 * @category errors
 * @since 0.3.0
 */
export class FormulaError extends Schema.TaggedError<
  FormulaError,
  { readonly brand: unique symbol }
>()("FormulaError", {
  formula: Schema.String,
  reason: Schema.String,
}) {
  /** `"<formula>: <reason>"`. */
  override get message(): string {
    return `${this.formula}: ${this.reason}`;
  }
}

/**
 * A parsed formula.
 *
 * @category parsing
 * @since 0.3.0
 */
export interface Formula {
  readonly text: string;
  /** The response, deparsed as R writes it, if there is one. */
  readonly response: Option.Option<string>;
  /** The fixed terms in R's order: by degree, then as written. */
  readonly terms: ReadonlyArray<string>;
  readonly intercept: boolean;
  /** The random terms as lme4 expands them, such as `1 | g` and `0 + x | g`. */
  readonly random: ReadonlyArray<string>;
  /** @internal */
  readonly parsed: Kernel.Parsed;
}

const failure = (text: string, reason: string) => new FormulaError({ formula: text, reason });

interface Expanded {
  readonly variables: ReadonlyArray<Kernel.Expr>;
  readonly names: ReadonlyArray<string>;
  readonly terms: ReadonlyArray<Kernel.Term>;
  readonly intercept: boolean;
  readonly bars: ReadonlyArray<Kernel.Bar>;
}

const interning = () => {
  const variables: Array<Kernel.Expr> = [];
  const names: Array<string> = [];
  const intern = (expr: Kernel.Expr): number =>
    Option.getOrElse(
      Array.findFirstIndex(names, (name) => name === Kernel.deparse(expr)),
      () => {
        variables.push(expr);
        names.push(Kernel.deparse(expr));
        return names.length - 1;
      },
    );
  return { variables, names, intern };
};

/** A sub-formula's terms over its own variables, with the intercept on unless removed. */
const expandSide = (rhs: Kernel.Expr): Expanded => {
  const { variables, names, intern } = interning();
  const terms = Kernel.expand(rhs, intern);
  return {
    variables,
    names,
    terms: Kernel.ordered(terms.terms),
    intercept: Option.getOrElse(terms.intercept, () => true),
    bars: terms.bars,
  };
};

/** lme4's random terms: `/` in groupings expanded, and `||` split into one term per column. */
const randomTerms = (bars: ReadonlyArray<Kernel.Bar>): Array<Kernel.Bar> =>
  bars.flatMap((bar) =>
    Kernel.groupings(bar.group).flatMap((group) => {
      if (!bar.separate) return [{ ...bar, group }];
      const lhs = expandSide(bar.lhs);
      const zero: Kernel.Expr = { _tag: "Num", value: 0, text: "0" };
      const pieces: Array<Kernel.Expr> = lhs.terms.map((term) => ({
        _tag: "Binary",
        op: "+",
        left: zero,
        right: term
          .map((value) => lhs.variables[value] ?? zero)
          .reduce((left, right) => ({ _tag: "Binary", op: ":", left, right })),
      }));
      const one: Kernel.Expr = { _tag: "Num", value: 1, text: "1" };
      return [...(lhs.intercept ? [one] : []), ...pieces].map((expr) => ({
        lhs: expr,
        group,
        separate: false,
      }));
    }),
  );

/**
 * Parses a formula. Fails with a `FormulaError` on a syntax error or an
 * operator R does not allow there.
 *
 * @example
 * ```ts
 * import { Result } from "effect"
 * import * as Formula from "@thomasfosterau/effect-statistics/Formula"
 *
 * Result.getOrThrow(Formula.parse("y ~ a * b")).terms // ["a", "b", "a:b"]
 * ```
 *
 * @category parsing
 * @since 0.3.0
 */
export const parse = (text: string): Result.Result<Formula, FormulaError> =>
  Result.try({
    try: () => {
      const parsed = Kernel.parse(text);
      const side = expandSide(parsed.rhs);
      return {
        text,
        response: Option.map(parsed.response, Kernel.deparse),
        terms: side.terms.map((term) => term.map((value) => side.names[value] ?? "").join(":")),
        intercept: side.intercept,
        random: randomTerms(side.bars).map(
          (randomTerm) => `${Kernel.deparse(randomTerm.lhs)} | ${Kernel.deparse(randomTerm.group)}`,
        ),
        parsed,
      };
    },
    catch: (error) =>
      failure(text, error instanceof Kernel.ParseError ? error.reason : String(error)),
  });

/**
 * A data set: columns by name, all of one length. Numbers are numeric
 * variables (`NaN` marks a missing value); strings and booleans are factors.
 *
 * @category design
 * @since 0.3.0
 */
export type Data = Readonly<Record<string, Kernel.Column>>;

/**
 * How to code factors.
 *
 * @category design
 * @since 0.3.0
 */
export interface DesignOptions {
  /** A factor's levels in order, the first being the reference; also makes a numeric column a factor. By variable name. */
  readonly levels?: Readonly<Record<string, ReadonlyArray<string>>>;
  /** Treatment (dummy) or sum (effects) coding, by variable name. Default treatment, as R. */
  readonly contrasts?: Readonly<Record<string, "treatment" | "sum">>;
}

/**
 * One random term, ready for `Multilevel.fit` or `fitLinear`.
 *
 * @category design
 * @since 0.3.0
 */
export interface RandomTerm extends RandomEffect {
  readonly levels: Int32Array;
  readonly count: number;
  readonly design: Linalg.Matrix;
  readonly terms: ReadonlyArray<string>;
  /** Each level's label, such as `"g1"` or `"h1:g1"` for an interaction. */
  readonly labels: ReadonlyArray<string>;
}

/**
 * A formula evaluated on data.
 *
 * @category design
 * @since 0.3.0
 */
export interface Design {
  readonly formula: Formula;
  readonly response: Option.Option<Float64Array>;
  /** The fixed-effects design matrix, as R's `model.matrix`. */
  readonly x: Linalg.Matrix;
  readonly columns: ReadonlyArray<string>;
  /** Each column's term, as R's `assign`: 0 for the intercept, then terms from 1. */
  readonly assign: ReadonlyArray<number>;
  /** The random terms, in lme4's order: by number of levels, most first. */
  readonly random: ReadonlyArray<RandomTerm>;
  /** The rows kept: rows with a missing value in any variable are dropped, as R's `na.omit`. */
  readonly rows: Int32Array;
}

const groupingOf = (
  group: Kernel.Expr,
  evaluate: (e: Kernel.Expr) => Kernel.Value,
  count: number,
) => {
  const factors = Array.map(Kernel.factorsOf(group), (expr) => {
    const value = evaluate(expr);
    return Predicate.isTagged(value, "Factor")
      ? Array.map(globalThis.Array.from(value.codes), (code) => value.levels[code] ?? "")
      : Array.map(globalThis.Array.from(value.values), String);
  });
  const labels = Array.makeBy(count, (row) =>
    Array.map(factors, (factor) => factor[row] ?? "").join(":"),
  );
  const levels = Array.dedupe(Array.sort(labels, Order.String));
  const index = MutableHashMap.make(
    ...Array.map(levels, (level, position) => [level, position] as const),
  );
  return {
    levels,
    codes: Int32Array.from(labels, (line) =>
      Option.getOrElse(MutableHashMap.get(index, line), () => -1),
    ),
  };
};

/**
 * Evaluates a formula on data: the response, the fixed-effects design
 * matrix as R's `model.matrix` builds it (treatment or sum contrasts, R's
 * rules for coding factors in interactions, R's column names), and lme4's
 * random terms. Fails with a `FormulaError` when the formula does not parse
 * or does not fit the data.
 *
 * @example
 * ```ts
 * import { Result } from "effect"
 * import * as Formula from "@thomasfosterau/effect-statistics/Formula"
 *
 * const data = { y: [3, 4, 6, 5, 8, 9], x: [1, 2, 3, 1, 2, 3], seat: ["a", "a", "a", "b", "b", "b"] }
 * const design = Result.getOrThrow(Formula.design("y ~ x + (1 | seat)", data))
 * design.random[0]?.labels // ["a", "b"]
 * ```
 *
 * @category design
 * @since 0.3.0
 */
export const design = (
  formula: string | Formula,
  data: Data,
  options: DesignOptions = {},
): Result.Result<Design, FormulaError> =>
  Result.flatMap(Predicate.isString(formula) ? parse(formula) : Result.succeed(formula), (field) =>
    Result.try({
      try: (): Design => {
        const settings: Kernel.Settings = {
          levels: options.levels ?? {},
          contrasts: options.contrasts ?? {},
        };
        const firstCount = Array.reduce(Record.values(data), -1, (total, value) =>
          Math.max(total, value.length),
        );
        const fixed = expandSide(field.parsed.rhs);
        const bars = randomTerms(fixed.bars);
        const sides = Array.map(bars, (bar) => expandSide(bar.lhs));
        const all = (expr: Kernel.Expr) => Kernel.evaluate(expr, data, firstCount, settings);
        const used = [
          ...Option.toArray(field.parsed.response),
          ...fixed.variables,
          ...sides.flatMap((side) => side.variables),
          ...bars.flatMap((bar) => Kernel.factorsOf(bar.group)),
        ];
        const missing = Array.reduce(used, new Uint8Array(firstCount), (mask, expr) => {
          const value = all(expr);
          if (Predicate.isTagged(value, "Numeric"))
            Array.forEach(globalThis.Array.from(value.values), (amount, index) =>
              Number.isNaN(amount) ? mask.set([1], index) : undefined,
            );
          return mask;
        });
        const rows = Int32Array.from(
          Array.filter(
            Array.makeBy(Math.max(firstCount, 0), (row) => row),
            (row) => missing[row] === 0,
          ),
        );
        const secondCount = rows.length;
        const evaluate = (expr: Kernel.Expr) => Kernel.subset(all(expr), rows);
        const matrix = (side: Expanded) =>
          Kernel.modelMatrix(
            side.terms,
            side.intercept,
            Array.map(side.variables, evaluate),
            side.names,
            secondCount,
            settings,
          );
        const matrixResult = matrix(fixed);
        const random = Array.map(bars, (bar, index): RandomTerm => {
          const last = matrix(sides[index] ?? expandSide(bar.lhs));
          const grouping = groupingOf(bar.group, evaluate, secondCount);
          return {
            name: Kernel.deparse(bar.group),
            levels: grouping.codes,
            count: grouping.levels.length,
            design: Linalg.make(secondCount, last.names.length, last.data),
            terms: last.names,
            labels: grouping.levels,
          };
        });
        const response = Option.map(field.parsed.response, (expr) => {
          const value = evaluate(expr);
          if (Predicate.isTagged(value, "Factor")) {
            if (value.levels.length !== 2)
              throw new Kernel.ParseError("a categorical response needs two levels", 0);
            return Float64Array.from(value.codes);
          }
          return value.values;
        });
        return {
          formula: field,
          response,
          x: Linalg.make(secondCount, matrixResult.names.length, matrixResult.data),
          columns: matrixResult.names,
          assign: matrixResult.assign,
          random: Array.sort(
            random,
            Order.mapInput(Order.flip(Order.Number), (randomTerm: RandomTerm) => randomTerm.count),
          ),
          rows,
        };
      },
      catch: (error) =>
        failure(field.text, error instanceof Kernel.ParseError ? error.reason : String(error)),
    }),
  );
