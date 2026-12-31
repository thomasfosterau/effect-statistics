/**
 * Wilkinson–Rogers model formulas as R reads them: a tokenizer and
 * precedence-climbing parser to an expression tree, R's deparser for term
 * names, and the term algebra (`+ - * / : ^`, intercepts, lme4's `|` and
 * `||` random terms with `/` grouping).
 *
 * @internal
 */

import * as Array from "effect/Array";
import * as HashMap from "effect/HashMap";
import * as MutableHashMap from "effect/MutableHashMap";
import * as MutableHashSet from "effect/MutableHashSet";
import * as Option from "effect/Option";
import * as Order from "effect/Order";
import * as Predicate from "effect/Predicate";

export type Expr =
  | { readonly _tag: "Num"; readonly value: number; readonly text: string }
  | { readonly _tag: "Var"; readonly name: string }
  | { readonly _tag: "Call"; readonly fn: string; readonly args: ReadonlyArray<Expr> }
  | { readonly _tag: "Binary"; readonly op: string; readonly left: Expr; readonly right: Expr }
  | { readonly _tag: "Unary"; readonly op: string; readonly operand: Expr }
  | { readonly _tag: "Paren"; readonly inner: Expr };

interface Token {
  readonly kind: "num" | "name" | "op" | "end";
  readonly text: string;
  readonly at: number;
}

export class ParseError {
  constructor(
    readonly reason: string,
    readonly at: number,
  ) {}
}

const OPERATORS = ["||", "~", "+", "-", "*", "/", "^", ":", "(", ")", "|", ","];

// fallow-ignore-next-line complexity -- one branch per token class
const tokenize = (text: string): Array<Token> => {
  const tokens: Array<Token> = [];
  let row = 0;
  while (row < text.length) {
    const textEntry = text[row]!;
    if (/\s/.test(textEntry)) {
      row++;
      continue;
    }
    const number = /^(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?/.exec(text.slice(row));
    if (number !== null) {
      tokens.push({ kind: "num", text: number[0], at: row });
      row += number[0].length;
      continue;
    }
    if (textEntry === "`") {
      const close = text.indexOf("`", row + 1);
      if (close < 0) throw new ParseError("unclosed backquote", row);
      tokens.push({ kind: "name", text: text.slice(row + 1, close), at: row });
      row = close + 1;
      continue;
    }
    const name = /^[A-Za-z_.][A-Za-z0-9_.]*/.exec(text.slice(row));
    if (name !== null) {
      tokens.push({ kind: "name", text: name[0], at: row });
      row += name[0].length;
      continue;
    }
    const op = OPERATORS.find((output) => text.startsWith(output, row));
    if (op === undefined) throw new ParseError(`unexpected "${textEntry}"`, row);
    tokens.push({ kind: "op", text: op, at: row });
    row += op.length;
  }
  tokens.push({ kind: "end", text: "", at: text.length });
  return tokens;
};

export interface Parsed {
  readonly response: Option.Option<Expr>;
  readonly rhs: Expr;
}

/** Parses `[lhs] ~ rhs` with R's precedences: `|` below `+ -`, below `* /`, below `:`, below unary signs, below `^`. */
// fallow-ignore-next-line complexity -- a recursive-descent parser
export const parse = (text: string): Parsed => {
  const tokens = tokenize(text);
  let count = 0;
  const peek = () => tokens[count]!;
  const isOp = (...ops: ReadonlyArray<string>) => peek().kind === "op" && ops.includes(peek().text);
  const consume = (op: string) => {
    if (!isOp(op)) throw new ParseError(`expected "${op}"`, peek().at);
    count++;
  };
  const binary = (next: () => Expr, ops: ReadonlyArray<string>) => (): Expr => {
    let left = next();
    while (isOp(...ops)) {
      const op = tokens[count++]!.text;
      left = { _tag: "Binary", op, left, right: next() };
    }
    return left;
  };
  const primary = (): Expr => {
    const token = peek();
    if (token.kind === "num") {
      count++;
      return { _tag: "Num", value: Number(token.text), text: token.text };
    }
    if (token.kind === "name") {
      count++;
      if (!isOp("(")) return { _tag: "Var", name: token.text };
      count++;
      const args: Array<Expr> = [];
      if (!isOp(")")) {
        args.push(bar());
        while (isOp(",")) {
          count++;
          args.push(bar());
        }
      }
      consume(")");
      return { _tag: "Call", fn: token.text, args };
    }
    if (isOp("(")) {
      count++;
      const inner = bar();
      consume(")");
      return { _tag: "Paren", inner };
    }
    throw new ParseError(
      token.kind === "end" ? "unexpected end of formula" : `unexpected "${token.text}"`,
      token.at,
    );
  };
  const power = (): Expr => {
    const base = primary();
    if (!isOp("^")) return base;
    count++;
    return { _tag: "Binary", op: "^", left: base, right: unary() };
  };
  const unary = (): Expr => {
    if (isOp("-", "+")) {
      const op = tokens[count++]!.text;
      return { _tag: "Unary", op, operand: unary() };
    }
    return power();
  };
  const colon = binary(unary, [":"]);
  const product = binary(colon, ["*", "/"]);
  const sum = binary(product, ["+", "-"]);
  const bar = binary(sum, ["|", "||"]);
  const first = isOp("~") ? Option.none<Expr>() : Option.some(bar());
  consume("~");
  const rhs = bar();
  if (peek().kind !== "end") throw new ParseError(`unexpected "${peek().text}"`, peek().at);
  return { response: first, rhs };
};

const PRECEDENCE = HashMap.make(
  ["|", 1],
  ["||", 1],
  ["+", 2],
  ["-", 2],
  ["*", 3],
  ["/", 3],
  [":", 4],
  ["^", 6],
);

/** R's deparse of an expression: spaces around `+ - * / |`, none around `^` and `:`. */
export const deparse = (expr: Expr): string => {
  if (Predicate.isTagged(expr, "Num")) return expr.text;
  if (Predicate.isTagged(expr, "Var"))
    return /^[A-Za-z.][A-Za-z0-9_.]*$/.test(expr.name) ? expr.name : `\`${expr.name}\``;
  if (Predicate.isTagged(expr, "Call")) return `${expr.fn}(${expr.args.map(deparse).join(", ")})`;
  if (Predicate.isTagged(expr, "Paren")) return `(${deparse(expr.inner)})`;
  if (Predicate.isTagged(expr, "Unary")) return `${expr.op}${deparse(expr.operand)}`;
  const tight = expr.op === "^" || expr.op === ":";
  const side = (item: Expr, right: boolean) => {
    const inner = deparse(item);
    if (!Predicate.isTagged(item, "Binary")) return inner;
    const firstOrElse = Option.getOrElse(HashMap.get(PRECEDENCE, item.op), () => 0);
    const secondOrElse = Option.getOrElse(HashMap.get(PRECEDENCE, expr.op), () => 0);
    return firstOrElse < secondOrElse || (firstOrElse === secondOrElse && right && !tight)
      ? `(${inner})`
      : inner;
  };
  return `${side(expr.left, false)}${tight ? expr.op : ` ${expr.op} `}${side(expr.right, true)}`;
};

/** A term: the variables (by first appearance) it multiplies, ascending. */
export type Term = ReadonlyArray<number>;

export interface Bar {
  readonly lhs: Expr;
  readonly group: Expr;
  /** Whether the intercept is suppressed in `lhs`, as `||` produces. */
  readonly separate: boolean;
}

export interface Terms {
  readonly terms: ReadonlyArray<Term>;
  /** `None` when the formula says nothing about the intercept. */
  readonly intercept: Option.Option<boolean>;
  readonly bars: ReadonlyArray<Bar>;
}

const key = (term: Term) => term.join(",");

const union = (left: ReadonlyArray<Term>, right: ReadonlyArray<Term>): Array<Term> => {
  const seen = MutableHashSet.fromIterable(left.map(key));
  return [
    ...left,
    ...right.filter((term) => {
      if (MutableHashSet.has(seen, key(term))) return false;
      MutableHashSet.add(seen, key(term));
      return true;
    }),
  ];
};

const cross = (left: ReadonlyArray<Term>, right: ReadonlyArray<Term>): Array<Term> =>
  union(
    [],
    left.flatMap((term) =>
      right.map((other) => Array.sort(Array.dedupe([...term, ...other]), Order.Number)),
    ),
  );

const EMPTY: Terms = { terms: [], intercept: Option.none(), bars: [] };

/**
 * Expands a right-hand side into terms over variable indices, interning each
 * variable's deparsed name with `intern`.
 */
// fallow-ignore-next-line complexity -- one case per formula operator
export const expand = (expr: Expr, intern: (v: Expr) => number): Terms => {
  if (Predicate.isTagged(expr, "Num")) {
    if (expr.value === 1) return { ...EMPTY, intercept: Option.some(true) };
    if (expr.value === 0) return { ...EMPTY, intercept: Option.some(false) };
    throw new ParseError(`a number in a formula must be 0 or 1, not ${expr.text}`, 0);
  }
  if (Predicate.isTagged(expr, "Paren")) {
    if (
      Predicate.isTagged(expr.inner, "Binary") &&
      (expr.inner.op === "|" || expr.inner.op === "||")
    )
      return {
        ...EMPTY,
        bars: [{ lhs: expr.inner.left, group: expr.inner.right, separate: expr.inner.op === "||" }],
      };
    return expand(expr.inner, intern);
  }
  if (Predicate.isTagged(expr, "Var") || Predicate.isTagged(expr, "Call"))
    return { ...EMPTY, terms: [[intern(expr)]] };
  if (Predicate.isTagged(expr, "Unary")) {
    const inner = expand(expr.operand, intern);
    if (expr.op === "+") return inner;
    return { terms: [], intercept: Option.map(inner.intercept, (flag) => !flag), bars: [] };
  }
  const left = expand(expr.left, intern);
  if (expr.op === "^") {
    if (!Predicate.isTagged(expr.right, "Num"))
      throw new ParseError("the power in a formula must be a number", 0);
    const degree = expr.right.value;
    let terms = left.terms;
    for (let depth = 1; depth < degree; depth++) terms = union(terms, cross(terms, left.terms));
    return { ...left, terms: terms.filter((term) => term.length <= degree) };
  }
  const right = expand(expr.right, intern);
  const bars = [...left.bars, ...right.bars];
  if (expr.op === "+")
    return {
      terms: union(left.terms, right.terms),
      intercept: Option.orElse(right.intercept, () => left.intercept),
      bars,
    };
  if (expr.op === "-") {
    const drop = MutableHashSet.fromIterable(right.terms.map(key));
    return {
      terms: left.terms.filter((term) => !MutableHashSet.has(drop, key(term))),
      intercept: Option.match(right.intercept, {
        onNone: () => left.intercept,
        onSome: (flag) => (flag ? Option.some(false) : left.intercept),
      }),
      bars: left.bars,
    };
  }
  if (expr.op === ":")
    return { terms: cross(left.terms, right.terms), intercept: Option.none(), bars };
  if (expr.op === "*")
    return {
      terms: union(union(left.terms, right.terms), cross(left.terms, right.terms)),
      intercept: Option.none(),
      bars,
    };
  if (expr.op === "/") {
    const all = [Array.sort(Array.dedupe(left.terms.flat()), Order.Number)];
    return { terms: union(left.terms, cross(all, right.terms)), intercept: Option.none(), bars };
  }
  throw new ParseError(`"${expr.op}" belongs inside parentheses`, 0);
};

/** Terms by degree, keeping the order of appearance within a degree, as R's `terms`. */
export const ordered = (terms: ReadonlyArray<Term>): Array<Term> =>
  terms
    .map((term, index) => ({ t: term, i: index }))
    .sort((left, right) => left.t.length - right.t.length || left.i - right.i)
    .map(({ t: term }) => term);

/**
 * R's `TermCode`: whether variable `v` of `term` is coded by contrasts
 * (`1`) or by indicators (`2`): contrasts when the term without `v` is empty
 * or contained in an earlier term.
 */
const code = (terms: ReadonlyArray<Term>, index: number, value: number): 1 | 2 => {
  const rest = terms[index]!.filter((uniform) => uniform !== value);
  if (Array.isReadonlyArrayEmpty(rest)) return 1;
  for (let column = 0; column < index; column++)
    if (rest.every((uniform) => terms[column]!.includes(uniform))) return 1;
  return 2;
};

/** lme4's expansion of `/` in a grouping: `a/b` groups by `b:a`, then `a`. */
export const groupings = (group: Expr): Array<Expr> => {
  if (Predicate.isTagged(group, "Paren")) return groupings(group.inner);
  if (Predicate.isTagged(group, "Binary") && group.op === "/") {
    const outer = groupings(group.left);
    const nested = outer[0]!;
    return [
      ...groupings(group.right).map((inner) => ({
        _tag: "Binary" as const,
        op: ":",
        left: inner,
        right: nested,
      })),
      ...outer,
    ];
  }
  return [group];
};

/** The variables an interaction of groupings multiplies: `g:h` → `[g, h]`. */
export const factorsOf = (group: Expr): Array<Expr> =>
  Predicate.isTagged(group, "Binary") && group.op === ":"
    ? [...factorsOf(group.left), ...factorsOf(group.right)]
    : Predicate.isTagged(group, "Paren")
      ? factorsOf(group.inner)
      : [group];

/** A variable's values over the kept rows: numbers, or a factor's codes into its levels. */
export type Value =
  | { readonly _tag: "Numeric"; readonly values: Float64Array }
  | { readonly _tag: "Factor"; readonly levels: ReadonlyArray<string>; readonly codes: Int32Array };

export type Column = ArrayLike<number> | ReadonlyArray<string> | ReadonlyArray<boolean>;

export interface Settings {
  readonly levels: Readonly<Record<string, ReadonlyArray<string>>>;
  readonly contrasts: Readonly<Record<string, "treatment" | "sum">>;
}

const NUMERIC = HashMap.make<ReadonlyArray<readonly [string, (x: number) => number]>>(
  ["log", Math.log],
  ["log2", Math.log2],
  ["log10", Math.log10],
  ["log1p", Math.log1p],
  // Half to even, as R rounds.
  [
    "round",
    (value: number) =>
      Math.abs(value % 1) === 0.5 && Math.round(value) % 2 !== 0
        ? Math.round(value) - 1
        : Math.round(value),
  ],
  ["exp", Math.exp],
  ["expm1", Math.expm1],
  ["sqrt", Math.sqrt],
  ["abs", Math.abs],
);

const ARITHMETIC = HashMap.make<ReadonlyArray<readonly [string, (a: number, b: number) => number]>>(
  ["+", (left, right) => left + right],
  ["-", (left, right) => left - right],
  ["*", (left, right) => left * right],
  ["/", (left, right) => left / right],
  ["^", (left, right) => left ** right],
);

/** A factor from raw labels, with `order` as its levels when given. */
const factor = (
  name: string,
  labels: ReadonlyArray<string>,
  order: Option.Option<ReadonlyArray<string>>,
  numeric: boolean,
): Value => {
  const levels = Option.getOrElse(order, () => {
    const unique = Array.dedupe(labels);
    return numeric
      ? Array.sort(unique, Order.mapInput(Order.Number, Number))
      : Array.sort(unique, Order.String);
  });
  const index = MutableHashMap.make(...levels.map((level, row) => [level, row] as const));
  const codes = Int32Array.from(labels, (line) => {
    const orUndefined = Option.getOrUndefined(MutableHashMap.get(index, line));
    if (orUndefined === undefined)
      throw new ParseError(`${name} has a value "${line}" outside its levels`, 0);
    return orUndefined;
  });
  return { _tag: "Factor", levels, codes };
};

/** Evaluates a variable expression over every row of `data`. */
// fallow-ignore-next-line complexity -- one case per expression form
export const evaluate = (
  expr: Expr,
  data: Readonly<Record<string, Column>>,
  count: number,
  settings: Settings,
): Value => {
  const name = deparse(expr);
  const order = Option.fromUndefinedOr(settings.levels[name]);
  const numeric = (item: Expr): Float64Array => {
    const value = evaluate(item, data, count, settings);
    if (Predicate.isTagged(value, "Factor"))
      throw new ParseError(`${deparse(item)} is categorical, so arithmetic on it is undefined`, 0);
    return value.values;
  };
  if (Predicate.isTagged(expr, "Num"))
    return { _tag: "Numeric", values: new Float64Array(count).fill(expr.value) };
  if (Predicate.isTagged(expr, "Var")) {
    const column = data[expr.name];
    if (column === undefined) throw new ParseError(`no column named ${expr.name}`, 0);
    if (column.length !== count)
      throw new ParseError(`column ${expr.name} has ${column.length} rows, not ${count}`, 0);
    const first = column[0];
    const labels = (transform: (v: Column[number]) => string) =>
      globalThis.Array.from({ length: count }, (_, row) => transform(column[row]!));
    if (Predicate.isString(first)) return factor(name, labels(String), order, false);
    if (Predicate.isBoolean(first))
      return factor(
        name,
        labels((value) => (value === true ? "TRUE" : "FALSE")),
        Option.orElse(order, () => Option.some(["FALSE", "TRUE"])),
        false,
      );
    if (Option.isSome(order)) return factor(name, labels(String), order, true);
    return {
      _tag: "Numeric",
      values: Float64Array.from({ length: count }, (_, row) => Number(column[row])),
    };
  }
  if (Predicate.isTagged(expr, "Paren")) return evaluate(expr.inner, data, count, settings);
  if (Predicate.isTagged(expr, "Unary")) {
    const numericResult = numeric(expr.operand);
    return {
      _tag: "Numeric",
      values: expr.op === "-" ? numericResult.map((value) => -value) : numericResult,
    };
  }
  if (Predicate.isTagged(expr, "Binary")) {
    const transform = Option.getOrUndefined(HashMap.get(ARITHMETIC, expr.op));
    if (transform === undefined) throw new ParseError(`"${expr.op}" is not arithmetic`, 0);
    const firstNumericResult = numeric(expr.left);
    const secondNumericResult = numeric(expr.right);
    return {
      _tag: "Numeric",
      values: firstNumericResult.map((value, index) =>
        transform(value, secondNumericResult[index]!),
      ),
    };
  }
  const [arg] = expr.args;
  if (arg === undefined || expr.args.length !== 1)
    throw new ParseError(`${expr.fn}() takes one argument`, 0);
  if (expr.fn === "I") return { _tag: "Numeric", values: numeric(arg) };
  if (expr.fn === "factor") {
    const value = evaluate(arg, data, count, { ...settings, levels: {} });
    if (Predicate.isTagged(value, "Factor"))
      return Option.isSome(order)
        ? factor(
            name,
            globalThis.Array.from(value.codes, (index) => value.levels[index]!),
            order,
            false,
          )
        : value;
    return factor(name, globalThis.Array.from(value.values, String), order, true);
  }
  const orUndefined = Option.getOrUndefined(HashMap.get(NUMERIC, expr.fn));
  if (orUndefined === undefined) throw new ParseError(`unknown function ${expr.fn}()`, 0);
  return { _tag: "Numeric", values: numeric(arg).map(orUndefined) };
};

/** Keeps rows `rows` of a value. */
export const subset = (value: Value, rows: Int32Array): Value =>
  Predicate.isTagged(value, "Numeric")
    ? { _tag: "Numeric", values: Float64Array.from(rows, (row) => value.values[row]!) }
    : { ...value, codes: Int32Array.from(rows, (row) => value.codes[row]!) };

/** A block of columns over the rows, with names. */
interface Block {
  readonly names: ReadonlyArray<string>;
  /** Column-major: one array per column. */
  readonly columns: ReadonlyArray<Float64Array>;
}

const pieces = (
  name: string,
  value: Value,
  coding: 1 | 2,
  contrast: "treatment" | "sum",
): Block => {
  if (Predicate.isTagged(value, "Numeric")) return { names: [name], columns: [value.values] };
  const { levels, codes } = value;
  if (levels.length < 2) throw new ParseError(`${name} needs at least two levels for contrasts`, 0);
  if (coding === 2)
    return {
      names: levels.map((level) => name + level),
      columns: levels.map((_, index) =>
        Float64Array.from(codes, (amount) => (amount === index ? 1 : 0)),
      ),
    };
  if (contrast === "sum") {
    const last = levels.length - 1;
    return {
      names: levels.slice(0, last).map((_, index) => `${name}${index + 1}`),
      columns: levels
        .slice(0, last)
        .map((_, index) =>
          Float64Array.from(codes, (amount) => (amount === index ? 1 : amount === last ? -1 : 0)),
        ),
    };
  }
  return {
    names: levels.slice(1).map((level) => name + level),
    columns: levels
      .slice(1)
      .map((_, index) => Float64Array.from(codes, (amount) => (amount === index + 1 ? 1 : 0))),
  };
};

/** The columns of one term: its variables' blocks multiplied, the first varying fastest. */
const product = (blocks: ReadonlyArray<Block>): Block =>
  blocks.reduce((acc, block) => ({
    names: block.names.flatMap((bn) => acc.names.map((an) => `${an}:${bn}`)),
    columns: block.columns.flatMap((bc) =>
      acc.columns.map((ac) => ac.map((value, index) => value * bc[index]! + 0)),
    ),
  }));

export interface Matrix {
  readonly names: ReadonlyArray<string>;
  readonly assign: ReadonlyArray<number>;
  /** Row-major `n × p`. */
  readonly data: Float64Array;
  readonly labels: ReadonlyArray<string>;
}

/** R's `model.matrix` for ordered `terms` over the variables `values` (by index), named `names`. */
export const modelMatrix = (
  terms: ReadonlyArray<Term>,
  intercept: boolean,
  values: ReadonlyArray<Value>,
  names: ReadonlyArray<string>,
  count: number,
  settings: Settings,
): Matrix => {
  const codes = terms.map((term, index) => term.map((value) => code(terms, index, value)));
  if (!intercept)
    outer: for (let row = 0; row < terms.length; row++)
      for (let column = 0; column < terms[row]!.length; column++)
        if (Predicate.isTagged(values[terms[row]![column]!]!, "Factor")) {
          codes[row]![column] = 2;
          break outer;
        }
  const blocks: Array<Block & { readonly term: number }> = intercept
    ? [{ names: ["(Intercept)"], columns: [new Float64Array(count).fill(1)], term: 0 }]
    : [];
  terms.forEach((term, index) => {
    const block = product(
      term.map((value, column) =>
        pieces(
          names[value]!,
          values[value]!,
          codes[index]![column]!,
          settings.contrasts[names[value]!] ?? "treatment",
        ),
      ),
    );
    blocks.push({ ...block, term: index + 1 });
  });
  const columns = blocks.flatMap((block) => block.columns);
  const length = columns.length;
  const data = new Float64Array(count * length);
  columns.forEach((column, index) =>
    column.forEach((value, row) => (data[row * length + index] = value)),
  );
  return {
    names: blocks.flatMap((block) => block.names),
    assign: blocks.flatMap((block) => block.columns.map(() => block.term)),
    data,
    labels: terms.map((term) => term.map((value) => names[value]!).join(":")),
  };
};
