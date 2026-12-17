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
  let i = 0;
  while (i < text.length) {
    const c = text[i]!;
    if (/\s/.test(c)) {
      i++;
      continue;
    }
    const number = /^(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?/.exec(text.slice(i));
    if (number !== null) {
      tokens.push({ kind: "num", text: number[0], at: i });
      i += number[0].length;
      continue;
    }
    if (c === "`") {
      const close = text.indexOf("`", i + 1);
      if (close < 0) throw new ParseError("unclosed backquote", i);
      tokens.push({ kind: "name", text: text.slice(i + 1, close), at: i });
      i = close + 1;
      continue;
    }
    const name = /^[A-Za-z_.][A-Za-z0-9_.]*/.exec(text.slice(i));
    if (name !== null) {
      tokens.push({ kind: "name", text: name[0], at: i });
      i += name[0].length;
      continue;
    }
    const op = OPERATORS.find((o) => text.startsWith(o, i));
    if (op === undefined) throw new ParseError(`unexpected "${c}"`, i);
    tokens.push({ kind: "op", text: op, at: i });
    i += op.length;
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
  let k = 0;
  const peek = () => tokens[k]!;
  const isOp = (...ops: ReadonlyArray<string>) => peek().kind === "op" && ops.includes(peek().text);
  const consume = (op: string) => {
    if (!isOp(op)) throw new ParseError(`expected "${op}"`, peek().at);
    k++;
  };
  const binary = (next: () => Expr, ops: ReadonlyArray<string>) => (): Expr => {
    let left = next();
    while (isOp(...ops)) {
      const op = tokens[k++]!.text;
      left = { _tag: "Binary", op, left, right: next() };
    }
    return left;
  };
  const primary = (): Expr => {
    const t = peek();
    if (t.kind === "num") {
      k++;
      return { _tag: "Num", value: Number(t.text), text: t.text };
    }
    if (t.kind === "name") {
      k++;
      if (!isOp("(")) return { _tag: "Var", name: t.text };
      k++;
      const args: Array<Expr> = [];
      if (!isOp(")")) {
        args.push(bar());
        while (isOp(",")) {
          k++;
          args.push(bar());
        }
      }
      consume(")");
      return { _tag: "Call", fn: t.text, args };
    }
    if (isOp("(")) {
      k++;
      const inner = bar();
      consume(")");
      return { _tag: "Paren", inner };
    }
    throw new ParseError(
      t.kind === "end" ? "unexpected end of formula" : `unexpected "${t.text}"`,
      t.at,
    );
  };
  const power = (): Expr => {
    const base = primary();
    if (!isOp("^")) return base;
    k++;
    return { _tag: "Binary", op: "^", left: base, right: unary() };
  };
  const unary = (): Expr => {
    if (isOp("-", "+")) {
      const op = tokens[k++]!.text;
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
export const deparse = (e: Expr): string => {
  if (Predicate.isTagged(e, "Num")) return e.text;
  if (Predicate.isTagged(e, "Var"))
    return /^[A-Za-z.][A-Za-z0-9_.]*$/.test(e.name) ? e.name : `\`${e.name}\``;
  if (Predicate.isTagged(e, "Call")) return `${e.fn}(${e.args.map(deparse).join(", ")})`;
  if (Predicate.isTagged(e, "Paren")) return `(${deparse(e.inner)})`;
  if (Predicate.isTagged(e, "Unary")) return `${e.op}${deparse(e.operand)}`;
  const tight = e.op === "^" || e.op === ":";
  const side = (x: Expr, right: boolean) => {
    const inner = deparse(x);
    if (!Predicate.isTagged(x, "Binary")) return inner;
    const p = Option.getOrElse(HashMap.get(PRECEDENCE, x.op), () => 0);
    const q = Option.getOrElse(HashMap.get(PRECEDENCE, e.op), () => 0);
    return p < q || (p === q && right && !tight) ? `(${inner})` : inner;
  };
  return `${side(e.left, false)}${tight ? e.op : ` ${e.op} `}${side(e.right, true)}`;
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

const key = (t: Term) => t.join(",");

const union = (a: ReadonlyArray<Term>, b: ReadonlyArray<Term>): Array<Term> => {
  const seen = MutableHashSet.fromIterable(a.map(key));
  return [
    ...a,
    ...b.filter((t) => {
      if (MutableHashSet.has(seen, key(t))) return false;
      MutableHashSet.add(seen, key(t));
      return true;
    }),
  ];
};

const cross = (a: ReadonlyArray<Term>, b: ReadonlyArray<Term>): Array<Term> =>
  union(
    [],
    a.flatMap((x) => b.map((y) => Array.sort(Array.dedupe([...x, ...y]), Order.Number))),
  );

const EMPTY: Terms = { terms: [], intercept: Option.none(), bars: [] };

/**
 * Expands a right-hand side into terms over variable indices, interning each
 * variable's deparsed name with `intern`.
 */
// fallow-ignore-next-line complexity -- one case per formula operator
export const expand = (e: Expr, intern: (v: Expr) => number): Terms => {
  if (Predicate.isTagged(e, "Num")) {
    if (e.value === 1) return { ...EMPTY, intercept: Option.some(true) };
    if (e.value === 0) return { ...EMPTY, intercept: Option.some(false) };
    throw new ParseError(`a number in a formula must be 0 or 1, not ${e.text}`, 0);
  }
  if (Predicate.isTagged(e, "Paren")) {
    if (Predicate.isTagged(e.inner, "Binary") && (e.inner.op === "|" || e.inner.op === "||"))
      return {
        ...EMPTY,
        bars: [{ lhs: e.inner.left, group: e.inner.right, separate: e.inner.op === "||" }],
      };
    return expand(e.inner, intern);
  }
  if (Predicate.isTagged(e, "Var") || Predicate.isTagged(e, "Call"))
    return { ...EMPTY, terms: [[intern(e)]] };
  if (Predicate.isTagged(e, "Unary")) {
    const inner = expand(e.operand, intern);
    if (e.op === "+") return inner;
    return { terms: [], intercept: Option.map(inner.intercept, (b) => !b), bars: [] };
  }
  const left = expand(e.left, intern);
  if (e.op === "^") {
    if (!Predicate.isTagged(e.right, "Num"))
      throw new ParseError("the power in a formula must be a number", 0);
    const degree = e.right.value;
    let terms = left.terms;
    for (let d = 1; d < degree; d++) terms = union(terms, cross(terms, left.terms));
    return { ...left, terms: terms.filter((t) => t.length <= degree) };
  }
  const right = expand(e.right, intern);
  const bars = [...left.bars, ...right.bars];
  if (e.op === "+")
    return {
      terms: union(left.terms, right.terms),
      intercept: Option.orElse(right.intercept, () => left.intercept),
      bars,
    };
  if (e.op === "-") {
    const drop = MutableHashSet.fromIterable(right.terms.map(key));
    return {
      terms: left.terms.filter((t) => !MutableHashSet.has(drop, key(t))),
      intercept: Option.match(right.intercept, {
        onNone: () => left.intercept,
        onSome: (b) => (b ? Option.some(false) : left.intercept),
      }),
      bars: left.bars,
    };
  }
  if (e.op === ":")
    return { terms: cross(left.terms, right.terms), intercept: Option.none(), bars };
  if (e.op === "*")
    return {
      terms: union(union(left.terms, right.terms), cross(left.terms, right.terms)),
      intercept: Option.none(),
      bars,
    };
  if (e.op === "/") {
    const all = [Array.sort(Array.dedupe(left.terms.flat()), Order.Number)];
    return { terms: union(left.terms, cross(all, right.terms)), intercept: Option.none(), bars };
  }
  throw new ParseError(`"${e.op}" belongs inside parentheses`, 0);
};

/** Terms by degree, keeping the order of appearance within a degree, as R's `terms`. */
export const ordered = (terms: ReadonlyArray<Term>): Array<Term> =>
  terms
    .map((t, i) => ({ t, i }))
    .sort((a, b) => a.t.length - b.t.length || a.i - b.i)
    .map(({ t }) => t);

/**
 * R's `TermCode`: whether variable `v` of `term` is coded by contrasts
 * (`1`) or by indicators (`2`): contrasts when the term without `v` is empty
 * or contained in an earlier term.
 */
const code = (terms: ReadonlyArray<Term>, index: number, v: number): 1 | 2 => {
  const rest = terms[index]!.filter((u) => u !== v);
  if (Array.isReadonlyArrayEmpty(rest)) return 1;
  for (let j = 0; j < index; j++) if (rest.every((u) => terms[j]!.includes(u))) return 1;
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
    (x: number) =>
      Math.abs(x % 1) === 0.5 && Math.round(x) % 2 !== 0 ? Math.round(x) - 1 : Math.round(x),
  ],
  ["exp", Math.exp],
  ["expm1", Math.expm1],
  ["sqrt", Math.sqrt],
  ["abs", Math.abs],
);

const ARITHMETIC = HashMap.make<ReadonlyArray<readonly [string, (a: number, b: number) => number]>>(
  ["+", (a, b) => a + b],
  ["-", (a, b) => a - b],
  ["*", (a, b) => a * b],
  ["/", (a, b) => a / b],
  ["^", (a, b) => a ** b],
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
  const index = MutableHashMap.make(...levels.map((l, i) => [l, i] as const));
  const codes = Int32Array.from(labels, (l) => {
    const c = Option.getOrUndefined(MutableHashMap.get(index, l));
    if (c === undefined) throw new ParseError(`${name} has a value "${l}" outside its levels`, 0);
    return c;
  });
  return { _tag: "Factor", levels, codes };
};

/** Evaluates a variable expression over every row of `data`. */
// fallow-ignore-next-line complexity -- one case per expression form
export const evaluate = (
  e: Expr,
  data: Readonly<Record<string, Column>>,
  n: number,
  settings: Settings,
): Value => {
  const name = deparse(e);
  const order = Option.fromUndefinedOr(settings.levels[name]);
  const numeric = (x: Expr): Float64Array => {
    const v = evaluate(x, data, n, settings);
    if (Predicate.isTagged(v, "Factor"))
      throw new ParseError(`${deparse(x)} is categorical, so arithmetic on it is undefined`, 0);
    return v.values;
  };
  if (Predicate.isTagged(e, "Num"))
    return { _tag: "Numeric", values: new Float64Array(n).fill(e.value) };
  if (Predicate.isTagged(e, "Var")) {
    const column = data[e.name];
    if (column === undefined) throw new ParseError(`no column named ${e.name}`, 0);
    if (column.length !== n)
      throw new ParseError(`column ${e.name} has ${column.length} rows, not ${n}`, 0);
    const first = column[0];
    const labels = (f: (v: Column[number]) => string) =>
      globalThis.Array.from({ length: n }, (_, i) => f(column[i]!));
    if (Predicate.isString(first)) return factor(name, labels(String), order, false);
    if (Predicate.isBoolean(first))
      return factor(
        name,
        labels((v) => (v === true ? "TRUE" : "FALSE")),
        Option.orElse(order, () => Option.some(["FALSE", "TRUE"])),
        false,
      );
    if (Option.isSome(order)) return factor(name, labels(String), order, true);
    return {
      _tag: "Numeric",
      values: Float64Array.from({ length: n }, (_, i) => Number(column[i])),
    };
  }
  if (Predicate.isTagged(e, "Paren")) return evaluate(e.inner, data, n, settings);
  if (Predicate.isTagged(e, "Unary")) {
    const v = numeric(e.operand);
    return { _tag: "Numeric", values: e.op === "-" ? v.map((x) => -x) : v };
  }
  if (Predicate.isTagged(e, "Binary")) {
    const f = Option.getOrUndefined(HashMap.get(ARITHMETIC, e.op));
    if (f === undefined) throw new ParseError(`"${e.op}" is not arithmetic`, 0);
    const a = numeric(e.left);
    const b = numeric(e.right);
    return { _tag: "Numeric", values: a.map((x, i) => f(x, b[i]!)) };
  }
  const [arg] = e.args;
  if (arg === undefined || e.args.length !== 1)
    throw new ParseError(`${e.fn}() takes one argument`, 0);
  if (e.fn === "I") return { _tag: "Numeric", values: numeric(arg) };
  if (e.fn === "factor") {
    const v = evaluate(arg, data, n, { ...settings, levels: {} });
    if (Predicate.isTagged(v, "Factor"))
      return Option.isSome(order)
        ? factor(
            name,
            globalThis.Array.from(v.codes, (c) => v.levels[c]!),
            order,
            false,
          )
        : v;
    return factor(name, globalThis.Array.from(v.values, String), order, true);
  }
  const f = Option.getOrUndefined(HashMap.get(NUMERIC, e.fn));
  if (f === undefined) throw new ParseError(`unknown function ${e.fn}()`, 0);
  return { _tag: "Numeric", values: numeric(arg).map(f) };
};

/** Keeps rows `rows` of a value. */
export const subset = (v: Value, rows: Int32Array): Value =>
  Predicate.isTagged(v, "Numeric")
    ? { _tag: "Numeric", values: Float64Array.from(rows, (i) => v.values[i]!) }
    : { ...v, codes: Int32Array.from(rows, (i) => v.codes[i]!) };

/** A block of columns over the rows, with names. */
interface Block {
  readonly names: ReadonlyArray<string>;
  /** Column-major: one array per column. */
  readonly columns: ReadonlyArray<Float64Array>;
}

const pieces = (name: string, v: Value, coding: 1 | 2, contrast: "treatment" | "sum"): Block => {
  if (Predicate.isTagged(v, "Numeric")) return { names: [name], columns: [v.values] };
  const { levels, codes } = v;
  if (levels.length < 2) throw new ParseError(`${name} needs at least two levels for contrasts`, 0);
  if (coding === 2)
    return {
      names: levels.map((l) => name + l),
      columns: levels.map((_, j) => Float64Array.from(codes, (c) => (c === j ? 1 : 0))),
    };
  if (contrast === "sum") {
    const last = levels.length - 1;
    return {
      names: levels.slice(0, last).map((_, j) => `${name}${j + 1}`),
      columns: levels
        .slice(0, last)
        .map((_, j) => Float64Array.from(codes, (c) => (c === j ? 1 : c === last ? -1 : 0))),
    };
  }
  return {
    names: levels.slice(1).map((l) => name + l),
    columns: levels.slice(1).map((_, j) => Float64Array.from(codes, (c) => (c === j + 1 ? 1 : 0))),
  };
};

/** The columns of one term: its variables' blocks multiplied, the first varying fastest. */
const product = (blocks: ReadonlyArray<Block>): Block =>
  blocks.reduce((acc, b) => ({
    names: b.names.flatMap((bn) => acc.names.map((an) => `${an}:${bn}`)),
    columns: b.columns.flatMap((bc) => acc.columns.map((ac) => ac.map((x, i) => x * bc[i]! + 0))),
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
  n: number,
  settings: Settings,
): Matrix => {
  const codes = terms.map((t, i) => t.map((v) => code(terms, i, v)));
  if (!intercept)
    outer: for (let i = 0; i < terms.length; i++)
      for (let j = 0; j < terms[i]!.length; j++)
        if (Predicate.isTagged(values[terms[i]![j]!]!, "Factor")) {
          codes[i]![j] = 2;
          break outer;
        }
  const blocks: Array<Block & { readonly term: number }> = intercept
    ? [{ names: ["(Intercept)"], columns: [new Float64Array(n).fill(1)], term: 0 }]
    : [];
  terms.forEach((t, i) => {
    const block = product(
      t.map((v, j) =>
        pieces(names[v]!, values[v]!, codes[i]![j]!, settings.contrasts[names[v]!] ?? "treatment"),
      ),
    );
    blocks.push({ ...block, term: i + 1 });
  });
  const columns = blocks.flatMap((b) => b.columns);
  const p = columns.length;
  const data = new Float64Array(n * p);
  columns.forEach((c, j) => c.forEach((x, i) => (data[i * p + j] = x)));
  return {
    names: blocks.flatMap((b) => b.names),
    assign: blocks.flatMap((b) => b.columns.map(() => b.term)),
    data,
    labels: terms.map((t) => t.map((v) => names[v]!).join(":")),
  };
};
