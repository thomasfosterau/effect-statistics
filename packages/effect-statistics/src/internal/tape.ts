/**
 * The reverse-mode tape: node values, and each node's parents with the
 * partial derivatives towards them, in growable typed arrays. Recording a
 * node writes into the arrays (doubling them when full); nothing is
 * allocated per operation once they have grown.
 *
 * @internal
 */

export interface Tape {
  values: Float64Array;
  adjoints: Float64Array;
  /** Node `i`'s edges are `starts[i] … starts[i + 1] − 1`. */
  starts: Int32Array;
  parents: Int32Array;
  partials: Float64Array;
  size: number;
  edges: number;
}

export const make = (capacity = 256): Tape => ({
  values: new Float64Array(capacity),
  adjoints: new Float64Array(capacity),
  starts: new Int32Array(capacity + 1),
  parents: new Int32Array(capacity * 2),
  partials: new Float64Array(capacity * 2),
  size: 0,
  edges: 0,
});

export const reset = (t: Tape): void => {
  t.size = 0;
  t.edges = 0;
};

const grow = <A extends Float64Array | Int32Array>(
  a: A,
  length: number,
  make: (n: number) => A,
): A => {
  if (length <= a.length) return a;
  const next = make(Math.max(length, 2 * a.length));
  next.set(a);
  return next;
};

const reserve = (t: Tape, edges: number): void => {
  const nodes = t.size + 1;
  t.values = grow(t.values, nodes, (n) => new Float64Array(n));
  t.adjoints = grow(t.adjoints, nodes, (n) => new Float64Array(n));
  t.starts = grow(t.starts, nodes + 1, (n) => new Int32Array(n));
  t.parents = grow(t.parents, t.edges + edges, (n) => new Int32Array(n));
  t.partials = grow(t.partials, t.edges + edges, (n) => new Float64Array(n));
};

const close = (t: Tape, value: number): number => {
  const i = t.size;
  t.values[i] = value;
  t.size = i + 1;
  t.starts[t.size] = t.edges;
  return i;
};

const edge = (t: Tape, parent: number, partial: number): void => {
  t.parents[t.edges] = parent;
  t.partials[t.edges] = partial;
  t.edges += 1;
};

/** A node with no parents: an input or a constant. */
export const leaf = (t: Tape, value: number): number => {
  reserve(t, 0);
  t.starts[t.size] = t.edges;
  return close(t, value);
};

export const unary = (t: Tape, value: number, a: number, da: number): number => {
  reserve(t, 1);
  t.starts[t.size] = t.edges;
  edge(t, a, da);
  return close(t, value);
};

export const binary = (
  t: Tape,
  value: number,
  a: number,
  da: number,
  b: number,
  db: number,
): number => {
  reserve(t, 2);
  t.starts[t.size] = t.edges;
  edge(t, a, da);
  edge(t, b, db);
  return close(t, value);
};

/** A node over many parents, with `partial(k)` towards `parents[k]`. */
export const nary = (
  t: Tape,
  value: number,
  parents: ArrayLike<number>,
  partial: (k: number) => number,
): number => {
  reserve(t, parents.length);
  t.starts[t.size] = t.edges;
  for (let k = 0; k < parents.length; k++) edge(t, parents[k]!, partial(k));
  return close(t, value);
};

/** Back-propagates from `output`: afterwards `adjoints[i]` is `∂output/∂node i`. */
export const backward = (t: Tape, output: number): void => {
  t.adjoints.fill(0, 0, t.size);
  t.adjoints[output] = 1;
  for (let i = output; i >= 0; i--) {
    const g = t.adjoints[i]!;
    if (g === 0) continue;
    for (let e = t.starts[i]!; e < t.starts[i + 1]!; e++)
      t.adjoints[t.parents[e]!]! += g * t.partials[e]!;
  }
};
