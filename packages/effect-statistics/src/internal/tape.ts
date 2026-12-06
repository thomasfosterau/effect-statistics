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

const grown = <A extends Float64Array | Int32Array>(a: A, next: A): A => {
  next.set(a);
  return next;
};

/** Makes room for one more node with `edges` edges, doubling whichever arrays are full. */
const reserve = (t: Tape, edges: number): void => {
  if (t.size + 1 >= t.values.length) {
    const n = 2 * t.values.length;
    t.values = grown(t.values, new Float64Array(n));
    t.adjoints = new Float64Array(n);
    t.starts = grown(t.starts, new Int32Array(n + 1));
  }
  if (t.edges + edges > t.parents.length) {
    const n = Math.max(t.edges + edges, 2 * t.parents.length);
    t.parents = grown(t.parents, new Int32Array(n));
    t.partials = grown(t.partials, new Float64Array(n));
  }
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
