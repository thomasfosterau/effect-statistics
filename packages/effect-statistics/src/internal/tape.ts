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

export const reset = (tape: Tape): void => {
  tape.size = 0;
  tape.edges = 0;
};

const grown = <A extends Float64Array | Int32Array>(value: A, next: A): A => {
  next.set(value);
  return next;
};

/** Makes room for one more node with `edges` edges, doubling whichever arrays are full. */
const reserve = (tape: Tape, edges: number): void => {
  if (tape.size + 1 >= tape.values.length) {
    const product = 2 * tape.values.length;
    tape.values = grown(tape.values, new Float64Array(product));
    tape.adjoints = new Float64Array(product);
    tape.starts = grown(tape.starts, new Int32Array(product + 1));
  }
  if (tape.edges + edges > tape.parents.length) {
    const largest = Math.max(tape.edges + edges, 2 * tape.parents.length);
    tape.parents = grown(tape.parents, new Int32Array(largest));
    tape.partials = grown(tape.partials, new Float64Array(largest));
  }
};

const close = (tape: Tape, value: number): number => {
  const size = tape.size;
  tape.values[size] = value;
  tape.size = size + 1;
  tape.starts[tape.size] = tape.edges;
  return size;
};

const edge = (tape: Tape, parent: number, partial: number): void => {
  tape.parents[tape.edges] = parent;
  tape.partials[tape.edges] = partial;
  tape.edges += 1;
};

/** A node with no parents: an input or a constant. */
export const leaf = (tape: Tape, value: number): number => {
  reserve(tape, 0);
  tape.starts[tape.size] = tape.edges;
  return close(tape, value);
};

export const unary = (tape: Tape, value: number, amount: number, da: number): number => {
  reserve(tape, 1);
  tape.starts[tape.size] = tape.edges;
  edge(tape, amount, da);
  return close(tape, value);
};

export const binary = (
  tape: Tape,
  value: number,
  first: number,
  da: number,
  second: number,
  db: number,
): number => {
  reserve(tape, 2);
  tape.starts[tape.size] = tape.edges;
  edge(tape, first, da);
  edge(tape, second, db);
  return close(tape, value);
};

/** A node over many parents, with `partial(k)` towards `parents[k]`. */
export const nary = (
  tape: Tape,
  value: number,
  parents: ArrayLike<number>,
  partial: (k: number) => number,
): number => {
  reserve(tape, parents.length);
  tape.starts[tape.size] = tape.edges;
  for (let inner = 0; inner < parents.length; inner++) edge(tape, parents[inner]!, partial(inner));
  return close(tape, value);
};

/** Back-propagates from `output`: afterwards `adjoints[i]` is `∂output/∂node i`. */
export const backward = (tape: Tape, output: number): void => {
  tape.adjoints.fill(0, 0, tape.size);
  tape.adjoints[output] = 1;
  for (let row = output; row >= 0; row--) {
    const adjoint = tape.adjoints[row]!;
    if (adjoint === 0) continue;
    for (let index = tape.starts[row]!; index < tape.starts[row + 1]!; index++)
      tape.adjoints[tape.parents[index]!]! += adjoint * tape.partials[index]!;
  }
};
