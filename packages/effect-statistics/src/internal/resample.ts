/** Resampling kernels: indices drawn into reusable buffers, and exact enumerations. */
import type { Source } from "../Distribution.ts";

/** Fills `out` with `out.length` indices drawn uniformly from 0 … n − 1, with replacement. */
export const drawIndices = (source: Source, count: number, out: Int32Array): Int32Array => {
  for (let row = 0; row < out.length; row++) out[row] = Math.floor(source.nextDouble() * count);
  return out;
};

/** Resets `out` to the identity, then shuffles it (Fisher–Yates). */
export const shuffle = (source: Source, out: Int32Array): Int32Array => {
  for (let row = 0; row < out.length; row++) out[row] = row;
  for (let row = out.length - 1; row > 0; row--) {
    const whole = Math.floor(source.nextDouble() * (row + 1));
    const outEntry = out[row]!;
    out[row] = out[whole]!;
    out[whole] = outEntry;
  }
  return out;
};

/** Fills `out` with fair coin flips. */
export const flips = (source: Source, out: Uint8Array): Uint8Array => {
  for (let row = 0; row < out.length; row++) out[row] = source.nextDouble() < 0.5 ? 1 : 0;
  return out;
};

/** Every leave-one-out index set of 0 … n − 1, passed in turn to `f`. */
export const leaveOneOut = (
  count: number,
  transform: (indices: Int32Array) => number,
): Float64Array => {
  const values = new Float64Array(count);
  const indices = new Int32Array(count - 1);
  for (let left = 0; left < count; left++) {
    for (let row = 0, inner = 0; row < count; row++) if (row !== left) indices[inner++] = row;
    values[left] = transform(indices);
  }
  return values;
};

/**
 * Every split of 0 … m + n − 1 into a first group of m and the rest, each
 * written as an arrangement (the first group's indices, ascending, then the
 * rest's) and passed to `transform`.
 */
export const splits = (
  size: number,
  count: number,
  transform: (arrangement: Int32Array) => number,
): Float64Array => {
  const total = size + count;
  const chosen = Int32Array.from({ length: size }, (_, row) => row);
  const arrangement = new Int32Array(total);
  const values: Array<number> = [];
  for (;;) {
    let first = 0;
    let second = size;
    for (let row = 0, column = 0; row < total; row++) {
      if (column < size && chosen[column] === row) {
        arrangement[first++] = row;
        column++;
      } else arrangement[second++] = row;
    }
    values.push(transform(arrangement));
    let difference = size - 1;
    while (difference >= 0 && chosen[difference] === total - size + difference) difference--;
    if (difference < 0) break;
    chosen[difference] = chosen[difference]! + 1;
    for (let column = difference + 1; column < size; column++)
      chosen[column] = chosen[column - 1]! + 1;
  }
  return Float64Array.from(values);
};

/** Every one of the 2ⁿ patterns of flips, passed to `transform`. */
export const allFlips = (
  total: number,
  transform: (flipped: Uint8Array) => number,
): Float64Array => {
  const count = 2 ** total;
  const flipped = new Uint8Array(total);
  const values = new Float64Array(count);
  for (let inner = 0; inner < count; inner++) {
    for (let row = 0; row < total; row++) flipped[row] = (inner >>> row) & 1;
    values[inner] = transform(flipped);
  }
  return values;
};

/** SciPy's p-value from a null distribution, with its tolerance for rounding and the +1 for a random one. */
export const nullTail = (
  values: Float64Array,
  observed: number,
  side: "less" | "greater",
  adjustment: number,
): number => {
  const gamma = Math.abs(observed) * 2.220446049250313e-14;
  let count = 0;
  for (let row = 0; row < values.length; row++) {
    const value = values[row]!;
    if (side === "less" ? value <= observed + gamma : value >= observed - gamma) count++;
  }
  return (count + adjustment) / (values.length + adjustment);
};

/** The fraction of `values` below `value`, counting ties as half (SciPy's `percentileofscore`, kind "mean"). */
export const fractionBelow = (values: ArrayLike<number>, value: number): number => {
  let count = 0;
  for (let row = 0; row < values.length; row++) {
    if (values[row]! < value) count += 2;
    else if (values[row] === value) count += 1;
  }
  return count / (2 * values.length);
};

/** The acceleration of a BCa interval from jackknife values. */
export const acceleration = (jackknife: ArrayLike<number>): number => {
  const count = jackknife.length;
  let mean = 0;
  for (let row = 0; row < count; row++) mean += jackknife[row]!;
  mean /= count;
  let num = 0;
  let den = 0;
  for (let row = 0; row < count; row++) {
    const difference = mean - jackknife[row]!;
    num += difference * difference * difference;
    den += difference * difference;
  }
  return num / (6 * den ** 1.5);
};
