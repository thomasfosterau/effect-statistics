/** Resampling kernels: indices drawn into reusable buffers, and exact enumerations. */
import type { Source } from "../Distribution.ts";

/** Fills `out` with `out.length` indices drawn uniformly from 0 … n − 1, with replacement. */
export const drawIndices = (source: Source, n: number, out: Int32Array): Int32Array => {
  for (let i = 0; i < out.length; i++) out[i] = Math.floor(source.nextDouble() * n);
  return out;
};

/** Resets `out` to the identity, then shuffles it (Fisher–Yates). */
export const shuffle = (source: Source, out: Int32Array): Int32Array => {
  for (let i = 0; i < out.length; i++) out[i] = i;
  for (let i = out.length - 1; i > 0; i--) {
    const j = Math.floor(source.nextDouble() * (i + 1));
    const t = out[i]!;
    out[i] = out[j]!;
    out[j] = t;
  }
  return out;
};

/** Fills `out` with fair coin flips. */
export const flips = (source: Source, out: Uint8Array): Uint8Array => {
  for (let i = 0; i < out.length; i++) out[i] = source.nextDouble() < 0.5 ? 1 : 0;
  return out;
};

/** Every leave-one-out index set of 0 … n − 1, passed in turn to `f`. */
export const leaveOneOut = (n: number, f: (indices: Int32Array) => number): Float64Array => {
  const values = new Float64Array(n);
  const indices = new Int32Array(n - 1);
  for (let left = 0; left < n; left++) {
    for (let i = 0, k = 0; i < n; i++) if (i !== left) indices[k++] = i;
    values[left] = f(indices);
  }
  return values;
};

/**
 * Every split of 0 … m + n − 1 into a first group of m and the rest, each
 * written as an arrangement (the first group's indices, ascending, then the
 * rest's) and passed to `f`.
 */
export const splits = (
  m: number,
  n: number,
  f: (arrangement: Int32Array) => number,
): Float64Array => {
  const total = m + n;
  const chosen = Int32Array.from({ length: m }, (_, i) => i);
  const arrangement = new Int32Array(total);
  const values: Array<number> = [];
  for (;;) {
    let a = 0;
    let b = m;
    for (let i = 0, c = 0; i < total; i++) {
      if (c < m && chosen[c] === i) {
        arrangement[a++] = i;
        c++;
      } else arrangement[b++] = i;
    }
    values.push(f(arrangement));
    let i = m - 1;
    while (i >= 0 && chosen[i] === total - m + i) i--;
    if (i < 0) break;
    chosen[i] = chosen[i]! + 1;
    for (let j = i + 1; j < m; j++) chosen[j] = chosen[j - 1]! + 1;
  }
  return Float64Array.from(values);
};

/** Every one of the 2ⁿ patterns of flips, passed to `f`. */
export const allFlips = (n: number, f: (flipped: Uint8Array) => number): Float64Array => {
  const count = 2 ** n;
  const flipped = new Uint8Array(n);
  const values = new Float64Array(count);
  for (let k = 0; k < count; k++) {
    for (let i = 0; i < n; i++) flipped[i] = (k >>> i) & 1;
    values[k] = f(flipped);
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
  for (let i = 0; i < values.length; i++) {
    const v = values[i]!;
    if (side === "less" ? v <= observed + gamma : v >= observed - gamma) count++;
  }
  return (count + adjustment) / (values.length + adjustment);
};

/** The fraction of `values` below `x`, counting ties as half (SciPy's `percentileofscore`, kind "mean"). */
export const fractionBelow = (values: ArrayLike<number>, x: number): number => {
  let count = 0;
  for (let i = 0; i < values.length; i++) {
    if (values[i]! < x) count += 2;
    else if (values[i] === x) count += 1;
  }
  return count / (2 * values.length);
};

/** The acceleration of a BCa interval from jackknife values. */
export const acceleration = (jackknife: ArrayLike<number>): number => {
  const n = jackknife.length;
  let mean = 0;
  for (let i = 0; i < n; i++) mean += jackknife[i]!;
  mean /= n;
  let num = 0;
  let den = 0;
  for (let i = 0; i < n; i++) {
    const u = mean - jackknife[i]!;
    num += u * u * u;
    den += u * u;
  }
  return num / (6 * den ** 1.5);
};
