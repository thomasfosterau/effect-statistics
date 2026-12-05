/** Kernels for low-discrepancy sequences and discrepancy measures. */
import type { Source } from "../Distribution.ts";
import { INITIAL, POLYNOMIALS } from "./sobolTable.ts";

const SOBOL_BITS = 30;
export const SOBOL_DIMENSIONS = 1024;

/** One dimension's direction numbers from its initial values, by the primitive polynomial's recurrence. */
const extend = (row: Uint32Array, poly: number, initial: string): void => {
  const m = Math.floor(Math.log2(poly));
  const init = initial.split(",");
  for (let j = 0; j < m; j++) row[j] = Number.parseInt(init[j]!, 36);
  for (let j = m; j < row.length; j++) {
    let next = row[j - m]!;
    for (let k = 0; k < m; k++) {
      if ((poly >> (m - 1 - k)) & 1) next ^= 2 ** (k + 1) * row[j - k - 1]!;
    }
    row[j] = next;
  }
};

/** Sobol direction numbers `v[d · bits + j]`, scaled to `bits` bits, as SciPy builds them. */
export const directions = (dimension: number): Uint32Array => {
  const bits = SOBOL_BITS;
  const polys = POLYNOMIALS.split(",");
  const initial = INITIAL.split(";");
  const v = new Uint32Array(dimension * bits);
  for (let j = 0; j < bits; j++) v[j] = 1;
  for (let d = 1; d < dimension; d++) {
    extend(v.subarray(d * bits, (d + 1) * bits), Number.parseInt(polys[d]!, 36), initial[d]!);
  }
  for (let d = 0; d < dimension; d++) {
    for (let j = 0; j < bits; j++) v[d * bits + j] = v[d * bits + j]! * 2 ** (bits - 1 - j);
  }
  return v;
};

/** The parity of the set bits of `x`. */
const parity = (x: number): number => {
  let p = x;
  p ^= p >>> 16;
  p ^= p >>> 8;
  p ^= p >>> 4;
  p ^= p >>> 2;
  p ^= p >>> 1;
  return p & 1;
};

/** A binary matrix (as rows of bits, top row the highest bit) times the bit vector `x`. */
const binaryTimes = (rows: Uint32Array, x: number): number => {
  let out = 0;
  for (let r = 0; r < rows.length; r++) if (parity(rows[r]! & x)) out += 2 ** (rows.length - 1 - r);
  return out;
};

/** Owen-style linear matrix scrambling plus a digital shift, applied to direction numbers in place; returns the shift. */
export const scramble = (v: Uint32Array, dimension: number, source: Source): Uint32Array => {
  const bits = SOBOL_BITS;
  const shift = new Uint32Array(dimension);
  for (let d = 0; d < dimension; d++) {
    shift[d] = Math.floor(source.nextDouble() * 2 ** bits);
    // A random lower-triangular binary matrix with a unit diagonal, as rows (bit `bits − 1 − r` is row r's diagonal).
    const rows = new Uint32Array(bits);
    for (let r = 0; r < bits; r++) {
      let row = 2 ** (bits - 1 - r);
      for (let c = 0; c < r; c++) if (source.nextDouble() < 0.5) row += 2 ** (bits - 1 - c);
      rows[r] = row;
    }
    for (let j = 0; j < bits; j++) v[d * bits + j] = binaryTimes(rows, v[d * bits + j]!);
  }
  return shift;
};

/** The position (from 0) of the lowest zero bit of `n`. */
const lowestZeroBit = (n: number): number => {
  let k = 0;
  while (Math.floor(n / 2 ** k) % 2 === 1) k++;
  return k;
};

/** Writes Sobol points `from … from + count − 1` into `out` (row-major), by Gray code from point 0. */
export const sobolPoints = (
  v: Uint32Array,
  shift: Uint32Array,
  dimension: number,
  from: number,
  count: number,
  out: Float64Array,
): Float64Array => {
  const bits = SOBOL_BITS;
  const scale = 2 ** -bits;
  const quasi = Uint32Array.from(shift);
  // Point `from` directly: the directions of the set bits of its Gray code.
  const gray = from ^ Math.floor(from / 2);
  for (let k = 0; k < bits && 2 ** k <= gray; k++) {
    if (Math.floor(gray / 2 ** k) % 2 === 1) {
      for (let d = 0; d < dimension; d++) quasi[d] = (quasi[d]! ^ v[d * bits + k]!) >>> 0;
    }
  }
  for (let i = 0; i < count; i++) {
    const l = lowestZeroBit(from + i);
    for (let d = 0; d < dimension; d++) {
      out[i * dimension + d] = quasi[d]! * scale;
      quasi[d] = (quasi[d]! ^ v[d * bits + l]!) >>> 0;
    }
  }
  return out;
};

/** The first `count` primes. */
export const primes = (count: number): Array<number> => {
  const found: Array<number> = [];
  for (let k = 2; found.length < count; k++) {
    let prime = true;
    for (const p of found) {
      if (p * p > k) break;
      if (k % p === 0) {
        prime = false;
        break;
      }
    }
    if (prime) found.push(k);
  }
  return found;
};

/** The radical inverse of `i` in `base`: its digits reflected about the point. */
export const radicalInverse = (i: number, base: number): number => {
  let result = 0;
  let f = 1 / base;
  let n = i;
  while (n > 0) {
    result += (n % base) * f;
    n = Math.floor(n / base);
    f /= base;
  }
  return result;
};

export type Discrepancy = "centered" | "wrapAround" | "mixture" | "l2Star";

/** SciPy's `qmc.discrepancy`: the squared L2 discrepancies (L2-star's square root). */
// fallow-ignore-next-line complexity -- four closed forms over the same double sum
export const discrepancy = (x: Float64Array, n: number, d: number, method: Discrepancy): number => {
  let single = 0;
  let pairs = 0;
  for (let i = 0; i < n; i++) {
    let p = 1;
    for (let k = 0; k < d; k++) {
      const u = x[i * d + k]!;
      const a = Math.abs(u - 0.5);
      p *=
        method === "centered"
          ? 1 + 0.5 * a - 0.5 * a * a
          : method === "mixture"
            ? 5 / 3 - 0.25 * a - 0.25 * a * a
            : 1 - u * u;
    }
    single += p;
    for (let j = 0; j < n; j++) {
      let q = 1;
      for (let k = 0; k < d; k++) {
        const u = x[i * d + k]!;
        const w = x[j * d + k]!;
        const diff = Math.abs(u - w);
        const a = Math.abs(u - 0.5);
        const b = Math.abs(w - 0.5);
        q *=
          method === "centered"
            ? 1 + 0.5 * a + 0.5 * b - 0.5 * diff
            : method === "wrapAround"
              ? 1.5 - diff * (1 - diff)
              : method === "mixture"
                ? 15 / 8 - 0.25 * a - 0.25 * b - 0.75 * diff + 0.5 * diff * diff
                : 1 - Math.max(u, w);
      }
      pairs += q;
    }
  }
  if (method === "centered") return (13 / 12) ** d - (2 / n) * single + pairs / (n * n);
  if (method === "wrapAround") return -((4 / 3) ** d) + pairs / (n * n);
  if (method === "mixture") return (19 / 12) ** d - (2 / n) * single + pairs / (n * n);
  return Math.sqrt(3 ** -d - (2 ** (1 - d) / n) * single + pairs / (n * n));
};
