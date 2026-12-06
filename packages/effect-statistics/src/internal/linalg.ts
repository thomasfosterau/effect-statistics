/**
 * Dense linear algebra kernels over row-major `Float64Array`s. Each assumes
 * its shapes were checked by the public module.
 *
 * @internal
 */

import * as Arr from "effect/Array";
import * as Option from "effect/Option";
import * as Order from "effect/Order";
import * as Simd from "./simd.ts";

const EPS = 2.220446049250313e-16;

/**
 * `out = a · b` for `a` of `m × k` and `b` of `k × n`. Each output entry sums
 * `a[i, p] · b[p, j]` in order of `p`, so results don't depend on blocking.
 */
export const matmul = (
  a: Float64Array,
  b: Float64Array,
  m: number,
  k: number,
  n: number,
  out: Float64Array,
): Float64Array => {
  if (n === 1) return matvec(a, b, m, k, out);
  const m4 = m - (m % 4);
  const n4 = n - (n % 4);
  // Even a 4 × 4 product is several times faster in WebAssembly, copies included.
  if (m4 > 0 && n4 > 0 && Simd.matmulBlocks(a, b, k, n, m4, n4, out)) {
    entries(a, b, k, n, 0, m4, n4, n, out);
    entries(a, b, k, n, m4, m, 0, n, out);
    return out;
  }
  // Columns `j..j+3` of `b`, packed so the micro-kernel reads them contiguously.
  const panel = new Float64Array(4 * k);
  for (let j = 0; j < n4; j += 4) {
    for (let p = 0, q = 0; p < k; p++, q += 4) {
      const r = p * n + j;
      panel[q] = b[r]!;
      panel[q + 1] = b[r + 1]!;
      panel[q + 2] = b[r + 2]!;
      panel[q + 3] = b[r + 3]!;
    }
    for (let i = 0; i < m4; i += 4) block4x4(a, panel, k, n, i, j, out);
    for (let i = m4; i < m; i++) block1x4(a, panel, k, n, i, j, out);
  }
  entries(a, b, k, n, 0, m, n4, n, out);
  return out;
};

/** `out[i, j]` for `i` in `[i0, i1)` and `j` in `[j0, j1)`, one in-order dot product each. */
const entries = (
  a: Float64Array,
  b: Float64Array,
  k: number,
  n: number,
  i0: number,
  i1: number,
  j0: number,
  j1: number,
  out: Float64Array,
): void => {
  for (let i = i0; i < i1; i++) {
    for (let j = j0; j < j1; j++) {
      let s = 0;
      for (let p = 0, r = i * k; p < k; p++) s += a[r + p]! * b[p * n + j]!;
      out[i * n + j] = s;
    }
  }
};

/** Rows `i..i+3` by panel columns `j..j+3`, in sixteen accumulators. */
const block4x4 = (
  a: Float64Array,
  panel: Float64Array,
  k: number,
  n: number,
  i: number,
  j: number,
  out: Float64Array,
): void => {
  const r0 = i * k;
  const r1 = r0 + k;
  const r2 = r1 + k;
  const r3 = r2 + k;
  let c00 = 0;
  let c01 = 0;
  let c02 = 0;
  let c03 = 0;
  let c10 = 0;
  let c11 = 0;
  let c12 = 0;
  let c13 = 0;
  let c20 = 0;
  let c21 = 0;
  let c22 = 0;
  let c23 = 0;
  let c30 = 0;
  let c31 = 0;
  let c32 = 0;
  let c33 = 0;
  for (let p = 0, q = 0; p < k; p++, q += 4) {
    const a0 = a[r0 + p]!;
    const a1 = a[r1 + p]!;
    const a2 = a[r2 + p]!;
    const a3 = a[r3 + p]!;
    const b0 = panel[q]!;
    const b1 = panel[q + 1]!;
    const b2 = panel[q + 2]!;
    const b3 = panel[q + 3]!;
    c00 += a0 * b0;
    c01 += a0 * b1;
    c02 += a0 * b2;
    c03 += a0 * b3;
    c10 += a1 * b0;
    c11 += a1 * b1;
    c12 += a1 * b2;
    c13 += a1 * b3;
    c20 += a2 * b0;
    c21 += a2 * b1;
    c22 += a2 * b2;
    c23 += a2 * b3;
    c30 += a3 * b0;
    c31 += a3 * b1;
    c32 += a3 * b2;
    c33 += a3 * b3;
  }
  const o0 = i * n + j;
  const o1 = o0 + n;
  const o2 = o1 + n;
  const o3 = o2 + n;
  out[o0] = c00;
  out[o0 + 1] = c01;
  out[o0 + 2] = c02;
  out[o0 + 3] = c03;
  out[o1] = c10;
  out[o1 + 1] = c11;
  out[o1 + 2] = c12;
  out[o1 + 3] = c13;
  out[o2] = c20;
  out[o2 + 1] = c21;
  out[o2 + 2] = c22;
  out[o2 + 3] = c23;
  out[o3] = c30;
  out[o3 + 1] = c31;
  out[o3 + 2] = c32;
  out[o3 + 3] = c33;
};

/** Row `i` by panel columns `j..j+3`. */
const block1x4 = (
  a: Float64Array,
  panel: Float64Array,
  k: number,
  n: number,
  i: number,
  j: number,
  out: Float64Array,
): void => {
  const r0 = i * k;
  let c0 = 0;
  let c1 = 0;
  let c2 = 0;
  let c3 = 0;
  for (let p = 0, q = 0; p < k; p++, q += 4) {
    const a0 = a[r0 + p]!;
    c0 += a0 * panel[q]!;
    c1 += a0 * panel[q + 1]!;
    c2 += a0 * panel[q + 2]!;
    c3 += a0 * panel[q + 3]!;
  }
  const o = i * n + j;
  out[o] = c0;
  out[o + 1] = c1;
  out[o + 2] = c2;
  out[o + 3] = c3;
};

/** `out = a · x` for `a` of `m × k`: one dot product per row. */
const matvec = (
  a: Float64Array,
  x: Float64Array,
  m: number,
  k: number,
  out: Float64Array,
): Float64Array => {
  for (let i = 0; i < m; i++) {
    let s = 0;
    for (let p = 0, r = i * k; p < k; p++) s += a[r + p]! * x[p]!;
    out[i] = s;
  }
  return out;
};

/** `out = aᵀ` for `a` of `m × n`. */
export const transpose = (
  a: Float64Array,
  m: number,
  n: number,
  out: Float64Array,
): Float64Array => {
  for (let i = 0; i < m; i++) for (let j = 0; j < n; j++) out[j * m + i] = a[i * n + j]!;
  return out;
};

/** The largest absolute entry. */
export const maxAbs = (a: ArrayLike<number>): number => {
  let max = 0;
  for (let i = 0; i < a.length; i++) {
    const v = Math.abs(a[i]!);
    if (v > max) max = v;
  }
  return max;
};

/** An LU factorisation with partial pivoting: `P·A = L·U`, packed in one matrix. */
export interface Lu {
  readonly n: number;
  /** `L` below the diagonal (unit diagonal implied), `U` on and above it. */
  readonly lu: Float64Array;
  /** Row `i` of `P·A` is row `pivots[i]` of `A`. */
  readonly pivots: Int32Array;
  /** `det(P)`: `1` or `−1`. */
  readonly sign: number;
  /** Whether a pivot was negligible next to the matrix's largest entry. */
  readonly singular: boolean;
}

/** The row at or below `k` with the largest entry in column `k`. */
const pivotRow = (m: Float64Array, n: number, k: number): number => {
  let p = k;
  let best = Math.abs(m[k * n + k]!);
  for (let i = k + 1; i < n; i++) {
    const v = Math.abs(m[i * n + k]!);
    if (v > best) {
      best = v;
      p = i;
    }
  }
  return p;
};

/** Swaps rows `i` and `j` of an `n`-column matrix. */
const swapRows = (m: Float64Array, n: number, i: number, j: number): void => {
  for (let c = 0; c < n; c++) {
    const t = m[i * n + c]!;
    m[i * n + c] = m[j * n + c]!;
    m[j * n + c] = t;
  }
};

/** Eliminates column `k` below the pivot, storing the multipliers in place. */
const eliminate = (m: Float64Array, n: number, k: number): void => {
  const pivot = m[k * n + k]!;
  for (let i = k + 1; i < n; i++) {
    const factor = (m[i * n + k]! /= pivot);
    if (factor === 0) continue;
    for (let j = k + 1; j < n; j++) m[i * n + j]! -= factor * m[k * n + j]!;
  }
};

/** Doolittle LU with partial pivoting, in place on a copy of `a`. */
export const lu = (a: Float64Array, n: number): Lu => {
  const m = Float64Array.from(a);
  const pivots = Int32Array.from({ length: n }, (_, i) => i);
  const tolerance = n * EPS * maxAbs(a);
  let sign = 1;
  let singular = false;
  for (let k = 0; k < n; k++) {
    const p = pivotRow(m, n, k);
    if (p !== k) {
      swapRows(m, n, k, p);
      const t = pivots[k]!;
      pivots[k] = pivots[p]!;
      pivots[p] = t;
      sign = -sign;
    }
    if (Math.abs(m[k * n + k]!) > tolerance) eliminate(m, n, k);
    else singular = true;
  }
  return { n, lu: m, pivots, sign, singular };
};

/** `out[i, c] -= scale · out[k, c]` for every column `c`. */
const subtractRow = (out: Float64Array, cols: number, i: number, k: number, scale: number) => {
  for (let c = 0; c < cols; c++) out[i * cols + c]! -= scale * out[k * cols + c]!;
};

/** Solves `A·X = B` for `B` of `n × cols`, given `A`'s LU. */
export const luSolve = (f: Lu, b: Float64Array, cols: number, out: Float64Array): Float64Array => {
  const { lu: m, n, pivots } = f;
  for (let i = 0; i < n; i++)
    out.set(b.subarray(pivots[i]! * cols, (pivots[i]! + 1) * cols), i * cols);
  // Forward: L·Y = P·B, with L's unit diagonal.
  for (let i = 0; i < n; i++)
    for (let k = 0; k < i; k++) subtractRow(out, cols, i, k, m[i * n + k]!);
  // Back: U·X = Y.
  for (let i = n - 1; i >= 0; i--) {
    for (let k = i + 1; k < n; k++) subtractRow(out, cols, i, k, m[i * n + k]!);
    const d = m[i * n + i]!;
    for (let c = 0; c < cols; c++) out[i * cols + c]! /= d;
  }
  return out;
};

/** `det(A)` from its LU. */
export const luDeterminant = (f: Lu): number => {
  let det = f.sign;
  for (let i = 0; i < f.n; i++) det *= f.lu[i * f.n + i]!;
  return det;
};

/**
 * The lower Cholesky factor `L` with `A = L·Lᵀ`, or `None` when `A` is not
 * (numerically) positive definite. Reads only `A`'s lower triangle.
 */
export const cholesky = (a: Float64Array, n: number): Option.Option<Float64Array> => {
  const l = new Float64Array(n * n);
  for (let j = 0; j < n; j++) {
    let d = a[j * n + j]!;
    for (let k = 0; k < j; k++) d -= l[j * n + k]! * l[j * n + k]!;
    if (!(d > 0) || !Number.isFinite(d)) return Option.none();
    const ljj = Math.sqrt(d);
    l[j * n + j] = ljj;
    for (let i = j + 1; i < n; i++) {
      let s = a[i * n + j]!;
      for (let k = 0; k < j; k++) s -= l[i * n + k]! * l[j * n + k]!;
      l[i * n + j] = s / ljj;
    }
  }
  return Option.some(l);
};

/** Solves `L·y = b` in place, for lower-triangular `L`. */
export const forwardSubstitute = (l: Float64Array, n: number, b: Float64Array): Float64Array => {
  for (let i = 0; i < n; i++) {
    let s = b[i]!;
    for (let k = 0; k < i; k++) s -= l[i * n + k]! * b[k]!;
    b[i] = s / l[i * n + i]!;
  }
  return b;
};

/** Solves `Lᵀ·x = y` in place, for lower-triangular `L`. */
export const backSubstituteTransposed = (
  l: Float64Array,
  n: number,
  y: Float64Array,
): Float64Array => {
  for (let i = n - 1; i >= 0; i--) {
    let s = y[i]!;
    for (let k = i + 1; k < n; k++) s -= l[k * n + i]! * y[k]!;
    y[i] = s / l[i * n + i]!;
  }
  return y;
};

/** `out = L·z` for lower-triangular `L`. */
export const lowerTimes = (
  l: Float64Array,
  n: number,
  z: ArrayLike<number>,
  out: { [i: number]: number },
): void => {
  for (let i = n - 1; i >= 0; i--) {
    let s = 0;
    for (let k = 0; k <= i; k++) s += l[i * n + k]! * z[k]!;
    out[i] = s;
  }
};

/** A thin QR factorisation of an `m × n` matrix, `m ≥ n`. */
export interface Qr {
  /** `m × n`, orthonormal columns. */
  readonly q: Float64Array;
  /** `n × n`, upper triangular. */
  readonly r: Float64Array;
}

/**
 * Householder reflections of an `m × n` matrix, `m ≥ n`, column-major so each
 * reflection reads contiguous memory: `R` on and above `w`'s diagonal, and
 * column `k` of `v` the unit reflector `H_k = I − 2·v·vᵀ`, zero above row `k`.
 */
interface Householder {
  readonly m: number;
  readonly n: number;
  readonly w: Float64Array;
  readonly v: Float64Array;
}

/** The Euclidean norm of `x[from, to)`, rescaled only when squaring would overflow or underflow. */
const norm2 = (x: Float64Array, from: number, to: number): number => {
  let s = 0;
  for (let i = from; i < to; i++) s += x[i]! * x[i]!;
  if (s > 1e-280 && s < 1e280) return Math.sqrt(s);
  let scale = 0;
  for (let i = from; i < to; i++) scale = Math.max(scale, Math.abs(x[i]!));
  if (scale === 0 || !Number.isFinite(scale)) return scale;
  s = 0;
  for (let i = from; i < to; i++) s += (x[i]! / scale) ** 2;
  return scale * Math.sqrt(s);
};

/** Applies the reflector in `v[vk + k, vk + m)` to `x[xj + k, xj + m)`. */
const reflect = (
  v: Float64Array,
  vk: number,
  x: Float64Array,
  xj: number,
  k: number,
  m: number,
): void => {
  let dot = 0;
  for (let i = k; i < m; i++) dot += v[vk + i]! * x[xj + i]!;
  if (dot === 0) return;
  const d = 2 * dot;
  for (let i = k; i < m; i++) x[xj + i]! -= d * v[vk + i]!;
};

/**
 * Applies the reflector in column `vk` of `v` to columns `j..to-1` of the
 * column-major `x` (`m` rows), four columns to a pass over `v`. Each column
 * gets exactly the arithmetic `reflect` would give it.
 */
const reflectColumns = (
  v: Float64Array,
  vk: number,
  x: Float64Array,
  j: number,
  to: number,
  k: number,
  m: number,
): void => {
  for (; j + 3 < to; j += 4) {
    const x0 = j * m;
    const x1 = x0 + m;
    const x2 = x1 + m;
    const x3 = x2 + m;
    let d0 = 0;
    let d1 = 0;
    let d2 = 0;
    let d3 = 0;
    for (let i = k; i < m; i++) {
      const vi = v[vk + i]!;
      d0 += vi * x[x0 + i]!;
      d1 += vi * x[x1 + i]!;
      d2 += vi * x[x2 + i]!;
      d3 += vi * x[x3 + i]!;
    }
    d0 *= 2;
    d1 *= 2;
    d2 *= 2;
    d3 *= 2;
    for (let i = k; i < m; i++) {
      const vi = v[vk + i]!;
      x[x0 + i]! -= d0 * vi;
      x[x1 + i]! -= d1 * vi;
      x[x2 + i]! -= d2 * vi;
      x[x3 + i]! -= d3 * vi;
    }
  }
  for (; j < to; j++) reflect(v, vk, x, j * m, k, m);
};

const householder = (a: Float64Array, m: number, n: number): Householder => {
  const w = new Float64Array(m * n);
  for (let i = 0; i < m; i++) for (let j = 0; j < n; j++) w[j * m + i] = a[i * n + j]!;
  const v = new Float64Array(m * n);
  for (let k = 0; k < n; k++) {
    const col = k * m;
    const norm = norm2(w, col + k, col + m);
    if (norm === 0) continue;
    const alpha = w[col + k]! > 0 ? -norm : norm;
    v[col + k] = w[col + k]! - alpha;
    for (let i = k + 1; i < m; i++) v[col + i] = w[col + i]!;
    const scale = norm2(v, col + k, col + m);
    for (let i = k; i < m; i++) v[col + i]! /= scale;
    reflectColumns(v, col, w, k, n, k, m);
  }
  return { m, n, w, v };
};

/** `R` from the reflected matrix, row-major `n × n`. */
const upperOf = ({ m, n, w }: Householder): Float64Array => {
  const r = new Float64Array(n * n);
  for (let j = 0; j < n; j++) for (let i = 0; i <= j; i++) r[i * n + j] = w[j * m + i]!;
  return r;
};

/** Householder QR of `a` (`m × n`, `m ≥ n`). */
export const qr = (a: Float64Array, m: number, n: number): Qr => {
  const h = householder(a, m, n);
  // Q = H₀·H₁·…·Hₙ₋₁ applied to the first n columns of the identity. Column
  // `j < k` is still `e_j` when `H_k` is applied, which leaves it alone.
  const qt = new Float64Array(m * n);
  for (let j = 0; j < n; j++) qt[j * m + j] = 1;
  for (let k = n - 1; k >= 0; k--) reflectColumns(h.v, k * m, qt, k, n, k, m);
  const q = new Float64Array(m * n);
  for (let j = 0; j < n; j++) for (let i = 0; i < m; i++) q[i * n + j] = qt[j * m + i]!;
  return { q, r: upperOf(h) };
};

/** `R` of a QR factorisation and the least-squares solution it gives. */
export interface QrSolution {
  readonly r: Float64Array;
  readonly solution: Float64Array;
}

/** `R` of `a`'s QR (`m × n`, `m ≥ n`), without forming `Q`. */
export const qrUpper = (a: Float64Array, m: number, n: number): Float64Array =>
  upperOf(householder(a, m, n));

/**
 * `R` of `a`'s QR and `x = R⁻¹·Qᵀ·b`, the least-squares solution of
 * `a·x ≈ b`, without forming `Q`. `x` is meaningless when `R` is singular.
 */
export const qrSolve = (
  a: Float64Array,
  m: number,
  n: number,
  b: ArrayLike<number>,
): QrSolution => {
  const h = householder(a, m, n);
  const qtb = Float64Array.from(b);
  for (let k = 0; k < n; k++) reflect(h.v, k * m, qtb, 0, k, m);
  const r = upperOf(h);
  return { r, solution: upperSolve(r, n, qtb.slice(0, n)) };
};

/** Solves `R·x = y` for upper-triangular `R` (`n × n`), in place. */
export const upperSolve = (r: Float64Array, n: number, y: Float64Array): Float64Array => {
  for (let i = n - 1; i >= 0; i--) {
    let s = y[i]!;
    for (let k = i + 1; k < n; k++) s -= r[i * n + k]! * y[k]!;
    y[i] = s / r[i * n + i]!;
  }
  return y;
};

/** Eigenvalues (ascending) and eigenvectors (as columns) of a symmetric matrix. */
export interface Eigen {
  readonly values: Float64Array;
  readonly vectors: Float64Array;
}

/** `√(a² + b²)` without overflow or underflow, faster than `Math.hypot`. */
const hypot = (a: number, b: number): number => {
  const x = Math.abs(a);
  const y = Math.abs(b);
  if (x > y) {
    const r = y / x;
    return x * Math.sqrt(1 + r * r);
  }
  if (y === 0) return 0;
  const r = x / y;
  return y * Math.sqrt(1 + r * r);
};

/**
 * Householder reduction to tridiagonal form (EISPACK's `tred2`, after JAMA),
 * accumulating the transformations. `w` holds `V` transposed, so row `j` of
 * `w` is column `j` of `V` and the inner loops run along contiguous memory.
 * Leaves the diagonal in `d` and the subdiagonal in `e[1..n)`.
 */
// fallow-ignore-next-line complexity -- EISPACK's tred2, kept step for step
const tridiagonalise = (
  w: Float64Array,
  n: number,
  d: Float64Array,
  e: Float64Array,
  vectors: boolean,
): void => {
  const last = (n - 1) * n;
  for (let j = 0; j < n; j++) d[j] = w[j * n + n - 1]!;
  for (let i = n - 1; i > 0; i--) {
    let scale = 0;
    let h = 0;
    for (let k = 0; k < i; k++) scale += Math.abs(d[k]!);
    if (scale === 0) {
      e[i] = d[i - 1]!;
      for (let j = 0; j < i; j++) {
        d[j] = w[j * n + i - 1]!;
        w[j * n + i] = 0;
        w[i * n + j] = 0;
      }
    } else {
      for (let k = 0; k < i; k++) {
        d[k]! /= scale;
        h += d[k]! * d[k]!;
      }
      let f = d[i - 1]!;
      let g = Math.sqrt(h);
      if (f > 0) g = -g;
      e[i] = scale * g;
      h -= f * g;
      d[i - 1] = f - g;
      for (let j = 0; j < i; j++) e[j] = 0;
      for (let j = 0; j < i; j++) {
        const wj = j * n;
        f = d[j]!;
        w[i * n + j] = f;
        g = e[j]! + w[wj + j]! * f;
        for (let k = j + 1; k < i; k++) {
          g += w[wj + k]! * d[k]!;
          e[k]! += w[wj + k]! * f;
        }
        e[j] = g;
      }
      f = 0;
      for (let j = 0; j < i; j++) {
        e[j]! /= h;
        f += e[j]! * d[j]!;
      }
      const hh = f / (h + h);
      for (let j = 0; j < i; j++) e[j]! -= hh * d[j]!;
      for (let j = 0; j < i; j++) {
        const wj = j * n;
        f = d[j]!;
        g = e[j]!;
        for (let k = j; k < i; k++) w[wj + k]! -= f * e[k]! + g * d[k]!;
        d[j] = w[wj + i - 1]!;
        w[wj + i] = 0;
      }
    }
    d[i] = h;
  }
  if (!vectors) {
    // `d[j]` holds `h` for the reflection at row `j`; the diagonal is where
    // the accumulation below would have read it from.
    for (let j = 0; j < n; j++) d[j] = w[j * n + j]!;
    e[0] = 0;
    return;
  }
  for (let i = 0; i < n - 1; i++) {
    const wi = i * n;
    const next = (i + 1) * n;
    w[wi + n - 1] = w[wi + i]!;
    w[wi + i] = 1;
    const h = d[i + 1]!;
    if (h !== 0) {
      for (let k = 0; k <= i; k++) d[k] = w[next + k]! / h;
      for (let j = 0; j <= i; j++) {
        const wj = j * n;
        let g = 0;
        for (let k = 0; k <= i; k++) g += w[next + k]! * w[wj + k]!;
        for (let k = 0; k <= i; k++) w[wj + k]! -= g * d[k]!;
      }
    }
    for (let k = 0; k <= i; k++) w[next + k] = 0;
  }
  for (let j = 0; j < n; j++) {
    d[j] = w[j * n + n - 1]!;
    w[j * n + n - 1] = 0;
  }
  w[last + n - 1] = 1;
  e[0] = 0;
};

/**
 * The implicit QL algorithm on the tridiagonal `d`, `e` (EISPACK's `tql2`,
 * after JAMA), rotating the rows of `w` (columns of `V`) along. Returns
 * whether every eigenvalue converged.
 */
// fallow-ignore-next-line complexity -- EISPACK's tql2, kept step for step
const tridiagonalQl = (
  w: Float64Array,
  n: number,
  d: Float64Array,
  e: Float64Array,
  vectors: boolean,
): boolean => {
  for (let i = 1; i < n; i++) e[i - 1] = e[i]!;
  e[n - 1] = 0;
  let f = 0;
  let tst1 = 0;
  for (let l = 0; l < n; l++) {
    tst1 = Math.max(tst1, Math.abs(d[l]!) + Math.abs(e[l]!));
    let m = l;
    while (m < n - 1 && !(Math.abs(e[m]!) <= EPS * tst1)) m++;
    if (m > l) {
      let iterations = 0;
      do {
        if (++iterations > 60) return false;
        let g = d[l]!;
        let p = (d[l + 1]! - g) / (2 * e[l]!);
        let r = hypot(p, 1);
        if (p < 0) r = -r;
        d[l] = e[l]! / (p + r);
        d[l + 1] = e[l]! * (p + r);
        const dl1 = d[l + 1]!;
        let h = g - d[l]!;
        for (let i = l + 2; i < n; i++) d[i]! -= h;
        f += h;
        p = d[m]!;
        let c = 1;
        let c2 = c;
        let c3 = c;
        const el1 = e[l + 1]!;
        let s = 0;
        let s2 = 0;
        for (let i = m - 1; i >= l; i--) {
          c3 = c2;
          c2 = c;
          s2 = s;
          g = c * e[i]!;
          h = c * p;
          r = hypot(p, e[i]!);
          e[i + 1] = s * r;
          s = e[i]! / r;
          c = p / r;
          p = c * d[i]! - s * g;
          d[i + 1] = h + s * (c * g + s * d[i]!);
          if (!vectors) continue;
          const wi = i * n;
          const wn = wi + n;
          for (let k = 0; k < n; k++) {
            const x = w[wn + k]!;
            w[wn + k] = s * w[wi + k]! + c * x;
            w[wi + k] = c * w[wi + k]! - s * x;
          }
        }
        p = (-s * s2 * c3 * el1 * e[l]!) / dl1;
        e[l] = s * p;
        d[l] = c * p;
      } while (Math.abs(e[l]!) > EPS * tst1);
    }
    d[l] = d[l]! + f;
    e[l] = 0;
  }
  return true;
};

/**
 * Eigenpairs of a symmetric matrix: Householder tridiagonalisation, then
 * implicit QL. Reads `a`'s upper triangle. Falls back to Jacobi rotations in
 * the rare case QL fails to converge.
 */
export const symmetricEigen = (a: Float64Array, n: number): Eigen => {
  if (n === 0) return { values: new Float64Array(0), vectors: new Float64Array(0) };
  const w = symmetricCopy(a, n);
  const d = new Float64Array(n);
  const e = new Float64Array(n);
  tridiagonalise(w, n, d, e, true);
  if (!tridiagonalQl(w, n, d, e, true)) return jacobiEigen(a, n);
  // Row `j` of `w` is the eigenvector for `d[j]`.
  return sortEigen(d, (j, r) => w[j * n + r]!, n);
};

/** The eigenvalues of a symmetric matrix, ascending, without its eigenvectors. Reads `a`'s upper triangle. */
export const symmetricEigenvalues = (a: Float64Array, n: number): Float64Array => {
  const w = symmetricCopy(a, n);
  const d = new Float64Array(n);
  const e = new Float64Array(n);
  tridiagonalise(w, n, d, e, false);
  if (n > 0 && !tridiagonalQl(w, n, d, e, false)) return jacobiEigen(a, n).values;
  return d.sort();
};

/** `a`'s upper triangle reflected into a full symmetric matrix. */
const symmetricCopy = (a: Float64Array, n: number): Float64Array => {
  const w = new Float64Array(n * n);
  for (let i = 0; i < n; i++)
    for (let j = i; j < n; j++) {
      w[i * n + j] = a[i * n + j]!;
      w[j * n + i] = a[i * n + j]!;
    }
  return w;
};

/** The sum of squares above the diagonal. */
const offDiagonal = (w: Float64Array, n: number): number => {
  let off = 0;
  for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) off += w[i * n + j]! ** 2;
  return off;
};

/** Rotates columns `p` and `q` of an `n × n` matrix by `(c, s)`. */
const rotateColumns = (x: Float64Array, n: number, p: number, q: number, c: number, s: number) => {
  for (let k = 0; k < n; k++) {
    const xp = x[k * n + p]!;
    const xq = x[k * n + q]!;
    x[k * n + p] = c * xp - s * xq;
    x[k * n + q] = s * xp + c * xq;
  }
};

/** Rotates rows `p` and `q` of an `n × n` matrix by `(c, s)`. */
const rotateRows = (x: Float64Array, n: number, p: number, q: number, c: number, s: number) => {
  for (let k = 0; k < n; k++) {
    const xp = x[p * n + k]!;
    const xq = x[q * n + k]!;
    x[p * n + k] = c * xp - s * xq;
    x[q * n + k] = s * xp + c * xq;
  }
};

/** The Jacobi rotation zeroing `w[p, q]`, applied to `w` and accumulated into `vectors`. */
const jacobiRotate = (w: Float64Array, vectors: Float64Array, n: number, p: number, q: number) => {
  const apq = w[p * n + q]!;
  if (apq === 0) return;
  const theta = (w[q * n + q]! - w[p * n + p]!) / (2 * apq);
  const t = Math.sign(theta || 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
  const c = 1 / Math.sqrt(t * t + 1);
  const s = t * c;
  rotateColumns(w, n, p, q, c, s);
  rotateRows(w, n, p, q, c, s);
  rotateColumns(vectors, n, p, q, c, s);
};

/** Cyclic Jacobi rotations until the off-diagonal is negligible. Reads `a`'s upper triangle. */
const jacobiEigen = (a: Float64Array, n: number, maxSweeps = 100): Eigen => {
  const w = symmetricCopy(a, n);
  const vectors = new Float64Array(n * n);
  for (let i = 0; i < n; i++) vectors[i * n + i] = 1;
  const threshold = (EPS * maxAbs(w)) ** 2;
  for (let sweeps = 0; sweeps < maxSweeps && offDiagonal(w, n) > threshold; sweeps++)
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) jacobiRotate(w, vectors, n, p, q);
  return sortEigen(
    Float64Array.from({ length: n }, (_, i) => w[i * n + i]!),
    (j, r) => vectors[r * n + j]!,
    n,
  );
};

/**
 * Eigenpairs sorted ascending, as LAPACK's syevd (and NumPy's eigh) return
 * them, from the unsorted values and `vector(j, r)`, entry `r` of the
 * eigenvector for `values[j]`.
 */
const sortEigen = (
  values: Float64Array,
  vector: (j: number, r: number) => number,
  n: number,
): Eigen => {
  const order = Arr.sort(
    Arr.makeBy(n, (i) => i),
    Order.mapInput(Order.Number, (i: number) => values[i]!),
  );
  const vectors = new Float64Array(n * n);
  for (let c = 0; c < n; c++) {
    const from = order[c]!;
    for (let r = 0; r < n; r++) vectors[r * n + c] = vector(from, r);
  }
  return { values: Float64Array.from(order, (i) => values[i]!), vectors };
};
