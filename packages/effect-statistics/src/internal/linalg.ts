/**
 * Dense linear algebra kernels over row-major `Float64Array`s. Each assumes
 * its shapes were checked by the public module.
 *
 * @internal
 */

import * as Array from "effect/Array";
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
  // Four running maxima, so the comparisons don't wait on each other; NaN is skipped either way.
  let m0 = 0;
  let m1 = 0;
  let m2 = 0;
  let m3 = 0;
  let i = 0;
  for (; i + 3 < a.length; i += 4) {
    const v0 = Math.abs(a[i]!);
    const v1 = Math.abs(a[i + 1]!);
    const v2 = Math.abs(a[i + 2]!);
    const v3 = Math.abs(a[i + 3]!);
    if (v0 > m0) m0 = v0;
    if (v1 > m1) m1 = v1;
    if (v2 > m2) m2 = v2;
    if (v3 > m3) m3 = v3;
  }
  for (; i < a.length; i++) {
    const v = Math.abs(a[i]!);
    if (v > m0) m0 = v;
  }
  return Math.max(m0, m1, m2, m3);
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

/** Swaps rows `i` and `j` of an `n`-column matrix, through `row`. */
const swapRows = (m: Float64Array, n: number, i: number, j: number, row: Float64Array): void => {
  row.set(m.subarray(i * n, i * n + n));
  m.copyWithin(i * n, j * n, j * n + n);
  m.set(row, j * n);
};

/**
 * Eliminates column `k` below the pivot in columns before `end`, storing the
 * multipliers in place. Rows go in fours so each pass reads the pivot row once; every entry gets
 * the same single update as one row at a time.
 */
const eliminate = (m: Float64Array, n: number, k: number, end: number): void => {
  const pivotRow = k * n;
  const pivot = m[pivotRow + k]!;
  let i = k + 1;
  for (; i + 3 < n; i += 4) {
    const r0 = i * n;
    const r1 = r0 + n;
    const r2 = r1 + n;
    const r3 = r2 + n;
    const f0 = (m[r0 + k]! /= pivot);
    const f1 = (m[r1 + k]! /= pivot);
    const f2 = (m[r2 + k]! /= pivot);
    const f3 = (m[r3 + k]! /= pivot);
    for (let j = k + 1; j < end; j++) {
      const p = m[pivotRow + j]!;
      m[r0 + j]! -= f0 * p;
      m[r1 + j]! -= f1 * p;
      m[r2 + j]! -= f2 * p;
      m[r3 + j]! -= f3 * p;
    }
  }
  for (; i < n; i++) {
    const r = i * n;
    const factor = (m[r + k]! /= pivot);
    for (let j = k + 1; j < end; j++) m[r + j]! -= factor * m[pivotRow + j]!;
  }
};

/** Columns per panel of the blocked LU. */
const LU_BLOCK = 4;

/**
 * Doolittle LU with partial pivoting, blocked right-looking as LAPACK's
 * `dgetrf`: each panel of columns is eliminated on its own, then the rows of
 * `U` right of it, then the trailing matrix in one block update. Every entry
 * still gets the unblocked algorithm's updates, one at a time in the same
 * order. Stops at the first negligible pivot: a singular factor's `lu` and
 * `pivots` mean nothing.
 */
export const lu = (a: Float64Array, n: number): Lu => {
  const w = workspace(n * n);
  const m = w.data;
  m.set(a);
  const pivots = Int32Array.from({ length: n }, (_, i) => i);
  const tolerance = n * EPS * maxAbs(a);
  const row = new Float64Array(n);
  let sign = 1;
  for (let k0 = 0; k0 < n; k0 += LU_BLOCK) {
    const end = Math.min(k0 + LU_BLOCK, n);
    for (let k = k0; k < end; k++) {
      const p = pivotRow(m, n, k);
      if (p !== k) {
        swapRows(m, n, k, p, row);
        const t = pivots[k]!;
        pivots[k] = pivots[p]!;
        pivots[p] = t;
        sign = -sign;
      }
      if (!(Math.abs(m[k * n + k]!) > tolerance))
        return { n, lu: m.slice(0, n * n), pivots, sign, singular: true };
      eliminate(m, n, k, end);
    }
    if (end < n) {
      for (let k = k0; k < end; k++) eliminateRight(m, n, k, end);
      update(w, end * n + k0, n, k0 * n + end, n, end * n + end, n, n - end, end - k0, n - end);
    }
  }
  return { n, lu: m.slice(0, n * n), pivots, sign, singular: false };
};

/** The panel's rows of `U` right of it: eliminates column `k` from rows `k+1..end-1`, columns `end..n-1`. */
const eliminateRight = (m: Float64Array, n: number, k: number, end: number): void => {
  const rk = k * n;
  for (let i = k + 1; i < end; i++) {
    const r = i * n;
    const f = m[r + k]!;
    for (let j = end; j < n; j++) m[r + j]! -= f * m[rk + j]!;
  }
};

/** A WebAssembly workspace where it's available, else a plain one with the JS block update. */
const workspace = (doubles: number): Simd.Workspace =>
  Option.getOrElse(Simd.workspace(doubles), () => {
    const data = new Float64Array(doubles);
    return {
      data,
      subtract: (a, lda, b, ldb, c, ldc, mb, k, nb) => {
        for (let i = 0; i < mb; i += 4)
          for (let j = 0; j < nb; j += 4)
            subtractBlock(data, a + i * lda, lda, b + j, ldb, c + i * ldc + j, ldc, k);
      },
    };
  });

/**
 * `c -= a · b` over an `m × n` block with inner dimension `k`, every entry's
 * terms subtracted in order: the workspace's kernel for the multiple-of-four
 * part, scalar loops for the edges.
 */
const update = (
  w: Simd.Workspace,
  a: number,
  lda: number,
  b: number,
  ldb: number,
  c: number,
  ldc: number,
  m: number,
  k: number,
  n: number,
): void => {
  const m4 = m - (m % 4);
  const n4 = n - (n % 4);
  if (m4 > 0 && n4 > 0) w.subtract(a, lda, b, ldb, c, ldc, m4, k, n4);
  const d = w.data;
  for (let i = 0; i < m; i++) {
    for (let j = i < m4 ? n4 : 0; j < n; j++) {
      let x = d[c + i * ldc + j]!;
      for (let p = 0; p < k; p++) x -= d[a + i * lda + p]! * d[b + p * ldb + j]!;
      d[c + i * ldc + j] = x;
    }
  }
};

/** One 4 × 4 block of the JS block update, in sixteen accumulators. */
// fallow-ignore-next-line complexity -- an unrolled 4 × 4 register block
const subtractBlock = (
  d: Float64Array,
  a: number,
  lda: number,
  b: number,
  ldb: number,
  c: number,
  ldc: number,
  k: number,
): void => {
  const a1 = a + lda;
  const a2 = a1 + lda;
  const a3 = a2 + lda;
  const c1 = c + ldc;
  const c2 = c1 + ldc;
  const c3 = c2 + ldc;
  let s00 = d[c]!;
  let s01 = d[c + 1]!;
  let s02 = d[c + 2]!;
  let s03 = d[c + 3]!;
  let s10 = d[c1]!;
  let s11 = d[c1 + 1]!;
  let s12 = d[c1 + 2]!;
  let s13 = d[c1 + 3]!;
  let s20 = d[c2]!;
  let s21 = d[c2 + 1]!;
  let s22 = d[c2 + 2]!;
  let s23 = d[c2 + 3]!;
  let s30 = d[c3]!;
  let s31 = d[c3 + 1]!;
  let s32 = d[c3 + 2]!;
  let s33 = d[c3 + 3]!;
  for (let p = 0, q = b; p < k; p++, q += ldb) {
    const x0 = d[a + p]!;
    const x1 = d[a1 + p]!;
    const x2 = d[a2 + p]!;
    const x3 = d[a3 + p]!;
    const y0 = d[q]!;
    const y1 = d[q + 1]!;
    const y2 = d[q + 2]!;
    const y3 = d[q + 3]!;
    s00 -= x0 * y0;
    s01 -= x0 * y1;
    s02 -= x0 * y2;
    s03 -= x0 * y3;
    s10 -= x1 * y0;
    s11 -= x1 * y1;
    s12 -= x1 * y2;
    s13 -= x1 * y3;
    s20 -= x2 * y0;
    s21 -= x2 * y1;
    s22 -= x2 * y2;
    s23 -= x2 * y3;
    s30 -= x3 * y0;
    s31 -= x3 * y1;
    s32 -= x3 * y2;
    s33 -= x3 * y3;
  }
  d[c] = s00;
  d[c + 1] = s01;
  d[c + 2] = s02;
  d[c + 3] = s03;
  d[c1] = s10;
  d[c1 + 1] = s11;
  d[c1 + 2] = s12;
  d[c1 + 3] = s13;
  d[c2] = s20;
  d[c2 + 1] = s21;
  d[c2 + 2] = s22;
  d[c2 + 3] = s23;
  d[c3] = s30;
  d[c3 + 1] = s31;
  d[c3 + 2] = s32;
  d[c3 + 3] = s33;
};

/**
 * `out[i, c] -= Σₖ m[i, k] · out[k, c]` for `k` in `[from, to)`, subtracting
 * the terms one at a time in order of `k`, four rows of `out` per pass.
 */
const subtractRows = (
  m: Float64Array,
  n: number,
  out: Float64Array,
  cols: number,
  i: number,
  from: number,
  to: number,
): void => {
  const target = i * cols;
  const lrow = i * n;
  let k = from;
  for (; k + 3 < to; k += 4) {
    const l0 = m[lrow + k]!;
    const l1 = m[lrow + k + 1]!;
    const l2 = m[lrow + k + 2]!;
    const l3 = m[lrow + k + 3]!;
    const o0 = k * cols;
    const o1 = o0 + cols;
    const o2 = o1 + cols;
    const o3 = o2 + cols;
    for (let c = 0; c < cols; c++) {
      let x = out[target + c]!;
      x -= l0 * out[o0 + c]!;
      x -= l1 * out[o1 + c]!;
      x -= l2 * out[o2 + c]!;
      x -= l3 * out[o3 + c]!;
      out[target + c] = x;
    }
  }
  for (; k < to; k++) {
    const l = m[lrow + k]!;
    const o = k * cols;
    for (let c = 0; c < cols; c++) out[target + c]! -= l * out[o + c]!;
  }
};

/**
 * Solves `A·X = B` for `B` of `n × cols`, given `A`'s LU. Rows go in blocks of
 * four: each row of `U·X = Y` subtracts the terms beyond its block before
 * those inside it, so a block's outer terms are one matrix update.
 */
export const luSolve = (f: Lu, b: Float64Array, cols: number, out: Float64Array): Float64Array => {
  const { n, pivots } = f;
  for (let i = 0; i < n; i++)
    out.set(b.subarray(pivots[i]! * cols, (pivots[i]! + 1) * cols), i * cols);
  return Option.match(
    cols < SOLVE_SIMD_MIN_COLUMNS || n < SOLVE_SIMD_MIN
      ? Option.none()
      : Simd.workspace(n * n + n * cols),
    { onNone: () => luSolveJs(f, out, cols), onSome: (w) => luSolveSimd(f, out, cols, w, false) },
  );
};

/**
 * `A⁻¹` from its LU: the solve with `P` as the right-hand side. With SIMD it
 * solves for the identity instead, whose forward pass leaves `L⁻¹`, lower
 * triangular, so it skips the columns right of each block of rows (they stay
 * `+0` in the full pass too), then permutes the columns. Each column's
 * arithmetic is the full solve's, so the bits are the same.
 */
export const luInverse = (f: Lu): Float64Array => {
  const { n, pivots } = f;
  const out = new Float64Array(n * n);
  return Option.match(n < SOLVE_SIMD_MIN ? Option.none() : Simd.workspace(2 * n * n), {
    onNone: () => {
      for (let i = 0; i < n; i++) out[i * n + pivots[i]!] = 1;
      return luSolveJs(f, out, n);
    },
    onSome: (w) => {
      for (let i = 0; i < n; i++) out[i * n + i] = 1;
      const x = luSolveSimd(f, out, n, w, true);
      const inverse = new Float64Array(n * n);
      for (let r = 0; r < n * n; r += n)
        for (let i = 0; i < n; i++) inverse[r + pivots[i]!] = x[r + i]!;
      return inverse;
    },
  });
};

const SOLVE_SIMD_MIN = 8;
const SOLVE_SIMD_MIN_COLUMNS = 4;

const luSolveJs = (f: Lu, out: Float64Array, cols: number): Float64Array => {
  const { lu: m, n } = f;
  // Forward: L·Y = P·B, with L's unit diagonal.
  for (let i = 1; i < n; i++) subtractRows(m, n, out, cols, i, 0, i);
  // Back: U·X = Y.
  for (let i = n - 1; i >= 0; i--) {
    const end = Math.min(i - (i % 4) + 4, n);
    subtractRows(m, n, out, cols, i, end, n);
    subtractRows(m, n, out, cols, i, i + 1, end);
    divideRow(out, cols, i, m[i * n + i]!);
  }
  return out;
};

/** `L` (unit diagonal) and `U`, each `n × n`. */
export interface LuFactors {
  readonly lower: Float64Array;
  readonly upper: Float64Array;
}

/** Unpacks `L` and `U` from an LU. */
export const luFactors = (f: Lu): LuFactors => {
  const { lu: m, n } = f;
  const lower = new Float64Array(n * n);
  const upper = new Float64Array(n * n);
  for (let i = 0; i < n; i++) {
    const r = i * n;
    lower.set(m.subarray(r, r + i), r);
    lower[r + i] = 1;
    upper.set(m.subarray(r + i, r + n), r + i);
  }
  return { lower, upper };
};

const divideRow = (out: Float64Array, cols: number, i: number, d: number): void => {
  for (let c = 0, r = i * cols; c < cols; c++) out[r + c]! /= d;
};

/** `luSolveJs` with each block's outer terms on the workspace kernel. */
/** The blocked solve; `lower` when `out` is the identity, so the forward pass needs only columns left of each block's end. */
const luSolveSimd = (
  f: Lu,
  out: Float64Array,
  cols: number,
  w: Simd.Workspace,
  lower: boolean,
): Float64Array => {
  const { lu: m, n } = f;
  const d = w.data;
  const x = n * n;
  d.set(m, 0);
  d.set(out, x);
  const rows = d.subarray(x, x + n * cols);
  for (let i0 = 0; i0 < n; i0 += 4) {
    const end = Math.min(i0 + 4, n);
    const width = lower ? end : cols;
    update(w, i0 * n, n, x, cols, x + i0 * cols, cols, end - i0, i0, width);
    for (let i = i0 + 1; i < end; i++) subtractRows(m, n, rows, cols, i, i0, i);
  }
  for (let i0 = n - 1 - ((n - 1) % 4); i0 >= 0; i0 -= 4) {
    const end = Math.min(i0 + 4, n);
    update(w, i0 * n + end, n, x + end * cols, cols, x + i0 * cols, cols, end - i0, n - end, cols);
    for (let i = end - 1; i >= i0; i--) {
      subtractRows(m, n, rows, cols, i, i + 1, end);
      divideRow(rows, cols, i, m[i * n + i]!);
    }
  }
  out.set(rows);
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
 *
 * Left-looking, four columns at a time: the bulk of each entry's dot product
 * (the columns before the block) runs as a block update, in WebAssembly SIMD
 * for larger matrices and in 4 × 4 JS register blocks otherwise. Each entry
 * still subtracts its terms in order of `k`, so both give the same bits.
 */
export const cholesky = (a: Float64Array, n: number): Option.Option<Float64Array> =>
  Option.match(n < CHOLESKY_SIMD_MIN ? Option.none() : Simd.workspace(n * n + 4 * n), {
    onNone: () => choleskyJs(a, n),
    onSome: (w) => choleskySimd(a, n, w),
  });

/** Below this order the JS factorisation wins: packing and copying cost more than SIMD saves. */
const CHOLESKY_SIMD_MIN = 48;

/** The JS factorisation: each 4 × 4 block of rows below the diagonal in registers. */
const choleskyJs = (a: Float64Array, n: number): Option.Option<Float64Array> => {
  const l = new Float64Array(n * n);
  for (let j0 = 0; j0 < n; j0 += 4) {
    const width = Math.min(4, n - j0);
    if (!choleskyDiagonalBlock(a, l, n, j0, width)) return Option.none();
    let i = j0 + width;
    if (width === 4) for (; i + 3 < n; i += 4) choleskyBlock4(a, l, n, j0, i);
    for (; i < n; i++) choleskyRow(a, l, n, j0, width, i);
  }
  return Option.some(l);
};

/** The factorisation in WebAssembly memory, the rows below each diagonal block in one SIMD update. */
/**
 * Packs rows `j0..j0+3` of `L` transposed at `panel`, and starts the rows
 * below the block, columns `j0..j0+3`, from `a`.
 */
const choleskyPrepare = (
  a: Float64Array,
  l: Float64Array,
  n: number,
  j0: number,
  panel: number,
): void => {
  for (let p = 0; p < j0; p++)
    for (let c = 0; c < 4; c++) l[panel + 4 * p + c] = l[(j0 + c) * n + p]!;
  for (let i = j0; i < n; i++) for (let c = 0; c < 4; c++) l[i * n + j0 + c] = a[i * n + j0 + c]!;
};

const choleskySimd = (
  a: Float64Array,
  n: number,
  w: Simd.Workspace,
): Option.Option<Float64Array> => {
  const l = w.data;
  l.fill(0, 0, n * n);
  const panel = n * n;
  for (let j0 = 0; j0 < n; j0 += 4) {
    const width = Math.min(4, n - j0);
    if (width < 4) {
      if (!choleskyDiagonalBlock(a, l, n, j0, width)) return Option.none();
      continue;
    }
    // Rows from the block down, columns j0..j0+3: start from `a`, subtract
    // the terms for k < j0 as one block update against the block's rows of L
    // (packed transposed, so `L·Lᵀ` reads as a plain product), then finish
    // the terms inside the block in order, the diagonal block first.
    choleskyPrepare(a, l, n, j0, panel);
    update(w, j0 * n, n, panel, 4, j0 * n + j0, n, n - j0, j0, 4);
    if (!choleskyDiagonalFinish(l, n, j0)) return Option.none();
    const below = j0 + width;
    for (let r = below * n; r < n * n; r += n)
      choleskyFinish(l, n, j0, r, l[r + j0]!, l[r + j0 + 1]!, l[r + j0 + 2]!, l[r + j0 + 3]!);
  }
  return Option.some(l.slice(0, n * n));
};

/**
 * The 4 × 4 diagonal block at `j0` from its partial sums over `k < j0` in
 * `l`: the terms inside the block in order, as `choleskyDiagonalBlock` would
 * subtract them, then the block's upper triangle cleared. False if a pivot
 * isn't positive.
 */
const choleskyDiagonalFinish = (l: Float64Array, n: number, j0: number): boolean => {
  for (let j = j0; j < j0 + 4; j++) {
    const rj = j * n;
    let d = l[rj + j]!;
    for (let k = j0; k < j; k++) d -= l[rj + k]! * l[rj + k]!;
    if (!(d > 0) || !Number.isFinite(d)) return false;
    const ljj = Math.sqrt(d);
    l[rj + j] = ljj;
    for (let i = j + 1; i < j0 + 4; i++) {
      const r = i * n;
      let s = l[r + j]!;
      for (let k = j0; k < j; k++) s -= l[r + k]! * l[rj + k]!;
      l[r + j] = s / ljj;
      l[rj + i] = 0;
    }
  }
  return true;
};

/** The `width × width` diagonal block at `j0`, entry by entry; false if a pivot isn't positive. */
const choleskyDiagonalBlock = (
  a: Float64Array,
  l: Float64Array,
  n: number,
  j0: number,
  width: number,
): boolean => {
  for (let j = j0; j < j0 + width; j++) {
    const rj = j * n;
    let d = a[rj + j]!;
    for (let k = 0; k < j; k++) d -= l[rj + k]! * l[rj + k]!;
    if (!(d > 0) || !Number.isFinite(d)) return false;
    const ljj = Math.sqrt(d);
    l[rj + j] = ljj;
    for (let i = j + 1; i < j0 + width; i++) {
      const r = i * n;
      let s = a[r + j]!;
      for (let k = 0; k < j; k++) s -= l[r + k]! * l[rj + k]!;
      l[r + j] = s / ljj;
    }
  }
  return true;
};

/** Row `i` of columns `j0..j0+width-1`, below the diagonal block. */
const choleskyRow = (
  a: Float64Array,
  l: Float64Array,
  n: number,
  j0: number,
  width: number,
  i: number,
): void => {
  const r = i * n;
  for (let j = j0; j < j0 + width; j++) {
    const rj = j * n;
    let s = a[r + j]!;
    for (let k = 0; k < j; k++) s -= l[r + k]! * l[rj + k]!;
    l[r + j] = s / l[rj + j]!;
  }
};

/** Rows `i..i+3` of columns `j0..j0+3`, below the diagonal block. */
// fallow-ignore-next-line complexity -- an unrolled 4 × 4 register block
const choleskyBlock4 = (a: Float64Array, l: Float64Array, n: number, j0: number, i: number) => {
  const r0 = i * n;
  const r1 = r0 + n;
  const r2 = r1 + n;
  const r3 = r2 + n;
  const q0 = j0 * n;
  const q1 = q0 + n;
  const q2 = q1 + n;
  const q3 = q2 + n;
  let s00 = a[r0 + j0]!;
  let s01 = a[r0 + j0 + 1]!;
  let s02 = a[r0 + j0 + 2]!;
  let s03 = a[r0 + j0 + 3]!;
  let s10 = a[r1 + j0]!;
  let s11 = a[r1 + j0 + 1]!;
  let s12 = a[r1 + j0 + 2]!;
  let s13 = a[r1 + j0 + 3]!;
  let s20 = a[r2 + j0]!;
  let s21 = a[r2 + j0 + 1]!;
  let s22 = a[r2 + j0 + 2]!;
  let s23 = a[r2 + j0 + 3]!;
  let s30 = a[r3 + j0]!;
  let s31 = a[r3 + j0 + 1]!;
  let s32 = a[r3 + j0 + 2]!;
  let s33 = a[r3 + j0 + 3]!;
  for (let k = 0; k < j0; k++) {
    const x0 = l[r0 + k]!;
    const x1 = l[r1 + k]!;
    const x2 = l[r2 + k]!;
    const x3 = l[r3 + k]!;
    const y0 = l[q0 + k]!;
    const y1 = l[q1 + k]!;
    const y2 = l[q2 + k]!;
    const y3 = l[q3 + k]!;
    // fallow-ignore-next-line code-duplication -- the 4 × 4 outer product `subtractBlock` also takes, here of `L·Lᵀ`
    s00 -= x0 * y0;
    s01 -= x0 * y1;
    s02 -= x0 * y2;
    s03 -= x0 * y3;
    s10 -= x1 * y0;
    s11 -= x1 * y1;
    s12 -= x1 * y2;
    s13 -= x1 * y3;
    s20 -= x2 * y0;
    s21 -= x2 * y1;
    s22 -= x2 * y2;
    s23 -= x2 * y3;
    s30 -= x3 * y0;
    s31 -= x3 * y1;
    s32 -= x3 * y2;
    s33 -= x3 * y3;
  }
  choleskyFinish(l, n, j0, r0, s00, s01, s02, s03);
  choleskyFinish(l, n, j0, r1, s10, s11, s12, s13);
  choleskyFinish(l, n, j0, r2, s20, s21, s22, s23);
  choleskyFinish(l, n, j0, r3, s30, s31, s32, s33);
};

/**
 * Finishes row `r` of the four columns at `j0` from its partial sums over
 * `k < j0`, subtracting the terms inside the block in order.
 */
const choleskyFinish = (
  l: Float64Array,
  n: number,
  j0: number,
  r: number,
  s0: number,
  s1: number,
  s2: number,
  s3: number,
): void => {
  const q0 = j0 * n;
  const q1 = q0 + n;
  const q2 = q1 + n;
  const q3 = q2 + n;
  const x0 = s0 / l[q0 + j0]!;
  s1 -= x0 * l[q1 + j0]!;
  const x1 = s1 / l[q1 + j0 + 1]!;
  s2 -= x0 * l[q2 + j0]!;
  s2 -= x1 * l[q2 + j0 + 1]!;
  const x2 = s2 / l[q2 + j0 + 2]!;
  s3 -= x0 * l[q3 + j0]!;
  s3 -= x1 * l[q3 + j0 + 1]!;
  s3 -= x2 * l[q3 + j0 + 2]!;
  l[r + j0] = x0;
  l[r + j0 + 1] = x1;
  l[r + j0 + 2] = x2;
  l[r + j0 + 3] = s3 / l[q3 + j0 + 3]!;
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
 * Householder QR of an `m × n` matrix, `m ≥ n`: `R` (row-major `n × n`) and
 * the unit reflectors, column `k` of the column-major `v` holding `v_k`
 * (zero above row `k`), with `H_k = I − 2·v_k·v_kᵀ`. `qtb` is
 * `Hₙ₋₁·…·H₀·b` for the `b` given, if any, and `q` the thin `Q` (row-major
 * `m × n`) if asked for.
 */
interface Householder {
  readonly r: Float64Array;
  readonly v: Float64Array;
  readonly qtb: Option.Option<Float64Array>;
  readonly q: Option.Option<Float64Array>;
}

/** What to compute beside `R`. */
interface HouseholderOptions {
  readonly b?: ArrayLike<number>;
  readonly q?: boolean;
}

/** The Euclidean norm of `x[from, to)`, rescaled only when squaring would overflow or underflow. */
const norm2 = (x: Float64Array, from: number, to: number): number => norm2By(x, from, to - from, 1);

/** `norm2` of `count` entries `stride` apart from `from`. */
const norm2By = (x: Float64Array, from: number, count: number, stride: number): number => {
  const end = from + count * stride;
  let s = 0;
  for (let i = from; i < end; i += stride) s += x[i]! * x[i]!;
  if (s > 1e-280 && s < 1e280) return Math.sqrt(s);
  let scale = 0;
  for (let i = from; i < end; i += stride) scale = Math.max(scale, Math.abs(x[i]!));
  if (scale === 0 || !Number.isFinite(scale)) return scale;
  s = 0;
  for (let i = from; i < end; i += stride) s += (x[i]! / scale) ** 2;
  return scale * Math.sqrt(s);
};

/**
 * Builds the unit reflector for the `count` entries of `x` from `from`,
 * `stride` apart, into `v[at, at + count)`. False when they're all zero.
 */
const reflector = (
  x: Float64Array,
  from: number,
  count: number,
  stride: number,
  v: Float64Array,
  at: number,
): boolean => {
  const norm = norm2By(x, from, count, stride);
  if (norm === 0) return false;
  const top = x[from]!;
  const head = top - (top > 0 ? -norm : norm);
  v[at] = head;
  // The copy and `norm2`'s plain sum of squares in one pass.
  let squares = head * head;
  for (let i = 1, from_ = from + stride; i < count; i++, from_ += stride) {
    const xi = x[from_]!;
    v[at + i] = xi;
    squares += xi * xi;
  }
  const scale = squares > 1e-280 && squares < 1e280 ? Math.sqrt(squares) : norm2(v, at, at + count);
  for (let i = 0; i < count; i++) v[at + i]! /= scale;
  return true;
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

/**
 * Below this many entries, or this many columns, the JS reflections win:
 * copying into WebAssembly costs more than the narrow SIMD passes save.
 */
const QR_SIMD_MIN = 2048;
const QR_SIMD_MIN_COLUMNS = 8;

/**
 * Householder QR of `a`, with `b` carried along as an extra column: in
 * WebAssembly SIMD where it's available and the matrix is big enough, else
 * in JS. Both give every column the same arithmetic, so the same bits.
 */
const householder = (
  a: Float64Array,
  m: number,
  n: number,
  options: HouseholderOptions = {},
): Householder =>
  m * n < QR_SIMD_MIN || n < QR_SIMD_MIN_COLUMNS
    ? householderJs(a, m, n, options)
    : Option.match(Simd.workspace(m * (n + 1) + 2 * m * n), {
        onNone: () => householderJs(a, m, n, options),
        onSome: (s) => householderSimd(a, m, n, options, s),
      });

/** Column-major, four columns to a pass over each reflector. */
const householderJs = (
  a: Float64Array,
  m: number,
  n: number,
  { b, q }: HouseholderOptions,
): Householder => {
  const w = columnMajor(a, m, n, b);
  const width = w.length / m;
  const v = new Float64Array(m * n);
  for (let k = 0; k < n; k++) {
    const col = k * m;
    if (reflector(w, col + k, m - k, 1, v, col + k)) reflectColumns(v, col, w, k, width, k, m);
  }
  const r = new Float64Array(n * n);
  for (let j = 0; j < n; j++) for (let i = 0; i <= j; i++) r[i * n + j] = w[j * m + i]!;
  return {
    r,
    v,
    qtb: Option.map(Option.fromUndefinedOr(b), () => w.slice(n * m, (n + 1) * m)),
    q: q === true ? Option.some(thinQ(v, m, n)) : Option.none(),
  };
};

/** `a` column-major, with `b`, if given, as column `n`. */
const columnMajor = (
  a: Float64Array,
  m: number,
  n: number,
  b?: ArrayLike<number>,
): Float64Array => {
  const w = new Float64Array(m * (b === undefined ? n : n + 1));
  for (let i = 0; i < m; i++) for (let j = 0; j < n; j++) w[j * m + i] = a[i * n + j]!;
  if (b !== undefined) for (let i = 0; i < m; i++) w[n * m + i] = b[i]!;
  return w;
};

/**
 * Q = H₀·H₁·…·Hₙ₋₁ applied to the first n columns of the identity, row-major.
 * Column `j < k` is still `e_j` when `H_k` is applied, which leaves it alone.
 */
const thinQ = (v: Float64Array, m: number, n: number): Float64Array => {
  const qt = new Float64Array(m * n);
  for (let j = 0; j < n; j++) qt[j * m + j] = 1;
  for (let k = n - 1; k >= 0; k--) reflectColumns(v, k * m, qt, k, n, k, m);
  const q = new Float64Array(m * n);
  for (let j = 0; j < n; j++) for (let i = 0; i < m; i++) q[i * n + j] = qt[j * m + i]!;
  return q;
};

/**
 * Applies `v`'s reflector to columns `k..ld-1` of the row-major block at
 * `w` (row stride `ld`), rows `k..m-1`, in pairs on the SIMD kernel. An odd
 * count borrows column `k − 1`, which must not be read again below row `k`;
 * at `k = 0` the first column goes in JS.
 */
const reflectBlock = (
  s: Simd.SimdWorkspace,
  v: number,
  w: number,
  ld: number,
  k: number,
  m: number,
): void => {
  const cols = ld - k;
  const at = w + k * ld + k;
  if (cols % 2 === 0) s.reflect(v, at, ld, m - k, cols);
  else if (k > 0) s.reflect(v, at - 1, ld, m - k, cols + 1);
  else {
    if (cols > 1) s.reflect(v, at + 1, ld, m, cols - 1);
    reflectStrided(s.data, v, at, ld, m);
  }
};

/** Row-major in WebAssembly memory, the reflections applied by the SIMD kernel. */
const householderSimd = (
  a: Float64Array,
  m: number,
  n: number,
  { b, q }: HouseholderOptions,
  s: Simd.SimdWorkspace,
): Householder => {
  const d = s.data;
  const ld = rowMajor(d, a, m, n, b);
  const v = m * ld;
  d.fill(0, v, v + m * n);
  for (let k = 0; k < n; k++) {
    const vk = v + k * m + k;
    if (reflector(d, k * ld + k, m - k, ld, d, vk)) reflectBlock(s, vk, 0, ld, k, m);
  }
  const r = new Float64Array(n * n);
  for (let i = 0; i < n; i++) r.set(d.subarray(i * ld + i, i * ld + n), i * n + i);
  return {
    r,
    v: d.slice(v, v + m * n),
    qtb: Option.map(Option.fromUndefinedOr(b), () =>
      Float64Array.from({ length: m }, (_, i) => d[i * ld + n]!),
    ),
    q: q === true ? Option.some(simdQ(s, v, m, n)) : Option.none(),
  };
};

/** `a` row-major into `d` from 0, with `b`, if given, as column `n`; the row stride. */
const rowMajor = (
  d: Float64Array,
  a: Float64Array,
  m: number,
  n: number,
  b?: ArrayLike<number>,
): number => {
  const ld = b === undefined ? n : n + 1;
  for (let i = 0; i < m; i++) d.set(a.subarray(i * n, (i + 1) * n), i * ld);
  if (b !== undefined) for (let i = 0; i < m; i++) d[i * ld + n] = b[i]!;
  return ld;
};

/**
 * The thin `Q` from the reflectors at `v`, formed after them in the
 * workspace. Q's columns `j ≥ k` take `H_k`: the borrowed column `k − 1` is
 * `e_{k−1}`, zero from row `k` on, which the reflection leaves alone.
 */
const simdQ = (s: Simd.SimdWorkspace, v: number, m: number, n: number): Float64Array => {
  const d = s.data;
  const qm = v + m * n;
  d.fill(0, qm, qm + m * n);
  for (let j = 0; j < n; j++) d[qm + j * n + j] = 1;
  for (let k = n - 1; k >= 0; k--) reflectBlock(s, v + k * m + k, qm, n, k, m);
  return d.slice(qm, qm + m * n);
};

/** `reflect` on the `rows` entries of `d` from `x`, `ld` apart. */
const reflectStrided = (d: Float64Array, v: number, x: number, ld: number, rows: number): void => {
  let dot = 0;
  for (let i = 0; i < rows; i++) dot += d[v + i]! * d[x + i * ld]!;
  const twice = 2 * dot;
  for (let i = 0; i < rows; i++) d[x + i * ld]! -= twice * d[v + i]!;
};

/** Householder QR of `a` (`m × n`, `m ≥ n`). */
export const qr = (a: Float64Array, m: number, n: number): Qr => {
  const h = householder(a, m, n, { q: true });
  return { q: Option.getOrElse(h.q, () => thinQ(h.v, m, n)), r: h.r };
};

/** `R` of a QR factorisation and the least-squares solution it gives. */
export interface QrSolution {
  readonly r: Float64Array;
  readonly solution: Float64Array;
}

/** `R` of `a`'s QR (`m × n`, `m ≥ n`), without forming `Q`. */
export const qrUpper = (a: Float64Array, m: number, n: number): Float64Array =>
  householder(a, m, n).r;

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
  const { r, qtb } = householder(a, m, n, { b });
  const y = Option.getOrElse(qtb, () => Float64Array.from(b));
  return { r, solution: upperSolve(r, n, y.slice(0, n)) };
};

/** `Σ (b[i] − f[i])²` in order of `i`, over `f`'s length. */
export const sumSquaredDifferences = (b: ArrayLike<number>, f: Float64Array): number => {
  let s = 0;
  for (let i = 0; i < f.length; i++) s += ((b[i] ?? 0) - f[i]!) ** 2;
  return s;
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
  { d, e, w }: SymmetricBlock,
  n: number,
  reduction: Reduction,
  accumulate: Option.Option<(d: Float64Array) => void>,
): void => {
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
      for (let j = 0; j < i; j++) {
        e[j] = 0;
        w[i * n + j] = d[j]!;
      }
      reduction.product(i);
      f = 0;
      for (let j = 0; j < i; j++) {
        e[j]! /= h;
        f += e[j]! * d[j]!;
      }
      const hh = f / (h + h);
      for (let j = 0; j < i; j++) e[j]! -= hh * d[j]!;
      reduction.update(i);
    }
    d[i] = h;
  }
  if (Option.isNone(accumulate)) {
    // `d[j]` holds `h` for the reflection at row `j`; the diagonal is where
    // the accumulation below would have read it from.
    for (let j = 0; j < n; j++) d[j] = w[j * n + j]!;
  } else accumulate.value(d);
  e[0] = 0;
};

/**
 * `tred2`'s two matrix steps for the leading `i × i` block: `e = A·d`, then
 * `A −= d·eᵀ + e·dᵀ`, moving column `i − 1` into `d` and clearing column `i`.
 */
interface Reduction {
  readonly product: (i: number) => void;
  readonly update: (i: number) => void;
}

/** The JS steps, over `A`'s upper triangle. */
const jsReduction = ({ d, e, w }: SymmetricBlock, n: number): Reduction => ({
  product: (i) => symmetricProduct(w, n, i, d, e),
  update: (i) => {
    for (let j = 0; j < i; j++) {
      const wj = j * n;
      const f = d[j]!;
      const g = e[j]!;
      for (let k = j; k < i; k++) w[wj + k]! -= f * e[k]! + g * d[k]!;
      d[j] = w[wj + i - 1]!;
      w[wj + i] = 0;
    }
  },
});

/**
 * The SIMD steps, with `w` at the start of the workspace and `d` and `e` at
 * `at` and `at + n`. They keep the whole block symmetric, so each entry of
 * the product is one row's dot product in order, the sum the JS steps form
 * from the upper triangle.
 */
const simdReduction = (ws: Simd.SimdWorkspace, n: number, at: number): Reduction => ({
  product: (i) => ws.symv(0, n, i, at, at + n),
  update: (i) => {
    ws.rank2(0, n, i, at, at + n);
    const w = ws.data;
    for (let j = 0; j < i; j++) {
      w[at + j] = w[j * n + i - 1]!;
      w[j * n + i] = 0;
    }
  },
});

/**
 * `e[0..i) = A·d[0..i)` for the symmetric `A` whose upper triangle is in `w`,
 * as `tred2` sums it: row `j`'s dot product starts from what earlier rows
 * added to `e[j]`. Four rows run together so their dot products overlap; each
 * sum keeps its order.
 */
const symmetricProduct = (
  w: Float64Array,
  n: number,
  i: number,
  d: Float64Array,
  e: Float64Array,
): void => {
  let j = 0;
  for (; j + 4 <= i; j += 4) {
    const r0 = j * n;
    const r1 = r0 + n;
    const r2 = r1 + n;
    const r3 = r2 + n;
    const f0 = d[j]!;
    const f1 = d[j + 1]!;
    const f2 = d[j + 2]!;
    const f3 = d[j + 3]!;
    let g0 = e[j]! + w[r0 + j]! * f0;
    g0 += w[r0 + j + 1]! * f1;
    e[j + 1]! += w[r0 + j + 1]! * f0;
    g0 += w[r0 + j + 2]! * f2;
    e[j + 2]! += w[r0 + j + 2]! * f0;
    g0 += w[r0 + j + 3]! * f3;
    e[j + 3]! += w[r0 + j + 3]! * f0;
    let g1 = e[j + 1]! + w[r1 + j + 1]! * f1;
    g1 += w[r1 + j + 2]! * f2;
    e[j + 2]! += w[r1 + j + 2]! * f1;
    g1 += w[r1 + j + 3]! * f3;
    e[j + 3]! += w[r1 + j + 3]! * f1;
    let g2 = e[j + 2]! + w[r2 + j + 2]! * f2;
    g2 += w[r2 + j + 3]! * f3;
    e[j + 3]! += w[r2 + j + 3]! * f2;
    let g3 = e[j + 3]! + w[r3 + j + 3]! * f3;
    for (let k = j + 4; k < i; k++) {
      const dk = d[k]!;
      const a0 = w[r0 + k]!;
      const a1 = w[r1 + k]!;
      const a2 = w[r2 + k]!;
      const a3 = w[r3 + k]!;
      g0 += a0 * dk;
      g1 += a1 * dk;
      g2 += a2 * dk;
      g3 += a3 * dk;
      e[k] = e[k]! + a0 * f0 + a1 * f1 + a2 * f2 + a3 * f3;
    }
    e[j] = g0;
    e[j + 1] = g1;
    e[j + 2] = g2;
    e[j + 3] = g3;
  }
  for (; j < i; j++) {
    const wj = j * n;
    const f = d[j]!;
    let g = e[j]! + w[wj + j]! * f;
    for (let k = j + 1; k < i; k++) {
      g += w[wj + k]! * d[k]!;
      e[k]! += w[wj + k]! * f;
    }
    e[j] = g;
  }
};

/** Accumulates the reflections in `w` into the orthogonal `Q` (`tred2`'s second half). */
const accumulate = (w: Float64Array, n: number, d: Float64Array): void => {
  for (let i = 0; i < n - 1; i++) {
    const wi = i * n;
    const next = (i + 1) * n;
    w[wi + n - 1] = w[wi + i]!;
    w[wi + i] = 1;
    const h = d[i + 1]!;
    if (h !== 0) {
      for (let k = 0; k <= i; k++) d[k] = w[next + k]! / h;
      for (let j = 0; j <= i; j++) projectRow(w, j * n, next, d, i + 1);
    }
    for (let k = 0; k <= i; k++) w[next + k] = 0;
  }
  finishAccumulate(w, 0, n, d);
};

/** `w[r..r+len) −= (w[r..r+len) · w[v..v+len)) · u[0..len)`, the dot product in order. */
const projectRow = (w: Float64Array, r: number, v: number, u: Float64Array, len: number): void => {
  let g = 0;
  for (let k = 0; k < len; k++) g += w[v + k]! * w[r + k]!;
  for (let k = 0; k < len; k++) w[r + k]! -= g * u[k]!;
};

/** Moves the last column of the `n × n` matrix at `w + q` into `d` and leaves `eₙ` there. */
const finishAccumulate = (w: Float64Array, q: number, n: number, d: Float64Array): void => {
  for (let j = 0; j < n; j++) {
    d[j] = w[q + j * n + n - 1]!;
    w[q + j * n + n - 1] = 0;
  }
  w[q + n * n - 1] = 1;
};

/** Copies the transpose of the `n × n` matrix at `from` to `to`. */
const transposeInto = (x: Float64Array, from: number, to: number, n: number): void => {
  for (let j = 0; j < n; j++) for (let k = 0; k < n; k++) x[to + k * n + j] = x[from + j * n + k]!;
};

/**
 * `accumulate` on `Qᵀ`, held after `w` in the workspace, so the SIMD kernel
 * takes the dot products of many columns at once. Every entry sees the same
 * operations in the same order.
 */
const accumulateSimd = (ws: Simd.SimdWorkspace, n: number, d: Float64Array): void => {
  const x = ws.data;
  const t = n * n + 2 * n;
  const v = t + n * n;
  const u = v + n;
  transposeInto(x, 0, t, n);
  for (let i = 0; i < n - 1; i++) {
    x[t + (n - 1) * n + i] = x[t + i * n + i]!;
    x[t + i * n + i] = 1;
    const h = d[i + 1]!;
    if (h !== 0) {
      for (let k = 0; k <= i; k++) x[v + k] = x[t + k * n + i + 1]!;
      for (let k = 0; k <= i; k++) x[u + k] = x[v + k]! / h;
      ws.project(v, u, t, n, i + 1, i + 1);
    }
    for (let k = 0; k <= i; k++) x[t + k * n + i + 1] = 0;
  }
  transposeInto(x, t, 0, n);
  finishAccumulate(x, 0, n, d);
};

/**
 * Applies one QL sweep's rotations to the rows of `w`: rotation `i` (from
 * `m − 1` down to `l`) mixes rows `i` and `i + 1` by `rc[i]`, `rs[i]`. Each
 * column runs the whole chain, carrying row `i + 1` in a register, so every
 * entry sees the same operations, in the same order, as one row pass per
 * rotation.
 */
const sweepRows = (
  w: Float64Array,
  n: number,
  l: number,
  m: number,
  rc: Float64Array,
  rs: Float64Array,
): void => {
  let k = 0;
  for (; k + 3 < n; k += 4) {
    let b0 = w[m * n + k]!;
    let b1 = w[m * n + k + 1]!;
    let b2 = w[m * n + k + 2]!;
    let b3 = w[m * n + k + 3]!;
    for (let i = m - 1; i >= l; i--) {
      const r = i * n + k;
      const a0 = w[r]!;
      const a1 = w[r + 1]!;
      const a2 = w[r + 2]!;
      const a3 = w[r + 3]!;
      const c = rc[i]!;
      const s = rs[i]!;
      w[r + n] = s * a0 + c * b0;
      w[r + n + 1] = s * a1 + c * b1;
      w[r + n + 2] = s * a2 + c * b2;
      w[r + n + 3] = s * a3 + c * b3;
      b0 = c * a0 - s * b0;
      b1 = c * a1 - s * b1;
      b2 = c * a2 - s * b2;
      b3 = c * a3 - s * b3;
    }
    w[l * n + k] = b0;
    w[l * n + k + 1] = b1;
    w[l * n + k + 2] = b2;
    w[l * n + k + 3] = b3;
  }
  for (; k < n; k++) {
    let b = w[m * n + k]!;
    for (let i = m - 1; i >= l; i--) {
      const a = w[i * n + k]!;
      const c = rc[i]!;
      const s = rs[i]!;
      w[(i + 1) * n + k] = s * a + c * b;
      b = c * a - s * b;
    }
    w[l * n + k] = b;
  }
};

/** Each QL sweep's cosines and sines, by row, and how to apply them to the eigenvectors. */
interface Rotations {
  readonly rc: Float64Array;
  readonly rs: Float64Array;
  readonly apply: (l: number, m: number) => void;
}

/** Below this order copying into WebAssembly memory costs more than SIMD saves. */
const EIGEN_SIMD_MIN = 16;

const noRotations = (n: number): Rotations => ({
  rc: new Float64Array(n),
  rs: new Float64Array(n),
  apply: () => {},
});

const jsRotations = (w: Float64Array, n: number): Rotations => {
  const rc = new Float64Array(n);
  const rs = new Float64Array(n);
  return { rc, rs, apply: (l, m) => sweepRows(w, n, l, m, rc, rs) };
};

/** Rotations kept in the workspace after `w`, for the SIMD sweep. */
const simdRotations = (ws: Simd.SimdWorkspace, n: number): Rotations => {
  const c = n * n;
  return {
    rc: ws.data.subarray(c, c + n),
    rs: ws.data.subarray(c + n, c + 2 * n),
    apply: (l, m) => ws.sweep(l * n, n, n, m - l + 1, c + l, c + n + l),
  };
};

/**
 * The implicit QL algorithm on the tridiagonal `d`, `e` (EISPACK's `tql2`,
 * after JAMA). Each sweep's rotations go to `rotations.apply`, which puts
 * them to the eigenvectors. Returns whether every eigenvalue converged.
 */
// fallow-ignore-next-line complexity -- EISPACK's tql2, kept step for step
const tridiagonalQl = (
  n: number,
  d: Float64Array,
  e: Float64Array,
  rotations: Rotations,
): boolean => {
  for (let i = 1; i < n; i++) e[i - 1] = e[i]!;
  e[n - 1] = 0;
  const { rc, rs } = rotations;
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
          rc[i] = c;
          rs[i] = s;
        }
        rotations.apply(l, m);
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
export const symmetricEigen = (a: Float64Array, n: number): Eigen =>
  Option.match(eigenWorkspace(n, 2 * n * n + 6 * n), {
    onNone: () => {
      const block = jsBlock(a, n);
      const accumulateJs = (d: Float64Array) => accumulate(block.w, n, d);
      tridiagonalise(block, n, jsReduction(block, n), Option.some(accumulateJs));
      return finishEigen(a, block, n, jsRotations(block.w, n));
    },
    onSome: (ws) => {
      // `w`, then the rotations, `Qᵀ` and its scratch (`accumulateSimd`), then `d` and `e`.
      const at = 2 * n * n + 4 * n;
      const block = symmetricBlock(a, n, ws.data, at);
      const accumulateWasm = (d: Float64Array) => accumulateSimd(ws, n, d);
      tridiagonalise(block, n, simdReduction(ws, n, at), Option.some(accumulateWasm));
      return finishEigen(a, block, n, simdRotations(ws, n));
    },
  });

/** A fresh block for the JS kernels. */
const jsBlock = (a: Float64Array, n: number): SymmetricBlock =>
  symmetricBlock(a, n, new Float64Array(n * n + 2 * n), n * n);

/** SIMD scratch of `doubles` for an `n × n` eigenproblem, if it's large enough to gain. */
const eigenWorkspace = (n: number, doubles: number): Option.Option<Simd.SimdWorkspace> =>
  n < EIGEN_SIMD_MIN ? Option.none() : Simd.workspace(doubles);

/** A symmetric matrix and the diagonal and subdiagonal it reduces to. */
interface SymmetricBlock {
  readonly w: Float64Array;
  readonly d: Float64Array;
  readonly e: Float64Array;
}

/** `a`'s upper triangle reflected into the start of `data`, with `d` and `e` at `at` and `at + n`. */
const symmetricBlock = (
  a: Float64Array,
  n: number,
  data: Float64Array,
  at: number,
): SymmetricBlock => {
  const w = data.subarray(0, n * n);
  w.set(symmetricCopy(a, n));
  return { d: data.subarray(at, at + n), e: data.subarray(at + n, at + 2 * n), w };
};

/** QL on the tridiagonal form, then the eigenpairs sorted; Jacobi if QL doesn't converge. */
const finishEigen = (
  a: Float64Array,
  { d, e, w }: SymmetricBlock,
  n: number,
  rotations: Rotations,
): Eigen => {
  if (!tridiagonalQl(n, d, e, rotations)) return jacobiEigen(a, n);
  // Row `j` of `w` is the eigenvector for `d[j]`.
  return sortEigen(d, (j, r) => w[j * n + r]!, n);
};

/** The eigenvalues of a symmetric matrix, ascending, without its eigenvectors. Reads `a`'s upper triangle. */
export const symmetricEigenvalues = (a: Float64Array, n: number): Float64Array =>
  Option.match(eigenWorkspace(n, n * n + 2 * n), {
    onNone: () => {
      const block = jsBlock(a, n);
      tridiagonalise(block, n, jsReduction(block, n), Option.none());
      return finishEigenvalues(a, n, block);
    },
    onSome: (ws) => {
      const block = symmetricBlock(a, n, ws.data, n * n);
      tridiagonalise(block, n, simdReduction(ws, n, n * n), Option.none());
      return finishEigenvalues(a, n, block);
    },
  });

/** QL on the tridiagonal form, copied out and sorted; Jacobi if QL doesn't converge. */
const finishEigenvalues = (a: Float64Array, n: number, { d, e }: SymmetricBlock): Float64Array =>
  n > 0 && !tridiagonalQl(n, d, e, noRotations(n)) ? jacobiEigen(a, n).values : d.slice().sort();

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
  const order = Array.sort(
    Array.makeBy(n, (i) => i),
    Order.mapInput(Order.Number, (i: number) => values[i]!),
  );
  const vectors = new Float64Array(n * n);
  for (let c = 0; c < n; c++) {
    const from = order[c]!;
    for (let r = 0; r < n; r++) vectors[r * n + c] = vector(from, r);
  }
  return { values: Float64Array.from(order, (i) => values[i]!), vectors };
};
