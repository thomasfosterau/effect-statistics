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
  matrix: Float64Array,
  rightHandSide: Float64Array,
  rows: number,
  inner: number,
  columns: number,
  out: Float64Array,
): Float64Array => {
  if (columns === 1) return matvec(matrix, rightHandSide, rows, inner, out);
  const m4 = rows - (rows % 4);
  const n4 = columns - (columns % 4);
  // Even a 4 × 4 product is several times faster in WebAssembly, copies included.
  if (m4 > 0 && n4 > 0 && Simd.matmulBlocks(matrix, rightHandSide, inner, columns, m4, n4, out)) {
    entries(matrix, rightHandSide, inner, columns, 0, m4, n4, columns, out);
    entries(matrix, rightHandSide, inner, columns, m4, rows, 0, columns, out);
    return out;
  }
  // Columns `j..j+3` of `b`, packed so the micro-kernel reads them contiguously.
  const panel = new Float64Array(4 * inner);
  for (let column = 0; column < n4; column += 4) {
    for (let term = 0, position = 0; term < inner; term++, position += 4) {
      const sum = term * columns + column;
      panel[position] = rightHandSide[sum]!;
      panel[position + 1] = rightHandSide[sum + 1]!;
      panel[position + 2] = rightHandSide[sum + 2]!;
      panel[position + 3] = rightHandSide[sum + 3]!;
    }
    for (let row = 0; row < m4; row += 4) block4x4(matrix, panel, inner, columns, row, column, out);
    for (let row = m4; row < rows; row++) block1x4(matrix, panel, inner, columns, row, column, out);
  }
  entries(matrix, rightHandSide, inner, columns, 0, rows, n4, columns, out);
  return out;
};

/** `out[i, j]` for `i` in `[i0, i1)` and `j` in `[j0, j1)`, one in-order dot product each. */
const entries = (
  matrix: Float64Array,
  rightHandSide: Float64Array,
  inner: number,
  columns: number,
  i0: number,
  i1: number,
  j0: number,
  j1: number,
  out: Float64Array,
): void => {
  for (let row = i0; row < i1; row++) {
    for (let column = j0; column < j1; column++) {
      let accumulated = 0;
      for (let term = 0, product = row * inner; term < inner; term++)
        accumulated += matrix[product + term]! * rightHandSide[term * columns + column]!;
      out[row * columns + column] = accumulated;
    }
  }
};

/** Rows `i..i+3` by panel columns `j..j+3`, in sixteen accumulators. */
const block4x4 = (
  matrix: Float64Array,
  panel: Float64Array,
  inner: number,
  columns: number,
  row: number,
  column: number,
  out: Float64Array,
): void => {
  const r0 = row * inner;
  const r1 = r0 + inner;
  const r2 = r1 + inner;
  const r3 = r2 + inner;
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
  for (let term = 0, position = 0; term < inner; term++, position += 4) {
    const a0 = matrix[r0 + term]!;
    const a1 = matrix[r1 + term]!;
    const a2 = matrix[r2 + term]!;
    const a3 = matrix[r3 + term]!;
    const b0 = panel[position]!;
    const b1 = panel[position + 1]!;
    const b2 = panel[position + 2]!;
    const b3 = panel[position + 3]!;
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
  const o0 = row * columns + column;
  const o1 = o0 + columns;
  const o2 = o1 + columns;
  const o3 = o2 + columns;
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

/** Row `row` by panel columns `j..j+3`. */
const block1x4 = (
  matrix: Float64Array,
  panel: Float64Array,
  inner: number,
  columns: number,
  row: number,
  column: number,
  out: Float64Array,
): void => {
  const r0 = row * inner;
  let c0 = 0;
  let c1 = 0;
  let c2 = 0;
  let c3 = 0;
  for (let term = 0, position = 0; term < inner; term++, position += 4) {
    const a0 = matrix[r0 + term]!;
    c0 += a0 * panel[position]!;
    c1 += a0 * panel[position + 1]!;
    c2 += a0 * panel[position + 2]!;
    c3 += a0 * panel[position + 3]!;
  }
  const sum = row * columns + column;
  out[sum] = c0;
  out[sum + 1] = c1;
  out[sum + 2] = c2;
  out[sum + 3] = c3;
};

/** `out = a · x` for `matrix` of `m × k`: one dot product per row. */
const matvec = (
  matrix: Float64Array,
  values: Float64Array,
  rows: number,
  inner: number,
  out: Float64Array,
): Float64Array => {
  for (let row = 0; row < rows; row++) {
    let accumulated = 0;
    for (let term = 0, product = row * inner; term < inner; term++)
      accumulated += matrix[product + term]! * values[term]!;
    out[row] = accumulated;
  }
  return out;
};

/** `out = aᵀ` for `matrix` of `m × n`. */
export const transpose = (
  matrix: Float64Array,
  rows: number,
  columns: number,
  out: Float64Array,
): Float64Array => {
  for (let row = 0; row < rows; row++)
    for (let column = 0; column < columns; column++)
      out[column * rows + row] = matrix[row * columns + column]!;
  return out;
};

/** The largest absolute entry. */
export const maxAbs = (matrix: ArrayLike<number>): number => {
  // Four running maxima, so the comparisons don't wait on each other; NaN is skipped either way.
  let m0 = 0;
  let m1 = 0;
  let m2 = 0;
  let m3 = 0;
  let row = 0;
  for (; row + 3 < matrix.length; row += 4) {
    const v0 = Math.abs(matrix[row]!);
    const v1 = Math.abs(matrix[row + 1]!);
    const v2 = Math.abs(matrix[row + 2]!);
    const v3 = Math.abs(matrix[row + 3]!);
    if (v0 > m0) m0 = v0;
    if (v1 > m1) m1 = v1;
    if (v2 > m2) m2 = v2;
    if (v3 > m3) m3 = v3;
  }
  for (; row < matrix.length; row++) {
    const magnitude = Math.abs(matrix[row]!);
    if (magnitude > m0) m0 = magnitude;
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
const pivotRow = (matrix: Float64Array, columns: number, inner: number): number => {
  let value = inner;
  let best = Math.abs(matrix[inner * columns + inner]!);
  for (let row = inner + 1; row < columns; row++) {
    const magnitude = Math.abs(matrix[row * columns + inner]!);
    if (magnitude > best) {
      best = magnitude;
      value = row;
    }
  }
  return value;
};

/** Swaps rows `index` and `column` of an `columns`-column matrix, through `row`. */
const swapRows = (
  matrix: Float64Array,
  columns: number,
  index: number,
  column: number,
  row: Float64Array,
): void => {
  row.set(matrix.subarray(index * columns, index * columns + columns));
  matrix.copyWithin(index * columns, column * columns, column * columns + columns);
  matrix.set(row, column * columns);
};

/**
 * Eliminates column `inner` below the pivot in columns before `end`, storing the
 * multipliers in place. Rows go in fours so each pass reads the pivot row once; every entry gets
 * the same single update as one row at a time.
 */
const eliminate = (matrix: Float64Array, columns: number, inner: number, end: number): void => {
  const pivotStart = inner * columns;
  const pivot = matrix[pivotStart + inner]!;
  let sum = inner + 1;
  for (; sum + 3 < columns; sum += 4) {
    const r0 = sum * columns;
    const r1 = r0 + columns;
    const r2 = r1 + columns;
    const r3 = r2 + columns;
    const f0 = (matrix[r0 + inner]! /= pivot);
    const f1 = (matrix[r1 + inner]! /= pivot);
    const f2 = (matrix[r2 + inner]! /= pivot);
    const f3 = (matrix[r3 + inner]! /= pivot);
    for (let column = inner + 1; column < end; column++) {
      const value = matrix[pivotStart + column]!;
      matrix[r0 + column]! -= f0 * value;
      matrix[r1 + column]! -= f1 * value;
      matrix[r2 + column]! -= f2 * value;
      matrix[r3 + column]! -= f3 * value;
    }
  }
  for (; sum < columns; sum++) {
    const product = sum * columns;
    const factor = (matrix[product + inner]! /= pivot);
    for (let column = inner + 1; column < end; column++)
      matrix[product + column]! -= factor * matrix[pivotStart + column]!;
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
export const lu = (matrix: Float64Array, columns: number): Lu => {
  const workspaceResult = workspace(columns * columns);
  const data = workspaceResult.data;
  data.set(matrix);
  const pivots = Int32Array.from({ length: columns }, (_, index) => index);
  const tolerance = columns * EPS * maxAbs(matrix);
  const row = new Float64Array(columns);
  let sign = 1;
  for (let k0 = 0; k0 < columns; k0 += LU_BLOCK) {
    const end = Math.min(k0 + LU_BLOCK, columns);
    for (let inner = k0; inner < end; inner++) {
      const pivotRowValue = pivotRow(data, columns, inner);
      if (pivotRowValue !== inner) {
        swapRows(data, columns, inner, pivotRowValue, row);
        const pivot = pivots[inner]!;
        pivots[inner] = pivots[pivotRowValue]!;
        pivots[pivotRowValue] = pivot;
        sign = -sign;
      }
      if (!(Math.abs(data[inner * columns + inner]!) > tolerance))
        return { n: columns, lu: data.slice(0, columns * columns), pivots, sign, singular: true };
      eliminate(data, columns, inner, end);
    }
    if (end < columns) {
      for (let inner = k0; inner < end; inner++) eliminateRight(data, columns, inner, end);
      update(
        workspaceResult,
        end * columns + k0,
        columns,
        k0 * columns + end,
        columns,
        end * columns + end,
        columns,
        columns - end,
        end - k0,
        columns - end,
      );
    }
  }
  return { n: columns, lu: data.slice(0, columns * columns), pivots, sign, singular: false };
};

/** The panel's rows of `U` right of it: eliminates column `inner` from rows `k+1..end-1`, columns `end..n-1`. */
const eliminateRight = (
  matrix: Float64Array,
  columns: number,
  inner: number,
  end: number,
): void => {
  const rk = inner * columns;
  for (let row = inner + 1; row < end; row++) {
    const product = row * columns;
    const projection = matrix[product + inner]!;
    for (let column = end; column < columns; column++)
      matrix[product + column]! -= projection * matrix[rk + column]!;
  }
};

/** A WebAssembly workspace where it's available, else a plain one with the JS block update. */
const workspace = (doubles: number): Simd.Workspace =>
  Option.getOrElse(Simd.workspace(doubles), () => {
    const data = new Float64Array(doubles);
    return {
      data,
      subtract: (leftStart, lda, rightStart, ldb, targetStart, ldc, mb, inner, nb) => {
        for (let row = 0; row < mb; row += 4)
          for (let column = 0; column < nb; column += 4)
            subtractBlock(
              data,
              leftStart + row * lda,
              lda,
              rightStart + column,
              ldb,
              targetStart + row * ldc + column,
              ldc,
              inner,
            );
      },
    };
  });

/**
 * `c -= a · b` over an `m × n` block with inner dimension `inner`, every entry's
 * terms subtracted in order: the workspace's kernel for the multiple-of-four
 * part, scalar loops for the edges.
 */
const update = (
  word: Simd.Workspace,
  leftStart: number,
  lda: number,
  rightStart: number,
  ldb: number,
  targetStart: number,
  ldc: number,
  rows: number,
  inner: number,
  columns: number,
): void => {
  const m4 = rows - (rows % 4);
  const n4 = columns - (columns % 4);
  if (m4 > 0 && n4 > 0)
    word.subtract(leftStart, lda, rightStart, ldb, targetStart, ldc, m4, inner, n4);
  const data = word.data;
  for (let row = 0; row < rows; row++) {
    for (let column = row < m4 ? n4 : 0; column < columns; column++) {
      let blockStart = data[targetStart + row * ldc + column]!;
      for (let term = 0; term < inner; term++)
        blockStart -= data[leftStart + row * lda + term]! * data[rightStart + term * ldb + column]!;
      data[targetStart + row * ldc + column] = blockStart;
    }
  }
};

/** One 4 × 4 block of the JS block update, in sixteen accumulators. */
// fallow-ignore-next-line complexity -- an unrolled 4 × 4 register block
const subtractBlock = (
  diagonal: Float64Array,
  leftStart: number,
  lda: number,
  rightStart: number,
  ldb: number,
  targetStart: number,
  ldc: number,
  inner: number,
): void => {
  const a1 = leftStart + lda;
  const a2 = a1 + lda;
  const a3 = a2 + lda;
  const c1 = targetStart + ldc;
  const c2 = c1 + ldc;
  const c3 = c2 + ldc;
  let s00 = diagonal[targetStart]!;
  let s01 = diagonal[targetStart + 1]!;
  let s02 = diagonal[targetStart + 2]!;
  let s03 = diagonal[targetStart + 3]!;
  let s10 = diagonal[c1]!;
  let s11 = diagonal[c1 + 1]!;
  let s12 = diagonal[c1 + 2]!;
  let s13 = diagonal[c1 + 3]!;
  let s20 = diagonal[c2]!;
  let s21 = diagonal[c2 + 1]!;
  let s22 = diagonal[c2 + 2]!;
  let s23 = diagonal[c2 + 3]!;
  let s30 = diagonal[c3]!;
  let s31 = diagonal[c3 + 1]!;
  let s32 = diagonal[c3 + 2]!;
  let s33 = diagonal[c3 + 3]!;
  for (let term = 0, position = rightStart; term < inner; term++, position += ldb) {
    const x0 = diagonal[leftStart + term]!;
    const x1 = diagonal[a1 + term]!;
    const x2 = diagonal[a2 + term]!;
    const x3 = diagonal[a3 + term]!;
    const y0 = diagonal[position]!;
    const y1 = diagonal[position + 1]!;
    const y2 = diagonal[position + 2]!;
    const y3 = diagonal[position + 3]!;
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
  diagonal[targetStart] = s00;
  diagonal[targetStart + 1] = s01;
  diagonal[targetStart + 2] = s02;
  diagonal[targetStart + 3] = s03;
  diagonal[c1] = s10;
  diagonal[c1 + 1] = s11;
  diagonal[c1 + 2] = s12;
  diagonal[c1 + 3] = s13;
  diagonal[c2] = s20;
  diagonal[c2 + 1] = s21;
  diagonal[c2 + 2] = s22;
  diagonal[c2 + 3] = s23;
  diagonal[c3] = s30;
  diagonal[c3 + 1] = s31;
  diagonal[c3 + 2] = s32;
  diagonal[c3 + 3] = s33;
};

/**
 * `out[i, c] -= Σₖ m[i, k] · out[k, c]` for `k` in `[from, to)`, subtracting
 * the terms one at a time in order of `k`, four rows of `out` per pass.
 */
const subtractRows = (
  matrix: Float64Array,
  columns: number,
  out: Float64Array,
  cols: number,
  row: number,
  from: number,
  to: number,
): void => {
  const target = row * cols;
  const lrow = row * columns;
  let currentFrom = from;
  for (; currentFrom + 3 < to; currentFrom += 4) {
    const l0 = matrix[lrow + currentFrom]!;
    const l1 = matrix[lrow + currentFrom + 1]!;
    const l2 = matrix[lrow + currentFrom + 2]!;
    const l3 = matrix[lrow + currentFrom + 3]!;
    const o0 = currentFrom * cols;
    const o1 = o0 + cols;
    const o2 = o1 + cols;
    const o3 = o2 + cols;
    for (let column = 0; column < cols; column++) {
      let outEntry = out[target + column]!;
      outEntry -= l0 * out[o0 + column]!;
      outEntry -= l1 * out[o1 + column]!;
      outEntry -= l2 * out[o2 + column]!;
      outEntry -= l3 * out[o3 + column]!;
      out[target + column] = outEntry;
    }
  }
  for (; currentFrom < to; currentFrom++) {
    const lowerStart = matrix[lrow + currentFrom]!;
    const product = currentFrom * cols;
    for (let column = 0; column < cols; column++)
      out[target + column]! -= lowerStart * out[product + column]!;
  }
};

/**
 * Solves `A·X = B` for `B` of `n × cols`, given `A`'s LU. Rows go in blocks of
 * four: each row of `U·X = Y` subtracts the terms beyond its block before
 * those inside it, so a block's outer terms are one matrix update.
 */
export const luSolve = (
  field: Lu,
  rightHandSide: Float64Array,
  cols: number,
  out: Float64Array,
): Float64Array => {
  const { n: columns, pivots } = field;
  for (let row = 0; row < columns; row++)
    out.set(rightHandSide.subarray(pivots[row]! * cols, (pivots[row]! + 1) * cols), row * cols);
  return Option.match(
    cols < SOLVE_SIMD_MIN_COLUMNS || columns < SOLVE_SIMD_MIN
      ? Option.none()
      : Simd.workspace(columns * columns + columns * cols),
    {
      onNone: () => luSolveJs(field, out, cols),
      onSome: (simdWorkspace) => luSolveSimd(field, out, cols, simdWorkspace, false),
    },
  );
};

/**
 * `A⁻¹` from its LU: the solve with `P` as the right-hand side. With SIMD it
 * solves for the identity instead, whose forward pass leaves `L⁻¹`, lower
 * triangular, so it skips the columns right of each block of rows (they stay
 * `+0` in the full pass too), then permutes the columns. Each column's
 * arithmetic is the full solve's, so the bits are the same.
 */
export const luInverse = (field: Lu): Float64Array => {
  const { n: columns, pivots } = field;
  const out = new Float64Array(columns * columns);
  return Option.match(
    columns < SOLVE_SIMD_MIN ? Option.none() : Simd.workspace(2 * columns * columns),
    {
      onNone: () => {
        for (let row = 0; row < columns; row++) out[row * columns + pivots[row]!] = 1;
        return luSolveJs(field, out, columns);
      },
      onSome: (simdWorkspace) => {
        for (let row = 0; row < columns; row++) out[row * columns + row] = 1;
        const luSolveSimdResult = luSolveSimd(field, out, columns, simdWorkspace, true);
        const inverse = new Float64Array(columns * columns);
        for (let row = 0; row < columns * columns; row += columns)
          for (let index = 0; index < columns; index++)
            inverse[row + pivots[index]!] = luSolveSimdResult[row + index]!;
        return inverse;
      },
    },
  );
};

const SOLVE_SIMD_MIN = 8;
const SOLVE_SIMD_MIN_COLUMNS = 4;

const luSolveJs = (field: Lu, out: Float64Array, cols: number): Float64Array => {
  const { lu: matrix, n: columns } = field;
  // Forward: L·Y = P·B, with L's unit diagonal.
  for (let row = 1; row < columns; row++) subtractRows(matrix, columns, out, cols, row, 0, row);
  // Back: U·X = Y.
  for (let row = columns - 1; row >= 0; row--) {
    const end = Math.min(row - (row % 4) + 4, columns);
    subtractRows(matrix, columns, out, cols, row, end, columns);
    subtractRows(matrix, columns, out, cols, row, row + 1, end);
    divideRow(out, cols, row, matrix[row * columns + row]!);
  }
  return out;
};

/** `L` (unit diagonal) and `U`, each `n × n`. */
export interface LuFactors {
  readonly lower: Float64Array;
  readonly upper: Float64Array;
}

/** Unpacks `L` and `U` from an LU. */
export const luFactors = (field: Lu): LuFactors => {
  const { lu: matrix, n: columns } = field;
  const lower = new Float64Array(columns * columns);
  const upper = new Float64Array(columns * columns);
  for (let row = 0; row < columns; row++) {
    const product = row * columns;
    lower.set(matrix.subarray(product, product + row), product);
    lower[product + row] = 1;
    upper.set(matrix.subarray(product + row, product + columns), product + row);
  }
  return { lower, upper };
};

const divideRow = (out: Float64Array, cols: number, row: number, dataStart: number): void => {
  for (let column = 0, product = row * cols; column < cols; column++)
    out[product + column]! /= dataStart;
};

/** `luSolveJs` with each block's outer terms on the workspace kernel. */
/** The blocked solve; `lower` when `out` is the identity, so the forward pass needs only columns left of each block's end. */
const luSolveSimd = (
  field: Lu,
  out: Float64Array,
  cols: number,
  word: Simd.Workspace,
  lower: boolean,
): Float64Array => {
  const { lu: matrix, n: columns } = field;
  const data = word.data;
  const product = columns * columns;
  data.set(matrix, 0);
  data.set(out, product);
  const rows = data.subarray(product, product + columns * cols);
  for (let i0 = 0; i0 < columns; i0 += 4) {
    const end = Math.min(i0 + 4, columns);
    const width = lower ? end : cols;
    update(
      word,
      i0 * columns,
      columns,
      product,
      cols,
      product + i0 * cols,
      cols,
      end - i0,
      i0,
      width,
    );
    for (let row = i0 + 1; row < end; row++)
      subtractRows(matrix, columns, rows, cols, row, i0, row);
  }
  for (let i0 = columns - 1 - ((columns - 1) % 4); i0 >= 0; i0 -= 4) {
    const end = Math.min(i0 + 4, columns);
    update(
      word,
      i0 * columns + end,
      columns,
      product + end * cols,
      cols,
      product + i0 * cols,
      cols,
      end - i0,
      columns - end,
      cols,
    );
    for (let row = end - 1; row >= i0; row--) {
      subtractRows(matrix, columns, rows, cols, row, row + 1, end);
      divideRow(rows, cols, row, matrix[row * columns + row]!);
    }
  }
  out.set(rows);
  return out;
};

/** `det(A)` from its LU. */
export const luDeterminant = (field: Lu): number => {
  let det = field.sign;
  for (let row = 0; row < field.n; row++) det *= field.lu[row * field.n + row]!;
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
export const cholesky = (matrix: Float64Array, columns: number): Option.Option<Float64Array> =>
  Option.match(
    columns < CHOLESKY_SIMD_MIN ? Option.none() : Simd.workspace(columns * columns + 4 * columns),
    {
      onNone: () => choleskyJs(matrix, columns),
      onSome: (simdWorkspace) => choleskySimd(matrix, columns, simdWorkspace),
    },
  );

/** Below this order the JS factorisation wins: packing and copying cost more than SIMD saves. */
const CHOLESKY_SIMD_MIN = 48;

/** The JS factorisation: each 4 × 4 block of rows below the diagonal in registers. */
const choleskyJs = (matrix: Float64Array, columns: number): Option.Option<Float64Array> => {
  const lower = new Float64Array(columns * columns);
  for (let j0 = 0; j0 < columns; j0 += 4) {
    const width = Math.min(4, columns - j0);
    if (!choleskyDiagonalBlock(matrix, lower, columns, j0, width)) return Option.none();
    let sum = j0 + width;
    if (width === 4)
      for (; sum + 3 < columns; sum += 4) choleskyBlock4(matrix, lower, columns, j0, sum);
    for (; sum < columns; sum++) choleskyRow(matrix, lower, columns, j0, width, sum);
  }
  return Option.some(lower);
};

/** The factorisation in WebAssembly memory, the rows below each diagonal block in one SIMD update. */
/**
 * Packs rows `j0..j0+3` of `L` transposed at `panel`, and starts the rows
 * below the block, columns `j0..j0+3`, from `matrix`.
 */
const choleskyPrepare = (
  matrix: Float64Array,
  lower: Float64Array,
  columns: number,
  j0: number,
  panel: number,
): void => {
  for (let term = 0; term < j0; term++)
    for (let column = 0; column < 4; column++)
      lower[panel + 4 * term + column] = lower[(j0 + column) * columns + term]!;
  for (let row = j0; row < columns; row++)
    for (let column = 0; column < 4; column++)
      lower[row * columns + j0 + column] = matrix[row * columns + j0 + column]!;
};

const choleskySimd = (
  matrix: Float64Array,
  columns: number,
  word: Simd.Workspace,
): Option.Option<Float64Array> => {
  const data = word.data;
  data.fill(0, 0, columns * columns);
  const panel = columns * columns;
  for (let j0 = 0; j0 < columns; j0 += 4) {
    const width = Math.min(4, columns - j0);
    if (width < 4) {
      if (!choleskyDiagonalBlock(matrix, data, columns, j0, width)) return Option.none();
      continue;
    }
    // Rows from the block down, columns j0..j0+3: start from `a`, subtract
    // the terms for k < j0 as one block update against the block's rows of L
    // (packed transposed, so `L·Lᵀ` reads as a plain product), then finish
    // the terms inside the block in order, the diagonal block first.
    choleskyPrepare(matrix, data, columns, j0, panel);
    update(word, j0 * columns, columns, panel, 4, j0 * columns + j0, columns, columns - j0, j0, 4);
    if (!choleskyDiagonalFinish(data, columns, j0)) return Option.none();
    const below = j0 + width;
    for (let row = below * columns; row < columns * columns; row += columns)
      choleskyFinish(
        data,
        columns,
        j0,
        row,
        data[row + j0]!,
        data[row + j0 + 1]!,
        data[row + j0 + 2]!,
        data[row + j0 + 3]!,
      );
  }
  return Option.some(data.slice(0, columns * columns));
};

/**
 * The 4 × 4 diagonal block at `j0` from its partial sums over `k < j0` in
 * `l`: the terms inside the block in order, as `choleskyDiagonalBlock` would
 * subtract them, then the block's upper triangle cleared. False if a pivot
 * isn't positive.
 */
const choleskyDiagonalFinish = (lower: Float64Array, columns: number, j0: number): boolean => {
  for (let column = j0; column < j0 + 4; column++) {
    const rj = column * columns;
    let dataStart = lower[rj + column]!;
    for (let inner = j0; inner < column; inner++)
      dataStart -= lower[rj + inner]! * lower[rj + inner]!;
    if (!(dataStart > 0) || !Number.isFinite(dataStart)) return false;
    const ljj = Math.sqrt(dataStart);
    lower[rj + column] = ljj;
    for (let row = column + 1; row < j0 + 4; row++) {
      const product = row * columns;
      let accumulated = lower[product + column]!;
      for (let inner = j0; inner < column; inner++)
        accumulated -= lower[product + inner]! * lower[rj + inner]!;
      lower[product + column] = accumulated / ljj;
      lower[rj + row] = 0;
    }
  }
  return true;
};

/** The `width × width` diagonal block at `j0`, entry by entry; false if a pivot isn't positive. */
const choleskyDiagonalBlock = (
  matrix: Float64Array,
  lower: Float64Array,
  columns: number,
  j0: number,
  width: number,
): boolean => {
  for (let column = j0; column < j0 + width; column++) {
    const rj = column * columns;
    let dataStart = matrix[rj + column]!;
    for (let inner = 0; inner < column; inner++)
      dataStart -= lower[rj + inner]! * lower[rj + inner]!;
    if (!(dataStart > 0) || !Number.isFinite(dataStart)) return false;
    const ljj = Math.sqrt(dataStart);
    lower[rj + column] = ljj;
    for (let row = column + 1; row < j0 + width; row++) {
      const product = row * columns;
      let accumulated = matrix[product + column]!;
      for (let inner = 0; inner < column; inner++)
        accumulated -= lower[product + inner]! * lower[rj + inner]!;
      lower[product + column] = accumulated / ljj;
    }
  }
  return true;
};

/** Row `row` of columns `j0..j0+width-1`, below the diagonal block. */
const choleskyRow = (
  matrix: Float64Array,
  lower: Float64Array,
  columns: number,
  j0: number,
  width: number,
  row: number,
): void => {
  const product = row * columns;
  for (let column = j0; column < j0 + width; column++) {
    const rj = column * columns;
    let accumulated = matrix[product + column]!;
    for (let inner = 0; inner < column; inner++)
      accumulated -= lower[product + inner]! * lower[rj + inner]!;
    lower[product + column] = accumulated / lower[rj + column]!;
  }
};

/** Rows `i..i+3` of columns `j0..j0+3`, below the diagonal block. */
// fallow-ignore-next-line complexity -- an unrolled 4 × 4 register block
const choleskyBlock4 = (
  matrix: Float64Array,
  lower: Float64Array,
  columns: number,
  j0: number,
  row: number,
) => {
  const r0 = row * columns;
  const r1 = r0 + columns;
  const r2 = r1 + columns;
  const r3 = r2 + columns;
  const q0 = j0 * columns;
  const q1 = q0 + columns;
  const q2 = q1 + columns;
  const q3 = q2 + columns;
  let s00 = matrix[r0 + j0]!;
  let s01 = matrix[r0 + j0 + 1]!;
  let s02 = matrix[r0 + j0 + 2]!;
  let s03 = matrix[r0 + j0 + 3]!;
  let s10 = matrix[r1 + j0]!;
  let s11 = matrix[r1 + j0 + 1]!;
  let s12 = matrix[r1 + j0 + 2]!;
  let s13 = matrix[r1 + j0 + 3]!;
  let s20 = matrix[r2 + j0]!;
  let s21 = matrix[r2 + j0 + 1]!;
  let s22 = matrix[r2 + j0 + 2]!;
  let s23 = matrix[r2 + j0 + 3]!;
  let s30 = matrix[r3 + j0]!;
  let s31 = matrix[r3 + j0 + 1]!;
  let s32 = matrix[r3 + j0 + 2]!;
  let s33 = matrix[r3 + j0 + 3]!;
  for (let inner = 0; inner < j0; inner++) {
    const x0 = lower[r0 + inner]!;
    const x1 = lower[r1 + inner]!;
    const x2 = lower[r2 + inner]!;
    const x3 = lower[r3 + inner]!;
    const y0 = lower[q0 + inner]!;
    const y1 = lower[q1 + inner]!;
    const y2 = lower[q2 + inner]!;
    const y3 = lower[q3 + inner]!;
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
  choleskyFinish(lower, columns, j0, r0, s00, s01, s02, s03);
  choleskyFinish(lower, columns, j0, r1, s10, s11, s12, s13);
  choleskyFinish(lower, columns, j0, r2, s20, s21, s22, s23);
  choleskyFinish(lower, columns, j0, r3, s30, s31, s32, s33);
};

/**
 * Finishes row `radius` of the four columns at `j0` from its partial sums over
 * `k < j0`, subtracting the terms inside the block in order.
 */
const choleskyFinish = (
  lower: Float64Array,
  columns: number,
  j0: number,
  radius: number,
  s0: number,
  s1: number,
  s2: number,
  s3: number,
): void => {
  const q0 = j0 * columns;
  const q1 = q0 + columns;
  const q2 = q1 + columns;
  const q3 = q2 + columns;
  const x0 = s0 / lower[q0 + j0]!;
  s1 -= x0 * lower[q1 + j0]!;
  const x1 = s1 / lower[q1 + j0 + 1]!;
  s2 -= x0 * lower[q2 + j0]!;
  s2 -= x1 * lower[q2 + j0 + 1]!;
  const x2 = s2 / lower[q2 + j0 + 2]!;
  s3 -= x0 * lower[q3 + j0]!;
  s3 -= x1 * lower[q3 + j0 + 1]!;
  s3 -= x2 * lower[q3 + j0 + 2]!;
  lower[radius + j0] = x0;
  lower[radius + j0 + 1] = x1;
  lower[radius + j0 + 2] = x2;
  lower[radius + j0 + 3] = s3 / lower[q3 + j0 + 3]!;
};

/** Solves `L·y = b` in place, for lower-triangular `L`. */
export const forwardSubstitute = (
  lower: Float64Array,
  columns: number,
  rightHandSide: Float64Array,
): Float64Array => {
  for (let row = 0; row < columns; row++) {
    let accumulated = rightHandSide[row]!;
    for (let inner = 0; inner < row; inner++)
      accumulated -= lower[row * columns + inner]! * rightHandSide[inner]!;
    rightHandSide[row] = accumulated / lower[row * columns + row]!;
  }
  return rightHandSide;
};

/** Solves `Lᵀ·x = y` in place, for lower-triangular `L`. */
export const backSubstituteTransposed = (
  lower: Float64Array,
  columns: number,
  responses: Float64Array,
): Float64Array => {
  for (let row = columns - 1; row >= 0; row--) {
    let accumulated = responses[row]!;
    for (let inner = row + 1; inner < columns; inner++)
      accumulated -= lower[inner * columns + row]! * responses[inner]!;
    responses[row] = accumulated / lower[row * columns + row]!;
  }
  return responses;
};

/** `out = L·z` for lower-triangular `L`. */
export const lowerTimes = (
  lower: Float64Array,
  columns: number,
  rotation: ArrayLike<number>,
  out: { [i: number]: number },
): void => {
  for (let row = columns - 1; row >= 0; row--) {
    let accumulated = 0;
    for (let inner = 0; inner <= row; inner++)
      accumulated += lower[row * columns + inner]! * rotation[inner]!;
    out[row] = accumulated;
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
const norm2 = (values: Float64Array, from: number, to: number): number =>
  norm2By(values, from, to - from, 1);

/** `norm2` of `count` entries `stride` apart from `from`. */
const norm2By = (values: Float64Array, from: number, count: number, stride: number): number => {
  const end = from + count * stride;
  let accumulated = 0;
  for (let row = from; row < end; row += stride) accumulated += values[row]! * values[row]!;
  if (accumulated > 1e-280 && accumulated < 1e280) return Math.sqrt(accumulated);
  let scale = 0;
  for (let row = from; row < end; row += stride) scale = Math.max(scale, Math.abs(values[row]!));
  if (scale === 0 || !Number.isFinite(scale)) return scale;
  accumulated = 0;
  for (let row = from; row < end; row += stride) accumulated += (values[row]! / scale) ** 2;
  return scale * Math.sqrt(accumulated);
};

/**
 * Builds the unit reflector for the `count` entries of `values` from `from`,
 * `stride` apart, into `v[at, at + count)`. False when they're all zero.
 */
const reflector = (
  values: Float64Array,
  from: number,
  count: number,
  stride: number,
  vectors: Float64Array,
  at: number,
): boolean => {
  const norm = norm2By(values, from, count, stride);
  if (norm === 0) return false;
  const top = values[from]!;
  const head = top - (top > 0 ? -norm : norm);
  vectors[at] = head;
  // The copy and `norm2`'s plain sum of squares in one pass.
  let squares = head * head;
  for (let row = 1, entry = from + stride; row < count; row++, entry += stride) {
    const xi = values[entry]!;
    vectors[at + row] = xi;
    squares += xi * xi;
  }
  const scale =
    squares > 1e-280 && squares < 1e280 ? Math.sqrt(squares) : norm2(vectors, at, at + count);
  for (let row = 0; row < count; row++) vectors[at + row]! /= scale;
  return true;
};

/** Applies the reflector in `v[vk + k, vk + m)` to `x[xj + k, xj + m)`. */
const reflect = (
  vectors: Float64Array,
  vk: number,
  values: Float64Array,
  xj: number,
  inner: number,
  rows: number,
): void => {
  let dot = 0;
  for (let row = inner; row < rows; row++) dot += vectors[vk + row]! * values[xj + row]!;
  const product = 2 * dot;
  for (let row = inner; row < rows; row++) values[xj + row]! -= product * vectors[vk + row]!;
};

/**
 * Applies the reflector in column `vk` of `vectors` to columns `j..to-1` of the
 * column-major `values` (`rows` rows), four columns to a pass over `vectors`. Each column
 * gets exactly the arithmetic `reflect` would give it.
 */
const reflectColumns = (
  vectors: Float64Array,
  vk: number,
  values: Float64Array,
  column: number,
  to: number,
  inner: number,
  rows: number,
): void => {
  for (; column + 3 < to; column += 4) {
    const x0 = column * rows;
    const x1 = x0 + rows;
    const x2 = x1 + rows;
    const x3 = x2 + rows;
    let d0 = 0;
    let d1 = 0;
    let d2 = 0;
    let d3 = 0;
    for (let row = inner; row < rows; row++) {
      const vi = vectors[vk + row]!;
      d0 += vi * values[x0 + row]!;
      d1 += vi * values[x1 + row]!;
      d2 += vi * values[x2 + row]!;
      d3 += vi * values[x3 + row]!;
    }
    d0 *= 2;
    d1 *= 2;
    d2 *= 2;
    d3 *= 2;
    for (let row = inner; row < rows; row++) {
      const vi = vectors[vk + row]!;
      values[x0 + row]! -= d0 * vi;
      values[x1 + row]! -= d1 * vi;
      values[x2 + row]! -= d2 * vi;
      values[x3 + row]! -= d3 * vi;
    }
  }
  for (; column < to; column++) reflect(vectors, vk, values, column * rows, inner, rows);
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
  matrix: Float64Array,
  rows: number,
  columns: number,
  options: HouseholderOptions = {},
): Householder =>
  rows * columns < QR_SIMD_MIN || columns < QR_SIMD_MIN_COLUMNS
    ? householderJs(matrix, rows, columns, options)
    : Option.match(Simd.workspace(rows * (columns + 1) + 2 * rows * columns), {
        onNone: () => householderJs(matrix, rows, columns, options),
        onSome: (simdWorkspace) => householderSimd(matrix, rows, columns, options, simdWorkspace),
      });

/** Column-major, four columns to a pass over each reflector. */
const householderJs = (
  matrix: Float64Array,
  rows: number,
  columns: number,
  { b: rightHandSide, q: flag }: HouseholderOptions,
): Householder => {
  const columnMajorResult = columnMajor(matrix, rows, columns, rightHandSide);
  const width = columnMajorResult.length / rows;
  const vectors = new Float64Array(rows * columns);
  for (let inner = 0; inner < columns; inner++) {
    const col = inner * rows;
    if (reflector(columnMajorResult, col + inner, rows - inner, 1, vectors, col + inner))
      reflectColumns(vectors, col, columnMajorResult, inner, width, inner, rows);
  }
  const upper = new Float64Array(columns * columns);
  for (let column = 0; column < columns; column++)
    for (let row = 0; row <= column; row++)
      upper[row * columns + column] = columnMajorResult[column * rows + row]!;
  return {
    r: upper,
    v: vectors,
    qtb: Option.map(Option.fromUndefinedOr(rightHandSide), () =>
      columnMajorResult.slice(columns * rows, (columns + 1) * rows),
    ),
    q: flag === true ? Option.some(thinQ(vectors, rows, columns)) : Option.none(),
  };
};

/** `a` column-major, with `b`, if given, as column `n`. */
const columnMajor = (
  matrix: Float64Array,
  rows: number,
  columns: number,
  rightHandSide?: ArrayLike<number>,
): Float64Array => {
  const work = new Float64Array(rows * (rightHandSide === undefined ? columns : columns + 1));
  for (let row = 0; row < rows; row++)
    for (let column = 0; column < columns; column++)
      work[column * rows + row] = matrix[row * columns + column]!;
  if (rightHandSide !== undefined)
    for (let row = 0; row < rows; row++) work[columns * rows + row] = rightHandSide[row]!;
  return work;
};

/**
 * Q = H₀·H₁·…·Hₙ₋₁ applied to the first n columns of the identity, row-major.
 * Column `j < k` is still `e_j` when `H_k` is applied, which leaves it alone.
 */
const thinQ = (vectors: Float64Array, rows: number, columns: number): Float64Array => {
  const qt = new Float64Array(rows * columns);
  for (let column = 0; column < columns; column++) qt[column * rows + column] = 1;
  for (let inner = columns - 1; inner >= 0; inner--)
    reflectColumns(vectors, inner * rows, qt, inner, columns, inner, rows);
  const orthogonal = new Float64Array(rows * columns);
  for (let column = 0; column < columns; column++)
    for (let row = 0; row < rows; row++)
      orthogonal[row * columns + column] = qt[column * rows + row]!;
  return orthogonal;
};

/**
 * Applies `vectorStart`'s reflector to columns `k..ld-1` of the row-major block at
 * `workStart` (row stride `ld`), rows `k..m-1`, in pairs on the SIMD kernel. An odd
 * count borrows column `k − 1`, which must not be read again below row `inner`;
 * at `k = 0` the first column goes in JS.
 */
const reflectBlock = (
  simdWorkspace: Simd.SimdWorkspace,
  vectorStart: number,
  workStart: number,
  ld: number,
  inner: number,
  rows: number,
): void => {
  const cols = ld - inner;
  const at = workStart + inner * ld + inner;
  if (cols % 2 === 0) simdWorkspace.reflect(vectorStart, at, ld, rows - inner, cols);
  else if (inner > 0) simdWorkspace.reflect(vectorStart, at - 1, ld, rows - inner, cols + 1);
  else {
    if (cols > 1) simdWorkspace.reflect(vectorStart, at + 1, ld, rows, cols - 1);
    reflectStrided(simdWorkspace.data, vectorStart, at, ld, rows);
  }
};

/** Row-major in WebAssembly memory, the reflections applied by the SIMD kernel. */
const householderSimd = (
  matrix: Float64Array,
  rows: number,
  columns: number,
  { b: rightHandSide, q: flag }: HouseholderOptions,
  simdWorkspace: Simd.SimdWorkspace,
): Householder => {
  const data = simdWorkspace.data;
  const ld = rowMajor(data, matrix, rows, columns, rightHandSide);
  const product = rows * ld;
  data.fill(0, product, product + rows * columns);
  for (let inner = 0; inner < columns; inner++) {
    const vk = product + inner * rows + inner;
    if (reflector(data, inner * ld + inner, rows - inner, ld, data, vk))
      reflectBlock(simdWorkspace, vk, 0, ld, inner, rows);
  }
  const upper = new Float64Array(columns * columns);
  for (let row = 0; row < columns; row++)
    upper.set(data.subarray(row * ld + row, row * ld + columns), row * columns + row);
  return {
    r: upper,
    v: data.slice(product, product + rows * columns),
    qtb: Option.map(Option.fromUndefinedOr(rightHandSide), () =>
      Float64Array.from({ length: rows }, (_, row) => data[row * ld + columns]!),
    ),
    q: flag === true ? Option.some(simdQ(simdWorkspace, product, rows, columns)) : Option.none(),
  };
};

/** `a` row-major into `d` from 0, with `b`, if given, as column `n`; the row stride. */
const rowMajor = (
  diagonal: Float64Array,
  matrix: Float64Array,
  rows: number,
  columns: number,
  rightHandSide?: ArrayLike<number>,
): number => {
  const ld = rightHandSide === undefined ? columns : columns + 1;
  for (let row = 0; row < rows; row++)
    diagonal.set(matrix.subarray(row * columns, (row + 1) * columns), row * ld);
  if (rightHandSide !== undefined)
    for (let row = 0; row < rows; row++) diagonal[row * ld + columns] = rightHandSide[row]!;
  return ld;
};

/**
 * The thin `Q` from the reflectors at `vectorStart`, formed after them in the
 * workspace. Q's columns `j ≥ k` take `H_k`: the borrowed column `k − 1` is
 * `e_{k−1}`, zero from row `k` on, which the reflection leaves alone.
 */
const simdQ = (
  simdWorkspace: Simd.SimdWorkspace,
  vectorStart: number,
  rows: number,
  columns: number,
): Float64Array => {
  const data = simdWorkspace.data;
  const qm = vectorStart + rows * columns;
  data.fill(0, qm, qm + rows * columns);
  for (let column = 0; column < columns; column++) data[qm + column * columns + column] = 1;
  for (let inner = columns - 1; inner >= 0; inner--)
    reflectBlock(simdWorkspace, vectorStart + inner * rows + inner, qm, columns, inner, rows);
  return data.slice(qm, qm + rows * columns);
};

/** `reflect` on the `rows` entries of `diagonal` from `blockStart`, `ld` apart. */
const reflectStrided = (
  diagonal: Float64Array,
  vectorStart: number,
  blockStart: number,
  ld: number,
  rows: number,
): void => {
  let dot = 0;
  for (let row = 0; row < rows; row++)
    dot += diagonal[vectorStart + row]! * diagonal[blockStart + row * ld]!;
  const twice = 2 * dot;
  for (let row = 0; row < rows; row++)
    diagonal[blockStart + row * ld]! -= twice * diagonal[vectorStart + row]!;
};

/** Householder QR of `a` (`m × n`, `m ≥ n`). */
export const qr = (matrix: Float64Array, rows: number, columns: number): Qr => {
  const householderResult = householder(matrix, rows, columns, { q: true });
  return {
    q: Option.getOrElse(householderResult.q, () => thinQ(householderResult.v, rows, columns)),
    r: householderResult.r,
  };
};

/** `R` of a QR factorisation and the least-squares solution it gives. */
export interface QrSolution {
  readonly r: Float64Array;
  readonly solution: Float64Array;
}

/** `R` of `a`'s QR (`m × n`, `m ≥ n`), without forming `Q`. */
export const qrUpper = (matrix: Float64Array, rows: number, columns: number): Float64Array =>
  householder(matrix, rows, columns).r;

/**
 * `R` of `a`'s QR and `x = R⁻¹·Qᵀ·b`, the least-squares solution of
 * `a·x ≈ b`, without forming `Q`. `x` is meaningless when `R` is singular.
 */
export const qrSolve = (
  matrix: Float64Array,
  rows: number,
  columns: number,
  rightHandSide: ArrayLike<number>,
): QrSolution => {
  const { r: upper, qtb } = householder(matrix, rows, columns, { b: rightHandSide });
  const orElse = Option.getOrElse(qtb, () => Float64Array.from(rightHandSide));
  return { r: upper, solution: upperSolve(upper, columns, orElse.slice(0, columns)) };
};

/** `Σ (b[i] − f[i])²` in order of `i`, over `values`'s length. */
export const sumSquaredDifferences = (
  rightHandSide: ArrayLike<number>,
  values: Float64Array,
): number => {
  let accumulated = 0;
  for (let row = 0; row < values.length; row++)
    accumulated += ((rightHandSide[row] ?? 0) - values[row]!) ** 2;
  return accumulated;
};

/** Solves `R·x = y` for upper-triangular `R` (`n × n`), in place. */
export const upperSolve = (
  upper: Float64Array,
  columns: number,
  responses: Float64Array,
): Float64Array => {
  for (let row = columns - 1; row >= 0; row--) {
    let accumulated = responses[row]!;
    for (let inner = row + 1; inner < columns; inner++)
      accumulated -= upper[row * columns + inner]! * responses[inner]!;
    responses[row] = accumulated / upper[row * columns + row]!;
  }
  return responses;
};

/** Eigenvalues (ascending) and eigenvectors (as columns) of a symmetric matrix. */
export interface Eigen {
  readonly values: Float64Array;
  readonly vectors: Float64Array;
}

/** `√(a² + b²)` without overflow or underflow, faster than `Math.hypot`. */
const hypot = (left: number, right: number): number => {
  const magnitude = Math.abs(left);
  const resultStart = Math.abs(right);
  if (magnitude > resultStart) {
    const radius = resultStart / magnitude;
    return magnitude * Math.sqrt(1 + radius * radius);
  }
  if (resultStart === 0) return 0;
  const quotient = magnitude / resultStart;
  return resultStart * Math.sqrt(1 + quotient * quotient);
};

/**
 * Householder reduction to tridiagonal form (EISPACK's `tred2`, after JAMA),
 * accumulating the transformations. `work` holds `V` transposed, so row `j` of
 * `work` is column `j` of `V` and the inner loops run along contiguous memory.
 * Leaves the diagonal in `diagonal` and the subdiagonal in `e[1..n)`.
 */
// fallow-ignore-next-line complexity -- EISPACK's tred2, kept step for step
const tridiagonalise = (
  { d: diagonal, e: values, w: work }: SymmetricBlock,
  columns: number,
  reduction: Reduction,
  accumulate: Option.Option<(d: Float64Array) => void>,
): void => {
  for (let column = 0; column < columns; column++)
    diagonal[column] = work[column * columns + columns - 1]!;
  for (let row = columns - 1; row > 0; row--) {
    let scale = 0;
    let subdiagonal = 0;
    for (let inner = 0; inner < row; inner++) scale += Math.abs(diagonal[inner]!);
    if (scale === 0) {
      values[row] = diagonal[row - 1]!;
      for (let column = 0; column < row; column++) {
        diagonal[column] = work[column * columns + row - 1]!;
        work[column * columns + row] = 0;
        work[row * columns + column] = 0;
      }
    } else {
      for (let inner = 0; inner < row; inner++) {
        diagonal[inner]! /= scale;
        subdiagonal += diagonal[inner]! * diagonal[inner]!;
      }
      let projection = diagonal[row - 1]!;
      let root = Math.sqrt(subdiagonal);
      if (projection > 0) root = -root;
      values[row] = scale * root;
      subdiagonal -= projection * root;
      diagonal[row - 1] = projection - root;
      for (let column = 0; column < row; column++) {
        values[column] = 0;
        work[row * columns + column] = diagonal[column]!;
      }
      reduction.product(row);
      projection = 0;
      for (let column = 0; column < row; column++) {
        values[column]! /= subdiagonal;
        projection += values[column]! * diagonal[column]!;
      }
      const hh = projection / (subdiagonal + subdiagonal);
      for (let column = 0; column < row; column++) values[column]! -= hh * diagonal[column]!;
      reduction.update(row);
    }
    diagonal[row] = subdiagonal;
  }
  if (Option.isNone(accumulate)) {
    // `d[j]` holds `h` for the reflection at row `j`; the diagonal is where
    // the accumulation below would have read it from.
    for (let column = 0; column < columns; column++)
      diagonal[column] = work[column * columns + column]!;
  } else accumulate.value(diagonal);
  values[0] = 0;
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
const jsReduction = (
  { d: diagonal, e: values, w: work }: SymmetricBlock,
  columns: number,
): Reduction => ({
  product: (row) => symmetricProduct(work, columns, row, diagonal, values),
  update: (row) => {
    for (let column = 0; column < row; column++) {
      const wj = column * columns;
      const projection = diagonal[column]!;
      const rotated = values[column]!;
      for (let inner = column; inner < row; inner++)
        work[wj + inner]! -= projection * values[inner]! + rotated * diagonal[inner]!;
      diagonal[column] = work[wj + row - 1]!;
      work[wj + row] = 0;
    }
  },
});

/**
 * The SIMD steps, with `w` at the start of the workspace and `d` and `e` at
 * `at` and `at + n`. They keep the whole block symmetric, so each entry of
 * the product is one row's dot product in order, the sum the JS steps form
 * from the upper triangle.
 */
const simdReduction = (ws: Simd.SimdWorkspace, columns: number, at: number): Reduction => ({
  product: (row) => ws.symv(0, columns, row, at, at + columns),
  update: (row) => {
    ws.rank2(0, columns, row, at, at + columns);
    const data = ws.data;
    for (let column = 0; column < row; column++) {
      data[at + column] = data[column * columns + row - 1]!;
      data[column * columns + row] = 0;
    }
  },
});

/**
 * `e[0..i) = A·d[0..i)` for the symmetric `A` whose upper triangle is in `work`,
 * as `tred2` sums it: row `j`'s dot product starts from what earlier rows
 * added to `e[j]`. Four rows run together so their dot products overlap; each
 * sum keeps its order.
 */
const symmetricProduct = (
  work: Float64Array,
  columns: number,
  row: number,
  diagonal: Float64Array,
  values: Float64Array,
): void => {
  let column = 0;
  for (; column + 4 <= row; column += 4) {
    const r0 = column * columns;
    const r1 = r0 + columns;
    const r2 = r1 + columns;
    const r3 = r2 + columns;
    const f0 = diagonal[column]!;
    const f1 = diagonal[column + 1]!;
    const f2 = diagonal[column + 2]!;
    const f3 = diagonal[column + 3]!;
    let g0 = values[column]! + work[r0 + column]! * f0;
    g0 += work[r0 + column + 1]! * f1;
    values[column + 1]! += work[r0 + column + 1]! * f0;
    g0 += work[r0 + column + 2]! * f2;
    values[column + 2]! += work[r0 + column + 2]! * f0;
    g0 += work[r0 + column + 3]! * f3;
    values[column + 3]! += work[r0 + column + 3]! * f0;
    let g1 = values[column + 1]! + work[r1 + column + 1]! * f1;
    g1 += work[r1 + column + 2]! * f2;
    values[column + 2]! += work[r1 + column + 2]! * f1;
    g1 += work[r1 + column + 3]! * f3;
    values[column + 3]! += work[r1 + column + 3]! * f1;
    let g2 = values[column + 2]! + work[r2 + column + 2]! * f2;
    g2 += work[r2 + column + 3]! * f3;
    values[column + 3]! += work[r2 + column + 3]! * f2;
    let g3 = values[column + 3]! + work[r3 + column + 3]! * f3;
    for (let inner = column + 4; inner < row; inner++) {
      const dk = diagonal[inner]!;
      const a0 = work[r0 + inner]!;
      const a1 = work[r1 + inner]!;
      const a2 = work[r2 + inner]!;
      const a3 = work[r3 + inner]!;
      g0 += a0 * dk;
      g1 += a1 * dk;
      g2 += a2 * dk;
      g3 += a3 * dk;
      values[inner] = values[inner]! + a0 * f0 + a1 * f1 + a2 * f2 + a3 * f3;
    }
    values[column] = g0;
    values[column + 1] = g1;
    values[column + 2] = g2;
    values[column + 3] = g3;
  }
  for (; column < row; column++) {
    const wj = column * columns;
    const projection = diagonal[column]!;
    let sum = values[column]! + work[wj + column]! * projection;
    for (let inner = column + 1; inner < row; inner++) {
      sum += work[wj + inner]! * diagonal[inner]!;
      values[inner]! += work[wj + inner]! * projection;
    }
    values[column] = sum;
  }
};

/** Accumulates the reflections in `work` into the orthogonal `Q` (`tred2`'s second half). */
const accumulate = (work: Float64Array, columns: number, diagonal: Float64Array): void => {
  for (let row = 0; row < columns - 1; row++) {
    const wi = row * columns;
    const next = (row + 1) * columns;
    work[wi + columns - 1] = work[wi + row]!;
    work[wi + row] = 1;
    const subdiagonal = diagonal[row + 1]!;
    if (subdiagonal !== 0) {
      for (let inner = 0; inner <= row; inner++)
        diagonal[inner] = work[next + inner]! / subdiagonal;
      for (let column = 0; column <= row; column++)
        projectRow(work, column * columns, next, diagonal, row + 1);
    }
    for (let inner = 0; inner <= row; inner++) work[next + inner] = 0;
  }
  finishAccumulate(work, 0, columns, diagonal);
};

/** `w[r..r+len) −= (w[r..r+len) · w[v..v+len)) · u[0..len)`, the dot product in order. */
const projectRow = (
  work: Float64Array,
  radius: number,
  vectorStart: number,
  upper: Float64Array,
  len: number,
): void => {
  let rotated = 0;
  for (let inner = 0; inner < len; inner++)
    rotated += work[vectorStart + inner]! * work[radius + inner]!;
  for (let inner = 0; inner < len; inner++) work[radius + inner]! -= rotated * upper[inner]!;
};

/** Moves the last column of the `n × n` matrix at `w + q` into `diagonal` and leaves `eₙ` there. */
const finishAccumulate = (
  work: Float64Array,
  basisStart: number,
  columns: number,
  diagonal: Float64Array,
): void => {
  for (let column = 0; column < columns; column++) {
    diagonal[column] = work[basisStart + column * columns + columns - 1]!;
    work[basisStart + column * columns + columns - 1] = 0;
  }
  work[basisStart + columns * columns - 1] = 1;
};

/** Copies the transpose of the `n × n` matrix at `from` to `to`. */
const transposeInto = (values: Float64Array, from: number, to: number, columns: number): void => {
  for (let column = 0; column < columns; column++)
    for (let inner = 0; inner < columns; inner++)
      values[to + inner * columns + column] = values[from + column * columns + inner]!;
};

/**
 * `accumulate` on `Qᵀ`, held after `w` in the workspace, so the SIMD kernel
 * takes the dot products of many columns at once. Every entry sees the same
 * operations in the same order.
 */
const accumulateSimd = (ws: Simd.SimdWorkspace, columns: number, diagonal: Float64Array): void => {
  const data = ws.data;
  const firstSum = columns * columns + 2 * columns;
  const secondSum = firstSum + columns * columns;
  const thirdSum = secondSum + columns;
  transposeInto(data, 0, firstSum, columns);
  for (let row = 0; row < columns - 1; row++) {
    data[firstSum + (columns - 1) * columns + row] = data[firstSum + row * columns + row]!;
    data[firstSum + row * columns + row] = 1;
    const subdiagonal = diagonal[row + 1]!;
    if (subdiagonal !== 0) {
      for (let inner = 0; inner <= row; inner++)
        data[secondSum + inner] = data[firstSum + inner * columns + row + 1]!;
      for (let inner = 0; inner <= row; inner++)
        data[thirdSum + inner] = data[secondSum + inner]! / subdiagonal;
      ws.project(secondSum, thirdSum, firstSum, columns, row + 1, row + 1);
    }
    for (let inner = 0; inner <= row; inner++) data[firstSum + inner * columns + row + 1] = 0;
  }
  transposeInto(data, firstSum, 0, columns);
  finishAccumulate(data, 0, columns, diagonal);
};

/**
 * Applies one QL sweep's rotations to the rows of `work`: rotation `i` (from
 * `m − 1` down to `lowerStart`) mixes rows `i` and `i + 1` by `rc[i]`, `rs[i]`. Each
 * column runs the whole chain, carrying row `i + 1` in a register, so every
 * entry sees the same operations, in the same order, as one row pass per
 * rotation.
 */
const sweepRows = (
  work: Float64Array,
  columns: number,
  lowerStart: number,
  rows: number,
  rc: Float64Array,
  rs: Float64Array,
): void => {
  let inner = 0;
  for (; inner + 3 < columns; inner += 4) {
    let b0 = work[rows * columns + inner]!;
    let b1 = work[rows * columns + inner + 1]!;
    let b2 = work[rows * columns + inner + 2]!;
    let b3 = work[rows * columns + inner + 3]!;
    for (let row = rows - 1; row >= lowerStart; row--) {
      const sum = row * columns + inner;
      const a0 = work[sum]!;
      const a1 = work[sum + 1]!;
      const a2 = work[sum + 2]!;
      const a3 = work[sum + 3]!;
      const targetStart = rc[row]!;
      const accumulated = rs[row]!;
      work[sum + columns] = accumulated * a0 + targetStart * b0;
      work[sum + columns + 1] = accumulated * a1 + targetStart * b1;
      work[sum + columns + 2] = accumulated * a2 + targetStart * b2;
      work[sum + columns + 3] = accumulated * a3 + targetStart * b3;
      b0 = targetStart * a0 - accumulated * b0;
      b1 = targetStart * a1 - accumulated * b1;
      b2 = targetStart * a2 - accumulated * b2;
      b3 = targetStart * a3 - accumulated * b3;
    }
    work[lowerStart * columns + inner] = b0;
    work[lowerStart * columns + inner + 1] = b1;
    work[lowerStart * columns + inner + 2] = b2;
    work[lowerStart * columns + inner + 3] = b3;
  }
  for (; inner < columns; inner++) {
    let rightStart = work[rows * columns + inner]!;
    for (let row = rows - 1; row >= lowerStart; row--) {
      const leftStart = work[row * columns + inner]!;
      const targetStart = rc[row]!;
      const accumulated = rs[row]!;
      work[(row + 1) * columns + inner] = accumulated * leftStart + targetStart * rightStart;
      rightStart = targetStart * leftStart - accumulated * rightStart;
    }
    work[lowerStart * columns + inner] = rightStart;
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

const noRotations = (columns: number): Rotations => ({
  rc: new Float64Array(columns),
  rs: new Float64Array(columns),
  apply: () => {},
});

const jsRotations = (work: Float64Array, columns: number): Rotations => {
  const rc = new Float64Array(columns);
  const rs = new Float64Array(columns);
  return {
    rc,
    rs,
    apply: (lowerStart, rows) => sweepRows(work, columns, lowerStart, rows, rc, rs),
  };
};

/** Rotations kept in the workspace after `w`, for the SIMD sweep. */
const simdRotations = (ws: Simd.SimdWorkspace, columns: number): Rotations => {
  const product = columns * columns;
  return {
    rc: ws.data.subarray(product, product + columns),
    rs: ws.data.subarray(product + columns, product + 2 * columns),
    apply: (lowerStart, rows) =>
      ws.sweep(
        lowerStart * columns,
        columns,
        columns,
        rows - lowerStart + 1,
        product + lowerStart,
        product + columns + lowerStart,
      ),
  };
};

/**
 * The implicit QL algorithm on the tridiagonal `d`, `e` (EISPACK's `tql2`,
 * after JAMA). Each sweep's rotations go to `rotations.apply`, which puts
 * them to the eigenvectors. Returns whether every eigenvalue converged.
 */
// fallow-ignore-next-line complexity -- EISPACK's tql2, kept step for step
const tridiagonalQl = (
  columns: number,
  diagonal: Float64Array,
  values: Float64Array,
  rotations: Rotations,
): boolean => {
  for (let row = 1; row < columns; row++) values[row - 1] = values[row]!;
  values[columns - 1] = 0;
  const { rc, rs } = rotations;
  let projection = 0;
  let tst1 = 0;
  for (let level = 0; level < columns; level++) {
    tst1 = Math.max(tst1, Math.abs(diagonal[level]!) + Math.abs(values[level]!));
    let rows = level;
    while (rows < columns - 1 && !(Math.abs(values[rows]!) <= EPS * tst1)) rows++;
    if (rows > level) {
      let iterations = 0;
      do {
        if (++iterations > 60) return false;
        let rotated = diagonal[level]!;
        let quotient = (diagonal[level + 1]! - rotated) / (2 * values[level]!);
        let hypotValue = hypot(quotient, 1);
        if (quotient < 0) hypotValue = -hypotValue;
        diagonal[level] = values[level]! / (quotient + hypotValue);
        diagonal[level + 1] = values[level]! * (quotient + hypotValue);
        const dl1 = diagonal[level + 1]!;
        let difference = rotated - diagonal[level]!;
        for (let row = level + 2; row < columns; row++) diagonal[row]! -= difference;
        projection += difference;
        quotient = diagonal[rows]!;
        let targetStart = 1;
        let c2 = targetStart;
        let c3 = targetStart;
        const el1 = values[level + 1]!;
        let accumulated = 0;
        let s2 = 0;
        for (let row = rows - 1; row >= level; row--) {
          c3 = c2;
          c2 = targetStart;
          s2 = accumulated;
          rotated = targetStart * values[row]!;
          difference = targetStart * quotient;
          hypotValue = hypot(quotient, values[row]!);
          values[row + 1] = accumulated * hypotValue;
          accumulated = values[row]! / hypotValue;
          targetStart = quotient / hypotValue;
          quotient = targetStart * diagonal[row]! - accumulated * rotated;
          diagonal[row + 1] =
            difference + accumulated * (targetStart * rotated + accumulated * diagonal[row]!);
          rc[row] = targetStart;
          rs[row] = accumulated;
        }
        rotations.apply(level, rows);
        quotient = (-accumulated * s2 * c3 * el1 * values[level]!) / dl1;
        values[level] = accumulated * quotient;
        diagonal[level] = targetStart * quotient;
      } while (Math.abs(values[level]!) > EPS * tst1);
    }
    diagonal[level] = diagonal[level]! + projection;
    values[level] = 0;
  }
  return true;
};

/**
 * Eigenpairs of a symmetric matrix: Householder tridiagonalisation, then
 * implicit QL. Reads `a`'s upper triangle. Falls back to Jacobi rotations in
 * the rare case QL fails to converge.
 */
export const symmetricEigen = (matrix: Float64Array, columns: number): Eigen =>
  Option.match(eigenWorkspace(columns, 2 * columns * columns + 6 * columns), {
    onNone: () => {
      const block = jsBlock(matrix, columns);
      const accumulateJs = (diagonal: Float64Array) => accumulate(block.w, columns, diagonal);
      tridiagonalise(block, columns, jsReduction(block, columns), Option.some(accumulateJs));
      return finishEigen(matrix, block, columns, jsRotations(block.w, columns));
    },
    onSome: (ws) => {
      // `w`, then the rotations, `Qᵀ` and its scratch (`accumulateSimd`), then `d` and `e`.
      const at = 2 * columns * columns + 4 * columns;
      const block = symmetricBlock(matrix, columns, ws.data, at);
      const accumulateWasm = (diagonal: Float64Array) => accumulateSimd(ws, columns, diagonal);
      tridiagonalise(block, columns, simdReduction(ws, columns, at), Option.some(accumulateWasm));
      return finishEigen(matrix, block, columns, simdRotations(ws, columns));
    },
  });

/** A fresh block for the JS kernels. */
const jsBlock = (matrix: Float64Array, columns: number): SymmetricBlock =>
  symmetricBlock(
    matrix,
    columns,
    new Float64Array(columns * columns + 2 * columns),
    columns * columns,
  );

/** SIMD scratch of `doubles` for an `n × n` eigenproblem, if it's large enough to gain. */
const eigenWorkspace = (columns: number, doubles: number): Option.Option<Simd.SimdWorkspace> =>
  columns < EIGEN_SIMD_MIN ? Option.none() : Simd.workspace(doubles);

/** A symmetric matrix and the diagonal and subdiagonal it reduces to. */
interface SymmetricBlock {
  readonly w: Float64Array;
  readonly d: Float64Array;
  readonly e: Float64Array;
}

/** `matrix`'s upper triangle reflected into the start of `data`, with `d` and `e` at `at` and `at + n`. */
const symmetricBlock = (
  matrix: Float64Array,
  columns: number,
  data: Float64Array,
  at: number,
): SymmetricBlock => {
  const subarrayResult = data.subarray(0, columns * columns);
  subarrayResult.set(symmetricCopy(matrix, columns));
  return {
    d: data.subarray(at, at + columns),
    e: data.subarray(at + columns, at + 2 * columns),
    w: subarrayResult,
  };
};

/** QL on the tridiagonal form, then the eigenpairs sorted; Jacobi if QL doesn't converge. */
const finishEigen = (
  matrix: Float64Array,
  { d: diagonal, e: values, w: work }: SymmetricBlock,
  columns: number,
  rotations: Rotations,
): Eigen => {
  if (!tridiagonalQl(columns, diagonal, values, rotations)) return jacobiEigen(matrix, columns);
  // Row `j` of `w` is the eigenvector for `d[j]`.
  return sortEigen(diagonal, (column, radius) => work[column * columns + radius]!, columns);
};

/** The eigenvalues of a symmetric matrix, ascending, without its eigenvectors. Reads `matrix`'s upper triangle. */
export const symmetricEigenvalues = (matrix: Float64Array, columns: number): Float64Array =>
  Option.match(eigenWorkspace(columns, columns * columns + 2 * columns), {
    onNone: () => {
      const block = jsBlock(matrix, columns);
      tridiagonalise(block, columns, jsReduction(block, columns), Option.none());
      return finishEigenvalues(matrix, columns, block);
    },
    onSome: (ws) => {
      const block = symmetricBlock(matrix, columns, ws.data, columns * columns);
      tridiagonalise(block, columns, simdReduction(ws, columns, columns * columns), Option.none());
      return finishEigenvalues(matrix, columns, block);
    },
  });

/** QL on the tridiagonal form, copied out and sorted; Jacobi if QL doesn't converge. */
const finishEigenvalues = (
  matrix: Float64Array,
  columns: number,
  { d: diagonal, e: values }: SymmetricBlock,
): Float64Array =>
  columns > 0 && !tridiagonalQl(columns, diagonal, values, noRotations(columns))
    ? jacobiEigen(matrix, columns).values
    : diagonal.slice().sort();

/** `a`'s upper triangle reflected into a full symmetric matrix. */
const symmetricCopy = (matrix: Float64Array, columns: number): Float64Array => {
  const work = new Float64Array(columns * columns);
  for (let row = 0; row < columns; row++)
    for (let column = row; column < columns; column++) {
      work[row * columns + column] = matrix[row * columns + column]!;
      work[column * columns + row] = matrix[row * columns + column]!;
    }
  return work;
};

/** The sum of squares above the diagonal. */
const offDiagonal = (work: Float64Array, columns: number): number => {
  let off = 0;
  for (let row = 0; row < columns; row++)
    for (let column = row + 1; column < columns; column++)
      off += work[row * columns + column]! ** 2;
  return off;
};

/** Rotates columns `secondColumns` and `basisStart` of an `n × n` matrix by `(c, s)`. */
const rotateColumns = (
  values: Float64Array,
  firstColumns: number,
  secondColumns: number,
  basisStart: number,
  targetStart: number,
  accumulated: number,
) => {
  for (let inner = 0; inner < firstColumns; inner++) {
    const xp = values[inner * firstColumns + secondColumns]!;
    const xq = values[inner * firstColumns + basisStart]!;
    values[inner * firstColumns + secondColumns] = targetStart * xp - accumulated * xq;
    values[inner * firstColumns + basisStart] = accumulated * xp + targetStart * xq;
  }
};

/** Rotates rows `secondColumns` and `basisStart` of an `n × n` matrix by `(c, s)`. */
const rotateRows = (
  values: Float64Array,
  firstColumns: number,
  secondColumns: number,
  basisStart: number,
  targetStart: number,
  accumulated: number,
) => {
  for (let inner = 0; inner < firstColumns; inner++) {
    const xp = values[secondColumns * firstColumns + inner]!;
    const xq = values[basisStart * firstColumns + inner]!;
    values[secondColumns * firstColumns + inner] = targetStart * xp - accumulated * xq;
    values[basisStart * firstColumns + inner] = accumulated * xp + targetStart * xq;
  }
};

/** The Jacobi rotation zeroing `w[p, q]`, applied to `work` and accumulated into `vectors`. */
const jacobiRotate = (
  work: Float64Array,
  vectors: Float64Array,
  firstColumns: number,
  secondColumns: number,
  basisStart: number,
) => {
  const apq = work[secondColumns * firstColumns + basisStart]!;
  if (apq === 0) return;
  const theta =
    (work[basisStart * firstColumns + basisStart]! -
      work[secondColumns * firstColumns + secondColumns]!) /
    (2 * apq);
  const firstQuotient = Math.sign(theta || 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
  const secondQuotient = 1 / Math.sqrt(firstQuotient * firstQuotient + 1);
  const product = firstQuotient * secondQuotient;
  rotateColumns(work, firstColumns, secondColumns, basisStart, secondQuotient, product);
  rotateRows(work, firstColumns, secondColumns, basisStart, secondQuotient, product);
  rotateColumns(vectors, firstColumns, secondColumns, basisStart, secondQuotient, product);
};

/** Cyclic Jacobi rotations until the off-diagonal is negligible. Reads `matrix`'s upper triangle. */
const jacobiEigen = (matrix: Float64Array, columns: number, maxSweeps = 100): Eigen => {
  const symmetricCopyResult = symmetricCopy(matrix, columns);
  const vectors = new Float64Array(columns * columns);
  for (let row = 0; row < columns; row++) vectors[row * columns + row] = 1;
  const threshold = (EPS * maxAbs(symmetricCopyResult)) ** 2;
  for (
    let sweeps = 0;
    sweeps < maxSweeps && offDiagonal(symmetricCopyResult, columns) > threshold;
    sweeps++
  )
    for (let term = 0; term < columns; term++)
      for (let position = term + 1; position < columns; position++)
        jacobiRotate(symmetricCopyResult, vectors, columns, term, position);
  return sortEigen(
    Float64Array.from({ length: columns }, (_, row) => symmetricCopyResult[row * columns + row]!),
    (column, radius) => vectors[radius * columns + column]!,
    columns,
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
  columns: number,
): Eigen => {
  const order = Array.sort(
    Array.makeBy(columns, (row) => row),
    Order.mapInput(Order.Number, (row: number) => values[row]!),
  );
  const vectors = new Float64Array(columns * columns);
  for (let column = 0; column < columns; column++) {
    const from = order[column]!;
    for (let row = 0; row < columns; row++) vectors[row * columns + column] = vector(from, row);
  }
  return { values: Float64Array.from(order, (row) => values[row]!), vectors };
};
