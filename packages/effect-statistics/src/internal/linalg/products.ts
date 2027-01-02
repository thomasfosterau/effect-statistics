import * as Simd from "../simd.ts";

export const EPS = 2.220446049250313e-16;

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
