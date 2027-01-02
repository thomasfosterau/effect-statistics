import * as Option from "effect/Option";
import * as Simd from "../simd.ts";

/** A WebAssembly workspace where it's available, else a plain one with the JS block update. */
export const workspace = (doubles: number): Simd.Workspace =>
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
export const update = (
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
export const subtractRows = (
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
