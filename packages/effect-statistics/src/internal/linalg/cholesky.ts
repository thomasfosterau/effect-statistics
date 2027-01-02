import * as Option from "effect/Option";
import * as Simd from "../simd.ts";
import { update } from "./update.ts";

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
