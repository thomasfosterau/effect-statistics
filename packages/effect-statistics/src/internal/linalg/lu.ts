import * as Option from "effect/Option";
import * as Simd from "../simd.ts";
import { EPS, maxAbs } from "./products.ts";
import { subtractRows, update, workspace } from "./update.ts";

/** An LU factorisation with partial pivoting: `P·A = L·U`, packed in one matrix. */
export interface Lu {
  readonly n: number;
  /** `L` below the diagonal (unit diagonal implied), `U` on and above it. */
  readonly lu: Float64Array;
  /** Row `i` of `P·A` is row `pivots[i]` of `A`. */
  readonly pivots: Int32Array;
  /** `det(P)`: `1` or `−1`. */
  readonly sign: number;
  /** Whether a pivot was `NaN` or within the tolerance, by default negligible next to the largest entry. */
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
 * order. Stops at the first pivot that is at most `tolerance` in size, or
 * `NaN`: a singular factor's `lu` is only part-reduced, and can't be solved with.
 */
export const lu = (
  matrix: Float64Array,
  columns: number,
  tolerance: number = columns * EPS * maxAbs(matrix),
): Lu => {
  const workspaceResult = workspace(columns * columns);
  const data = workspaceResult.data;
  data.set(matrix);
  const pivots = Int32Array.from({ length: columns }, (_, index) => index);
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

/** `2⁵¹²`: a power of two, so scaling by it is exact. */
const SCALE = 2 ** 512;

/**
 * `det(A)` from its LU. The running product is kept within `2^±256`, with the
 * powers of two taken out counted apart, so it overflows or underflows only
 * when the determinant does.
 */
export const luDeterminant = (field: Lu): number => {
  let det = field.sign;
  let exponent = 0;
  for (let row = 0; row < field.n; row++) {
    let pivot = field.lu[row * field.n + row]!;
    if (!Number.isFinite(pivot)) return det * pivot;
    while (Math.abs(pivot) > 2 ** 256) {
      pivot /= SCALE;
      exponent++;
    }
    while (pivot !== 0 && Math.abs(pivot) < 2 ** -256) {
      pivot *= SCALE;
      exponent--;
    }
    det *= pivot;
    if (Math.abs(det) > 2 ** 256) {
      det /= SCALE;
      exponent++;
    } else if (det !== 0 && Math.abs(det) < 2 ** -256) {
      det *= SCALE;
      exponent--;
    }
  }
  for (; exponent > 0; exponent--) det *= SCALE;
  for (; exponent < 0; exponent++) det /= SCALE;
  return det;
};

/**
 * `det(A)` of any square matrix: `0` only at a pivot that is exactly zero, and
 * `NaN` if an entry left at that point isn't finite, as the elimination stops
 * before it reaches the product.
 */
export const determinant = (matrix: Float64Array, columns: number): number => {
  const field = lu(matrix, columns, 0);
  if (!field.singular) return luDeterminant(field);
  return field.lu.every(Number.isFinite) ? 0 : Number.NaN;
};
