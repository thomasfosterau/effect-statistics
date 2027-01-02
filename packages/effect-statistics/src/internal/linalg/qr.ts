import * as Option from "effect/Option";
import * as Simd from "../simd.ts";
import { upperSolve } from "./triangular.ts";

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
