import * as Array from "effect/Array";
import * as Option from "effect/Option";
import * as Order from "effect/Order";
import * as Simd from "../simd.ts";
import { EPS, maxAbs } from "./products.ts";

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
