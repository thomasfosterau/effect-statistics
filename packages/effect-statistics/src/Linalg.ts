/**
 * Dense linear algebra in f64 at the sizes statistical models use (up to a
 * thousand or so): products, LU with partial pivoting, Cholesky, Householder
 * QR, the symmetric eigendecomposition (Jacobi), solves, least squares,
 * inverses and determinants. A `Matrix` is row-major over a `Float64Array`.
 * Operations that can fail on a valid input (a singular matrix, one that is
 * not positive definite) return a `Result`; a shape mismatch is a defect and
 * throws a `DimensionError`.
 *
 * Products run in WebAssembly SIMD where the runtime can compile it at
 * runtime, and in plain JS where it can't (Cloudflare Workers): both sum in
 * the same order, so results are identical everywhere.
 *
 * @example
 * ```ts
 * import { Result } from "effect"
 * import * as Linalg from "@thomasfosterau/effect-statistics/Linalg"
 *
 * const a = Linalg.fromRows([[4, 2], [2, 3]])
 * const x = Linalg.solve(a, [2, 1]) // Result.succeed(Float64Array [0.5, 0])
 * Result.isSuccess(Linalg.cholesky(a)) // true: a is positive definite
 * ```
 *
 * @since 0.2.0
 */
import * as Option from "effect/Option";
import * as Result from "effect/Result";
import * as Schema from "effect/Schema";
import * as Kernel from "./internal/linalg.ts";

/**
 * A dense `rows × cols` matrix, row-major: entry `(i, j)` is
 * `data[i * cols + j]`.
 *
 * @category models
 * @since 0.2.0
 */
export interface Matrix {
  readonly rows: number;
  readonly cols: number;
  readonly data: Float64Array;
}

/**
 * Shapes that don't fit the operation, such as multiplying a `2 × 3` by a
 * `2 × 3`. Thrown: a shape mismatch is a defect in the caller.
 *
 * @example
 * ```ts
 * import * as Linalg from "@thomasfosterau/effect-statistics/Linalg"
 *
 * try {
 *   Linalg.multiply(Linalg.identity(2), Linalg.identity(3))
 * } catch (error) {
 *   error instanceof Linalg.DimensionError // true
 * }
 * ```
 *
 * @category errors
 * @since 0.2.0
 */
export class DimensionError extends Schema.TaggedError<
  DimensionError,
  { readonly brand: unique symbol }
>()("DimensionError", {
  /** The operation, such as `"multiply"`. */
  operation: Schema.String,
  /** What was expected and what was given. */
  reason: Schema.String,
}) {
  /** `"<operation>: <reason>"`. */
  override get message(): string {
    return `${this.operation}: ${this.reason}`;
  }
}

/**
 * The matrix is singular (or rank-deficient) to working precision: a pivot
 * was negligible next to its largest entry.
 *
 * @example
 * ```ts
 * import { Result } from "effect"
 * import * as Linalg from "@thomasfosterau/effect-statistics/Linalg"
 *
 * Result.isFailure(Linalg.inverse(Linalg.fromRows([[1, 2], [2, 4]]))) // true
 * ```
 *
 * @category errors
 * @since 0.2.0
 */
export class SingularMatrixError extends Schema.TaggedError<
  SingularMatrixError,
  { readonly brand: unique symbol }
>()("SingularMatrixError", {
  /** The operation, such as `"solve"`. */
  operation: Schema.String,
}) {
  /** `"<operation>: the matrix is singular to working precision"`. */
  override get message(): string {
    return `${this.operation}: the matrix is singular to working precision`;
  }
}

/**
 * The matrix is not positive definite, so it has no Cholesky factor.
 *
 * @example
 * ```ts
 * import { Result } from "effect"
 * import * as Linalg from "@thomasfosterau/effect-statistics/Linalg"
 *
 * Result.isFailure(Linalg.cholesky(Linalg.fromRows([[1, 2], [2, 1]]))) // true
 * ```
 *
 * @category errors
 * @since 0.2.0
 */
export class NotPositiveDefiniteError extends Schema.TaggedError<
  NotPositiveDefiniteError,
  { readonly brand: unique symbol }
>()("NotPositiveDefiniteError", {}) {
  /** `"the matrix is not positive definite"`. */
  override get message(): string {
    return "the matrix is not positive definite";
  }
}

const require = (ok: boolean, operation: string, reason: string): void => {
  if (!ok) throw new DimensionError({ operation, reason });
};

const shape = (matrix: Matrix) => `${matrix.rows} × ${matrix.cols}`;

const requireSquare = (matrix: Matrix, operation: string) =>
  require(matrix.rows === matrix.cols, operation, `needs a square matrix, got ${shape(matrix)}`);

/**
 * A `rows × cols` matrix over `data` (row-major, not copied), or zeros.
 *
 * Throws a `DimensionError` unless the sizes are non-negative integers and
 * `data` has `rows · cols` entries.
 *
 * @example
 * ```ts
 * import * as Linalg from "@thomasfosterau/effect-statistics/Linalg"
 *
 * Linalg.make(2, 2, Float64Array.of(1, 2, 3, 4))
 * ```
 *
 * @category constructors
 * @since 0.2.0
 */
export const make = (rows: number, cols: number, data?: Float64Array): Matrix => {
  require(Number.isSafeInteger(rows) &&
    rows >= 0 &&
    Number.isSafeInteger(cols) &&
    cols >= 0, "make", `sizes must be non-negative integers, got ${rows} × ${cols}`);
  const values = data ?? new Float64Array(rows * cols);
  require(values.length ===
    rows * cols, "make", `needs ${rows * cols} entries, got ${values.length}`);
  return { rows, cols, data: values };
};

/**
 * A matrix from an array of rows, copied.
 *
 * Throws a `DimensionError` unless every row has the same length.
 *
 * @example
 * ```ts
 * import * as Linalg from "@thomasfosterau/effect-statistics/Linalg"
 *
 * Linalg.fromRows([[1, 2], [3, 4]]).cols // 2
 * ```
 *
 * @category constructors
 * @since 0.2.0
 */
export const fromRows = (rows: ReadonlyArray<ArrayLike<number>>): Matrix => {
  const cols = rows[0]?.length ?? 0;
  require(rows.every(
    (row) => row.length === cols,
  ), "fromRows", "every row must have the same length");
  return make(rows.length, cols, Float64Array.from(rows.flatMap((row) => Array.from(row))));
};

/**
 * The rows of a matrix as plain arrays.
 *
 * @example
 * ```ts
 * import * as Linalg from "@thomasfosterau/effect-statistics/Linalg"
 *
 * Linalg.toRows(Linalg.identity(2)) // [[1, 0], [0, 1]]
 * ```
 *
 * @category conversions
 * @since 0.2.0
 */
export const toRows = (matrix: Matrix): Array<Array<number>> =>
  Array.from({ length: matrix.rows }, (_, row) =>
    Array.from(matrix.data.subarray(row * matrix.cols, (row + 1) * matrix.cols)),
  );

/**
 * The `n × n` identity.
 *
 * @example
 * ```ts
 * import * as Linalg from "@thomasfosterau/effect-statistics/Linalg"
 *
 * Linalg.identity(3)
 * ```
 *
 * @category constructors
 * @since 0.2.0
 */
export const identity = (columns: number): Matrix => diagonal(new Float64Array(columns).fill(1));

/**
 * A square matrix with `values` on its diagonal.
 *
 * @example
 * ```ts
 * import * as Linalg from "@thomasfosterau/effect-statistics/Linalg"
 *
 * Linalg.diagonal([1, 2, 3])
 * ```
 *
 * @category constructors
 * @since 0.2.0
 */
export const diagonal = (values: ArrayLike<number>): Matrix => {
  const count = values.length;
  const matrix = make(count, count);
  Array.from(values, (index, row) => (matrix.data[row * count + row] = index));
  return matrix;
};

/**
 * Entry `(i, j)`.
 *
 * @example
 * ```ts
 * import * as Linalg from "@thomasfosterau/effect-statistics/Linalg"
 *
 * Linalg.get(Linalg.fromRows([[1, 2], [3, 4]]), 1, 0) // 3
 * ```
 *
 * @category getters
 * @since 0.2.0
 */
export const get = (matrix: Matrix, row: number, column: number): number =>
  matrix.data[row * matrix.cols + column] ?? Number.NaN;

/**
 * The transpose.
 *
 * @example
 * ```ts
 * import * as Linalg from "@thomasfosterau/effect-statistics/Linalg"
 *
 * Linalg.transpose(Linalg.fromRows([[1, 2, 3]])).rows // 3
 * ```
 *
 * @category operations
 * @since 0.2.0
 */
export const transpose = (matrix: Matrix): Matrix =>
  make(
    matrix.cols,
    matrix.rows,
    Kernel.transpose(matrix.data, matrix.rows, matrix.cols, new Float64Array(matrix.data.length)),
  );

/**
 * The product `a · b`.
 *
 * Throws a `DimensionError` unless `a.cols === b.rows`.
 *
 * @example
 * ```ts
 * import * as Linalg from "@thomasfosterau/effect-statistics/Linalg"
 *
 * const a = Linalg.fromRows([[1, 2], [3, 4]])
 * Linalg.toRows(Linalg.multiply(a, a)) // [[7, 10], [15, 22]]
 * ```
 *
 * @category operations
 * @since 0.2.0
 */
export const multiply = (left: Matrix, right: Matrix): Matrix => {
  require(left.cols ===
    right.rows, "multiply", `cannot multiply ${shape(left)} by ${shape(right)}`);
  return make(
    left.rows,
    right.cols,
    Kernel.matmul(
      left.data,
      right.data,
      left.rows,
      left.cols,
      right.cols,
      new Float64Array(left.rows * right.cols),
    ),
  );
};

/**
 * The product `a · x` of a matrix and a vector.
 *
 * Throws a `DimensionError` unless `x` has `a.cols` entries.
 *
 * @example
 * ```ts
 * import * as Linalg from "@thomasfosterau/effect-statistics/Linalg"
 *
 * Linalg.multiplyVector(Linalg.fromRows([[1, 2], [3, 4]]), [1, 1]) // [3, 7]
 * ```
 *
 * @category operations
 * @since 0.2.0
 */
export const multiplyVector = (matrix: Matrix, values: ArrayLike<number>): Float64Array => {
  require(values.length ===
    matrix.cols, "multiplyVector", `needs ${matrix.cols} entries, got ${values.length}`);
  return Kernel.matmul(
    matrix.data,
    Float64Array.from(values),
    matrix.rows,
    matrix.cols,
    1,
    new Float64Array(matrix.rows),
  );
};

/**
 * An LU factorisation `P·A = L·U` with partial pivoting.
 *
 * @category models
 * @since 0.2.0
 */
export interface Lu {
  /** The unit lower-triangular factor. */
  readonly lower: Matrix;
  /** The upper-triangular factor. */
  readonly upper: Matrix;
  /** Row `i` of `P·A` is row `permutation[i]` of `A`. */
  readonly permutation: Int32Array;
  /** `det(A)`. */
  readonly determinant: number;
  /** Solves `A·x = b`. */
  readonly solve: (b: ArrayLike<number>) => Float64Array;
}

const luOf = (matrix: Matrix, operation: string) => {
  requireSquare(matrix, operation);
  return Kernel.lu(matrix.data, matrix.rows);
};

/**
 * The LU factorisation of a square matrix, with partial pivoting.
 *
 * Fails with a `SingularMatrixError` when a pivot is negligible (below
 * `n · ε` times the largest entry); throws a `DimensionError` unless `matrix` is
 * square.
 *
 * @example
 * ```ts
 * import { Result } from "effect"
 * import * as Linalg from "@thomasfosterau/effect-statistics/Linalg"
 *
 * const f = Result.getOrThrow(Linalg.lu(Linalg.fromRows([[0, 1], [2, 3]])))
 * f.determinant // −2
 * ```
 *
 * @category decompositions
 * @since 0.2.0
 */
export const lu = (matrix: Matrix): Result.Result<Lu, SingularMatrixError> => {
  const luOfResult = luOf(matrix, "lu");
  if (luOfResult.singular) return Result.fail(new SingularMatrixError({ operation: "lu" }));
  const rows = matrix.rows;
  const { lower, upper } = Kernel.luFactors(luOfResult);
  return Result.succeed({
    lower: make(rows, rows, lower),
    upper: make(rows, rows, upper),
    permutation: luOfResult.pivots,
    determinant: Kernel.luDeterminant(luOfResult),
    solve: (rightHandSide) => {
      require(rightHandSide.length ===
        rows, "solve", `needs ${rows} entries, got ${rightHandSide.length}`);
      return Kernel.luSolve(
        luOfResult,
        Float64Array.from(rightHandSide),
        1,
        new Float64Array(rows),
      );
    },
  });
};

/**
 * Solves `a · x = b` for `x`, by LU with partial pivoting.
 *
 * Fails with a `SingularMatrixError` when `matrix` is singular to working
 * precision; throws a `DimensionError` unless `matrix` is square and `rightHandSide` has
 * `a.rows` entries.
 *
 * @example
 * ```ts
 * import * as Linalg from "@thomasfosterau/effect-statistics/Linalg"
 *
 * Linalg.solve(Linalg.fromRows([[2, 0], [0, 4]]), [2, 2]) // Result.succeed([1, 0.5])
 * ```
 *
 * @category solvers
 * @since 0.2.0
 */
export const solve = (
  matrix: Matrix,
  rightHandSide: ArrayLike<number>,
): Result.Result<Float64Array, SingularMatrixError> =>
  Result.map(
    solveMatrix(matrix, make(rightHandSide.length, 1, Float64Array.from(rightHandSide))),
    (item) => item.data,
  );

/**
 * Solves `a · X = B` for a matrix of right-hand sides.
 *
 * Fails with a `SingularMatrixError` when `a` is singular to working
 * precision; throws a `DimensionError` unless `a` is square and `b` has
 * `a.rows` rows.
 *
 * @example
 * ```ts
 * import * as Linalg from "@thomasfosterau/effect-statistics/Linalg"
 *
 * Linalg.solveMatrix(Linalg.fromRows([[2, 0], [0, 4]]), Linalg.identity(2))
 * ```
 *
 * @category solvers
 * @since 0.2.0
 */
export const solveMatrix = (
  left: Matrix,
  right: Matrix,
): Result.Result<Matrix, SingularMatrixError> => {
  const luOfResult = luOf(left, "solve");
  require(right.rows ===
    left.rows, "solve", `right-hand side has ${right.rows} rows, needs ${left.rows}`);
  if (luOfResult.singular) return Result.fail(new SingularMatrixError({ operation: "solve" }));
  return Result.succeed(
    make(
      right.rows,
      right.cols,
      Kernel.luSolve(luOfResult, right.data, right.cols, new Float64Array(right.data.length)),
    ),
  );
};

/**
 * The inverse of a square matrix. Prefer `solve` to multiplying by an
 * inverse: it is faster and more accurate.
 *
 * Fails with a `SingularMatrixError` when `a` is singular to working
 * precision; throws a `DimensionError` unless `a` is square.
 *
 * @example
 * ```ts
 * import * as Linalg from "@thomasfosterau/effect-statistics/Linalg"
 *
 * Linalg.inverse(Linalg.fromRows([[2, 0], [0, 4]])) // [[0.5, 0], [0, 0.25]]
 * ```
 *
 * @category solvers
 * @since 0.2.0
 */
export const inverse = (matrix: Matrix): Result.Result<Matrix, SingularMatrixError> => {
  const luOfResult = luOf(matrix, "inverse");
  return luOfResult.singular
    ? Result.fail(new SingularMatrixError({ operation: "inverse" }))
    : Result.succeed(make(matrix.rows, matrix.rows, Kernel.luInverse(luOfResult)));
};

/**
 * The determinant, by LU; not finite for a matrix with a `NaN` or an
 * infinity.
 *
 * It is `0` when the elimination meets a pivot of exactly zero. Rounding can
 * leave a tiny number instead for a singular matrix, so test for singularity
 * with `lu`, `solve` or `inverse`, which fail when a pivot is negligible.
 *
 * Throws a `DimensionError` unless `matrix` is square.
 *
 * @example
 * ```ts
 * import * as Linalg from "@thomasfosterau/effect-statistics/Linalg"
 *
 * Linalg.determinant(Linalg.fromRows([[1, 2], [3, 4]])) // −2
 * ```
 *
 * @category solvers
 * @since 0.2.0
 */
export const determinant = (matrix: Matrix): number => {
  requireSquare(matrix, "determinant");
  return Kernel.determinant(matrix.data, matrix.rows);
};

/**
 * A Cholesky factorisation `A = L·Lᵀ` of a symmetric positive definite
 * matrix.
 *
 * @category models
 * @since 0.2.0
 */
export interface Cholesky {
  /** The lower-triangular factor `L`. */
  readonly lower: Matrix;
  /** `ln det(A)`, without overflow. */
  readonly logDeterminant: number;
  /** Solves `A·x = b`. */
  readonly solve: (b: ArrayLike<number>) => Float64Array;
  /** Solves `L·y = b`: whitens `b`, so `|y|²` is the Mahalanobis form `bᵀ·A⁻¹·b`. */
  readonly solveLower: (b: ArrayLike<number>) => Float64Array;
}

/**
 * The Cholesky factorisation of a symmetric positive definite matrix (only
 * its lower triangle is read).
 *
 * Fails with a `NotPositiveDefiniteError` otherwise; throws a
 * `DimensionError` unless `a` is square.
 *
 * @example
 * ```ts
 * import { Result } from "effect"
 * import * as Linalg from "@thomasfosterau/effect-statistics/Linalg"
 *
 * const c = Result.getOrThrow(Linalg.cholesky(Linalg.fromRows([[4, 2], [2, 3]])))
 * Linalg.toRows(c.lower) // [[2, 0], [1, 1.414…]]
 * ```
 *
 * @category decompositions
 * @since 0.2.0
 */
export const cholesky = (matrix: Matrix): Result.Result<Cholesky, NotPositiveDefiniteError> => {
  requireSquare(matrix, "cholesky");
  const rows = matrix.rows;
  const factor = Kernel.cholesky(matrix.data, rows);
  if (Option.isNone(factor)) return Result.fail(new NotPositiveDefiniteError());
  const value = factor.value;
  const lower = make(rows, rows, value);
  const check = (rightHandSide: ArrayLike<number>) =>
    require(rightHandSide.length ===
      rows, "cholesky", `needs ${rows} entries, got ${rightHandSide.length}`);
  return Result.succeed({
    lower,
    logDeterminant: Array.from({ length: rows }, (_, row) =>
      Math.log(value[row * rows + row] ?? 0),
    ).reduce((total, blockStart) => total + 2 * blockStart, 0),
    solve: (rightHandSide) => {
      check(rightHandSide);
      return Kernel.backSubstituteTransposed(
        value,
        rows,
        Kernel.forwardSubstitute(value, rows, Float64Array.from(rightHandSide)),
      );
    },
    solveLower: (rightHandSide) => {
      check(rightHandSide);
      return Kernel.forwardSubstitute(value, rows, Float64Array.from(rightHandSide));
    },
  });
};

/**
 * A thin QR factorisation `A = Q·R`.
 *
 * @category models
 * @since 0.2.0
 */
export interface Qr {
  /** `m × n` with orthonormal columns. */
  readonly q: Matrix;
  /** `n × n`, upper triangular. */
  readonly r: Matrix;
}

/**
 * The thin QR factorisation of an `m × n` matrix with `m ≥ n`, by
 * Householder reflections.
 *
 * Throws a `DimensionError` when `m < n`.
 *
 * @example
 * ```ts
 * import * as Linalg from "@thomasfosterau/effect-statistics/Linalg"
 *
 * const { q, r } = Linalg.qr(Linalg.fromRows([[1, 1], [1, 2], [1, 3]]))
 * ```
 *
 * @category decompositions
 * @since 0.2.0
 */
export const qr = (matrix: Matrix): Qr => {
  require(matrix.rows >=
    matrix.cols, "qr", `needs at least as many rows as columns, got ${shape(matrix)}`);
  const field = Kernel.qr(matrix.data, matrix.rows, matrix.cols);
  return { q: make(matrix.rows, matrix.cols, field.q), r: make(matrix.cols, matrix.cols, field.r) };
};

/**
 * A least-squares fit: the `x` minimising `|a·x − b|²`.
 *
 * @category models
 * @since 0.2.0
 */
export interface LeastSquares {
  /** The coefficients. */
  readonly solution: Float64Array;
  /** `|a·x − b|²`. */
  readonly residualSumOfSquares: number;
  /** The upper-triangular `R` of `a`'s QR, from which `(aᵀa)⁻¹ = R⁻¹R⁻ᵀ`. */
  readonly r: Matrix;
}

/**
 * Least squares by Householder QR, for an `m × n` matrix with `m ≥ n` of
 * full column rank.
 *
 * Fails with a `SingularMatrixError` when `a` is rank-deficient to working
 * precision; throws a `DimensionError` when `m < n` or `b` has the wrong
 * length.
 *
 * @example
 * ```ts
 * import * as Linalg from "@thomasfosterau/effect-statistics/Linalg"
 *
 * // A line through (1, 1), (2, 2), (3, 2).
 * Linalg.leastSquares(Linalg.fromRows([[1, 1], [1, 2], [1, 3]]), [1, 2, 2])
 * ```
 *
 * @category solvers
 * @since 0.2.0
 */
export const leastSquares = (
  matrix: Matrix,
  rightHandSide: ArrayLike<number>,
): Result.Result<LeastSquares, SingularMatrixError> => {
  require(rightHandSide.length ===
    matrix.rows, "leastSquares", `needs ${matrix.rows} entries, got ${rightHandSide.length}`);
  require(matrix.rows >=
    matrix.cols, "leastSquares", `needs at least as many rows as columns, got ${shape(matrix)}`);
  const cols = matrix.cols;
  const { r: rData, solution } = Kernel.qrSolve(matrix.data, matrix.rows, cols, rightHandSide);
  const result = make(cols, cols, rData);
  const diagonalScale = Kernel.maxAbs(result.data);
  const rankDeficient = Array.from({ length: cols }, (_, row) =>
    Math.abs(result.data[row * cols + row] ?? 0),
  ).some(
    (dataStart) =>
      !(dataStart > Math.max(matrix.rows, cols) * 2.220446049250313e-16 * diagonalScale),
  );
  if (rankDeficient) return Result.fail(new SingularMatrixError({ operation: "leastSquares" }));
  const fitted = multiplyVector(matrix, solution);
  const residualSumOfSquares = Kernel.sumSquaredDifferences(rightHandSide, fitted);
  return Result.succeed({ solution, residualSumOfSquares, r: result });
};

/**
 * The eigendecomposition of a symmetric matrix.
 *
 * @category models
 * @since 0.2.0
 */
export interface Eigen {
  /** Eigenvalues, ascending. */
  readonly values: Float64Array;
  /** Eigenvectors as columns, in the same order. */
  readonly vectors: Matrix;
}

/**
 * The eigenvalues (ascending) and eigenvectors of a symmetric matrix, by
 * Householder tridiagonalisation and implicit QL, as LAPACK's `dsyev` (only
 * its upper triangle is read). Accurate to working precision relative to the
 * largest eigenvalue. Use `eigenvaluesSymmetric` when the vectors aren't
 * needed: it is about three times faster.
 *
 * Throws a `DimensionError` unless `matrix` is square.
 *
 * @example
 * ```ts
 * import * as Linalg from "@thomasfosterau/effect-statistics/Linalg"
 *
 * Linalg.eigenSymmetric(Linalg.fromRows([[2, 1], [1, 2]])).values // [1, 3]
 * ```
 *
 * @category decompositions
 * @since 0.2.0
 */
export const eigenSymmetric = (matrix: Matrix): Eigen => {
  requireSquare(matrix, "eigenSymmetric");
  const eigen = Kernel.symmetricEigen(matrix.data, matrix.rows);
  return { values: eigen.values, vectors: make(matrix.rows, matrix.rows, eigen.vectors) };
};

/**
 * The eigenvalues of a symmetric matrix, ascending, without its eigenvectors
 * (only its upper triangle is read): the same values `eigenSymmetric` gives,
 * at about a third of the cost.
 *
 * Throws a `DimensionError` unless `matrix` is square.
 *
 * @example
 * ```ts
 * import * as Linalg from "@thomasfosterau/effect-statistics/Linalg"
 *
 * Linalg.eigenvaluesSymmetric(Linalg.fromRows([[2, 1], [1, 2]])) // Float64Array [1, 3]
 * ```
 *
 * @category decompositions
 * @since 0.3.0
 */
export const eigenvaluesSymmetric = (matrix: Matrix): Float64Array => {
  requireSquare(matrix, "eigenvaluesSymmetric");
  return Kernel.symmetricEigenvalues(matrix.data, matrix.rows);
};
