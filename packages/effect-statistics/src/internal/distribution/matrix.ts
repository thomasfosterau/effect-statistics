import * as Array from "effect/Array";
import * as Option from "effect/Option";
import * as Result from "effect/Result";
import * as Families from "../families.ts";
import * as Sampling from "../sampling.ts";
import * as Special from "../special.ts";
import * as Linalg from "../../Linalg.ts";
import { type Distribution, isPositive, ParameterError, require } from "./model.ts";

/**
 * A distribution over `rows × cols` matrices, such as covariance or
 * correlation matrices.
 *
 * @category models
 * @since 0.3.0
 */
export interface MatrixVariate extends Distribution<Linalg.Matrix> {
  readonly rows: number;
  readonly cols: number;
  /** The expected matrix (`NaN` entries where it is not finite). */
  readonly mean: Linalg.Matrix;
  /** The log density at `x`: `−Infinity` off the support, such as a matrix that is not positive definite. */
  readonly logDensity: (x: Linalg.Matrix) => number;
}

/** The Cholesky factor of a square symmetric positive definite parameter, or a `ParameterError`. */
const factorOf = (tag: string, name: string, matrix: Linalg.Matrix): Linalg.Cholesky => {
  require(matrix.rows === matrix.cols &&
    matrix.rows >
      0, tag, `${name} must be a non-empty square matrix, got ${matrix.rows} × ${matrix.cols}`);
  const factor = Linalg.cholesky(matrix);
  if (Result.isFailure(factor))
    throw new ParameterError({
      distribution: tag,
      reason: `${name} must be symmetric positive definite`,
    });
  return factor.success;
};

/** `tr(A⁻¹·B)` through `A`'s Cholesky factor. */
const traceSolve = (factor: Linalg.Cholesky, matrix: Linalg.Matrix): number => {
  const rows = matrix.rows;
  return Array.reduce(Array.range(0, rows - 1), 0, (sum, innerIndex) => {
    const column = Float64Array.from(
      { length: rows },
      (_, row) => matrix.data[row * rows + innerIndex] ?? Number.NaN,
    );
    return sum + (factor.solve(column)[innerIndex] ?? Number.NaN);
  });
};

/** `matrix`'s Cholesky factor when it is a `p × p` symmetric positive definite matrix. */
const supportFactor = (
  matrix: Linalg.Matrix,
  probability: number,
): Option.Option<Linalg.Cholesky> =>
  matrix.rows === probability && matrix.cols === probability
    ? Result.getSuccess(Linalg.cholesky(matrix))
    : Option.none();

const scaled = (matrix: Linalg.Matrix, by: number): Linalg.Matrix =>
  Linalg.make(
    matrix.rows,
    matrix.cols,
    matrix.data.map((datum) => datum * by),
  );

interface WishartParts {
  readonly mean: Linalg.Matrix;
  readonly draw: typeof Families.wishart;
  /** The log density at `x`, given its Cholesky factor and the shared normaliser. */
  readonly score: (x: Linalg.Matrix, fx: Linalg.Cholesky, base: number) => number;
}

/** The Wishart and inverse Wishart: shared checks, normaliser and support. */
const wishartFamily = (
  tag: string,
  df: number,
  scale: Linalg.Matrix,
  sign: 1 | -1,
  parts: (factor: Linalg.Cholesky, p: number) => WishartParts,
): MatrixVariate => {
  const factor = factorOf(tag, "scale", scale);
  const rows = scale.rows;
  require(Number.isFinite(df) &&
    df > rows - 1, tag, `df must be finite and > ${rows - 1}, got ${df}`);
  const base =
    -0.5 * sign * df * factor.logDeterminant -
    0.5 * df * rows * Math.LN2 -
    Special.logMultivariateGamma(rows, df / 2);
  const { draw, mean, score } = parts(factor, rows);
  return {
    _tag: tag,
    rows,
    cols: rows,
    mean,
    sample: (source) =>
      Linalg.make(
        rows,
        rows,
        draw(source, factor.lower.data, rows, df, new Float64Array(rows * rows)),
      ),
    logDensity: (matrix) =>
      Option.match(supportFactor(matrix, rows), {
        onNone: () => -Infinity,
        onSome: (fx) => score(matrix, fx, base),
      }),
  };
};

/**
 * The Wishart distribution with `df` degrees of freedom and scale matrix
 * `V`: the scatter matrix `Σ xᵢxᵢᵀ` of `df` draws from a zero-mean normal
 * with covariance `V`. Sampled by Bartlett's decomposition.
 *
 * Throws a `ParameterError` unless `scale` is symmetric positive definite
 * and `df > p − 1` for its size `p`.
 *
 * @example
 * ```ts
 * import * as Distribution from "@thomasfosterau/effect-statistics/Distribution"
 * import * as Linalg from "@thomasfosterau/effect-statistics/Linalg"
 *
 * Linalg.toRows(Distribution.wishart(5, Linalg.identity(2)).mean) // [[5, 0], [0, 5]]
 * ```
 *
 * @category constructors
 * @since 0.3.0
 */
export const wishart = (df: number, scale: Linalg.Matrix): MatrixVariate =>
  wishartFamily("Wishart", df, scale, 1, (factor, probability) => ({
    mean: scaled(scale, df),
    draw: Families.wishart,
    score: (matrix, fx, base) =>
      base + 0.5 * (df - probability - 1) * fx.logDeterminant - 0.5 * traceSolve(factor, matrix),
  }));

/**
 * The inverse Wishart distribution with `df` degrees of freedom and scale
 * matrix `Ψ`: the inverse of a Wishart draw with scale `Ψ⁻¹`, and the
 * conjugate prior of a normal covariance. Its mean is `Ψ / (df − p − 1)`.
 *
 * Throws a `ParameterError` unless `scale` is symmetric positive definite
 * and `df > p − 1` for its size `p`.
 *
 * @example
 * ```ts
 * import * as Distribution from "@thomasfosterau/effect-statistics/Distribution"
 * import * as Linalg from "@thomasfosterau/effect-statistics/Linalg"
 *
 * Linalg.toRows(Distribution.inverseWishart(5, Linalg.identity(2)).mean) // [[0.5, 0], [0, 0.5]]
 * ```
 *
 * @category constructors
 * @since 0.3.0
 */
export const inverseWishart = (df: number, scale: Linalg.Matrix): MatrixVariate =>
  wishartFamily("InverseWishart", df, scale, -1, (_, probability) => ({
    mean: scaled(scale, df > probability + 1 ? 1 / (df - probability - 1) : Number.NaN),
    draw: Families.inverseWishart,
    score: (_x, fx, base) =>
      base - 0.5 * (df + probability + 1) * fx.logDeterminant - 0.5 * traceSolve(fx, scale),
  }));

/** `ln c_d(η)`, the LKJ normaliser (Lewandowski, Kurowicka and Joe 2009). */
const lkjLogNormaliser = (dimensions: number, eta: number): number =>
  Array.reduce(Array.range(1, Math.max(1, dimensions - 1)), 0, (sum, component) => {
    if (component > dimensions - 1) return sum;
    const bound = eta + (dimensions - component - 1) / 2;
    return (
      sum +
      (2 * eta - 2 + dimensions - component) * (dimensions - component) * Math.LN2 +
      (dimensions - component) * Special.logBeta(bound, bound)
    );
  });

/**
 * The LKJ distribution over `d × d` correlation matrices, with density
 * proportional to `det(R)^{η − 1}`: uniform over correlation matrices at
 * `η = 1`, concentrated towards the identity as `η` grows. Each
 * off-diagonal correlation is marginally a beta(`η − 1 + d/2`) on `[−1, 1]`.
 * Sampled through canonical partial correlations, as Stan's
 * `lkj_corr_cholesky_rng`.
 *
 * Throws a `ParameterError` unless `dimension` is a positive safe integer
 * and `eta` finite and positive.
 *
 * @example
 * ```ts
 * import * as Random from "@thomasfosterau/effect-ext/Random"
 * import * as Distribution from "@thomasfosterau/effect-statistics/Distribution"
 *
 * // A weakly informative prior on how seats' swings correlate.
 * const prior = Distribution.lkj(4, 2)
 * prior.sample(Random.philox(1)).data // 16 entries, ones on the diagonal
 * ```
 *
 * @category constructors
 * @since 0.3.0
 */
export const lkj = (dimension: number, eta: number): MatrixVariate => {
  require(Number.isSafeInteger(dimension) &&
    dimension > 0, "Lkj", `dimension must be a positive safe integer, got ${dimension}`);
  require(isPositive(eta), "Lkj", `eta must be finite and > 0, got ${eta}`);
  const currentDimension = dimension;
  const logNormaliser = currentDimension === 1 ? 0 : lkjLogNormaliser(currentDimension, eta);
  const isCorrelation = (matrix: Linalg.Matrix) =>
    Array.every(
      Array.range(0, currentDimension - 1),
      (row) => Math.abs((matrix.data[row * currentDimension + row] ?? 0) - 1) <= 1e-12,
    );
  return {
    _tag: "Lkj",
    rows: currentDimension,
    cols: currentDimension,
    mean: Linalg.identity(currentDimension),
    sample: (source) =>
      Linalg.make(
        currentDimension,
        currentDimension,
        Families.lkj(
          (amount) => Sampling.beta(source, amount, amount),
          currentDimension,
          eta,
          new Float64Array(currentDimension * currentDimension),
        ),
      ),
    logDensity: (matrix) =>
      Option.match(supportFactor(matrix, currentDimension), {
        onNone: () => -Infinity,
        onSome: (fx) =>
          isCorrelation(matrix) ? (eta - 1) * fx.logDeterminant - logNormaliser : -Infinity,
      }),
  };
};

/**
 * The matrix normal distribution with mean `M` (`n × p`), row covariance
 * `U` (`n × n`) and column covariance `V` (`p × p`): `vec(X)` is normal
 * with covariance `V ⊗ U`. Sampled as `M + A·Z·Bᵀ` for the Cholesky factors
 * `A` and `B` and a matrix `Z` of standard normals.
 *
 * Throws a `ParameterError` unless `mean` is finite and the covariances are
 * symmetric positive definite matrices of matching sizes.
 *
 * @example
 * ```ts
 * import * as Random from "@thomasfosterau/effect-ext/Random"
 * import * as Distribution from "@thomasfosterau/effect-statistics/Distribution"
 * import * as Linalg from "@thomasfosterau/effect-statistics/Linalg"
 *
 * const effects = Distribution.matrixNormal(Linalg.make(3, 2), Linalg.identity(3), Linalg.identity(2))
 * effects.sample(Random.philox(1)).rows // 3
 * ```
 *
 * @category constructors
 * @since 0.3.0
 */
export const matrixNormal = (
  mean: Linalg.Matrix,
  rowCovariance: Linalg.Matrix,
  columnCovariance: Linalg.Matrix,
): MatrixVariate => {
  const tag = "MatrixNormal";
  const firstCholesky = factorOf(tag, "rowCovariance", rowCovariance);
  const secondCholesky = factorOf(tag, "columnCovariance", columnCovariance);
  const rows = mean.rows;
  const cols = mean.cols;
  require(mean.data.every(Number.isFinite), tag, "every entry of the mean must be finite");
  require(rowCovariance.rows === rows &&
    columnCovariance.rows ===
      cols, tag, `needs ${rows} × ${rows} and ${cols} × ${cols} covariances for a ${rows} × ${cols} mean`);
  const base =
    -rows * cols * Special.LN_SQRT_2PI -
    0.5 * cols * firstCholesky.logDeterminant -
    0.5 * rows * secondCholesky.logDeterminant;
  const columnFactorT = Linalg.transpose(secondCholesky.lower);
  return {
    _tag: tag,
    rows,
    cols,
    mean,
    sample: (source) => {
      const linalg = Linalg.make(rows, cols);
      Sampling.fillNormal(source, linalg.data, 0, 1);
      const draw = Linalg.multiply(Linalg.multiply(firstCholesky.lower, linalg), columnFactorT);
      return Linalg.make(
        rows,
        cols,
        draw.data.map((datum, index) => datum + (mean.data[index] ?? 0)),
      );
    },
    logDensity: (matrix) => {
      if (matrix.rows !== rows || matrix.cols !== cols) return -Infinity;
      // Whiten the columns by U, then the rows by V: the sum of squares is tr(V⁻¹DᵀU⁻¹D).
      const centred = matrix.data.map((value, index) => value - (mean.data[index] ?? 0));
      const columns = Array.map(Array.range(0, cols - 1), (column) =>
        firstCholesky.solveLower(
          Float64Array.from(
            { length: rows },
            (_, row) => centred[row * cols + column] ?? Number.NaN,
          ),
        ),
      );
      const squares = Array.reduce(Array.range(0, rows - 1), 0, (sum, index) => {
        const row = secondCholesky.solveLower(
          Float64Array.from(columns, (column) => column[index] ?? Number.NaN),
        );
        return sum + row.reduce((total, correlation) => total + correlation * correlation, 0);
      });
      return base - 0.5 * squares;
    },
  };
};
