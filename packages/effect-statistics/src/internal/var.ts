/**
 * Vector autoregression by equation-wise least squares, as statsmodels'
 * `VAR`: design, residual covariance, information criteria, forecasts,
 * moving-average (impulse-response) matrices and forecast-error covariance.
 *
 * @internal
 */

import * as Option from "effect/Option";
import * as Linalg from "./linalg.ts";

export interface Estimate {
  readonly k: number;
  readonly p: number;
  readonly nobs: number;
  /** `(1 + k·p) × k`: the intercepts, then lag 1's coefficients transposed, and so on. */
  readonly b: Float64Array;
  /** `(Zᵀ Z)⁻¹`, `(1 + k·p)²`. */
  readonly zzInverse: Float64Array;
  /** `nobs × k`. */
  readonly residuals: Float64Array;
  readonly sigmaMle: Float64Array;
}

/**
 * Least squares on rows `offset + p …` of `y` (`n × k`, row-major), so fits
 * of several orders can share one sample.
 */
// fallow-ignore-next-line complexity -- dense matrix products as plain loops
export const estimate = (
  responses: Float64Array,
  count: number,
  inner: number,
  columns: number,
  offset: number,
): Option.Option<Estimate> => {
  const nobs = count - columns - offset;
  const sum = 1 + inner * columns;
  const rotation = new Float64Array(nobs * sum);
  const target = new Float64Array(nobs * inner);
  for (let step = 0; step < nobs; step++) {
    const row = step + columns + offset;
    rotation[step * sum] = 1;
    for (let lag = 1; lag <= columns; lag++)
      for (let column = 0; column < inner; column++)
        rotation[step * sum + 1 + (lag - 1) * inner + column] =
          responses[(row - lag) * inner + column]!;
    for (let column = 0; column < inner; column++)
      target[step * inner + column] = responses[row * inner + column]!;
  }
  const zz = new Float64Array(sum * sum);
  const zy = new Float64Array(sum * inner);
  for (let step = 0; step < nobs; step++)
    for (let index = 0; index < sum; index++) {
      const za = rotation[step * sum + index]!;
      for (let other = 0; other < sum; other++)
        zz[index * sum + other] = zz[index * sum + other]! + za * rotation[step * sum + other]!;
      for (let column = 0; column < inner; column++)
        zy[index * inner + column] =
          zy[index * inner + column]! + za * target[step * inner + column]!;
    }
  const field = Linalg.lu(zz, sum);
  if (field.singular) return Option.none();
  const identity = new Float64Array(sum * sum);
  for (let row = 0; row < sum; row++) identity[row * sum + row] = 1;
  const zzInverse = Linalg.luSolve(field, identity, sum, new Float64Array(sum * sum));
  const luSolveResult = Linalg.luSolve(field, zy, inner, new Float64Array(sum * inner));
  const residuals = new Float64Array(nobs * inner);
  for (let step = 0; step < nobs; step++)
    for (let column = 0; column < inner; column++) {
      let fitted = 0;
      for (let index = 0; index < sum; index++)
        fitted += rotation[step * sum + index]! * luSolveResult[index * inner + column]!;
      residuals[step * inner + column] = target[step * inner + column]! - fitted;
    }
  const sigmaMle = new Float64Array(inner * inner);
  for (let step = 0; step < nobs; step++)
    for (let row = 0; row < inner; row++)
      for (let column = 0; column < inner; column++)
        sigmaMle[row * inner + column] =
          sigmaMle[row * inner + column]! +
          (residuals[step * inner + row]! * residuals[step * inner + column]!) / nobs;
  return Option.some({
    k: inner,
    p: columns,
    nobs,
    b: luSolveResult,
    zzInverse,
    residuals,
    sigmaMle,
  });
};

/** `log det Σ` for a positive-definite `Σ`, `NaN` otherwise. */
export const logDeterminant = (sigma: Float64Array, inner: number): number =>
  Option.match(Linalg.cholesky(sigma, inner), {
    onNone: () => Number.NaN,
    onSome: (lower) => {
      let accumulated = 0;
      for (let row = 0; row < inner; row++) accumulated += 2 * Math.log(lower[row * inner + row]!);
      return accumulated;
    },
  });

/** Lag `lag`'s coefficient matrix `Aₗ` (`k × k`, row = equation). */
export const lagMatrix = (entry: Estimate, lag: number): Float64Array => {
  const { b: rightHandSide, k: inner } = entry;
  const matrix = new Float64Array(inner * inner);
  for (let row = 0; row < inner; row++)
    for (let column = 0; column < inner; column++)
      matrix[row * inner + column] = rightHandSide[(1 + (lag - 1) * inner + column) * inner + row]!;
  return matrix;
};

/** The moving-average matrices `Φ₀ = I`, `Φₕ = Σ Φₕ₋ₗ Aₗ`, for `h = 0 … horizon`. */
// fallow-ignore-next-line complexity -- dense matrix products as plain loops
export const movingAverage = (entry: Estimate, horizon: number): Array<Float64Array> => {
  const { k: inner, p: columns } = entry;
  const lags = Array.from({ length: columns }, (_, index) => lagMatrix(entry, index + 1));
  const phi: Array<Float64Array> = [];
  const identity = new Float64Array(inner * inner);
  for (let row = 0; row < inner; row++) identity[row * inner + row] = 1;
  phi.push(identity);
  for (let index = 1; index <= horizon; index++) {
    const out = new Float64Array(inner * inner);
    for (let level = 1; level <= Math.min(index, columns); level++) {
      const prev = phi[index - level]!;
      const lag = lags[level - 1]!;
      for (let row = 0; row < inner; row++)
        for (let column = 0; column < inner; column++) {
          let accumulated = 0;
          for (let rank = 0; rank < inner; rank++)
            accumulated += prev[row * inner + rank]! * lag[rank * inner + column]!;
          out[row * inner + column] = out[row * inner + column]! + accumulated;
        }
    }
    phi.push(out);
  }
  return phi;
};

/** Point forecasts `horizon` steps past the last `p` rows of `history` (`… × k`). */
export const forecast = (entry: Estimate, history: Float64Array, horizon: number): Float64Array => {
  const { b: rightHandSide, k: inner, p: columns } = entry;
  const rows = history.length / inner;
  const path = new Float64Array((columns + horizon) * inner);
  path.set(history.subarray((rows - columns) * inner));
  for (let index = 0; index < horizon; index++) {
    const sum = columns + index;
    for (let column = 0; column < inner; column++) {
      let accumulated = rightHandSide[column]!;
      for (let lag = 1; lag <= columns; lag++)
        for (let row = 0; row < inner; row++)
          accumulated +=
            rightHandSide[(1 + (lag - 1) * inner + row) * inner + column]! *
            path[(sum - lag) * inner + row]!;
      path[sum * inner + column] = accumulated;
    }
  }
  return path.slice(columns * inner);
};

/** `Σ Φᵢ Σ Φᵢᵀ` over `i < h`, for each `h = 1 … horizon`. */
// fallow-ignore-next-line complexity -- dense matrix products as plain loops
export const forecastCovariance = (
  phi: ReadonlyArray<Float64Array>,
  sigma: Float64Array,
  inner: number,
  horizon: number,
): Array<Float64Array> => {
  const out: Array<Float64Array> = [];
  const running = new Float64Array(inner * inner);
  const tmp = new Float64Array(inner * inner);
  for (let index = 0; index < horizon; index++) {
    const phiEntry = phi[index]!;
    for (let row = 0; row < inner; row++)
      for (let column = 0; column < inner; column++) {
        let accumulated = 0;
        for (let rank = 0; rank < inner; rank++)
          accumulated += phiEntry[row * inner + rank]! * sigma[rank * inner + column]!;
        tmp[row * inner + column] = accumulated;
      }
    for (let row = 0; row < inner; row++)
      for (let column = 0; column < inner; column++) {
        let accumulated = 0;
        for (let rank = 0; rank < inner; rank++)
          accumulated += tmp[row * inner + rank]! * phiEntry[column * inner + rank]!;
        running[row * inner + column] = running[row * inner + column]! + accumulated;
      }
    out.push(Float64Array.from(running));
  }
  return out;
};

/** `Φ·L` for each `Φ`, with `L` the lower Cholesky factor of `Σ`. */
export const orthogonalise = (
  phi: ReadonlyArray<Float64Array>,
  lower: Float64Array,
  inner: number,
): Array<Float64Array> =>
  phi.map((values) => {
    const out = new Float64Array(inner * inner);
    for (let row = 0; row < inner; row++)
      for (let column = 0; column < inner; column++) {
        let accumulated = 0;
        for (let rank = 0; rank < inner; rank++)
          accumulated += values[row * inner + rank]! * lower[rank * inner + column]!;
        out[row * inner + column] = accumulated;
      }
    return out;
  });
