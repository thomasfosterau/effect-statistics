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
  y: Float64Array,
  n: number,
  k: number,
  p: number,
  offset: number,
): Option.Option<Estimate> => {
  const nobs = n - p - offset;
  const m = 1 + k * p;
  const z = new Float64Array(nobs * m);
  const target = new Float64Array(nobs * k);
  for (let t = 0; t < nobs; t++) {
    const row = t + p + offset;
    z[t * m] = 1;
    for (let lag = 1; lag <= p; lag++)
      for (let j = 0; j < k; j++) z[t * m + 1 + (lag - 1) * k + j] = y[(row - lag) * k + j]!;
    for (let j = 0; j < k; j++) target[t * k + j] = y[row * k + j]!;
  }
  const zz = new Float64Array(m * m);
  const zy = new Float64Array(m * k);
  for (let t = 0; t < nobs; t++)
    for (let a = 0; a < m; a++) {
      const za = z[t * m + a]!;
      for (let b = 0; b < m; b++) zz[a * m + b] = zz[a * m + b]! + za * z[t * m + b]!;
      for (let j = 0; j < k; j++) zy[a * k + j] = zy[a * k + j]! + za * target[t * k + j]!;
    }
  const f = Linalg.lu(zz, m);
  if (f.singular) return Option.none();
  const identity = new Float64Array(m * m);
  for (let i = 0; i < m; i++) identity[i * m + i] = 1;
  const zzInverse = Linalg.luSolve(f, identity, m, new Float64Array(m * m));
  const b = Linalg.luSolve(f, zy, k, new Float64Array(m * k));
  const residuals = new Float64Array(nobs * k);
  for (let t = 0; t < nobs; t++)
    for (let j = 0; j < k; j++) {
      let fitted = 0;
      for (let a = 0; a < m; a++) fitted += z[t * m + a]! * b[a * k + j]!;
      residuals[t * k + j] = target[t * k + j]! - fitted;
    }
  const sigmaMle = new Float64Array(k * k);
  for (let t = 0; t < nobs; t++)
    for (let i = 0; i < k; i++)
      for (let j = 0; j < k; j++)
        sigmaMle[i * k + j] =
          sigmaMle[i * k + j]! + (residuals[t * k + i]! * residuals[t * k + j]!) / nobs;
  return Option.some({ k, p, nobs, b, zzInverse, residuals, sigmaMle });
};

/** `log det Σ` for a positive-definite `Σ`, `NaN` otherwise. */
export const logDeterminant = (sigma: Float64Array, k: number): number =>
  Option.match(Linalg.cholesky(sigma, k), {
    onNone: () => Number.NaN,
    onSome: (l) => {
      let s = 0;
      for (let i = 0; i < k; i++) s += 2 * Math.log(l[i * k + i]!);
      return s;
    },
  });

/** Lag `lag`'s coefficient matrix `Aₗ` (`k × k`, row = equation). */
export const lagMatrix = (e: Estimate, lag: number): Float64Array => {
  const { b, k } = e;
  const a = new Float64Array(k * k);
  for (let i = 0; i < k; i++)
    for (let j = 0; j < k; j++) a[i * k + j] = b[(1 + (lag - 1) * k + j) * k + i]!;
  return a;
};

/** The moving-average matrices `Φ₀ = I`, `Φₕ = Σ Φₕ₋ₗ Aₗ`, for `h = 0 … horizon`. */
// fallow-ignore-next-line complexity -- dense matrix products as plain loops
export const movingAverage = (e: Estimate, horizon: number): Array<Float64Array> => {
  const { k, p } = e;
  const lags = Array.from({ length: p }, (_, l) => lagMatrix(e, l + 1));
  const phi: Array<Float64Array> = [];
  const identity = new Float64Array(k * k);
  for (let i = 0; i < k; i++) identity[i * k + i] = 1;
  phi.push(identity);
  for (let h = 1; h <= horizon; h++) {
    const out = new Float64Array(k * k);
    for (let l = 1; l <= Math.min(h, p); l++) {
      const prev = phi[h - l]!;
      const a = lags[l - 1]!;
      for (let i = 0; i < k; i++)
        for (let j = 0; j < k; j++) {
          let s = 0;
          for (let r = 0; r < k; r++) s += prev[i * k + r]! * a[r * k + j]!;
          out[i * k + j] = out[i * k + j]! + s;
        }
    }
    phi.push(out);
  }
  return phi;
};

/** Point forecasts `horizon` steps past the last `p` rows of `history` (`… × k`). */
export const forecast = (e: Estimate, history: Float64Array, horizon: number): Float64Array => {
  const { b, k, p } = e;
  const rows = history.length / k;
  const path = new Float64Array((p + horizon) * k);
  path.set(history.subarray((rows - p) * k));
  for (let h = 0; h < horizon; h++) {
    const t = p + h;
    for (let j = 0; j < k; j++) {
      let s = b[j]!;
      for (let lag = 1; lag <= p; lag++)
        for (let r = 0; r < k; r++)
          s += b[(1 + (lag - 1) * k + r) * k + j]! * path[(t - lag) * k + r]!;
      path[t * k + j] = s;
    }
  }
  return path.slice(p * k);
};

/** `Σ Φᵢ Σ Φᵢᵀ` over `i < h`, for each `h = 1 … horizon`. */
// fallow-ignore-next-line complexity -- dense matrix products as plain loops
export const forecastCovariance = (
  phi: ReadonlyArray<Float64Array>,
  sigma: Float64Array,
  k: number,
  horizon: number,
): Array<Float64Array> => {
  const out: Array<Float64Array> = [];
  const running = new Float64Array(k * k);
  const tmp = new Float64Array(k * k);
  for (let h = 0; h < horizon; h++) {
    const f = phi[h]!;
    for (let i = 0; i < k; i++)
      for (let j = 0; j < k; j++) {
        let s = 0;
        for (let r = 0; r < k; r++) s += f[i * k + r]! * sigma[r * k + j]!;
        tmp[i * k + j] = s;
      }
    for (let i = 0; i < k; i++)
      for (let j = 0; j < k; j++) {
        let s = 0;
        for (let r = 0; r < k; r++) s += tmp[i * k + r]! * f[j * k + r]!;
        running[i * k + j] = running[i * k + j]! + s;
      }
    out.push(Float64Array.from(running));
  }
  return out;
};

/** `Φ·L` for each `Φ`, with `L` the lower Cholesky factor of `Σ`. */
export const orthogonalise = (
  phi: ReadonlyArray<Float64Array>,
  l: Float64Array,
  k: number,
): Array<Float64Array> =>
  phi.map((f) => {
    const out = new Float64Array(k * k);
    for (let i = 0; i < k; i++)
      for (let j = 0; j < k; j++) {
        let s = 0;
        for (let r = 0; r < k; r++) s += f[i * k + r]! * l[r * k + j]!;
        out[i * k + j] = s;
      }
    return out;
  });
