/**
 * ARIMA kernels after R's `arima`: polynomial expansion of the seasonal
 * parts, the stationarity transform, the state-space form with differencing
 * in the state (`makeARIMA`), the exact likelihood by Kalman filter with a
 * diffuse prior on the differencing states (`ARIMA_Like`), and forecasts
 * (`KalmanForecast`).
 *
 * @internal
 */

import * as Linalg from "./linalg.ts";

/**
 * Multiplies out `(1 + σ Σ aᵢBⁱ)(1 + σ Σ bⱼBʲˢ)` as `1 + σ Σ cₖBᵏ` and
 * returns `c`: `σ = −1` for AR polynomials, `+1` for MA.
 */
const expand = (
  matrix: ArrayLike<number>,
  rightHandSide: ArrayLike<number>,
  scale: number,
  sign: number,
): Float64Array => {
  const coefficients = new Float64Array(matrix.length + scale * rightHandSide.length);
  for (let row = 0; row < matrix.length; row++) coefficients[row] = matrix[row]!;
  for (let column = 0; column < rightHandSide.length; column++) {
    coefficients[(column + 1) * scale - 1] =
      coefficients[(column + 1) * scale - 1]! + rightHandSide[column]!;
    for (let row = 0; row < matrix.length; row++)
      coefficients[(column + 1) * scale + row] =
        coefficients[(column + 1) * scale + row]! - sign * matrix[row]! * rightHandSide[column]!;
  }
  return coefficients;
};

export const expandAr = (
  matrix: ArrayLike<number>,
  rightHandSide: ArrayLike<number>,
  scale: number,
): Float64Array => expand(matrix, rightHandSide, scale, 1);

export const expandMa = (
  matrix: ArrayLike<number>,
  rightHandSide: ArrayLike<number>,
  scale: number,
): Float64Array => expand(matrix, rightHandSide, scale, -1);

/**
 * The differencing operator `(1 − B)ᵈ(1 − Bˢ)ᴰ` as `1 − Σ δᵢBⁱ`: returns `δ`,
 * so `yₜ = Δyₜ + Σ δᵢyₜ₋ᵢ`.
 */
export const differencing = (
  dimensions: number,
  seasonalD: number,
  scale: number,
): Float64Array => {
  let poly = [1];
  const times = (position: ReadonlyArray<number>) => {
    const out = Array.from({ length: poly.length + position.length - 1 }, () => 0);
    for (let row = 0; row < poly.length; row++)
      for (let column = 0; column < position.length; column++)
        out[row + column] = out[row + column]! + poly[row]! * position[column]!;
    poly = out;
  };
  for (let row = 0; row < dimensions; row++) times([1, -1]);
  const seasonal = Array.from({ length: scale + 1 }, () => 0);
  seasonal[0] = 1;
  seasonal[scale] = -1;
  for (let row = 0; row < seasonalD; row++) times(seasonal);
  return Float64Array.from(poly.slice(1), (index) => -index);
};

/**
 * R's `partrans`: maps unconstrained values to the coefficients of a
 * stationary AR polynomial, through partial autocorrelations `tanh(x)`
 * and the Durbin–Levinson recursion.
 */
export const stationary = (raw: ArrayLike<number>): Float64Array => {
  const length = raw.length;
  const phi = Float64Array.from(raw, Math.tanh);
  const work = Float64Array.from(phi);
  for (let column = 1; column < length; column++) {
    const phiEntry = phi[column]!;
    for (let inner = 0; inner < column; inner++)
      work[inner] = work[inner]! - phiEntry * phi[column - inner - 1]!;
    for (let inner = 0; inner < column; inner++) phi[inner] = work[inner]!;
  }
  return phi;
};

/** The state-space form: ARMA states (`r`), then differencing states (`d`). */
export interface Model {
  readonly phi: Float64Array;
  readonly theta: Float64Array;
  readonly delta: Float64Array;
  readonly r: number;
  readonly rd: number;
  /** `V = R·Rᵀ` on the ARMA block, `rd × rd`. */
  readonly v: Float64Array;
  /** The filtered state and covariance, updated in place by `likelihood`. */
  a: Float64Array;
  p: Float64Array;
  /** The prior covariance of the state at the first step. */
  readonly pn: Float64Array;
}

const KAPPA = 1e6;

/**
 * The stationary covariance of the ARMA block, solving `P = T·P·Tᵀ + R·Rᵀ`
 * as a linear system in `vec(P)`.
 */
// fallow-ignore-next-line complexity -- the Kronecker system written out, one pass
const stationaryCovariance = (
  phi: Float64Array,
  theta: Float64Array,
  ratio: number,
): Float64Array => {
  const target = new Float64Array(ratio * ratio);
  for (let row = 0; row < ratio; row++) {
    if (row < phi.length) target[row * ratio] = phi[row]!;
    if (row < ratio - 1) target[row * ratio + row + 1] = 1;
  }
  const rr = Float64Array.from({ length: ratio }, (_, row) =>
    row === 0 ? 1 : (theta[row - 1] ?? 0),
  );
  const product = ratio * ratio;
  // (I − T ⊗ T) vec(P) = vec(R·Rᵀ), row-major vec.
  const matrix = new Float64Array(product * product);
  const rightHandSide = new Float64Array(product);
  for (let index = 0; index < ratio; index++)
    for (let column = 0; column < ratio; column++) {
      const row = index * ratio + column;
      rightHandSide[row] = rr[index]! * rr[column]!;
      matrix[row * product + row] = 1;
      for (let inner = 0; inner < ratio; inner++) {
        const tik = target[index * ratio + inner]!;
        if (tik === 0) continue;
        for (let level = 0; level < ratio; level++)
          matrix[row * product + inner * ratio + level] =
            matrix[row * product + inner * ratio + level]! - tik * target[column * ratio + level]!;
      }
    }
  const field = Linalg.lu(matrix, product);
  return Linalg.luSolve(field, rightHandSide, 1, new Float64Array(product));
};

export const model = (phi: Float64Array, theta: Float64Array, delta: Float64Array): Model => {
  const largest = Math.max(phi.length, theta.length + 1);
  const length = delta.length;
  const rd = largest + length;
  const vector = new Float64Array(rd * rd);
  const rr = Float64Array.from({ length: largest }, (_, row) =>
    row === 0 ? 1 : (theta[row - 1] ?? 0),
  );
  for (let row = 0; row < largest; row++)
    for (let column = 0; column < largest; column++)
      vector[row * rd + column] = rr[row]! * rr[column]!;
  const pn = new Float64Array(rd * rd);
  const q0 = stationaryCovariance(phi, theta, largest);
  for (let row = 0; row < largest; row++)
    for (let column = 0; column < largest; column++)
      pn[row * rd + column] = q0[row * largest + column]!;
  for (let row = largest; row < rd; row++) pn[row * rd + row] = KAPPA;
  return {
    phi,
    theta,
    delta,
    r: largest,
    rd,
    v: vector,
    a: new Float64Array(rd),
    p: new Float64Array(rd * rd),
    pn,
  };
};

/** `out = T·a`. */
const transitionState = (match: Model, matrix: Float64Array, out: Float64Array): void => {
  const { delta, phi, r: ratio } = match;
  for (let row = 0; row < ratio; row++)
    out[row] =
      (row < ratio - 1 ? matrix[row + 1]! : 0) + (row < phi.length ? phi[row]! * matrix[0]! : 0);
  if (match.rd > ratio) {
    for (let row = ratio + 1; row < match.rd; row++) out[row] = matrix[row - 1]!;
    let response = matrix[0]!;
    for (let row = 0; row < delta.length; row++) response += delta[row]! * matrix[ratio + row]!;
    out[ratio] = response;
  }
};

/** `out = T·P·Tᵀ + V`, by applying `T` to columns and then rows. */
const transitionCovariance = (
  match: Model,
  probabilities: Float64Array,
  out: Float64Array,
): void => {
  const rd = match.rd;
  const col = new Float64Array(rd);
  const tmp = new Float64Array(rd);
  const tp = new Float64Array(rd * rd);
  for (let column = 0; column < rd; column++) {
    for (let row = 0; row < rd; row++) col[row] = probabilities[row * rd + column]!;
    transitionState(match, col, tmp);
    for (let row = 0; row < rd; row++) tp[row * rd + column] = tmp[row]!;
  }
  for (let row = 0; row < rd; row++) {
    transitionState(match, tp.subarray(row * rd, (row + 1) * rd), tmp);
    for (let column = 0; column < rd; column++)
      out[row * rd + column] = tmp[column]! + match.v[row * rd + column]!;
  }
};

/** `Z·x`: the ARMA state's first entry plus the differencing states. */
const observe = (match: Model, design: ArrayLike<number>): number => {
  let response = design[0]!;
  for (let row = 0; row < match.delta.length; row++)
    response += match.delta[row]! * design[match.r + row]!;
  return response;
};

export interface Likelihood {
  readonly ssq: number;
  readonly sumlog: number;
  readonly nu: number;
  /** Standardised innovations, `NaN` where missing. */
  readonly residuals: Float64Array;
}

/**
 * R's `ARIMA_Like`: filters `y` (σ² = 1 throughout), skipping from the sums
 * the steps whose innovation variance is still diffuse (≥ 10⁴). Leaves the
 * filtered state in `m.a` and `m.p`.
 */
// fallow-ignore-next-line complexity -- one Kalman step with the diffuse test
export const likelihood = (match: Model, responses: ArrayLike<number>): Likelihood => {
  const rd = match.rd;
  const count = responses.length;
  let matrix = new Float64Array(rd);
  let probabilities = new Float64Array(rd * rd);
  const anew = new Float64Array(rd);
  const pnew = new Float64Array(rd * rd);
  const mz = new Float64Array(rd);
  const residuals = new Float64Array(count);
  let ssq = 0;
  let sumlog = 0;
  let nu = 0;
  for (let level = 0; level < count; level++) {
    transitionState(match, matrix, anew);
    if (level > 0) transitionCovariance(match, probabilities, pnew);
    else pnew.set(match.pn);
    const yl = responses[level]!;
    if (Number.isNaN(yl)) {
      residuals[level] = Number.NaN;
      matrix = Float64Array.from(anew);
      probabilities = Float64Array.from(pnew);
      continue;
    }
    const resid = yl - observe(match, anew);
    for (let row = 0; row < rd; row++) {
      let pnewEntry = pnew[row * rd]!;
      for (let inner = 0; inner < match.delta.length; inner++)
        pnewEntry += match.delta[inner]! * pnew[row * rd + match.r + inner]!;
      mz[row] = pnewEntry;
    }
    const gain = observe(match, mz);
    if (gain < 1e4) {
      nu++;
      ssq += (resid * resid) / gain;
      sumlog += Math.log(gain);
    }
    residuals[level] = resid / Math.sqrt(gain);
    for (let row = 0; row < rd; row++) matrix[row] = anew[row]! + (mz[row]! * resid) / gain;
    for (let row = 0; row < rd; row++)
      for (let column = 0; column < rd; column++)
        probabilities[row * rd + column] =
          pnew[row * rd + column]! - (mz[row]! * mz[column]!) / gain;
  }
  match.a = matrix;
  match.p = probabilities;
  return { ssq, sumlog, nu, residuals };
};

export interface Ahead {
  readonly mean: Float64Array;
  readonly variance: Float64Array;
}

/** Point forecasts and their variances (in units of σ²) from the filtered state, as `KalmanForecast`. */
export const forecast = (match: Model, horizon: number): Ahead => {
  const rd = match.rd;
  let matrix = Float64Array.from(match.a);
  let probabilities = Float64Array.from(match.p);
  const mean = new Float64Array(horizon);
  const variance = new Float64Array(horizon);
  const anew = new Float64Array(rd);
  const pnew = new Float64Array(rd * rd);
  const pz = new Float64Array(rd);
  for (let index = 0; index < horizon; index++) {
    transitionState(match, matrix, anew);
    transitionCovariance(match, probabilities, pnew);
    matrix = Float64Array.from(anew);
    probabilities = Float64Array.from(pnew);
    mean[index] = observe(match, matrix);
    for (let row = 0; row < rd; row++) {
      let scale = probabilities[row * rd]!;
      for (let inner = 0; inner < match.delta.length; inner++)
        scale += match.delta[inner]! * probabilities[row * rd + match.r + inner]!;
      pz[row] = scale;
    }
    variance[index] = observe(match, pz);
  }
  return { mean, variance };
};
