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
  a: ArrayLike<number>,
  b: ArrayLike<number>,
  s: number,
  sign: number,
): Float64Array => {
  const c = new Float64Array(a.length + s * b.length);
  for (let i = 0; i < a.length; i++) c[i] = a[i]!;
  for (let j = 0; j < b.length; j++) {
    c[(j + 1) * s - 1] = c[(j + 1) * s - 1]! + b[j]!;
    for (let i = 0; i < a.length; i++)
      c[(j + 1) * s + i] = c[(j + 1) * s + i]! - sign * a[i]! * b[j]!;
  }
  return c;
};

export const expandAr = (a: ArrayLike<number>, b: ArrayLike<number>, s: number): Float64Array =>
  expand(a, b, s, 1);

export const expandMa = (a: ArrayLike<number>, b: ArrayLike<number>, s: number): Float64Array =>
  expand(a, b, s, -1);

/**
 * The differencing operator `(1 − B)ᵈ(1 − Bˢ)ᴰ` as `1 − Σ δᵢBⁱ`: returns `δ`,
 * so `yₜ = Δyₜ + Σ δᵢyₜ₋ᵢ`.
 */
export const differencing = (d: number, seasonalD: number, s: number): Float64Array => {
  let poly = [1];
  const times = (q: ReadonlyArray<number>) => {
    const out = Array.from({ length: poly.length + q.length - 1 }, () => 0);
    for (let i = 0; i < poly.length; i++)
      for (let j = 0; j < q.length; j++) out[i + j] = out[i + j]! + poly[i]! * q[j]!;
    poly = out;
  };
  for (let i = 0; i < d; i++) times([1, -1]);
  const seasonal = Array.from({ length: s + 1 }, () => 0);
  seasonal[0] = 1;
  seasonal[s] = -1;
  for (let i = 0; i < seasonalD; i++) times(seasonal);
  return Float64Array.from(poly.slice(1), (c) => -c);
};

/**
 * R's `partrans`: maps unconstrained values to the coefficients of a
 * stationary AR polynomial, through partial autocorrelations `tanh(x)`
 * and the Durbin–Levinson recursion.
 */
export const stationary = (raw: ArrayLike<number>): Float64Array => {
  const p = raw.length;
  const phi = Float64Array.from(raw, Math.tanh);
  const work = Float64Array.from(phi);
  for (let j = 1; j < p; j++) {
    const a = phi[j]!;
    for (let k = 0; k < j; k++) work[k] = work[k]! - a * phi[j - k - 1]!;
    for (let k = 0; k < j; k++) phi[k] = work[k]!;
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
const stationaryCovariance = (phi: Float64Array, theta: Float64Array, r: number): Float64Array => {
  const t = new Float64Array(r * r);
  for (let i = 0; i < r; i++) {
    if (i < phi.length) t[i * r] = phi[i]!;
    if (i < r - 1) t[i * r + i + 1] = 1;
  }
  const rr = Float64Array.from({ length: r }, (_, i) => (i === 0 ? 1 : (theta[i - 1] ?? 0)));
  const n = r * r;
  // (I − T ⊗ T) vec(P) = vec(R·Rᵀ), row-major vec.
  const a = new Float64Array(n * n);
  const b = new Float64Array(n);
  for (let i = 0; i < r; i++)
    for (let j = 0; j < r; j++) {
      const row = i * r + j;
      b[row] = rr[i]! * rr[j]!;
      a[row * n + row] = 1;
      for (let k = 0; k < r; k++) {
        const tik = t[i * r + k]!;
        if (tik === 0) continue;
        for (let l = 0; l < r; l++)
          a[row * n + k * r + l] = a[row * n + k * r + l]! - tik * t[j * r + l]!;
      }
    }
  const f = Linalg.lu(a, n);
  return Linalg.luSolve(f, b, 1, new Float64Array(n));
};

export const model = (phi: Float64Array, theta: Float64Array, delta: Float64Array): Model => {
  const r = Math.max(phi.length, theta.length + 1);
  const d = delta.length;
  const rd = r + d;
  const v = new Float64Array(rd * rd);
  const rr = Float64Array.from({ length: r }, (_, i) => (i === 0 ? 1 : (theta[i - 1] ?? 0)));
  for (let i = 0; i < r; i++) for (let j = 0; j < r; j++) v[i * rd + j] = rr[i]! * rr[j]!;
  const pn = new Float64Array(rd * rd);
  const q0 = stationaryCovariance(phi, theta, r);
  for (let i = 0; i < r; i++) for (let j = 0; j < r; j++) pn[i * rd + j] = q0[i * r + j]!;
  for (let i = r; i < rd; i++) pn[i * rd + i] = KAPPA;
  return { phi, theta, delta, r, rd, v, a: new Float64Array(rd), p: new Float64Array(rd * rd), pn };
};

/** `out = T·a`. */
const transitionState = (m: Model, a: Float64Array, out: Float64Array): void => {
  const { delta, phi, r } = m;
  for (let i = 0; i < r; i++)
    out[i] = (i < r - 1 ? a[i + 1]! : 0) + (i < phi.length ? phi[i]! * a[0]! : 0);
  if (m.rd > r) {
    for (let i = r + 1; i < m.rd; i++) out[i] = a[i - 1]!;
    let y = a[0]!;
    for (let i = 0; i < delta.length; i++) y += delta[i]! * a[r + i]!;
    out[r] = y;
  }
};

/** `out = T·P·Tᵀ + V`, by applying `T` to columns and then rows. */
const transitionCovariance = (m: Model, p: Float64Array, out: Float64Array): void => {
  const rd = m.rd;
  const col = new Float64Array(rd);
  const tmp = new Float64Array(rd);
  const tp = new Float64Array(rd * rd);
  for (let j = 0; j < rd; j++) {
    for (let i = 0; i < rd; i++) col[i] = p[i * rd + j]!;
    transitionState(m, col, tmp);
    for (let i = 0; i < rd; i++) tp[i * rd + j] = tmp[i]!;
  }
  for (let i = 0; i < rd; i++) {
    transitionState(m, tp.subarray(i * rd, (i + 1) * rd), tmp);
    for (let j = 0; j < rd; j++) out[i * rd + j] = tmp[j]! + m.v[i * rd + j]!;
  }
};

/** `Z·x`: the ARMA state's first entry plus the differencing states. */
const observe = (m: Model, x: ArrayLike<number>): number => {
  let y = x[0]!;
  for (let i = 0; i < m.delta.length; i++) y += m.delta[i]! * x[m.r + i]!;
  return y;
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
export const likelihood = (m: Model, y: ArrayLike<number>): Likelihood => {
  const rd = m.rd;
  const n = y.length;
  let a = new Float64Array(rd);
  let p = new Float64Array(rd * rd);
  const anew = new Float64Array(rd);
  const pnew = new Float64Array(rd * rd);
  const mz = new Float64Array(rd);
  const residuals = new Float64Array(n);
  let ssq = 0;
  let sumlog = 0;
  let nu = 0;
  for (let l = 0; l < n; l++) {
    transitionState(m, a, anew);
    if (l > 0) transitionCovariance(m, p, pnew);
    else pnew.set(m.pn);
    const yl = y[l]!;
    if (Number.isNaN(yl)) {
      residuals[l] = Number.NaN;
      a = Float64Array.from(anew);
      p = Float64Array.from(pnew);
      continue;
    }
    const resid = yl - observe(m, anew);
    for (let i = 0; i < rd; i++) {
      let s = pnew[i * rd]!;
      for (let k = 0; k < m.delta.length; k++) s += m.delta[k]! * pnew[i * rd + m.r + k]!;
      mz[i] = s;
    }
    const gain = observe(m, mz);
    if (gain < 1e4) {
      nu++;
      ssq += (resid * resid) / gain;
      sumlog += Math.log(gain);
    }
    residuals[l] = resid / Math.sqrt(gain);
    for (let i = 0; i < rd; i++) a[i] = anew[i]! + (mz[i]! * resid) / gain;
    for (let i = 0; i < rd; i++)
      for (let j = 0; j < rd; j++) p[i * rd + j] = pnew[i * rd + j]! - (mz[i]! * mz[j]!) / gain;
  }
  m.a = a;
  m.p = p;
  return { ssq, sumlog, nu, residuals };
};

export interface Ahead {
  readonly mean: Float64Array;
  readonly variance: Float64Array;
}

/** Point forecasts and their variances (in units of σ²) from the filtered state, as `KalmanForecast`. */
export const forecast = (m: Model, horizon: number): Ahead => {
  const rd = m.rd;
  let a = Float64Array.from(m.a);
  let p = Float64Array.from(m.p);
  const mean = new Float64Array(horizon);
  const variance = new Float64Array(horizon);
  const anew = new Float64Array(rd);
  const pnew = new Float64Array(rd * rd);
  const pz = new Float64Array(rd);
  for (let h = 0; h < horizon; h++) {
    transitionState(m, a, anew);
    transitionCovariance(m, p, pnew);
    a = Float64Array.from(anew);
    p = Float64Array.from(pnew);
    mean[h] = observe(m, a);
    for (let i = 0; i < rd; i++) {
      let s = p[i * rd]!;
      for (let k = 0; k < m.delta.length; k++) s += m.delta[k]! * p[i * rd + m.r + k]!;
      pz[i] = s;
    }
    variance[h] = observe(m, pz);
  }
  return { mean, variance };
};
