/**
 * Kalman filter and smoother kernels with univariate treatment of the
 * observations (Durbin and Koopman, ch. 6.4): each observation updates the
 * state on its own, so several or none at a step cost nothing extra and no
 * matrix is inverted.
 */

export interface Model {
  readonly m: number;
  /** T, row-major m × m. */
  readonly transition: Float64Array;
  readonly intercept: Float64Array;
  /** Q, row-major m × m. */
  readonly covariance: Float64Array;
  readonly initialMean: Float64Array;
  readonly initialCovariance: Float64Array;
}

/** Observations sorted by step. */
export interface Observations {
  readonly count: number;
  readonly step: Int32Array;
  /** Row-major count × m. */
  readonly loading: Float64Array;
  readonly value: Float64Array;
  readonly variance: Float64Array;
  readonly offset: Float64Array;
}

export interface Filtered {
  readonly steps: number;
  readonly m: number;
  /** Before each step's observations: steps + 1 states, the last a forecast. */
  readonly predictedMean: Float64Array;
  readonly predictedCovariance: Float64Array;
  readonly filteredMean: Float64Array;
  readonly filteredCovariance: Float64Array;
  readonly logLikelihood: number;
  /** Per observation: innovation, its variance (0 when skipped) and gain. */
  readonly innovation: Float64Array;
  readonly innovationVariance: Float64Array;
  readonly gain: Float64Array;
}

const LOG_2PI = Math.log(2 * Math.PI);

/** out = T x + c */
const propagateMean = (model: Model, x: Float64Array, out: Float64Array): void => {
  const { intercept, m, transition } = model;
  for (let i = 0; i < m; i++) {
    let s = intercept[i]!;
    for (let j = 0; j < m; j++) s += transition[i * m + j]! * x[j]!;
    out[i] = s;
  }
};

/** out = T P T' + Q */
const propagateCovariance = (
  model: Model,
  p: Float64Array,
  scratch: Float64Array,
  out: Float64Array,
): void => {
  const { covariance, m, transition } = model;
  for (let i = 0; i < m; i++) {
    for (let j = 0; j < m; j++) {
      let s = 0;
      for (let k = 0; k < m; k++) s += transition[i * m + k]! * p[k * m + j]!;
      scratch[i * m + j] = s;
    }
  }
  for (let i = 0; i < m; i++) {
    for (let j = 0; j < m; j++) {
      let s = covariance[i * m + j]!;
      for (let k = 0; k < m; k++) s += scratch[i * m + k]! * transition[j * m + k]!;
      out[i * m + j] = s;
    }
  }
};

/** One observation's update of (a, P) in place; returns its log-likelihood term. */
// fallow-ignore-next-line complexity -- the univariate update, step for step as Durbin and Koopman write it
const update = (
  m: number,
  obs: Observations,
  o: number,
  a: Float64Array,
  p: Float64Array,
  out: { innovation: Float64Array; innovationVariance: Float64Array; gain: Float64Array },
): number => {
  const y = obs.value[o]!;
  const h = obs.variance[o]!;
  const z = obs.loading.subarray(o * m, (o + 1) * m);
  const k = out.gain.subarray(o * m, (o + 1) * m);
  for (let i = 0; i < m; i++) {
    let s = 0;
    for (let j = 0; j < m; j++) s += p[i * m + j]! * z[j]!;
    k[i] = s;
  }
  let f = h;
  let v = y - obs.offset[o]!;
  for (let i = 0; i < m; i++) {
    f += z[i]! * k[i]!;
    v -= z[i]! * a[i]!;
  }
  if (Number.isNaN(y) || !(f > 0)) {
    k.fill(0);
    out.innovationVariance[o] = 0;
    return 0;
  }
  out.innovation[o] = v;
  out.innovationVariance[o] = f;
  for (let i = 0; i < m; i++) a[i] = a[i]! + (k[i]! * v) / f;
  for (let i = 0; i < m; i++) {
    for (let j = 0; j < m; j++) p[i * m + j] = p[i * m + j]! - (k[i]! * k[j]!) / f;
  }
  for (let i = 0; i < m; i++) k[i] = k[i]! / f;
  return -0.5 * (LOG_2PI + Math.log(f) + (v * v) / f);
};

export const filter = (model: Model, steps: number, obs: Observations): Filtered => {
  const { m } = model;
  const mm = m * m;
  const predictedMean = new Float64Array((steps + 1) * m);
  const predictedCovariance = new Float64Array((steps + 1) * mm);
  const filteredMean = new Float64Array(steps * m);
  const filteredCovariance = new Float64Array(steps * mm);
  const sink = {
    innovation: new Float64Array(obs.count),
    innovationVariance: new Float64Array(obs.count),
    gain: new Float64Array(obs.count * m),
  };
  const scratch = new Float64Array(mm);
  predictedMean.set(model.initialMean);
  predictedCovariance.set(model.initialCovariance);
  let logLikelihood = 0;
  let o = 0;
  for (let t = 0; t < steps; t++) {
    const a = filteredMean.subarray(t * m, (t + 1) * m);
    const p = filteredCovariance.subarray(t * mm, (t + 1) * mm);
    a.set(predictedMean.subarray(t * m, (t + 1) * m));
    p.set(predictedCovariance.subarray(t * mm, (t + 1) * mm));
    for (; o < obs.count && obs.step[o] === t; o++) logLikelihood += update(m, obs, o, a, p, sink);
    propagateMean(model, a, predictedMean.subarray((t + 1) * m, (t + 2) * m));
    propagateCovariance(
      model,
      p,
      scratch,
      predictedCovariance.subarray((t + 1) * mm, (t + 2) * mm),
    );
  }
  return {
    steps,
    m,
    predictedMean,
    predictedCovariance,
    filteredMean,
    filteredCovariance,
    logLikelihood,
    ...sink,
  };
};

export interface Smoothed {
  readonly mean: Float64Array;
  readonly covariance: Float64Array;
}

/** r ← z v / F + L' r and N ← z z' / F + L' N L, with L = I − k z' (k = P z / F). */
// fallow-ignore-next-line complexity -- the univariate backward step, as Durbin and Koopman write it
const backward = (
  m: number,
  z: Float64Array,
  k: Float64Array,
  v: number,
  f: number,
  r: Float64Array,
  n: Float64Array,
  scratch: Float64Array,
): void => {
  // L' r = r − z (k · r)
  let kr = 0;
  for (let i = 0; i < m; i++) kr += k[i]! * r[i]!;
  for (let i = 0; i < m; i++) r[i] = r[i]! + z[i]! * (v / f - kr);
  // N L = N − (N k) z'; L' (N L) = N L − z (k' N L)
  const nk = scratch.subarray(0, m);
  for (let i = 0; i < m; i++) {
    let s = 0;
    for (let j = 0; j < m; j++) s += n[i * m + j]! * k[j]!;
    nk[i] = s;
  }
  for (let i = 0; i < m; i++) {
    for (let j = 0; j < m; j++) n[i * m + j] = n[i * m + j]! - nk[i]! * z[j]!;
  }
  const knl = scratch.subarray(m, 2 * m);
  for (let j = 0; j < m; j++) {
    let s = 0;
    for (let i = 0; i < m; i++) s += k[i]! * n[i * m + j]!;
    knl[j] = s;
  }
  for (let i = 0; i < m; i++) {
    for (let j = 0; j < m; j++) {
      n[i * m + j] = n[i * m + j]! - z[i]! * knl[j]! + (z[i]! * z[j]!) / f;
    }
  }
};

/** r ← T' r, N ← T' N T */
const backThroughTransition = (
  model: Model,
  r: Float64Array,
  n: Float64Array,
  scratch: Float64Array,
): void => {
  const { m, transition } = model;
  const rr = scratch.subarray(0, m);
  for (let j = 0; j < m; j++) {
    let s = 0;
    for (let i = 0; i < m; i++) s += transition[i * m + j]! * r[i]!;
    rr[j] = s;
  }
  r.set(rr);
  const nt = scratch.subarray(m, m + m * m);
  for (let i = 0; i < m; i++) {
    for (let j = 0; j < m; j++) {
      let s = 0;
      for (let k = 0; k < m; k++) s += n[i * m + k]! * transition[k * m + j]!;
      nt[i * m + j] = s;
    }
  }
  for (let i = 0; i < m; i++) {
    for (let j = 0; j < m; j++) {
      let s = 0;
      for (let k = 0; k < m; k++) s += transition[k * m + i]! * nt[k * m + j]!;
      n[i * m + j] = s;
    }
  }
};

/** α̂ = a + P r and V = P − P N P, from the predicted state at step t. */
const combine = (f: Filtered, t: number, r: Float64Array, n: Float64Array, out: Smoothed): void => {
  const { m } = f;
  const mm = m * m;
  const a = f.predictedMean.subarray(t * m, (t + 1) * m);
  const p = f.predictedCovariance.subarray(t * mm, (t + 1) * mm);
  const pn = new Float64Array(mm);
  for (let i = 0; i < m; i++) {
    let s = a[i]!;
    for (let j = 0; j < m; j++) {
      s += p[i * m + j]! * r[j]!;
      let q = 0;
      for (let k = 0; k < m; k++) q += p[i * m + k]! * n[k * m + j]!;
      pn[i * m + j] = q;
    }
    out.mean[t * m + i] = s;
  }
  for (let i = 0; i < m; i++) {
    for (let j = 0; j < m; j++) {
      let s = p[i * m + j]!;
      for (let k = 0; k < m; k++) s -= pn[i * m + k]! * p[k * m + j]!;
      out.covariance[t * mm + i * m + j] = s;
    }
  }
};

export const smooth = (model: Model, obs: Observations, f: Filtered): Smoothed => {
  const { m, steps } = f;
  const out = { mean: new Float64Array(steps * m), covariance: new Float64Array(steps * m * m) };
  const r = new Float64Array(m);
  const n = new Float64Array(m * m);
  const scratch = new Float64Array(m + m * m);
  let o = obs.count - 1;
  for (let t = steps - 1; t >= 0; t--) {
    if (t < steps - 1) backThroughTransition(model, r, n, scratch);
    for (; o >= 0 && obs.step[o] === t; o--) {
      const fo = f.innovationVariance[o]!;
      if (fo > 0) {
        backward(
          m,
          obs.loading.subarray(o * m, (o + 1) * m),
          f.gain.subarray(o * m, (o + 1) * m),
          f.innovation[o]!,
          fo,
          r,
          n,
          scratch,
        );
      }
    }
    combine(f, t, r, n, out);
  }
  return out;
};
