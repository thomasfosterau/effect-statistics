/**
 * Variational kernels: stochastic-gradient ADVI with Adam and iterate
 * averaging, and Pathfinder's normal approximations along an L-BFGS path
 * (Zhang, Carpenter, Gelman and Vehtari, 2022), following Stan's
 * implementation.
 *
 * @internal
 */

import * as Option from "effect/Option";
import * as Linalg from "./linalg.ts";
import * as Optimise from "./optimise.ts";
import { standardNormal, type Uniform as Source } from "./sampling.ts";

/** A log density that writes its gradient into `g`. */
export type Target = (x: Float64Array, g: Float64Array) => number;

const LN_2PI = Math.log(2 * Math.PI);

/** A normal `N(mean, L·Lᵀ)`, with `L` lower triangular, row-major. */
export interface Normal {
  readonly mean: Float64Array;
  readonly factor: Float64Array;
}

/** `out = mean + L·z` for a standard normal `z`; returns `log q(out)`. */
export const drawNormal = (
  q: Normal,
  source: Source,
  z: Float64Array,
  out: Float64Array,
): number => {
  const d = q.mean.length;
  let squares = 0;
  for (let i = 0; i < d; i++) {
    z[i] = standardNormal(source);
    squares += z[i]! * z[i]!;
  }
  let logDet = 0;
  for (let i = 0; i < d; i++) {
    let v = q.mean[i]!;
    for (let k = 0; k <= i; k++) v += q.factor[i * d + k]! * z[k]!;
    out[i] = v;
    logDet += Math.log(Math.abs(q.factor[i * d + i]!));
  }
  return -logDet - 0.5 * (squares + d * LN_2PI);
};

/** The evidence lower bound `E_q[log p − log q]`, from `draws` draws. */
export const elbo = (target: Target, q: Normal, draws: number, source: Source): number => {
  const d = q.mean.length;
  const z = new Float64Array(d);
  const x = new Float64Array(d);
  const g = new Float64Array(d);
  let total = 0;
  for (let s = 0; s < draws; s++) {
    const logQ = drawNormal(q, source, z, x);
    const lp = target(x, g);
    total += Number.isNaN(lp) ? Number.NEGATIVE_INFINITY : lp - logQ;
  }
  return total / draws;
};

export interface AdviSettings {
  readonly fullRank: boolean;
  readonly iterations: number;
  readonly samples: number;
  readonly learningRate: number;
}

/**
 * Maximises the ELBO over `N(μ, L·Lᵀ)` (diagonal `L` for mean-field) by
 * Adam on reparameterisation gradients (Kucukelbir et al., 2017), with
 * `L`'s diagonal on the log scale. Returns the average of the second half's
 * iterates, which cancels most of the gradient noise.
 */
// fallow-ignore-next-line complexity -- one stochastic-gradient step over both families
export const advi = (
  target: Target,
  start: Float64Array,
  settings: AdviSettings,
  source: Source,
): Normal => {
  const d = start.length;
  const full = settings.fullRank;
  // Parameters: μ (d), then L's log-diagonal (d), then its strict lower triangle row by row.
  const size = full ? 2 * d + (d * (d - 1)) / 2 : 2 * d;
  const theta = new Float64Array(size);
  theta.set(start);
  const grad = new Float64Array(size);
  const m = new Float64Array(size);
  const v = new Float64Array(size);
  const average = new Float64Array(size);
  const z = new Float64Array(d);
  const x = new Float64Array(d);
  const g = new Float64Array(d);
  const half = Math.floor(settings.iterations / 2);
  const beta1 = 0.9;
  const beta2 = 0.999;
  for (let t = 1; t <= settings.iterations; t++) {
    grad.fill(0);
    let used = 0;
    for (let s = 0; s < settings.samples; s++) {
      for (let i = 0; i < d; i++) z[i] = standardNormal(source);
      let at = 2 * d;
      for (let i = 0; i < d; i++) {
        let xi = theta[i]! + Math.exp(theta[d + i]!) * z[i]!;
        if (full) for (let k = 0; k < i; k++) xi += theta[at++]! * z[k]!;
        x[i] = xi;
      }
      const lp = target(x, g);
      if (!Number.isFinite(lp)) continue;
      used++;
      at = 2 * d;
      for (let i = 0; i < d; i++) {
        grad[i] = grad[i]! + g[i]!;
        grad[d + i] = grad[d + i]! + g[i]! * z[i]! * Math.exp(theta[d + i]!);
        if (full)
          for (let k = 0; k < i; k++) {
            grad[at] = grad[at]! + g[i]! * z[k]!;
            at++;
          }
      }
    }
    if (used === 0) continue;
    const c1 = 1 - beta1 ** t;
    const c2 = 1 - beta2 ** t;
    for (let j = 0; j < size; j++) {
      // The entropy's gradient is 1 for each log-diagonal entry.
      const gj = grad[j]! / used + (j >= d && j < 2 * d ? 1 : 0);
      m[j] = beta1 * m[j]! + (1 - beta1) * gj;
      v[j] = beta2 * v[j]! + (1 - beta2) * gj * gj;
      theta[j] =
        theta[j]! + (settings.learningRate * (m[j]! / c1)) / (Math.sqrt(v[j]! / c2) + 1e-8);
    }
    if (t > half)
      for (let j = 0; j < size; j++)
        average[j] = average[j]! + (theta[j]! - average[j]!) / (t - half);
  }
  const factor = new Float64Array(d * d);
  let at = 2 * d;
  for (let i = 0; i < d; i++) {
    factor[i * d + i] = Math.exp(average[d + i]!);
    if (full) for (let k = 0; k < i; k++) factor[i * d + k] = average[at++]!;
  }
  return { mean: average.slice(0, d), factor };
};

/** One Pathfinder approximation: the normal, its ELBO and the L-BFGS iterate it was built at. */
export interface PathPoint extends Normal {
  readonly elbo: number;
  readonly iteration: number;
}

export interface PathfinderSettings {
  readonly history: number;
  readonly elboDraws: number;
  readonly maxIterations: number;
  readonly gradientTolerance: number;
  readonly valueTolerance: number;
}

/** A curvature pair is usable when `sᵀy > 0` and `|y|²/sᵀy` is not absurd (Stan's `check_curve`). */
const usable = (s: Float64Array, y: Float64Array): boolean => {
  const sy = Optimise.dot(s, y);
  return sy > 0 && Math.abs(Optimise.dot(y, y) / sy) <= 1e12;
};

/** Gilbert and Lemaréchal's diagonal update of the inverse Hessian's diagonal `α`. */
const updateDiagonal = (alpha: Float64Array, s: Float64Array, y: Float64Array): void => {
  const d = alpha.length;
  let yAy = 0;
  let sAs = 0;
  for (let i = 0; i < d; i++) {
    yAy += y[i]! * alpha[i]! * y[i]!;
    sAs += (s[i]! * s[i]!) / alpha[i]!;
  }
  const sy = Optimise.dot(s, y);
  for (let i = 0; i < d; i++)
    alpha[i] = sy / (yAy / alpha[i]! + y[i]! * y[i]! - (yAy / sAs) * (s[i]! / alpha[i]!) ** 2);
};

/**
 * The dense L-BFGS inverse Hessian `H = diag(α) + βγβᵀ` from the last pairs
 * (Byrd, Nocedal and Schnabel's compact form), as Stan's
 * `taylor_approximation_dense` writes it.
 */
// fallow-ignore-next-line complexity -- the compact representation's matrix products
const inverseHessian = (
  alpha: Float64Array,
  ss: ReadonlyArray<Float64Array>,
  ys: ReadonlyArray<Float64Array>,
): Float64Array => {
  const d = alpha.length;
  const j = ss.length;
  // N = −R⁻¹Sᵀ, J × d, with R upper triangular, R[a][b] = s_aᵀ y_b for a ≤ b.
  const r = new Float64Array(j * j);
  for (let a = 0; a < j; a++)
    for (let b = a; b < j; b++) r[a * j + b] = Optimise.dot(ss[a]!, ys[b]!);
  const n = new Float64Array(j * d);
  for (let c = 0; c < d; c++)
    for (let a = j - 1; a >= 0; a--) {
      let v = ss[a]![c]!;
      for (let b = a + 1; b < j; b++) v -= r[a * j + b]! * n[b * d + c]!;
      n[a * d + c] = v / r[a * j + a]!;
    }
  for (let k = 0; k < n.length; k++) n[k] = -n[k]!;
  // YA = Yᵀ·diag(α) (J × d), and YAY = Yᵀ·diag(α)·Y + diag(D) (J × J).
  const ya = new Float64Array(j * d);
  for (let a = 0; a < j; a++) for (let c = 0; c < d; c++) ya[a * d + c] = ys[a]![c]! * alpha[c]!;
  const yay = new Float64Array(j * j);
  for (let a = 0; a < j; a++)
    for (let b = 0; b < j; b++) {
      let v = 0;
      for (let c = 0; c < d; c++) v += ya[a * d + c]! * ys[b]![c]!;
      yay[a * j + b] = v + (a === b ? r[a * j + a]! : 0);
    }
  // W = YA + YAY·N (J × d); H = diag(α) + YAᵀN + NᵀW.
  const w = new Float64Array(j * d);
  for (let a = 0; a < j; a++)
    for (let c = 0; c < d; c++) {
      let v = ya[a * d + c]!;
      for (let b = 0; b < j; b++) v += yay[a * j + b]! * n[b * d + c]!;
      w[a * d + c] = v;
    }
  const h = new Float64Array(d * d);
  for (let p = 0; p < d; p++)
    for (let q = 0; q < d; q++) {
      let v = p === q ? alpha[p]! : 0;
      for (let a = 0; a < j; a++)
        v += ya[a * d + p]! * n[a * d + q]! + n[a * d + p]! * w[a * d + q]!;
      h[p * d + q] = v;
    }
  return h;
};

/**
 * Runs L-BFGS on `−log p` from `start`, and at each iterate forms the normal
 * centred on a Newton step with the L-BFGS inverse Hessian, estimating its
 * ELBO. Returns every approximation formed, in order.
 */
export const pathfinder = (
  target: Target,
  start: Float64Array,
  settings: PathfinderSettings,
  source: Source,
): ReadonlyArray<PathPoint> => {
  const d = start.length;
  const xs: Array<Float64Array> = [];
  const gs: Array<Float64Array> = [];
  const negative: Optimise.Objective = (x, g) => {
    const lp = target(x, g);
    for (let i = 0; i < d; i++) g[i] = -g[i]!;
    return -lp;
  };
  Optimise.lbfgs(
    negative,
    start,
    {
      gradientTolerance: settings.gradientTolerance,
      valueTolerance: settings.valueTolerance,
      maxIterations: settings.maxIterations,
    },
    settings.history,
    (x, g) => {
      xs.push(Float64Array.from(x));
      gs.push(Float64Array.from(g));
    },
  );
  const alpha = new Float64Array(d).fill(1);
  const ss: Array<Float64Array> = [];
  const ys: Array<Float64Array> = [];
  const points: Array<PathPoint> = [];
  for (let l = 1; l < xs.length; l++) {
    const x = xs[l]!;
    const g = gs[l]!;
    const s = Float64Array.from(x, (xi, i) => xi - xs[l - 1]![i]!);
    const y = Float64Array.from(g, (gi, i) => gi - gs[l - 1]![i]!);
    if (!usable(s, y)) continue;
    updateDiagonal(alpha, s, y);
    ss.push(s);
    ys.push(y);
    if (ss.length > settings.history) {
      ss.shift();
      ys.shift();
    }
    const h = inverseHessian(alpha, ss, ys);
    const factor = Linalg.cholesky(h, d);
    if (Option.isNone(factor)) continue;
    const mean = new Float64Array(d);
    for (let p = 0; p < d; p++) {
      let v = x[p]!;
      for (let q = 0; q < d; q++) v -= h[p * d + q]! * g[q]!;
      mean[p] = v;
    }
    const q = { mean, factor: factor.value };
    points.push({ ...q, elbo: elbo(target, q, settings.elboDraws, source), iteration: l });
  }
  return points;
};
