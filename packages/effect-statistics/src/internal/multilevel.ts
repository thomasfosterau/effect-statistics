/**
 * The Laplace approximation to a generalised linear mixed model's
 * likelihood, as lme4's `glmer` computes it: random effects `b = Λ(θ)·u` with
 * spherical `u ~ N(0, I)`, the conditional mode of `u` by penalised IRLS,
 * and the deviance `−2·log p(y | û) + |û|² + log|L|²`.
 *
 * @internal
 */

import * as Option from "effect/Option";
import * as Glm from "./glm.ts";
import * as Linalg from "./linalg.ts";

/** A grouping factor: each observation's level, and the columns of `Z` that vary by level. */
export interface Factor {
  /** The level of each observation, from 0; a negative level has no effect. */
  readonly index: Int32Array;
  readonly levels: number;
  /** Random-effect terms per level (1 for an intercept alone). */
  readonly r: number;
  /** `n × r`, row-major: each observation's values of the terms. */
  readonly z: Float64Array;
  /** Where the factor's effects start in `u`. */
  readonly start: number;
  /** Where its parameters start in `θ`. */
  readonly thetaStart: number;
}

/** A mixed model's data. */
export interface Model {
  readonly problem: Glm.Problem;
  readonly family: "binomial" | "poisson";
  readonly priorWeights: Float64Array;
  readonly trials: Float64Array;
  readonly factors: ReadonlyArray<Factor>;
  /** Total random effects. */
  readonly q: number;
  /** Total covariance parameters. */
  readonly thetaLength: number;
}

/** The lower-triangular `Λ` (`r × r`, row-major) from `θ`'s entries, column by column as lme4 orders them. */
export const lambda = (theta: Float64Array, factor: Factor): Float64Array => {
  const { r } = factor;
  const l = new Float64Array(r * r);
  let k = factor.thetaStart;
  for (let j = 0; j < r; j++) for (let i = j; i < r; i++) l[i * r + j] = theta[k++]!;
  return l;
};

/** `θ` at lme4's start: identity `Λ`. */
export const initialTheta = (factors: ReadonlyArray<Factor>, length: number): Float64Array => {
  const theta = new Float64Array(length);
  for (const f of factors) {
    let k = f.thetaStart;
    for (let j = 0; j < f.r; j++) {
      for (let i = j; i < f.r; i++) theta[k++] = i === j ? 1 : 0;
    }
  }
  return theta;
};

/** Each observation's row of `Z·Λ`, factor by factor: `n × Σr`. */
const zLambda = (model: Model, theta: Float64Array): Float64Array => {
  const { n } = model.problem;
  const width = model.factors.reduce((s, f) => s + f.r, 0);
  const v = new Float64Array(n * width);
  let col = 0;
  for (const f of model.factors) {
    const l = lambda(theta, f);
    for (let i = 0; i < n; i++) {
      for (let a = 0; a < f.r; a++) {
        let s = 0;
        for (let b = a; b < f.r; b++) s += f.z[i * f.r + b]! * l[b * f.r + a]!;
        v[i * width + col + a] = s;
      }
    }
    col += f.r;
  }
  return v;
};

/** The positions in `u` that observation `i` touches, written into `at`. */
const positions = (model: Model, i: number, at: Int32Array): void => {
  let col = 0;
  for (const f of model.factors) {
    const level = f.index[i]!;
    for (let a = 0; a < f.r; a++) at[col + a] = level >= 0 ? f.start + level * f.r + a : -1;
    col += f.r;
  }
};

/** A conditional mode and the Laplace deviance there. */
export interface Mode {
  readonly u: Float64Array;
  readonly eta: Float64Array;
  readonly mu: Float64Array;
  /** `−2·log p(y | û) + |û|² + log|L|²`. */
  readonly deviance: number;
  readonly converged: boolean;
}

/** The fixed part of the linear predictor, `X·β + offset`. */
const fixedPart = (model: Model, beta: Float64Array): Float64Array => {
  const { n, offset, p, x } = model.problem;
  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let s = offset[i]!;
    for (let j = 0; j < p; j++) s += x[i * p + j]! * beta[j]!;
    out[i] = s;
  }
  return out;
};

interface Workspace {
  readonly v: Float64Array;
  readonly width: number;
  readonly at: Int32Array;
}

const predictInto = (
  model: Model,
  ws: Workspace,
  fixed: Float64Array,
  u: Float64Array,
  eta: Float64Array,
  mu: Float64Array,
) => {
  const { n } = model.problem;
  for (let i = 0; i < n; i++) {
    positions(model, i, ws.at);
    let s = fixed[i]!;
    for (let a = 0; a < ws.width; a++) {
      const k = ws.at[a]!;
      if (k >= 0) s += ws.v[i * ws.width + a]! * u[k]!;
    }
    eta[i] = s;
    mu[i] = model.problem.link.inverse(s);
  }
};

const minusTwoLogLikelihood = (model: Model, mu: Float64Array): number =>
  -2 * Glm.logLikelihood(model.family, model.problem, mu, 0, model.priorWeights, model.trials);

const sumSquares = (u: Float64Array): number => {
  let s = 0;
  for (let i = 0; i < u.length; i++) s += u[i]! * u[i]!;
  return s;
};

/** The penalised Hessian and the score. */
interface Curvature {
  readonly h: Float64Array;
  readonly score: Float64Array;
}

/** `I + VᵀWV` and the score `Vᵀ·r` at the current `η`, `μ`. */
const curvature = (
  model: Model,
  ws: Workspace,
  eta: Float64Array,
  mu: Float64Array,
  q: number,
): Curvature => {
  const { n, weights, y } = model.problem;
  const { link } = model.problem;
  const variance = model.problem.family.variance;
  const h = new Float64Array(q * q);
  const score = new Float64Array(q);
  for (let k = 0; k < q; k++) h[k * q + k] = 1;
  for (let i = 0; i < n; i++) {
    const d = link.derivative(eta[i]!);
    const vi = variance(mu[i]!);
    const w = (weights[i]! * d * d) / vi;
    const r = (weights[i]! * (y[i]! - mu[i]!) * d) / vi;
    positions(model, i, ws.at);
    for (let a = 0; a < ws.width; a++) {
      const ka = ws.at[a]!;
      if (ka < 0) continue;
      const va = ws.v[i * ws.width + a]!;
      score[ka]! += r * va;
      for (let b = 0; b < ws.width; b++) {
        const kb = ws.at[b]!;
        if (kb >= 0) h[ka * q + kb]! += w * va * ws.v[i * ws.width + b]!;
      }
    }
  }
  return { h, score };
};

const logDeterminant = (l: Float64Array, q: number): number => {
  let s = 0;
  for (let k = 0; k < q; k++) s += 2 * Math.log(l[k * q + k]!);
  return s;
};

/**
 * The conditional mode of `u` for fixed `θ`, `β` by penalised IRLS with
 * step halving, from `start`.
 */
// fallow-ignore-next-line complexity -- lme4's PIRLS with step halving, kept as one loop
export const conditionalMode = (
  model: Model,
  theta: Float64Array,
  beta: Float64Array,
  start: Float64Array,
  tolerance: number,
): Mode => {
  const { n } = model.problem;
  const q = model.q;
  const v = zLambda(model, theta);
  const width = model.factors.reduce((s, f) => s + f.r, 0);
  const ws: Workspace = { v, width, at: new Int32Array(width) };
  const fixed = fixedPart(model, beta);
  let u = Float64Array.from(start);
  const eta = new Float64Array(n);
  const mu = new Float64Array(n);
  predictInto(model, ws, fixed, u, eta, mu);
  let objective = minusTwoLogLikelihood(model, mu) + sumSquares(u);
  let converged = false;
  for (let it = 0; it < 100 && !converged; it++) {
    const { h, score } = curvature(model, ws, eta, mu, q);
    const factor = Linalg.cholesky(h, q);
    if (Option.isNone(factor)) break;
    const gradient = Float64Array.from(score, (s, k) => s - u[k]!);
    const delta = Linalg.backSubstituteTransposed(
      factor.value,
      q,
      Linalg.forwardSubstitute(factor.value, q, gradient),
    );
    let accepted = false;
    for (let halving = 0; halving < 40; halving++) {
      const scale = 2 ** -halving;
      const trial = Float64Array.from(u, (x, k) => x + scale * delta[k]!);
      predictInto(model, ws, fixed, trial, eta, mu);
      const next = minusTwoLogLikelihood(model, mu) + sumSquares(trial);
      if (Number.isFinite(next) && next <= objective + 1e-12 * Math.abs(objective)) {
        converged = Math.abs(objective - next) < tolerance * (Math.abs(next) + 0.1);
        objective = next;
        u = trial;
        accepted = true;
        break;
      }
    }
    if (!accepted) {
      predictInto(model, ws, fixed, u, eta, mu);
      converged = true;
    }
  }
  const { h } = curvature(model, ws, eta, mu, q);
  const factor = Linalg.cholesky(h, q);
  const logDet = Option.isSome(factor) ? logDeterminant(factor.value, q) : Number.NaN;
  return { u, eta, mu, deviance: objective + logDet, converged };
};

/** The precision of `(β, u)` at a mode: `[[XᵀWX, XᵀWV], [VᵀWX, VᵀWV + I]]`. */
export const jointPrecision = (model: Model, theta: Float64Array, mode: Mode): Float64Array => {
  const { n, p, weights, x } = model.problem;
  const q = model.q;
  const m = p + q;
  const v = zLambda(model, theta);
  const width = model.factors.reduce((s, f) => s + f.r, 0);
  const at = new Int32Array(width);
  const out = new Float64Array(m * m);
  for (let k = 0; k < q; k++) out[(p + k) * m + p + k] = 1;
  const row = new Float64Array(m);
  const cols = new Int32Array(p + width);
  for (let i = 0; i < n; i++) {
    const d = model.problem.link.derivative(mode.eta[i]!);
    const w = (weights[i]! * d * d) / model.problem.family.variance(mode.mu[i]!);
    positions(model, i, at);
    let count = 0;
    for (let j = 0; j < p; j++) {
      cols[count] = j;
      row[count++] = x[i * p + j]!;
    }
    for (let a = 0; a < width; a++) {
      if (at[a]! < 0) continue;
      cols[count] = p + at[a]!;
      row[count++] = v[i * width + a]!;
    }
    for (let a = 0; a < count; a++) {
      for (let b = 0; b < count; b++) out[cols[a]! * m + cols[b]!]! += w * row[a]! * row[b]!;
    }
  }
  return out;
};

/** `b = Λ·u`, factor by factor. */
export const effects = (model: Model, theta: Float64Array, u: Float64Array): Float64Array => {
  const b = new Float64Array(model.q);
  for (const f of model.factors) {
    const l = lambda(theta, f);
    for (let level = 0; level < f.levels; level++) {
      const base = f.start + level * f.r;
      for (let i = 0; i < f.r; i++) {
        let s = 0;
        for (let j = 0; j <= i; j++) s += l[i * f.r + j]! * u[base + j]!;
        b[base + i] = s;
      }
    }
  }
  return b;
};
