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
  const { r: rank } = factor;
  const lower = new Float64Array(rank * rank);
  let thetaStart = factor.thetaStart;
  for (let column = 0; column < rank; column++)
    for (let row = column; row < rank; row++) lower[row * rank + column] = theta[thetaStart++]!;
  return lower;
};

/** `θ` at lme4's start: identity `Λ`. */
export const initialTheta = (factors: ReadonlyArray<Factor>, length: number): Float64Array => {
  const theta = new Float64Array(length);
  for (const factor of factors) {
    let thetaStart = factor.thetaStart;
    for (let column = 0; column < factor.r; column++) {
      for (let row = column; row < factor.r; row++) theta[thetaStart++] = row === column ? 1 : 0;
    }
  }
  return theta;
};

/** Each observation's row of `Z·Λ`, factor by factor: `n × Σr`. */
export const zLambda = (
  factors: ReadonlyArray<Factor>,
  count: number,
  theta: Float64Array,
): Float64Array => {
  const width = factors.reduce((total, factor) => total + factor.r, 0);
  const vectors = new Float64Array(count * width);
  let col = 0;
  for (const factor of factors) {
    const lambdaResult = lambda(theta, factor);
    for (let row = 0; row < count; row++) {
      for (let index = 0; index < factor.r; index++) {
        let accumulated = 0;
        for (let other = index; other < factor.r; other++)
          accumulated +=
            factor.z[row * factor.r + other]! * lambdaResult[other * factor.r + index]!;
        vectors[row * width + col + index] = accumulated;
      }
    }
    col += factor.r;
  }
  return vectors;
};

/** The positions in `u` that observation `row` touches, written into `at`. */
export const positions = (factors: ReadonlyArray<Factor>, row: number, at: Int32Array): void => {
  let col = 0;
  for (const factor of factors) {
    const level = factor.index[row]!;
    for (let index = 0; index < factor.r; index++)
      at[col + index] = level >= 0 ? factor.start + level * factor.r + index : -1;
    col += factor.r;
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
  const { n: count, offset, p: columns, x: values } = model.problem;
  const out = new Float64Array(count);
  for (let row = 0; row < count; row++) {
    let offsetEntry = offset[row]!;
    for (let column = 0; column < columns; column++)
      offsetEntry += values[row * columns + column]! * beta[column]!;
    out[row] = offsetEntry;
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
  upper: Float64Array,
  eta: Float64Array,
  mu: Float64Array,
) => {
  const { n: count } = model.problem;
  for (let row = 0; row < count; row++) {
    positions(model.factors, row, ws.at);
    let fixedEntry = fixed[row]!;
    for (let index = 0; index < ws.width; index++) {
      const inner = ws.at[index]!;
      if (inner >= 0) fixedEntry += ws.v[row * ws.width + index]! * upper[inner]!;
    }
    eta[row] = fixedEntry;
    mu[row] = model.problem.link.inverse(fixedEntry);
  }
};

const minusTwoLogLikelihood = (model: Model, mu: Float64Array): number =>
  -2 * Glm.logLikelihood(model.family, model.problem, mu, 0, model.priorWeights, model.trials);

const sumSquares = (upper: Float64Array): number => {
  let accumulated = 0;
  for (let row = 0; row < upper.length; row++) accumulated += upper[row]! * upper[row]!;
  return accumulated;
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
  basisStart: number,
): Curvature => {
  const { n: count, weights, y: responses } = model.problem;
  const { link } = model.problem;
  const variance = model.problem.family.variance;
  const hessian = new Float64Array(basisStart * basisStart);
  const score = new Float64Array(basisStart);
  for (let inner = 0; inner < basisStart; inner++) hessian[inner * basisStart + inner] = 1;
  for (let row = 0; row < count; row++) {
    const derivativeValue = link.derivative(eta[row]!);
    const vi = variance(mu[row]!);
    const quotient = (weights[row]! * derivativeValue * derivativeValue) / vi;
    const secondQuotient = (weights[row]! * (responses[row]! - mu[row]!) * derivativeValue) / vi;
    positions(model.factors, row, ws.at);
    for (let index = 0; index < ws.width; index++) {
      const ka = ws.at[index]!;
      if (ka < 0) continue;
      const va = ws.v[row * ws.width + index]!;
      score[ka]! += secondQuotient * va;
      for (let other = 0; other < ws.width; other++) {
        const kb = ws.at[other]!;
        if (kb >= 0)
          hessian[ka * basisStart + kb]! += quotient * va * ws.v[row * ws.width + other]!;
      }
    }
  }
  return { h: hessian, score };
};

const logDeterminant = (lower: Float64Array, basisStart: number): number => {
  let accumulated = 0;
  for (let inner = 0; inner < basisStart; inner++)
    accumulated += 2 * Math.log(lower[inner * basisStart + inner]!);
  return accumulated;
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
  const { n: count } = model.problem;
  const modelQ = model.q;
  const zLambdaResult = zLambda(model.factors, count, theta);
  const width = model.factors.reduce((total, field) => total + field.r, 0);
  const ws: Workspace = { v: zLambdaResult, width, at: new Int32Array(width) };
  const fixed = fixedPart(model, beta);
  let upper = Float64Array.from(start);
  const eta = new Float64Array(count);
  const mu = new Float64Array(count);
  predictInto(model, ws, fixed, upper, eta, mu);
  let objective = minusTwoLogLikelihood(model, mu) + sumSquares(upper);
  let converged = false;
  for (let it = 0; it < 100 && !converged; it++) {
    const { h: values, score } = curvature(model, ws, eta, mu, modelQ);
    const factor = Linalg.cholesky(values, modelQ);
    if (Option.isNone(factor)) break;
    const gradient = Float64Array.from(score, (index, inner) => index - upper[inner]!);
    const delta = Linalg.backSubstituteTransposed(
      factor.value,
      modelQ,
      Linalg.forwardSubstitute(factor.value, modelQ, gradient),
    );
    let accepted = false;
    for (let halving = 0; halving < 40; halving++) {
      const scale = 2 ** -halving;
      const trial = Float64Array.from(upper, (index, inner) => index + scale * delta[inner]!);
      predictInto(model, ws, fixed, trial, eta, mu);
      const next = minusTwoLogLikelihood(model, mu) + sumSquares(trial);
      if (Number.isFinite(next) && next <= objective + 1e-12 * Math.abs(objective)) {
        converged = Math.abs(objective - next) < tolerance * (Math.abs(next) + 0.1);
        objective = next;
        upper = trial;
        accepted = true;
        break;
      }
    }
    if (!accepted) {
      predictInto(model, ws, fixed, upper, eta, mu);
      converged = true;
    }
  }
  const { h: hessian } = curvature(model, ws, eta, mu, modelQ);
  const factor = Linalg.cholesky(hessian, modelQ);
  const logDet = Option.isSome(factor) ? logDeterminant(factor.value, modelQ) : Number.NaN;
  return { u: upper, eta, mu, deviance: objective + logDet, converged };
};

/** The precision of `(β, u)` at a mode: `[[XᵀWX, XᵀWV], [VᵀWX, VᵀWV + I]]`. */
export const jointPrecision = (model: Model, theta: Float64Array, mode: Mode): Float64Array => {
  const { n: total, p: columns, weights, x: values } = model.problem;
  const modelQ = model.q;
  const sum = columns + modelQ;
  const zLambdaResult = zLambda(model.factors, total, theta);
  const width = model.factors.reduce((result, factor) => result + factor.r, 0);
  const at = new Int32Array(width);
  const out = new Float64Array(sum * sum);
  for (let inner = 0; inner < modelQ; inner++) out[(columns + inner) * sum + columns + inner] = 1;
  const row = new Float64Array(sum);
  const cols = new Int32Array(columns + width);
  for (let index = 0; index < total; index++) {
    const derivativeValue = model.problem.link.derivative(mode.eta[index]!);
    const quotient =
      (weights[index]! * derivativeValue * derivativeValue) /
      model.problem.family.variance(mode.mu[index]!);
    positions(model.factors, index, at);
    let count = 0;
    for (let column = 0; column < columns; column++) {
      cols[count] = column;
      row[count++] = values[index * columns + column]!;
    }
    for (let leftStart = 0; leftStart < width; leftStart++) {
      if (at[leftStart]! < 0) continue;
      cols[count] = columns + at[leftStart]!;
      row[count++] = zLambdaResult[index * width + leftStart]!;
    }
    for (let leftStart = 0; leftStart < count; leftStart++) {
      for (let other = 0; other < count; other++)
        out[cols[leftStart]! * sum + cols[other]!]! += quotient * row[leftStart]! * row[other]!;
    }
  }
  return out;
};

/** `b = Λ·u`, factor by factor. */
export const effects = (
  model: Pick<Model, "factors" | "q">,
  theta: Float64Array,
  upper: Float64Array,
): Float64Array => {
  const rightHandSide = new Float64Array(model.q);
  for (const factor of model.factors) {
    const lambdaResult = lambda(theta, factor);
    for (let level = 0; level < factor.levels; level++) {
      const base = factor.start + level * factor.r;
      for (let row = 0; row < factor.r; row++) {
        let accumulated = 0;
        for (let column = 0; column <= row; column++)
          accumulated += lambdaResult[row * factor.r + column]! * upper[base + column]!;
        rightHandSide[base + row] = accumulated;
      }
    }
  }
  return rightHandSide;
};

/**
 * The adaptive Gauss–Hermite deviance for one scalar random effect, as
 * lme4's `glmer` with `nAGQ > 1`: each level's integral over `u`, centred at
 * its conditional mode and scaled by its curvature, by the rule `nodes`,
 * `weights` for a standard normal. One node at zero gives the Laplace deviance.
 */
// fallow-ignore-next-line complexity -- per-level quadrature sums, kept together
export const adaptiveDeviance = (
  model: Model,
  theta: Float64Array,
  beta: Float64Array,
  mode: Mode,
  nodes: Float64Array,
  weights: Float64Array,
): number => {
  const { n: count } = model.problem;
  const factor = model.factors[0]!;
  const lambda = theta[0]!;
  const binary = Glm.isBinary(model.family, count, model.trials);
  const fixed = fixedPart(model, beta);
  const logLik = (row: number, eta: number) =>
    Glm.observationLogLikelihood(
      model.family,
      model.problem,
      model.problem.link.inverse(eta),
      row,
      binary,
      model.priorWeights,
      model.trials,
    );
  // Each level's curvature: 1 + Σ wᵢ (λ zᵢ)².
  const curvatureOf = new Float64Array(factor.levels).fill(1);
  const g0 = Float64Array.from(
    { length: factor.levels },
    (_, index) => mode.u[index]! * mode.u[index]!,
  );
  const gk = new Float64Array(factor.levels * nodes.length);
  let unattached = 0;
  for (let row = 0; row < count; row++) {
    const level = factor.index[row]!;
    if (level < 0) {
      unattached += -2 * logLik(row, fixed[row]!);
      continue;
    }
    const product = lambda * factor.z[row]!;
    const derivativeValue = model.problem.link.derivative(mode.eta[row]!);
    curvatureOf[level] =
      curvatureOf[level]! +
      (model.problem.weights[row]! * derivativeValue * derivativeValue * product * product) /
        model.problem.family.variance(mode.mu[row]!);
    g0[level] = g0[level]! - 2 * logLik(row, mode.eta[row]!);
  }
  for (let row = 0; row < count; row++) {
    const level = factor.index[row]!;
    if (level < 0) continue;
    const quotient = 1 / Math.sqrt(curvatureOf[level]!);
    const product = lambda * factor.z[row]!;
    for (let inner = 0; inner < nodes.length; inner++) {
      const sum = mode.u[level]! + quotient * nodes[inner]!;
      gk[level * nodes.length + inner] =
        gk[level * nodes.length + inner]! - 2 * logLik(row, fixed[row]! + product * sum);
    }
  }
  let total = unattached;
  for (let level = 0; level < factor.levels; level++) {
    const quotient = 1 / Math.sqrt(curvatureOf[level]!);
    let sum = 0;
    for (let inner = 0; inner < nodes.length; inner++) {
      const firstSum = mode.u[level]! + quotient * nodes[inner]!;
      const secondSum = gk[level * nodes.length + inner]! + firstSum * firstSum;
      sum +=
        weights[inner]! *
        Math.exp(-0.5 * (secondSum - g0[level]!) + 0.5 * nodes[inner]! * nodes[inner]!);
    }
    total += g0[level]! + Math.log(curvatureOf[level]!) - 2 * Math.log(sum);
  }
  return total;
};
