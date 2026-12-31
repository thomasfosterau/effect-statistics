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
  normal: Normal,
  source: Source,
  standard: Float64Array,
  out: Float64Array,
): number => {
  const length = normal.mean.length;
  let squares = 0;
  for (let row = 0; row < length; row++) {
    standard[row] = standardNormal(source);
    squares += standard[row]! * standard[row]!;
  }
  let logDet = 0;
  for (let row = 0; row < length; row++) {
    let meanEntry = normal.mean[row]!;
    for (let inner = 0; inner <= row; inner++)
      meanEntry += normal.factor[row * length + inner]! * standard[inner]!;
    out[row] = meanEntry;
    logDet += Math.log(Math.abs(normal.factor[row * length + row]!));
  }
  return -logDet - 0.5 * (squares + length * LN_2PI);
};

/** The evidence lower bound `E_q[log p − log q]`, from `draws` draws. */
export const elbo = (target: Target, normal: Normal, draws: number, source: Source): number => {
  const length = normal.mean.length;
  const standard = new Float64Array(length);
  const position = new Float64Array(length);
  const gradient = new Float64Array(length);
  let total = 0;
  for (let step = 0; step < draws; step++) {
    const logQ = drawNormal(normal, source, standard, position);
    const lp = target(position, gradient);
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
  const length = start.length;
  const full = settings.fullRank;
  // Parameters: μ (d), then L's log-diagonal (d), then its strict lower triangle row by row.
  const size = full ? 2 * length + (length * (length - 1)) / 2 : 2 * length;
  const theta = new Float64Array(size);
  theta.set(start);
  const grad = new Float64Array(size);
  const metric = new Float64Array(size);
  const velocity = new Float64Array(size);
  const average = new Float64Array(size);
  const standard = new Float64Array(length);
  const position = new Float64Array(length);
  const gradient = new Float64Array(length);
  const half = Math.floor(settings.iterations / 2);
  const beta1 = 0.9;
  const beta2 = 0.999;
  for (let step = 1; step <= settings.iterations; step++) {
    grad.fill(0);
    let used = 0;
    for (let scale = 0; scale < settings.samples; scale++) {
      for (let row = 0; row < length; row++) standard[row] = standardNormal(source);
      let at = 2 * length;
      for (let row = 0; row < length; row++) {
        let xi = theta[row]! + Math.exp(theta[length + row]!) * standard[row]!;
        if (full) for (let inner = 0; inner < row; inner++) xi += theta[at++]! * standard[inner]!;
        position[row] = xi;
      }
      const lp = target(position, gradient);
      if (!Number.isFinite(lp)) continue;
      used++;
      at = 2 * length;
      for (let row = 0; row < length; row++) {
        grad[row] = grad[row]! + gradient[row]!;
        grad[length + row] =
          grad[length + row]! + gradient[row]! * standard[row]! * Math.exp(theta[length + row]!);
        if (full)
          for (let inner = 0; inner < row; inner++) {
            grad[at] = grad[at]! + gradient[row]! * standard[inner]!;
            at++;
          }
      }
    }
    if (used === 0) continue;
    const c1 = 1 - beta1 ** step;
    const c2 = 1 - beta2 ** step;
    for (let column = 0; column < size; column++) {
      // The entropy's gradient is 1 for each log-diagonal entry.
      const gj = grad[column]! / used + (column >= length && column < 2 * length ? 1 : 0);
      metric[column] = beta1 * metric[column]! + (1 - beta1) * gj;
      velocity[column] = beta2 * velocity[column]! + (1 - beta2) * gj * gj;
      theta[column] =
        theta[column]! +
        (settings.learningRate * (metric[column]! / c1)) /
          (Math.sqrt(velocity[column]! / c2) + 1e-8);
    }
    if (step > half)
      for (let column = 0; column < size; column++)
        average[column] = average[column]! + (theta[column]! - average[column]!) / (step - half);
  }
  const factor = new Float64Array(length * length);
  let at = 2 * length;
  for (let row = 0; row < length; row++) {
    factor[row * length + row] = Math.exp(average[length + row]!);
    if (full)
      for (let inner = 0; inner < row; inner++) factor[row * length + inner] = average[at++]!;
  }
  return { mean: average.slice(0, length), factor };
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
const usable = (scales: Float64Array, responses: Float64Array): boolean => {
  const sy = Optimise.dot(scales, responses);
  return sy > 0 && Math.abs(Optimise.dot(responses, responses) / sy) <= 1e12;
};

/** Gilbert and Lemaréchal's diagonal update of the inverse Hessian's diagonal `α`. */
const updateDiagonal = (
  alpha: Float64Array,
  scales: Float64Array,
  responses: Float64Array,
): void => {
  const length = alpha.length;
  let yAy = 0;
  let sAs = 0;
  for (let row = 0; row < length; row++) {
    yAy += responses[row]! * alpha[row]! * responses[row]!;
    sAs += (scales[row]! * scales[row]!) / alpha[row]!;
  }
  const sy = Optimise.dot(scales, responses);
  for (let row = 0; row < length; row++)
    alpha[row] =
      sy /
      (yAy / alpha[row]! +
        responses[row]! * responses[row]! -
        (yAy / sAs) * (scales[row]! / alpha[row]!) ** 2);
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
  const firstLength = alpha.length;
  const secondLength = ss.length;
  // N = −R⁻¹Sᵀ, J × d, with R upper triangular, R[a][b] = s_aᵀ y_b for a ≤ b.
  const momentum = new Float64Array(secondLength * secondLength);
  for (let index = 0; index < secondLength; index++)
    for (let other = index; other < secondLength; other++)
      momentum[index * secondLength + other] = Optimise.dot(ss[index]!, ys[other]!);
  const counts = new Float64Array(secondLength * firstLength);
  for (let column = 0; column < firstLength; column++)
    for (let index = secondLength - 1; index >= 0; index--) {
      let variance = ss[index]![column]!;
      for (let other = index + 1; other < secondLength; other++)
        variance -= momentum[index * secondLength + other]! * counts[other * firstLength + column]!;
      counts[index * firstLength + column] = variance / momentum[index * secondLength + index]!;
    }
  for (let inner = 0; inner < counts.length; inner++) counts[inner] = -counts[inner]!;
  // YA = Yᵀ·diag(α) (J × d), and YAY = Yᵀ·diag(α)·Y + diag(D) (J × J).
  const ya = new Float64Array(secondLength * firstLength);
  for (let index = 0; index < secondLength; index++)
    for (let column = 0; column < firstLength; column++)
      ya[index * firstLength + column] = ys[index]![column]! * alpha[column]!;
  const yay = new Float64Array(secondLength * secondLength);
  for (let index = 0; index < secondLength; index++)
    for (let other = 0; other < secondLength; other++) {
      let variance = 0;
      for (let column = 0; column < firstLength; column++)
        variance += ya[index * firstLength + column]! * ys[other]![column]!;
      yay[index * secondLength + other] =
        variance + (index === other ? momentum[index * secondLength + index]! : 0);
    }
  // W = YA + YAY·N (J × d); H = diag(α) + YAᵀN + NᵀW.
  const weights = new Float64Array(secondLength * firstLength);
  for (let index = 0; index < secondLength; index++)
    for (let column = 0; column < firstLength; column++) {
      let variance = ya[index * firstLength + column]!;
      for (let other = 0; other < secondLength; other++)
        variance += yay[index * secondLength + other]! * counts[other * firstLength + column]!;
      weights[index * firstLength + column] = variance;
    }
  const hessian = new Float64Array(firstLength * firstLength);
  for (let term = 0; term < firstLength; term++)
    for (let position = 0; position < firstLength; position++) {
      let alphaEntry = term === position ? alpha[term]! : 0;
      for (let index = 0; index < secondLength; index++)
        alphaEntry +=
          ya[index * firstLength + term]! * counts[index * firstLength + position]! +
          counts[index * firstLength + term]! * weights[index * firstLength + position]!;
      hessian[term * firstLength + position] = alphaEntry;
    }
  return hessian;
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
  const length = start.length;
  const xs: Array<Float64Array> = [];
  const gs: Array<Float64Array> = [];
  const negative: Optimise.Objective = (position, gradient) => {
    const lp = target(position, gradient);
    for (let row = 0; row < length; row++) gradient[row] = -gradient[row]!;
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
    (position, gradient) => {
      xs.push(Float64Array.from(position));
      gs.push(Float64Array.from(gradient));
    },
  );
  const alpha = new Float64Array(length).fill(1);
  const ss: Array<Float64Array> = [];
  const ys: Array<Float64Array> = [];
  const points: Array<PathPoint> = [];
  for (let level = 1; level < xs.length; level++) {
    const position = xs[level]!;
    const gradient = gs[level]!;
    const scales = Float64Array.from(position, (xi, row) => xi - xs[level - 1]![row]!);
    const responses = Float64Array.from(gradient, (gi, row) => gi - gs[level - 1]![row]!);
    if (!usable(scales, responses)) continue;
    updateDiagonal(alpha, scales, responses);
    ss.push(scales);
    ys.push(responses);
    if (ss.length > settings.history) {
      ss.shift();
      ys.shift();
    }
    const inverseHessianResult = inverseHessian(alpha, ss, ys);
    const factor = Linalg.cholesky(inverseHessianResult, length);
    if (Option.isNone(factor)) continue;
    const mean = new Float64Array(length);
    for (let term = 0; term < length; term++) {
      let variance = position[term]!;
      for (let value = 0; value < length; value++)
        variance -= inverseHessianResult[term * length + value]! * gradient[value]!;
      mean[term] = variance;
    }
    const query = { mean, factor: factor.value };
    points.push({
      ...query,
      elbo: elbo(target, query, settings.elboDraws, source),
      iteration: level,
    });
  }
  return points;
};
