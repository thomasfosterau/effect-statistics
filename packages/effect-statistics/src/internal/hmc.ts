/**
 * Hamiltonian Monte Carlo kernels, following Stan's samplers: the
 * multinomial No-U-Turn sampler with the generalised U-turn criterion
 * (Betancourt, 2017), static HMC, the step-size heuristic, dual averaging and
 * windowed metric adaptation. Every buffer is allocated once per chain.
 *
 * @internal
 */

import * as Option from "effect/Option";
import * as Linalg from "./linalg.ts";
import { standardNormal, type Uniform as Source } from "./sampling.ts";

/** A log density that writes its gradient into `g` and returns its value. */
export type Target = (q: Float64Array, g: Float64Array) => number;

export type MetricKind = "unit" | "diagonal" | "dense";

/**
 * The inverse metric `Σ` (an estimate of the posterior covariance), and the
 * factor that draws momenta from `N(0, Σ⁻¹)`.
 */
export interface Metric {
  readonly kind: MetricKind;
  readonly d: number;
  /** `Σ`: `d` entries for unit and diagonal metrics, `d²` for dense. */
  inverse: Float64Array;
  /** Dense only: the lower Cholesky factor of `Σ`. */
  factor: Float64Array;
}

export const unitMetric = (kind: MetricKind, dimensions: number): Metric => ({
  kind,
  d: dimensions,
  inverse:
    kind === "dense"
      ? Float64Array.from({ length: dimensions * dimensions }, (_, at) =>
          Math.floor(at / dimensions) === at % dimensions ? 1 : 0,
        )
      : new Float64Array(dimensions).fill(1),
  factor:
    kind === "dense"
      ? Float64Array.from({ length: dimensions * dimensions }, (_, at) =>
          Math.floor(at / dimensions) === at % dimensions ? 1 : 0,
        )
      : new Float64Array(0),
});

/** `out = Σ·p`, the velocity. */
const velocity = (metric: Metric, momentum: Float64Array, out: Float64Array): void => {
  const dimensions = metric.d;
  const inverse = metric.inverse;
  if (metric.kind !== "dense") {
    for (let row = 0; row < dimensions; row++) out[row] = inverse[row]! * momentum[row]!;
    return;
  }
  for (let row = 0; row < dimensions; row++) {
    let variance = 0;
    for (let column = 0; column < dimensions; column++)
      variance += inverse[row * dimensions + column]! * momentum[column]!;
    out[row] = variance;
  }
};

/** Draws `p ~ N(0, Σ⁻¹)`: `p = z / √σ` for a diagonal metric, `L⁻ᵀ·z` for a dense one. */
const sampleMomentum = (metric: Metric, source: Source, momentum: Float64Array): void => {
  const dimensions = metric.d;
  for (let row = 0; row < dimensions; row++) momentum[row] = standardNormal(source);
  if (metric.kind === "dense") {
    Linalg.backSubstituteTransposed(metric.factor, dimensions, momentum);
    return;
  }
  for (let row = 0; row < dimensions; row++)
    momentum[row] = momentum[row]! / Math.sqrt(metric.inverse[row]!);
};

/** A phase-space point: position, momentum, gradient and log density. */
interface Point {
  readonly q: Float64Array;
  readonly p: Float64Array;
  readonly g: Float64Array;
  lp: number;
}

const point = (dimensions: number): Point => ({
  q: new Float64Array(dimensions),
  p: new Float64Array(dimensions),
  g: new Float64Array(dimensions),
  lp: Number.NaN,
});

const copyPoint = (to: Point, from: Point): void => {
  to.q.set(from.q);
  to.p.set(from.p);
  to.g.set(from.g);
  to.lp = from.lp;
};

/** One subtree depth's scratch, so building a tree allocates nothing. */
interface Level {
  readonly sharpInitEnd: Float64Array;
  readonly initEnd: Float64Array;
  readonly rhoInit: Float64Array;
  readonly sharpFinalBeg: Float64Array;
  readonly finalBeg: Float64Array;
  readonly rhoFinal: Float64Array;
  readonly proposeFinal: Point;
  readonly rhoExtended: Float64Array;
}

/** A chain's Hamiltonian sampler: its metric, step size and buffers. */
export interface Sampler {
  readonly d: number;
  readonly target: Target;
  readonly metric: Metric;
  readonly maxDepth: number;
  stepSize: number;
  /** The chain's current point. */
  readonly z: Point;
  readonly work: Point;
  readonly fwd: Point;
  readonly bwd: Point;
  readonly propose: Point;
  readonly sample: Point;
  readonly v: Float64Array;
  readonly rho: Float64Array;
  readonly rhoFwd: Float64Array;
  readonly rhoBwd: Float64Array;
  readonly rhoExtended: Float64Array;
  readonly pFwdFwd: Float64Array;
  readonly pFwdBwd: Float64Array;
  readonly pBwdFwd: Float64Array;
  readonly pBwdBwd: Float64Array;
  readonly sharpFwdFwd: Float64Array;
  readonly sharpFwdBwd: Float64Array;
  readonly sharpBwdFwd: Float64Array;
  readonly sharpBwdBwd: Float64Array;
  readonly levels: ReadonlyArray<Level>;
  /** Per-transition tallies. */
  leapfrogs: number;
  sumMetropolis: number;
  divergent: boolean;
  logWeight: number;
}

const vector = (dimensions: number) => new Float64Array(dimensions);

export const sampler = (
  target: Target,
  start: ArrayLike<number>,
  metric: Metric,
  maxDepth: number,
  stepSize: number,
): Sampler => {
  const length = start.length;
  const source: Sampler = {
    d: length,
    target,
    metric,
    maxDepth,
    stepSize,
    z: point(length),
    work: point(length),
    fwd: point(length),
    bwd: point(length),
    propose: point(length),
    sample: point(length),
    v: vector(length),
    rho: vector(length),
    rhoFwd: vector(length),
    rhoBwd: vector(length),
    rhoExtended: vector(length),
    pFwdFwd: vector(length),
    pFwdBwd: vector(length),
    pBwdFwd: vector(length),
    pBwdBwd: vector(length),
    sharpFwdFwd: vector(length),
    sharpFwdBwd: vector(length),
    sharpBwdFwd: vector(length),
    sharpBwdBwd: vector(length),
    levels: Array.from({ length: maxDepth + 1 }, () => ({
      sharpInitEnd: vector(length),
      initEnd: vector(length),
      rhoInit: vector(length),
      sharpFinalBeg: vector(length),
      finalBeg: vector(length),
      rhoFinal: vector(length),
      proposeFinal: point(length),
      rhoExtended: vector(length),
    })),
    leapfrogs: 0,
    sumMetropolis: 0,
    divergent: false,
    logWeight: 0,
  };
  source.z.q.set(Float64Array.from(start));
  refresh(source);
  return source;
};

/** Recomputes the current point's log density and gradient (after its position changed). */
export const refresh = (source: Sampler): void => {
  source.z.lp = source.target(source.z.q, source.z.g);
};

const kinetic = (source: Sampler, momentum: Float64Array): number => {
  velocity(source.metric, momentum, source.v);
  let count = 0;
  for (let row = 0; row < source.d; row++) count += momentum[row]! * source.v[row]!;
  return 0.5 * count;
};

const hamiltonian = (source: Sampler, last: Point): number => {
  const difference = kinetic(source, last.p) - last.lp;
  return Number.isNaN(difference) ? Number.POSITIVE_INFINITY : difference;
};

const leapfrog = (source: Sampler, last: Point, epsilon: number): void => {
  const dimensions = source.d;
  const half = 0.5 * epsilon;
  for (let row = 0; row < dimensions; row++) last.p[row] = last.p[row]! + half * last.g[row]!;
  velocity(source.metric, last.p, source.v);
  for (let row = 0; row < dimensions; row++) last.q[row] = last.q[row]! + epsilon * source.v[row]!;
  last.lp = source.target(last.q, last.g);
  for (let row = 0; row < dimensions; row++) last.p[row] = last.p[row]! + half * last.g[row]!;
};

const logAddExp = (left: number, right: number): number => {
  if (left === Number.NEGATIVE_INFINITY) return right;
  if (right === Number.NEGATIVE_INFINITY) return left;
  const largest = Math.max(left, right);
  return largest + Math.log(Math.exp(left - largest) + Math.exp(right - largest));
};

const dot = (matrix: Float64Array, rightHandSide: Float64Array, dimensions: number): number => {
  let scale = 0;
  for (let row = 0; row < dimensions; row++) scale += matrix[row]! * rightHandSide[row]!;
  return scale;
};

/** The generalised no-U-turn criterion: both ends still move along `rho`. */
const persists = (
  source: Sampler,
  sharpMinus: Float64Array,
  sharpPlus: Float64Array,
  rho: Float64Array,
) => dot(sharpPlus, rho, source.d) > 0 && dot(sharpMinus, rho, source.d) > 0;

const sum = (
  out: Float64Array,
  matrix: Float64Array,
  rightHandSide: Float64Array,
  dimensions: number,
): Float64Array => {
  for (let row = 0; row < dimensions; row++) out[row] = matrix[row]! + rightHandSide[row]!;
  return out;
};

const MAX_DELTA_H = 1000;

/** A tree's log weight, accumulated through `buildTree`. */
interface Weight {
  value: number;
}

const leaf = (
  source: Sampler,
  propose: Point,
  sharpBeg: Float64Array,
  sharpEnd: Float64Array,
  rho: Float64Array,
  pBeg: Float64Array,
  pEnd: Float64Array,
  h0: number,
  sign: number,
  weight: Weight,
): boolean => {
  const work = source.work;
  leapfrog(source, work, sign * source.stepSize);
  source.leapfrogs++;
  const hamiltonianValue = hamiltonian(source, work);
  if (hamiltonianValue - h0 > MAX_DELTA_H) source.divergent = true;
  weight.value = logAddExp(weight.value, h0 - hamiltonianValue);
  source.sumMetropolis += h0 - hamiltonianValue > 0 ? 1 : Math.exp(h0 - hamiltonianValue);
  copyPoint(propose, work);
  velocity(source.metric, work.p, sharpBeg);
  sharpEnd.set(sharpBeg);
  for (let row = 0; row < source.d; row++) rho[row] = rho[row]! + work.p[row]!;
  pBeg.set(work.p);
  pEnd.set(work.p);
  return !source.divergent;
};

const buildTree = (
  value: Sampler,
  depth: number,
  propose: Point,
  sharpBeg: Float64Array,
  sharpEnd: Float64Array,
  rho: Float64Array,
  pBeg: Float64Array,
  pEnd: Float64Array,
  h0: number,
  sign: number,
  weight: Weight,
  source: Source,
): boolean => {
  if (depth === 0)
    return leaf(value, propose, sharpBeg, sharpEnd, rho, pBeg, pEnd, h0, sign, weight);
  const level = value.levels[depth]!;
  const dimensions = value.d;
  const init: Weight = { value: Number.NEGATIVE_INFINITY };
  level.rhoInit.fill(0);
  if (
    !buildTree(
      value,
      depth - 1,
      propose,
      sharpBeg,
      level.sharpInitEnd,
      level.rhoInit,
      pBeg,
      level.initEnd,
      h0,
      sign,
      init,
      source,
    )
  )
    return false;
  const final: Weight = { value: Number.NEGATIVE_INFINITY };
  level.rhoFinal.fill(0);
  copyPoint(level.proposeFinal, value.work);
  if (
    !buildTree(
      value,
      depth - 1,
      level.proposeFinal,
      level.sharpFinalBeg,
      sharpEnd,
      level.rhoFinal,
      level.finalBeg,
      pEnd,
      h0,
      sign,
      final,
      source,
    )
  )
    return false;
  const subtree = logAddExp(init.value, final.value);
  weight.value = logAddExp(weight.value, subtree);
  if (final.value > subtree || source.nextDouble() < Math.exp(final.value - subtree))
    copyPoint(propose, level.proposeFinal);
  const rhoSubtree = sum(level.rhoExtended, level.rhoInit, level.rhoFinal, dimensions);
  for (let row = 0; row < dimensions; row++) rho[row] = rho[row]! + rhoSubtree[row]!;
  let persist = persists(value, sharpBeg, sharpEnd, rhoSubtree);
  persist &&= persists(
    value,
    sharpBeg,
    level.sharpFinalBeg,
    sum(level.rhoExtended, level.rhoInit, level.finalBeg, dimensions),
  );
  persist &&= persists(
    value,
    level.sharpInitEnd,
    sharpEnd,
    sum(level.rhoExtended, level.rhoFinal, level.initEnd, dimensions),
  );
  return persist;
};

/** What one transition did. */
export interface Transition {
  /** The average Metropolis acceptance probability over the trajectory. */
  readonly acceptance: number;
  readonly divergent: boolean;
  readonly leapfrogs: number;
  readonly depth: number;
}

const startTrajectory = (value: Sampler, source: Source): number => {
  sampleMomentum(value.metric, source, value.z.p);
  value.leapfrogs = 0;
  value.sumMetropolis = 0;
  value.divergent = false;
  return hamiltonian(value, value.z);
};

/** One multinomial NUTS transition from `s.z`, as Stan's `base_nuts` makes it. */
export const nutsTransition = (value: Sampler, source: Source): Transition => {
  const dimensions = value.d;
  const h0 = startTrajectory(value, source);
  copyPoint(value.fwd, value.z);
  copyPoint(value.bwd, value.z);
  copyPoint(value.sample, value.z);
  copyPoint(value.propose, value.z);
  velocity(value.metric, value.z.p, value.sharpFwdFwd);
  value.sharpFwdBwd.set(value.sharpFwdFwd);
  value.sharpBwdFwd.set(value.sharpFwdFwd);
  value.sharpBwdBwd.set(value.sharpFwdFwd);
  value.pFwdFwd.set(value.z.p);
  value.pFwdBwd.set(value.z.p);
  value.pBwdFwd.set(value.z.p);
  value.pBwdBwd.set(value.z.p);
  value.rho.set(value.z.p);
  let logWeight = 0;
  let depth = 0;
  while (depth < value.maxDepth) {
    value.rhoFwd.fill(0);
    value.rhoBwd.fill(0);
    const subtree: Weight = { value: Number.NEGATIVE_INFINITY };
    let valid: boolean;
    if (source.nextDouble() > 0.5) {
      copyPoint(value.work, value.fwd);
      value.rhoBwd.set(value.rho);
      value.pBwdFwd.set(value.pFwdBwd);
      value.sharpBwdFwd.set(value.sharpFwdBwd);
      valid = buildTree(
        value,
        depth,
        value.propose,
        value.sharpFwdBwd,
        value.sharpFwdFwd,
        value.rhoFwd,
        value.pFwdBwd,
        value.pFwdFwd,
        h0,
        1,
        subtree,
        source,
      );
      copyPoint(value.fwd, value.work);
    } else {
      copyPoint(value.work, value.bwd);
      value.rhoFwd.set(value.rho);
      value.pFwdBwd.set(value.pBwdFwd);
      value.sharpFwdBwd.set(value.sharpBwdFwd);
      valid = buildTree(
        value,
        depth,
        value.propose,
        value.sharpBwdFwd,
        value.sharpBwdBwd,
        value.rhoBwd,
        value.pBwdFwd,
        value.pBwdBwd,
        h0,
        -1,
        subtree,
        source,
      );
      copyPoint(value.bwd, value.work);
    }
    if (!valid) break;
    depth++;
    if (subtree.value > logWeight || source.nextDouble() < Math.exp(subtree.value - logWeight))
      copyPoint(value.sample, value.propose);
    logWeight = logAddExp(logWeight, subtree.value);
    sum(value.rho, value.rhoBwd, value.rhoFwd, dimensions);
    let persist = persists(value, value.sharpBwdBwd, value.sharpFwdFwd, value.rho);
    persist &&= persists(
      value,
      value.sharpBwdBwd,
      value.sharpFwdBwd,
      sum(value.rhoExtended, value.rhoBwd, value.pFwdBwd, dimensions),
    );
    persist &&= persists(
      value,
      value.sharpBwdFwd,
      value.sharpFwdFwd,
      sum(value.rhoExtended, value.rhoFwd, value.pBwdFwd, dimensions),
    );
    if (!persist) break;
  }
  copyPoint(value.z, value.sample);
  return {
    acceptance: value.leapfrogs > 0 ? value.sumMetropolis / value.leapfrogs : 0,
    divergent: value.divergent,
    leapfrogs: value.leapfrogs,
    depth,
  };
};

/** One static HMC transition of `steps` leapfrog steps, with a Metropolis correction. */
export const staticTransition = (value: Sampler, source: Source, steps: number): Transition => {
  const h0 = startTrajectory(value, source);
  copyPoint(value.work, value.z);
  for (let row = 0; row < steps; row++) {
    leapfrog(value, value.work, value.stepSize);
    value.leapfrogs++;
  }
  const hamiltonianValue = hamiltonian(value, value.work);
  const acceptance = h0 - hamiltonianValue > 0 ? 1 : Math.exp(h0 - hamiltonianValue);
  if (source.nextDouble() < acceptance) copyPoint(value.z, value.work);
  return {
    acceptance,
    divergent: hamiltonianValue - h0 > MAX_DELTA_H,
    leapfrogs: steps,
    depth: 0,
  };
};

const LOG_08 = Math.log(0.8);

/** The leapfrog energy change from `s.z` with a fresh momentum, at the current step size. */
const trialDeltaH = (value: Sampler, source: Source): number => {
  const h0 = startTrajectory(value, source);
  copyPoint(value.work, value.z);
  leapfrog(value, value.work, value.stepSize);
  return h0 - hamiltonian(value, value.work);
};

/**
 * Stan's step-size heuristic: double or halve the step until one leapfrog
 * step's acceptance probability crosses 0.8.
 */
export const initialiseStepSize = (value: Sampler, source: Source): void => {
  const direction = trialDeltaH(value, source) > LOG_08 ? 1 : -1;
  for (let row = 0; row < 100; row++) {
    const delta = trialDeltaH(value, source);
    if (direction === 1 ? !(delta > LOG_08) : !(delta < LOG_08)) return;
    const next = direction === 1 ? 2 * value.stepSize : 0.5 * value.stepSize;
    if (!(next > 0) || next > 1e7) return;
    value.stepSize = next;
  }
};

/** Nesterov dual averaging of the log step size (Hoffman and Gelman, 2014), with Stan's constants. */
export interface DualAveraging {
  readonly delta: number;
  mu: number;
  counter: number;
  sBar: number;
  xBar: number;
}

const dualAveraging = (delta: number, stepSize: number): DualAveraging => ({
  delta,
  mu: Math.log(10 * stepSize),
  counter: 0,
  sBar: 0,
  xBar: 0,
});

const restartDualAveraging = (value: DualAveraging, stepSize: number): void => {
  value.mu = Math.log(10 * stepSize);
  value.counter = 0;
  value.sBar = 0;
  value.xBar = 0;
};

/** One dual-averaging update from a transition's acceptance; returns the next step size. */
const learnStepSize = (value: DualAveraging, acceptance: number): number => {
  value.counter++;
  const eta = 1 / (value.counter + 10);
  value.sBar = (1 - eta) * value.sBar + eta * (value.delta - Math.min(1, acceptance));
  const difference = value.mu - (value.sBar * Math.sqrt(value.counter)) / 0.05;
  const xEta = value.counter ** -0.75;
  value.xBar = (1 - xEta) * value.xBar + xEta * difference;
  return Math.exp(difference);
};

const finalStepSize = (value: DualAveraging): number => Math.exp(value.xBar);

/**
 * Stan's adaptation windows: a fast initial buffer, slow windows doubling in
 * length in which the metric is estimated, and a fast terminal buffer.
 */
export interface Windows {
  readonly warmup: number;
  readonly initBuffer: number;
  readonly termBuffer: number;
  readonly adaptMetric: boolean;
  counter: number;
  windowSize: number;
  nextWindow: number;
}

const windows = (warmup: number): Windows => {
  const fits = 75 + 50 + 25 <= warmup;
  const initBuffer = fits ? 75 : Math.floor(0.15 * warmup);
  const termBuffer = fits ? 50 : Math.floor(0.1 * warmup);
  const windowSize = fits ? 25 : warmup - initBuffer - termBuffer;
  return {
    warmup,
    initBuffer,
    termBuffer,
    adaptMetric: warmup >= 20,
    counter: 0,
    windowSize,
    nextWindow: initBuffer + windowSize - 1,
  };
};

const inSlowWindow = (word: Windows): boolean =>
  word.counter >= word.initBuffer &&
  word.counter < word.warmup - word.termBuffer &&
  word.counter !== word.warmup;

const endOfWindow = (word: Windows): boolean =>
  word.counter === word.nextWindow && word.counter !== word.warmup;

const computeNextWindow = (word: Windows): void => {
  const last = word.warmup - word.termBuffer - 1;
  if (word.nextWindow === last) return;
  word.windowSize *= 2;
  word.nextWindow = word.counter + word.windowSize;
  if (
    word.nextWindow !== last &&
    word.nextWindow + 2 * word.windowSize >= word.warmup - word.termBuffer
  )
    word.nextWindow = last;
};

/** Welford's running mean and (co)variance of positions in a slow window. */
export interface Estimator {
  n: number;
  readonly mean: Float64Array;
  /** `d` sums of squares, or `d²` cross-products for a dense metric. */
  readonly m2: Float64Array;
  readonly delta: Float64Array;
}

const estimator = (metric: Metric): Estimator => ({
  n: 0,
  mean: new Float64Array(metric.d),
  m2: new Float64Array(metric.kind === "dense" ? metric.d * metric.d : metric.d),
  delta: new Float64Array(metric.d),
});

const addSample = (entry: Estimator, metric: Metric, position: Float64Array): void => {
  const dimensions = metric.d;
  entry.n++;
  for (let row = 0; row < dimensions; row++) {
    entry.delta[row] = position[row]! - entry.mean[row]!;
    entry.mean[row] = entry.mean[row]! + entry.delta[row]! / entry.n;
  }
  if (metric.kind === "dense") {
    for (let row = 0; row < dimensions; row++)
      for (let column = 0; column < dimensions; column++)
        entry.m2[row * dimensions + column] =
          entry.m2[row * dimensions + column]! +
          entry.delta[row]! * (position[column]! - entry.mean[column]!);
    return;
  }
  for (let row = 0; row < dimensions; row++)
    entry.m2[row] = entry.m2[row]! + entry.delta[row]! * (position[row]! - entry.mean[row]!);
};

/** Replaces the metric with the window's regularised (co)variance, shrunk towards `1e-3·I` as Stan does. */
const updateMetric = (entry: Estimator, metric: Metric): void => {
  const dimensions = metric.d;
  const count = entry.n;
  const quotient = count / (count + 5);
  const ridge = 1e-3 * (5 / (count + 5));
  if (metric.kind === "dense") {
    const next = Float64Array.from(
      entry.m2,
      (index, at) =>
        quotient * (index / (count - 1)) +
        (Math.floor(at / dimensions) === at % dimensions ? ridge : 0),
    );
    const factor = Linalg.cholesky(next, dimensions);
    if (Option.isSome(factor)) {
      metric.inverse = next;
      metric.factor = factor.value;
    }
  } else {
    metric.inverse = Float64Array.from(
      entry.m2,
      (index) => quotient * (index / (count - 1)) + ridge,
    );
  }
  entry.n = 0;
  entry.mean.fill(0);
  entry.m2.fill(0);
};

/** Warmup state for one chain: dual averaging, and windowed metric estimation unless the metric is the unit one. */
export interface Adaptation {
  readonly stepSize: DualAveraging;
  readonly windows: Windows;
  readonly estimator: Estimator;
}

export const adaptation = (source: Sampler, delta: number, warmup: number): Adaptation => ({
  stepSize: dualAveraging(delta, source.stepSize),
  windows: windows(warmup),
  estimator: estimator(source.metric),
});

/** After a warmup transition: one dual-averaging step and, at the end of a slow window, a new metric. */
export const adapt = (
  value: Adaptation,
  innerSampler: Sampler,
  source: Source,
  acceptance: number,
): void => {
  innerSampler.stepSize = learnStepSize(value.stepSize, acceptance);
  const word = value.windows;
  if (innerSampler.metric.kind !== "unit" && word.adaptMetric) {
    if (inSlowWindow(word)) addSample(value.estimator, innerSampler.metric, innerSampler.z.q);
    if (endOfWindow(word)) {
      computeNextWindow(word);
      updateMetric(value.estimator, innerSampler.metric);
      initialiseStepSize(innerSampler, source);
      restartDualAveraging(value.stepSize, innerSampler.stepSize);
    }
  }
  word.counter++;
};

/** At the end of warmup: fix the step size at its dual average. */
export const finishAdaptation = (value: Adaptation, source: Sampler): void => {
  if (value.stepSize.counter > 0) source.stepSize = finalStepSize(value.stepSize);
};
