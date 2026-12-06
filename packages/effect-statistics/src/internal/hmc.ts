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

export const unitMetric = (kind: MetricKind, d: number): Metric => ({
  kind,
  d,
  inverse:
    kind === "dense"
      ? Float64Array.from({ length: d * d }, (_, at) => (Math.floor(at / d) === at % d ? 1 : 0))
      : new Float64Array(d).fill(1),
  factor:
    kind === "dense"
      ? Float64Array.from({ length: d * d }, (_, at) => (Math.floor(at / d) === at % d ? 1 : 0))
      : new Float64Array(0),
});

/** `out = Σ·p`, the velocity. */
const velocity = (m: Metric, p: Float64Array, out: Float64Array): void => {
  const d = m.d;
  const s = m.inverse;
  if (m.kind !== "dense") {
    for (let i = 0; i < d; i++) out[i] = s[i]! * p[i]!;
    return;
  }
  for (let i = 0; i < d; i++) {
    let v = 0;
    for (let j = 0; j < d; j++) v += s[i * d + j]! * p[j]!;
    out[i] = v;
  }
};

/** Draws `p ~ N(0, Σ⁻¹)`: `p = z / √σ` for a diagonal metric, `L⁻ᵀ·z` for a dense one. */
const sampleMomentum = (m: Metric, source: Source, p: Float64Array): void => {
  const d = m.d;
  for (let i = 0; i < d; i++) p[i] = standardNormal(source);
  if (m.kind === "dense") {
    Linalg.backSubstituteTransposed(m.factor, d, p);
    return;
  }
  for (let i = 0; i < d; i++) p[i] = p[i]! / Math.sqrt(m.inverse[i]!);
};

/** A phase-space point: position, momentum, gradient and log density. */
interface Point {
  readonly q: Float64Array;
  readonly p: Float64Array;
  readonly g: Float64Array;
  lp: number;
}

const point = (d: number): Point => ({
  q: new Float64Array(d),
  p: new Float64Array(d),
  g: new Float64Array(d),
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

const vector = (d: number) => new Float64Array(d);

export const sampler = (
  target: Target,
  start: ArrayLike<number>,
  metric: Metric,
  maxDepth: number,
  stepSize: number,
): Sampler => {
  const d = start.length;
  const s: Sampler = {
    d,
    target,
    metric,
    maxDepth,
    stepSize,
    z: point(d),
    work: point(d),
    fwd: point(d),
    bwd: point(d),
    propose: point(d),
    sample: point(d),
    v: vector(d),
    rho: vector(d),
    rhoFwd: vector(d),
    rhoBwd: vector(d),
    rhoExtended: vector(d),
    pFwdFwd: vector(d),
    pFwdBwd: vector(d),
    pBwdFwd: vector(d),
    pBwdBwd: vector(d),
    sharpFwdFwd: vector(d),
    sharpFwdBwd: vector(d),
    sharpBwdFwd: vector(d),
    sharpBwdBwd: vector(d),
    levels: Array.from({ length: maxDepth + 1 }, () => ({
      sharpInitEnd: vector(d),
      initEnd: vector(d),
      rhoInit: vector(d),
      sharpFinalBeg: vector(d),
      finalBeg: vector(d),
      rhoFinal: vector(d),
      proposeFinal: point(d),
      rhoExtended: vector(d),
    })),
    leapfrogs: 0,
    sumMetropolis: 0,
    divergent: false,
    logWeight: 0,
  };
  s.z.q.set(Float64Array.from(start));
  refresh(s);
  return s;
};

/** Recomputes the current point's log density and gradient (after its position changed). */
export const refresh = (s: Sampler): void => {
  s.z.lp = s.target(s.z.q, s.z.g);
};

const kinetic = (s: Sampler, p: Float64Array): number => {
  velocity(s.metric, p, s.v);
  let k = 0;
  for (let i = 0; i < s.d; i++) k += p[i]! * s.v[i]!;
  return 0.5 * k;
};

const hamiltonian = (s: Sampler, z: Point): number => {
  const h = kinetic(s, z.p) - z.lp;
  return Number.isNaN(h) ? Number.POSITIVE_INFINITY : h;
};

const leapfrog = (s: Sampler, z: Point, epsilon: number): void => {
  const d = s.d;
  const half = 0.5 * epsilon;
  for (let i = 0; i < d; i++) z.p[i] = z.p[i]! + half * z.g[i]!;
  velocity(s.metric, z.p, s.v);
  for (let i = 0; i < d; i++) z.q[i] = z.q[i]! + epsilon * s.v[i]!;
  z.lp = s.target(z.q, z.g);
  for (let i = 0; i < d; i++) z.p[i] = z.p[i]! + half * z.g[i]!;
};

const logAddExp = (a: number, b: number): number => {
  if (a === Number.NEGATIVE_INFINITY) return b;
  if (b === Number.NEGATIVE_INFINITY) return a;
  const m = Math.max(a, b);
  return m + Math.log(Math.exp(a - m) + Math.exp(b - m));
};

const dot = (a: Float64Array, b: Float64Array, d: number): number => {
  let s = 0;
  for (let i = 0; i < d; i++) s += a[i]! * b[i]!;
  return s;
};

/** The generalised no-U-turn criterion: both ends still move along `rho`. */
const persists = (
  s: Sampler,
  sharpMinus: Float64Array,
  sharpPlus: Float64Array,
  rho: Float64Array,
) => dot(sharpPlus, rho, s.d) > 0 && dot(sharpMinus, rho, s.d) > 0;

const sum = (out: Float64Array, a: Float64Array, b: Float64Array, d: number): Float64Array => {
  for (let i = 0; i < d; i++) out[i] = a[i]! + b[i]!;
  return out;
};

const MAX_DELTA_H = 1000;

/** A tree's log weight, accumulated through `buildTree`. */
interface Weight {
  value: number;
}

const leaf = (
  s: Sampler,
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
  const z = s.work;
  leapfrog(s, z, sign * s.stepSize);
  s.leapfrogs++;
  const h = hamiltonian(s, z);
  if (h - h0 > MAX_DELTA_H) s.divergent = true;
  weight.value = logAddExp(weight.value, h0 - h);
  s.sumMetropolis += h0 - h > 0 ? 1 : Math.exp(h0 - h);
  copyPoint(propose, z);
  velocity(s.metric, z.p, sharpBeg);
  sharpEnd.set(sharpBeg);
  for (let i = 0; i < s.d; i++) rho[i] = rho[i]! + z.p[i]!;
  pBeg.set(z.p);
  pEnd.set(z.p);
  return !s.divergent;
};

const buildTree = (
  s: Sampler,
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
  if (depth === 0) return leaf(s, propose, sharpBeg, sharpEnd, rho, pBeg, pEnd, h0, sign, weight);
  const l = s.levels[depth]!;
  const d = s.d;
  const init: Weight = { value: Number.NEGATIVE_INFINITY };
  l.rhoInit.fill(0);
  if (
    !buildTree(
      s,
      depth - 1,
      propose,
      sharpBeg,
      l.sharpInitEnd,
      l.rhoInit,
      pBeg,
      l.initEnd,
      h0,
      sign,
      init,
      source,
    )
  )
    return false;
  const final: Weight = { value: Number.NEGATIVE_INFINITY };
  l.rhoFinal.fill(0);
  copyPoint(l.proposeFinal, s.work);
  if (
    !buildTree(
      s,
      depth - 1,
      l.proposeFinal,
      l.sharpFinalBeg,
      sharpEnd,
      l.rhoFinal,
      l.finalBeg,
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
    copyPoint(propose, l.proposeFinal);
  const rhoSubtree = sum(l.rhoExtended, l.rhoInit, l.rhoFinal, d);
  for (let i = 0; i < d; i++) rho[i] = rho[i]! + rhoSubtree[i]!;
  let persist = persists(s, sharpBeg, sharpEnd, rhoSubtree);
  persist &&= persists(s, sharpBeg, l.sharpFinalBeg, sum(l.rhoExtended, l.rhoInit, l.finalBeg, d));
  persist &&= persists(s, l.sharpInitEnd, sharpEnd, sum(l.rhoExtended, l.rhoFinal, l.initEnd, d));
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

const startTrajectory = (s: Sampler, source: Source): number => {
  sampleMomentum(s.metric, source, s.z.p);
  s.leapfrogs = 0;
  s.sumMetropolis = 0;
  s.divergent = false;
  return hamiltonian(s, s.z);
};

/** One multinomial NUTS transition from `s.z`, as Stan's `base_nuts` makes it. */
export const nutsTransition = (s: Sampler, source: Source): Transition => {
  const d = s.d;
  const h0 = startTrajectory(s, source);
  copyPoint(s.fwd, s.z);
  copyPoint(s.bwd, s.z);
  copyPoint(s.sample, s.z);
  copyPoint(s.propose, s.z);
  velocity(s.metric, s.z.p, s.sharpFwdFwd);
  s.sharpFwdBwd.set(s.sharpFwdFwd);
  s.sharpBwdFwd.set(s.sharpFwdFwd);
  s.sharpBwdBwd.set(s.sharpFwdFwd);
  s.pFwdFwd.set(s.z.p);
  s.pFwdBwd.set(s.z.p);
  s.pBwdFwd.set(s.z.p);
  s.pBwdBwd.set(s.z.p);
  s.rho.set(s.z.p);
  let logWeight = 0;
  let depth = 0;
  while (depth < s.maxDepth) {
    s.rhoFwd.fill(0);
    s.rhoBwd.fill(0);
    const subtree: Weight = { value: Number.NEGATIVE_INFINITY };
    let valid: boolean;
    if (source.nextDouble() > 0.5) {
      copyPoint(s.work, s.fwd);
      s.rhoBwd.set(s.rho);
      s.pBwdFwd.set(s.pFwdBwd);
      s.sharpBwdFwd.set(s.sharpFwdBwd);
      valid = buildTree(
        s,
        depth,
        s.propose,
        s.sharpFwdBwd,
        s.sharpFwdFwd,
        s.rhoFwd,
        s.pFwdBwd,
        s.pFwdFwd,
        h0,
        1,
        subtree,
        source,
      );
      copyPoint(s.fwd, s.work);
    } else {
      copyPoint(s.work, s.bwd);
      s.rhoFwd.set(s.rho);
      s.pFwdBwd.set(s.pBwdFwd);
      s.sharpFwdBwd.set(s.sharpBwdFwd);
      valid = buildTree(
        s,
        depth,
        s.propose,
        s.sharpBwdFwd,
        s.sharpBwdBwd,
        s.rhoBwd,
        s.pBwdFwd,
        s.pBwdBwd,
        h0,
        -1,
        subtree,
        source,
      );
      copyPoint(s.bwd, s.work);
    }
    if (!valid) break;
    depth++;
    if (subtree.value > logWeight || source.nextDouble() < Math.exp(subtree.value - logWeight))
      copyPoint(s.sample, s.propose);
    logWeight = logAddExp(logWeight, subtree.value);
    sum(s.rho, s.rhoBwd, s.rhoFwd, d);
    let persist = persists(s, s.sharpBwdBwd, s.sharpFwdFwd, s.rho);
    persist &&= persists(
      s,
      s.sharpBwdBwd,
      s.sharpFwdBwd,
      sum(s.rhoExtended, s.rhoBwd, s.pFwdBwd, d),
    );
    persist &&= persists(
      s,
      s.sharpBwdFwd,
      s.sharpFwdFwd,
      sum(s.rhoExtended, s.rhoFwd, s.pBwdFwd, d),
    );
    if (!persist) break;
  }
  copyPoint(s.z, s.sample);
  return {
    acceptance: s.leapfrogs > 0 ? s.sumMetropolis / s.leapfrogs : 0,
    divergent: s.divergent,
    leapfrogs: s.leapfrogs,
    depth,
  };
};

/** One static HMC transition of `steps` leapfrog steps, with a Metropolis correction. */
export const staticTransition = (s: Sampler, source: Source, steps: number): Transition => {
  const h0 = startTrajectory(s, source);
  copyPoint(s.work, s.z);
  for (let i = 0; i < steps; i++) {
    leapfrog(s, s.work, s.stepSize);
    s.leapfrogs++;
  }
  const h = hamiltonian(s, s.work);
  const acceptance = h0 - h > 0 ? 1 : Math.exp(h0 - h);
  if (source.nextDouble() < acceptance) copyPoint(s.z, s.work);
  return {
    acceptance,
    divergent: h - h0 > MAX_DELTA_H,
    leapfrogs: steps,
    depth: 0,
  };
};

const LOG_08 = Math.log(0.8);

/** The leapfrog energy change from `s.z` with a fresh momentum, at the current step size. */
const trialDeltaH = (s: Sampler, source: Source): number => {
  const h0 = startTrajectory(s, source);
  copyPoint(s.work, s.z);
  leapfrog(s, s.work, s.stepSize);
  return h0 - hamiltonian(s, s.work);
};

/**
 * Stan's step-size heuristic: double or halve the step until one leapfrog
 * step's acceptance probability crosses 0.8.
 */
export const initialiseStepSize = (s: Sampler, source: Source): void => {
  const direction = trialDeltaH(s, source) > LOG_08 ? 1 : -1;
  for (let i = 0; i < 100; i++) {
    const delta = trialDeltaH(s, source);
    if (direction === 1 ? !(delta > LOG_08) : !(delta < LOG_08)) return;
    const next = direction === 1 ? 2 * s.stepSize : 0.5 * s.stepSize;
    if (!(next > 0) || next > 1e7) return;
    s.stepSize = next;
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

const restartDualAveraging = (a: DualAveraging, stepSize: number): void => {
  a.mu = Math.log(10 * stepSize);
  a.counter = 0;
  a.sBar = 0;
  a.xBar = 0;
};

/** One dual-averaging update from a transition's acceptance; returns the next step size. */
const learnStepSize = (a: DualAveraging, acceptance: number): number => {
  a.counter++;
  const eta = 1 / (a.counter + 10);
  a.sBar = (1 - eta) * a.sBar + eta * (a.delta - Math.min(1, acceptance));
  const x = a.mu - (a.sBar * Math.sqrt(a.counter)) / 0.05;
  const xEta = a.counter ** -0.75;
  a.xBar = (1 - xEta) * a.xBar + xEta * x;
  return Math.exp(x);
};

const finalStepSize = (a: DualAveraging): number => Math.exp(a.xBar);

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

const inSlowWindow = (w: Windows): boolean =>
  w.counter >= w.initBuffer && w.counter < w.warmup - w.termBuffer && w.counter !== w.warmup;

const endOfWindow = (w: Windows): boolean => w.counter === w.nextWindow && w.counter !== w.warmup;

const computeNextWindow = (w: Windows): void => {
  const last = w.warmup - w.termBuffer - 1;
  if (w.nextWindow === last) return;
  w.windowSize *= 2;
  w.nextWindow = w.counter + w.windowSize;
  if (w.nextWindow !== last && w.nextWindow + 2 * w.windowSize >= w.warmup - w.termBuffer)
    w.nextWindow = last;
};

/** Welford's running mean and (co)variance of positions in a slow window. */
export interface Estimator {
  n: number;
  readonly mean: Float64Array;
  /** `d` sums of squares, or `d²` cross-products for a dense metric. */
  readonly m2: Float64Array;
  readonly delta: Float64Array;
}

const estimator = (m: Metric): Estimator => ({
  n: 0,
  mean: new Float64Array(m.d),
  m2: new Float64Array(m.kind === "dense" ? m.d * m.d : m.d),
  delta: new Float64Array(m.d),
});

const addSample = (e: Estimator, m: Metric, q: Float64Array): void => {
  const d = m.d;
  e.n++;
  for (let i = 0; i < d; i++) {
    e.delta[i] = q[i]! - e.mean[i]!;
    e.mean[i] = e.mean[i]! + e.delta[i]! / e.n;
  }
  if (m.kind === "dense") {
    for (let i = 0; i < d; i++)
      for (let j = 0; j < d; j++)
        e.m2[i * d + j] = e.m2[i * d + j]! + e.delta[i]! * (q[j]! - e.mean[j]!);
    return;
  }
  for (let i = 0; i < d; i++) e.m2[i] = e.m2[i]! + e.delta[i]! * (q[i]! - e.mean[i]!);
};

/** Replaces the metric with the window's regularised (co)variance, shrunk towards `1e-3·I` as Stan does. */
const updateMetric = (e: Estimator, m: Metric): void => {
  const d = m.d;
  const n = e.n;
  const w = n / (n + 5);
  const ridge = 1e-3 * (5 / (n + 5));
  if (m.kind === "dense") {
    const next = Float64Array.from(
      e.m2,
      (s, at) => w * (s / (n - 1)) + (Math.floor(at / d) === at % d ? ridge : 0),
    );
    const factor = Linalg.cholesky(next, d);
    if (Option.isSome(factor)) {
      m.inverse = next;
      m.factor = factor.value;
    }
  } else {
    m.inverse = Float64Array.from(e.m2, (s) => w * (s / (n - 1)) + ridge);
  }
  e.n = 0;
  e.mean.fill(0);
  e.m2.fill(0);
};

/** Warmup state for one chain: dual averaging, and windowed metric estimation unless the metric is the unit one. */
export interface Adaptation {
  readonly stepSize: DualAveraging;
  readonly windows: Windows;
  readonly estimator: Estimator;
}

export const adaptation = (s: Sampler, delta: number, warmup: number): Adaptation => ({
  stepSize: dualAveraging(delta, s.stepSize),
  windows: windows(warmup),
  estimator: estimator(s.metric),
});

/** After a warmup transition: one dual-averaging step and, at the end of a slow window, a new metric. */
export const adapt = (a: Adaptation, s: Sampler, source: Source, acceptance: number): void => {
  s.stepSize = learnStepSize(a.stepSize, acceptance);
  const w = a.windows;
  if (s.metric.kind !== "unit" && w.adaptMetric) {
    if (inSlowWindow(w)) addSample(a.estimator, s.metric, s.z.q);
    if (endOfWindow(w)) {
      computeNextWindow(w);
      updateMetric(a.estimator, s.metric);
      initialiseStepSize(s, source);
      restartDualAveraging(a.stepSize, s.stepSize);
    }
  }
  w.counter++;
};

/** At the end of warmup: fix the step size at its dual average. */
export const finishAdaptation = (a: Adaptation, s: Sampler): void => {
  if (a.stepSize.counter > 0) s.stepSize = finalStepSize(a.stepSize);
};
