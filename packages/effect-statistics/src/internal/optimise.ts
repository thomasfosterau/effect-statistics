/**
 * Minimisation kernels: Brent's method in one dimension, Nelder–Mead, L-BFGS
 * with a strong Wolfe line search, and damped Newton. Each reports whether it
 * converged rather than failing, so the public module chooses the error.
 *
 * @internal
 */

import * as Array from "effect/Array";
import * as Option from "effect/Option";
import * as Linalg from "./linalg.ts";

const EPS = 2.220446049250313e-16;

/** Why a search stopped. */
export type Stop = "converged" | "maxIterations" | "lineSearch" | "notFinite";

/** A scalar minimisation's outcome. */
export interface ScalarOutcome {
  readonly x: number;
  readonly value: number;
  readonly iterations: number;
  readonly stop: Stop;
}

/** A vector minimisation's outcome. */
export interface Outcome {
  readonly x: Float64Array;
  readonly value: number;
  readonly gradient: Float64Array;
  readonly iterations: number;
  readonly evaluations: number;
  readonly stop: Stop;
}

/** An objective that returns `f(x)` and writes `∇f(x)` into `gradient`. */
export type Objective = (x: Float64Array, gradient: Float64Array) => number;

/** An objective that also writes the row-major Hessian. */
export type SecondOrder = (
  x: Float64Array,
  gradient: Float64Array,
  hessian: Float64Array,
) => number;

const CGOLD = 0.3819660112501051;

/**
 * Brent's minimisation on `[a, b]`: golden-section steps, replaced by
 * parabolic interpolation wherever that is safe (Brent, 1973, chapter 5).
 */
// fallow-ignore-next-line complexity -- Brent's localmin, kept step for step
export const brentMinimum = (
  f: (x: number) => number,
  lower: number,
  upper: number,
  tolerance: number,
  maxIterations: number,
): ScalarOutcome => {
  let a = lower;
  let b = upper;
  let x = a + CGOLD * (b - a);
  let w = x;
  let v = x;
  let fx = f(x);
  let fw = fx;
  let fv = fx;
  let d = 0;
  let e = 0;
  for (let i = 1; i <= maxIterations; i++) {
    const xm = 0.5 * (a + b);
    const tol1 = tolerance * Math.abs(x) + 1e-12;
    const tol2 = 2 * tol1;
    if (Math.abs(x - xm) <= tol2 - 0.5 * (b - a)) {
      return { x, value: fx, iterations: i, stop: "converged" };
    }
    let golden = true;
    if (Math.abs(e) > tol1) {
      const r = (x - w) * (fx - fv);
      let q = (x - v) * (fx - fw);
      let p = (x - v) * q - (x - w) * r;
      q = 2 * (q - r);
      if (q > 0) p = -p;
      q = Math.abs(q);
      const previous = e;
      e = d;
      if (Math.abs(p) < Math.abs(0.5 * q * previous) && p > q * (a - x) && p < q * (b - x)) {
        d = p / q;
        const u = x + d;
        if (u - a < tol2 || b - u < tol2) d = xm >= x ? tol1 : -tol1;
        golden = false;
      }
    }
    if (golden) {
      e = x >= xm ? a - x : b - x;
      d = CGOLD * e;
    }
    const u = Math.abs(d) >= tol1 ? x + d : x + (d >= 0 ? tol1 : -tol1);
    const fu = f(u);
    if (Number.isNaN(fu)) return { x, value: fx, iterations: i, stop: "notFinite" };
    if (fu <= fx) {
      if (u >= x) a = x;
      else b = x;
      v = w;
      fv = fw;
      w = x;
      fw = fx;
      x = u;
      fx = fu;
    } else {
      if (u < x) a = u;
      else b = u;
      if (fu <= fw || w === x) {
        v = w;
        fv = fw;
        w = u;
        fw = fu;
      } else if (fu <= fv || v === x || v === w) {
        v = u;
        fv = fu;
      }
    }
  }
  return { x, value: fx, iterations: maxIterations, stop: "maxIterations" };
};

/** Indices of `values` in ascending order (insertion sort: the simplex is small). */
const order = (values: Float64Array, index: Uint32Array): void => {
  for (let i = 1; i < index.length; i++) {
    const k = index[i]!;
    let j = i - 1;
    while (j >= 0 && values[index[j]!]! > values[k]!) {
      index[j + 1] = index[j]!;
      j--;
    }
    index[j + 1] = k;
  }
};

/** `out = c + t·(c − p)`. */
const along = (out: Float64Array, c: Float64Array, p: Float64Array, t: number): Float64Array => {
  for (let i = 0; i < out.length; i++) out[i] = c[i]! + t * (c[i]! - p[i]!);
  return out;
};

const simplexConverged = (
  simplex: ReadonlyArray<Float64Array>,
  values: Float64Array,
  index: Uint32Array,
  tolerance: number,
): boolean => {
  const best = simplex[index[0]!]!;
  const fBest = values[index[0]!]!;
  for (let k = 1; k < simplex.length; k++) {
    const s = simplex[index[k]!]!;
    if (Math.abs(values[index[k]!]! - fBest) > tolerance * Math.max(1, Math.abs(fBest))) {
      return false;
    }
    for (let i = 0; i < s.length; i++) {
      if (Math.abs(s[i]! - best[i]!) > tolerance * Math.max(1, Math.abs(best[i]!))) return false;
    }
  }
  return true;
};

/**
 * Nelder–Mead with the standard coefficients (reflect 1, expand 2, contract
 * ½, shrink ½) and SciPy's starting simplex (each coordinate moved by 5%).
 */
// fallow-ignore-next-line complexity -- the Nelder–Mead step table, kept as one loop
export const nelderMead = (
  f: (x: Float64Array) => number,
  x0: Float64Array,
  tolerance: number,
  maxIterations: number,
): Outcome => {
  const n = x0.length;
  const simplex = globalThis.Array.from({ length: n + 1 }, (_, k) => {
    const s = Float64Array.from(x0);
    if (k > 0) s[k - 1] = s[k - 1]! === 0 ? 0.00025 : 1.05 * s[k - 1]!;
    return s;
  });
  const values = Float64Array.from(simplex, (s) => f(s));
  let evaluations = n + 1;
  const index = Uint32Array.from({ length: n + 1 }, (_, i) => i);
  const centroid = new Float64Array(n);
  const reflected = new Float64Array(n);
  const trial = new Float64Array(n);
  const finish = (iterations: number, stop: Stop): Outcome => ({
    x: Float64Array.from(simplex[index[0]!]!),
    value: values[index[0]!]!,
    gradient: new Float64Array(0),
    iterations,
    evaluations,
    stop,
  });
  for (let it = 1; it <= maxIterations; it++) {
    order(values, index);
    if (simplexConverged(simplex, values, index, tolerance)) return finish(it, "converged");
    const worst = index[n]!;
    centroid.fill(0);
    for (let k = 0; k < n; k++) {
      const s = simplex[index[k]!]!;
      for (let i = 0; i < n; i++) centroid[i]! += s[i]! / n;
    }
    const fr = f(along(reflected, centroid, simplex[worst]!, 1));
    evaluations++;
    const fBest = values[index[0]!]!;
    const fSecond = values[index[n - 1]!]!;
    if (fr < fBest) {
      const fe = f(along(trial, centroid, simplex[worst]!, 2));
      evaluations++;
      if (fe < fr) {
        simplex[worst]!.set(trial);
        values[worst] = fe;
      } else {
        simplex[worst]!.set(reflected);
        values[worst] = fr;
      }
      continue;
    }
    if (fr < fSecond) {
      simplex[worst]!.set(reflected);
      values[worst] = fr;
      continue;
    }
    // Contract outside when the reflection improved on the worst point, inside otherwise.
    const outside = fr < values[worst]!;
    const fc = outside
      ? f(along(trial, centroid, simplex[worst]!, 0.5))
      : f(along(trial, centroid, simplex[worst]!, -0.5));
    evaluations++;
    if (fc < (outside ? fr : values[worst]!)) {
      simplex[worst]!.set(trial);
      values[worst] = fc;
      continue;
    }
    const best = simplex[index[0]!]!;
    for (let k = 1; k <= n; k++) {
      const s = simplex[index[k]!]!;
      for (let i = 0; i < n; i++) s[i] = best[i]! + 0.5 * (s[i]! - best[i]!);
      values[index[k]!] = f(s);
      evaluations++;
    }
    if (!Number.isFinite(values[index[0]!]!)) return finish(it, "notFinite");
  }
  order(values, index);
  return finish(maxIterations, "maxIterations");
};

export const dot = (a: Float64Array, b: Float64Array): number => {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i]! * b[i]!;
  return s;
};

const maxAbs = (a: Float64Array): number => {
  let m = 0;
  for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i]!));
  return m;
};

/** The minimiser of the cubic through `(a, fa, da)` and `(b, fb, db)`, kept inside the interval. */
const cubicStep = (a: number, fa: number, da: number, b: number, fb: number, db: number) => {
  const d1 = da + db - (3 * (fa - fb)) / (a - b);
  const radicand = d1 * d1 - da * db;
  const lo = Math.min(a, b);
  const hi = Math.max(a, b);
  if (radicand >= 0) {
    const d2 = Math.sign(b - a) * Math.sqrt(radicand);
    const t = b - (b - a) * ((db + d2 - d1) / (db - da + 2 * d2));
    if (Number.isFinite(t) && t > lo + 0.1 * (hi - lo) && t < hi - 0.1 * (hi - lo)) return t;
  }
  return (a + b) / 2;
};

/** A point on the search line: its step, value and directional derivative. */
interface LinePoint {
  readonly alpha: number;
  readonly value: number;
  readonly slope: number;
}

/**
 * A step satisfying the strong Wolfe conditions (Nocedal and Wright,
 * Algorithms 3.5 and 3.6), or `None` when the line search fails.
 */
/** The strong Wolfe tests against the line's start. */
interface Wolfe {
  readonly start: LinePoint;
  readonly armijo: (p: LinePoint) => boolean;
  readonly curvature: (p: LinePoint) => boolean;
}

const wolfeTests = (start: LinePoint): Wolfe => ({
  start,
  armijo: (p) => p.value <= start.value + 1e-4 * p.alpha * start.slope,
  curvature: (p) => Math.abs(p.slope) <= -0.9 * start.slope,
});

/** Narrows a bracket to a strong Wolfe step (Nocedal and Wright, Algorithm 3.6). */
// fallow-ignore-next-line complexity -- Nocedal and Wright's zoom, kept step for step
const zoom = (
  phi: (alpha: number) => LinePoint,
  tests: Wolfe,
  loIn: LinePoint,
  hiIn: LinePoint,
): Option.Option<LinePoint> => {
  let lo = loIn;
  let hi = hiIn;
  for (let i = 0; i < 50; i++) {
    const alpha = cubicStep(lo.alpha, lo.value, lo.slope, hi.alpha, hi.value, hi.slope);
    const p = phi(alpha);
    if (!Number.isFinite(p.value) || !tests.armijo(p) || p.value >= lo.value) {
      hi = p;
    } else {
      if (tests.curvature(p)) return Option.some(p);
      if (p.slope * (hi.alpha - lo.alpha) >= 0) hi = lo;
      lo = p;
    }
    if (Math.abs(hi.alpha - lo.alpha) <= EPS * Math.max(1, lo.alpha)) break;
  }
  return lo.alpha > 0 && lo.value < tests.start.value ? Option.some(lo) : Option.none();
};

/**
 * A step satisfying the strong Wolfe conditions (Nocedal and Wright,
 * Algorithm 3.5), or `None` when the line search fails.
 */
const wolfe = (
  phi: (alpha: number) => LinePoint,
  start: LinePoint,
  alpha0: number,
): Option.Option<LinePoint> => {
  const tests = wolfeTests(start);
  let previous = start;
  let alpha = alpha0;
  for (let i = 0; i < 50; i++) {
    const p = phi(alpha);
    if (!Number.isFinite(p.value) || !tests.armijo(p) || (i > 0 && p.value >= previous.value)) {
      return zoom(phi, tests, previous, p);
    }
    if (tests.curvature(p)) return Option.some(p);
    if (p.slope >= 0) return zoom(phi, tests, p, previous);
    previous = p;
    alpha *= 2;
  }
  return Option.none();
};

/** Two-loop recursion: `out = −H·g` for the L-BFGS inverse Hessian `H`. */
const twoLoop = (
  g: Float64Array,
  s: ReadonlyArray<Float64Array>,
  y: ReadonlyArray<Float64Array>,
  rho: ReadonlyArray<number>,
  out: Float64Array,
): Float64Array => {
  const m = s.length;
  const alphas = new Float64Array(m);
  out.set(g);
  for (let k = m - 1; k >= 0; k--) {
    alphas[k] = rho[k]! * dot(s[k]!, out);
    const yk = y[k]!;
    for (let i = 0; i < out.length; i++) out[i]! -= alphas[k]! * yk[i]!;
  }
  if (m > 0) {
    const gamma = dot(s[m - 1]!, y[m - 1]!) / dot(y[m - 1]!, y[m - 1]!);
    for (let i = 0; i < out.length; i++) out[i]! *= gamma;
  }
  for (let k = 0; k < m; k++) {
    const beta = rho[k]! * dot(y[k]!, out);
    const sk = s[k]!;
    for (let i = 0; i < out.length; i++) out[i]! += (alphas[k]! - beta) * sk[i]!;
  }
  for (let i = 0; i < out.length; i++) out[i] = -out[i]!;
  return out;
};

const outcome = (
  x: Float64Array,
  value: number,
  gradient: Float64Array,
  iterations: number,
  evaluations: number,
  stop: Stop,
): Outcome => ({ x, value, gradient, iterations, evaluations, stop });

/** Settings shared by the gradient methods. */
export interface GradientSettings {
  readonly gradientTolerance: number;
  readonly valueTolerance: number;
  readonly maxIterations: number;
}

/**
 * L-BFGS (Nocedal and Wright, Algorithm 7.5) with `memory` correction pairs.
 * Stops when the largest gradient entry is within `gradientTolerance`, or the
 * value stops changing by more than `valueTolerance` relative. `observe`
 * sees the start and every accepted iterate with its gradient.
 */
// fallow-ignore-next-line complexity -- one L-BFGS iteration with its stopping tests
export const lbfgs = (
  objective: Objective,
  x0: Float64Array,
  settings: GradientSettings,
  memory: number,
  observe: (x: Float64Array, gradient: Float64Array) => void = () => undefined,
): Outcome => {
  const n = x0.length;
  let x = Float64Array.from(x0);
  let g = new Float64Array(n);
  let value = objective(x, g);
  let evaluations = 1;
  const s: Array<Float64Array> = [];
  const y: Array<Float64Array> = [];
  const rho: Array<number> = [];
  const direction = new Float64Array(n);
  const trial = new Float64Array(n);
  const trialGradient = new Float64Array(n);
  const finish = (iterations: number, stop: Stop): Outcome =>
    outcome(x, value, g, iterations, evaluations, stop);
  if (!Number.isFinite(value)) return finish(0, "notFinite");
  observe(x, g);
  for (let it = 1; it <= settings.maxIterations; it++) {
    if (maxAbs(g) <= settings.gradientTolerance) return finish(it - 1, "converged");
    twoLoop(g, s, y, rho, direction);
    let slope = dot(g, direction);
    if (!(slope < 0)) {
      // The curvature pairs lost positive definiteness: restart along −g.
      s.length = 0;
      y.length = 0;
      rho.length = 0;
      for (let i = 0; i < n; i++) direction[i] = -g[i]!;
      slope = dot(g, direction);
    }
    let lastAlpha = Number.NaN;
    const phi = (alpha: number): LinePoint => {
      for (let i = 0; i < n; i++) trial[i] = x[i]! + alpha * direction[i]!;
      const v = objective(trial, trialGradient);
      evaluations++;
      lastAlpha = alpha;
      return { alpha, value: v, slope: dot(trialGradient, direction) };
    };
    const alpha0 = Array.isReadonlyArrayEmpty(s) ? Math.min(1, 1 / Math.max(maxAbs(g), EPS)) : 1;
    const step = wolfe(phi, { alpha: 0, value, slope }, alpha0);
    if (Option.isNone(step)) return finish(it, "lineSearch");
    if (lastAlpha !== step.value.alpha) phi(step.value.alpha);
    const sk = new Float64Array(n);
    const yk = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      sk[i] = trial[i]! - x[i]!;
      yk[i] = trialGradient[i]! - g[i]!;
    }
    const sy = dot(sk, yk);
    const previous = value;
    x = Float64Array.from(trial);
    g = Float64Array.from(trialGradient);
    value = step.value.value;
    observe(x, g);
    if (sy > EPS * dot(yk, yk)) {
      if (s.length === memory) {
        s.shift();
        y.shift();
        rho.shift();
      }
      s.push(sk);
      y.push(yk);
      rho.push(1 / sy);
    }
    if (maxAbs(g) <= settings.gradientTolerance) return finish(it, "converged");
    if (previous - value <= settings.valueTolerance * Math.max(1, Math.abs(value))) {
      return finish(it, "converged");
    }
  }
  return finish(settings.maxIterations, "maxIterations");
};

/**
 * The Cholesky factor of `h + τ·I` for the smallest `τ` in a doubling
 * sequence that makes it positive definite (Nocedal and Wright, Algorithm 3.3).
 */
const dampedCholesky = (h: Float64Array, n: number): Float64Array => {
  let minDiagonal = Infinity;
  let scale = 0;
  for (let i = 0; i < n; i++) {
    minDiagonal = Math.min(minDiagonal, h[i * n + i]!);
    scale = Math.max(scale, Math.abs(h[i * n + i]!));
  }
  let tau = minDiagonal > 0 ? 0 : -minDiagonal + 1e-3 * Math.max(scale, 1);
  const shifted = new Float64Array(h.length);
  for (;;) {
    shifted.set(h);
    for (let i = 0; i < n; i++) shifted[i * n + i]! += tau;
    const factor = Linalg.cholesky(shifted, n);
    if (Option.isSome(factor)) return factor.value;
    tau = Math.max(2 * tau, 1e-3 * Math.max(scale, 1));
  }
};

/**
 * Newton's method with a Hessian shifted to positive definite when needed
 * and Armijo backtracking, for small smooth problems such as likelihoods.
 * Returns the Hessian at the solution as well.
 */
// fallow-ignore-next-line complexity -- one damped Newton iteration with its stopping tests
export const newton = (
  objective: SecondOrder,
  x0: Float64Array,
  settings: GradientSettings,
): Outcome & { readonly hessian: Float64Array } => {
  const n = x0.length;
  const x = Float64Array.from(x0);
  const g = new Float64Array(n);
  const h = new Float64Array(n * n);
  let value = objective(x, g, h);
  let evaluations = 1;
  const trial = new Float64Array(n);
  const trialGradient = new Float64Array(n);
  const trialHessian = new Float64Array(n * n);
  const finish = (iterations: number, stop: Stop) => ({
    ...outcome(x, value, g, iterations, evaluations, stop),
    hessian: h,
  });
  if (!Number.isFinite(value)) return finish(0, "notFinite");
  for (let it = 1; it <= settings.maxIterations; it++) {
    if (maxAbs(g) <= settings.gradientTolerance) return finish(it - 1, "converged");
    const l = dampedCholesky(h, n);
    const direction = Linalg.backSubstituteTransposed(
      l,
      n,
      Linalg.forwardSubstitute(
        l,
        n,
        Float64Array.from(g, (v) => -v),
      ),
    );
    const slope = dot(g, direction);
    let alpha = 1;
    let accepted = false;
    for (let k = 0; k < 60; k++) {
      for (let i = 0; i < n; i++) trial[i] = x[i]! + alpha * direction[i]!;
      const v = objective(trial, trialGradient, trialHessian);
      evaluations++;
      if (Number.isFinite(v) && v <= value + 1e-4 * alpha * slope) {
        const previous = value;
        x.set(trial);
        g.set(trialGradient);
        h.set(trialHessian);
        value = v;
        accepted = true;
        if (
          maxAbs(g) > settings.gradientTolerance &&
          previous - value <= settings.valueTolerance * Math.max(1, Math.abs(value)) &&
          alpha === 1
        ) {
          return finish(it, "converged");
        }
        break;
      }
      alpha /= 2;
    }
    if (!accepted) return finish(it, "lineSearch");
  }
  return finish(
    settings.maxIterations,
    maxAbs(g) <= settings.gradientTolerance ? "converged" : "maxIterations",
  );
};

/** Central differences of `f` at `x` into `out`, each step `relative · max(1, |xᵢ|)`. */
export const centralDifference = (
  f: (x: Float64Array) => number,
  x: ArrayLike<number>,
  relative: number,
  out: Float64Array,
): Float64Array => {
  const point = Float64Array.from(x);
  for (let i = 0; i < point.length; i++) {
    const xi = point[i]!;
    const h = relative * Math.max(1, Math.abs(xi));
    point[i] = xi + h;
    const up = f(point);
    point[i] = xi - h;
    const down = f(point);
    point[i] = xi;
    out[i] = (up - down) / (2 * h);
  }
  return out;
};
