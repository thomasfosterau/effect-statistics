/**
 * Root and quantile searches, and the quadrature the combinators use for
 * moments.
 *
 * @internal
 */
import { brent } from "./special.ts";

/**
 * The smallest integer `k` in `[lo, hi]` with `holds(k)`, for a predicate that
 * is false and then true. Starts at `guess`, gallops to a bracket, then
 * bisects, so it costs `O(log |k − guess|)` calls.
 */
export const smallestInteger = (
  holds: (k: number) => boolean,
  guess: number,
  lo: number,
  hi: number,
): number => {
  const start = Math.min(hi, Math.max(lo, Number.isFinite(guess) ? Math.round(guess) : lo));
  const [a, b] = holds(start) ? gallopDown(holds, start, lo) : gallopUp(holds, start, hi);
  return bisect(holds, a, b);
};

/** From `b`, where `holds`, steps down by doubling to an `a` where it fails (or `lo − 1`). */
const gallopDown = (
  holds: (k: number) => boolean,
  start: number,
  lo: number,
): readonly [number, number] => {
  let b = start;
  let step = 1;
  let a = b - step;
  while (a >= lo && holds(a)) {
    b = a;
    step *= 2;
    a = b - step;
  }
  return [Math.max(a, lo - 1), b];
};

/** From `a`, where `holds` fails, steps up by doubling to a `b` where it holds (or `hi`). */
const gallopUp = (
  holds: (k: number) => boolean,
  start: number,
  hi: number,
): readonly [number, number] => {
  let a = start;
  let step = 1;
  let b = a + step;
  while (b < hi && !holds(b)) {
    a = b;
    step *= 2;
    b = a + step;
  }
  return [a, Math.min(b, hi)];
};

/** The smallest `k` in `(a, b]` with `holds(k)`, given it fails at `a` and holds at `b`. */
const bisect = (holds: (k: number) => boolean, aIn: number, bIn: number): number => {
  let a = aIn;
  let b = bIn;
  while (b - a > 1) {
    const m = Math.floor(a + (b - a) / 2);
    if (holds(m)) b = m;
    else a = m;
  }
  return b;
};

/**
 * The `x` in `[lo, hi]` where the increasing `f` crosses `target`, by Brent's
 * method; widens an infinite bracket by doubling first.
 */
export const crossing = (
  f: (x: number) => number,
  target: number,
  loIn: number,
  hiIn: number,
): number => {
  let lo = loIn;
  let hi = hiIn;
  if (lo === hi) return lo;
  if (!Number.isFinite(lo)) {
    // With both ends infinite, widen downwards from zero.
    const anchor = Number.isFinite(hi) ? hi : 0;
    lo = Math.min(-1, anchor - 1);
    let width = 1;
    while (f(lo) > target && Number.isFinite(lo)) {
      width *= 2;
      lo = anchor - width;
    }
  }
  if (!Number.isFinite(hi)) {
    hi = Math.max(1, lo + 1);
    let width = 1;
    while (f(hi) < target && Number.isFinite(hi)) {
      width *= 2;
      hi = lo + width;
    }
  }
  const result = brent(
    (x) => f(x) - target,
    lo,
    hi,
    1e-15 * Math.max(1, Math.abs(lo), Math.abs(hi)),
  );
  return result.converged ? result.root : Number.NaN;
};

/**
 * `∫₀¹ g(u) du` by tanh–sinh quadrature, which tolerates integrable
 * singularities at the ends. `g` receives both `u` and `1 − u`, so it can work
 * from whichever end is nearer without rounding.
 */
export const tanhSinh = (g: (u: number, oneMinusU: number) => number): number => {
  const h = 1 / 32;
  let sum = 0;
  for (let i = -160; i <= 160; i++) {
    const t = i * h;
    const s = (Math.PI / 2) * Math.sinh(t);
    const cosh = Math.cosh(s);
    // u = (1 + tanh s) / 2, computed from whichever end is nearer.
    const e = Math.exp(-2 * Math.abs(s));
    const small = e / (1 + e);
    const u = s < 0 ? small : 1 - small;
    const oneMinusU = s < 0 ? 1 - small : small;
    if (small === 0) continue;
    const weight = (h * (Math.PI / 4) * Math.cosh(t)) / (cosh * cosh);
    const value = g(u, oneMinusU);
    if (Number.isFinite(value)) sum += weight * value;
  }
  return sum;
};

/** `Σ f(k)` for integers `k` from `lo` to `hi`. */
export const sumOver = (lo: number, hi: number, f: (k: number) => number): number => {
  let sum = 0;
  for (let k = lo; k <= hi; k++) sum += f(k);
  return sum;
};

/** The mass function's running sum from `lo` up to `k`, by direct evaluation. */
export const massBetween = (logMass: (k: number) => number, lo: number, hi: number): number =>
  sumOver(lo, hi, (k) => Math.exp(logMass(k)));

/** A root search's outcome. */
export interface Iterated {
  readonly x: number;
  readonly iterations: number;
  readonly converged: boolean;
}

/** Bisection on a bracket whose ends differ in sign, to within `tolerance`. */
export const bisection = (
  f: (x: number) => number,
  loIn: number,
  hiIn: number,
  tolerance: number,
  maxIterations: number,
): Iterated => {
  let lo = loIn;
  let hi = hiIn;
  let fLo = f(lo);
  for (let i = 1; i <= maxIterations; i++) {
    const mid = lo + (hi - lo) / 2;
    const fMid = f(mid);
    if (fMid === 0 || (hi - lo) / 2 <= tolerance) return { x: mid, iterations: i, converged: true };
    if (Math.sign(fMid) === Math.sign(fLo)) {
      lo = mid;
      fLo = fMid;
    } else {
      hi = mid;
    }
  }
  return { x: lo + (hi - lo) / 2, iterations: maxIterations, converged: false };
};

/** Iterates `x ← g(x)` until successive values agree to within `tolerance` (relative above 1). */
export const fixedPoint = (
  g: (x: number) => number,
  x0: number,
  tolerance: number,
  maxIterations: number,
): Iterated => {
  let x = x0;
  for (let i = 1; i <= maxIterations; i++) {
    const next = g(x);
    if (!Number.isFinite(next)) return { x: next, iterations: i, converged: false };
    if (Math.abs(next - x) <= tolerance * Math.max(1, Math.abs(next))) {
      return { x: next, iterations: i, converged: true };
    }
    x = next;
  }
  return { x, iterations: maxIterations, converged: false };
};
