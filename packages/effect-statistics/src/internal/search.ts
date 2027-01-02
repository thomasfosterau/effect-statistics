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
  const [first, second] = holds(start) ? gallopDown(holds, start, lo) : gallopUp(holds, start, hi);
  return bisect(holds, first, second);
};

/** From `b`, where `holds`, steps down by doubling to an `a` where it fails (or `lo − 1`). */
const gallopDown = (
  holds: (k: number) => boolean,
  start: number,
  lo: number,
): readonly [number, number] => {
  let currentStart = start;
  let step = 1;
  let difference = currentStart - step;
  while (difference >= lo && holds(difference)) {
    currentStart = difference;
    step *= 2;
    difference = currentStart - step;
  }
  return [Math.max(difference, lo - 1), currentStart];
};

/** From `a`, where `holds` fails, steps up by doubling to a `b` where it holds (or `hi`). */
const gallopUp = (
  holds: (k: number) => boolean,
  start: number,
  hi: number,
): readonly [number, number] => {
  let currentStart = start;
  let step = 1;
  let sum = currentStart + step;
  while (sum < hi && !holds(sum)) {
    currentStart = sum;
    step *= 2;
    sum = currentStart + step;
  }
  return [currentStart, Math.min(sum, hi)];
};

/** The smallest `k` in `(a, b]` with `holds(k)`, given it fails at `a` and holds at `b`. */
const bisect = (holds: (k: number) => boolean, aIn: number, bIn: number): number => {
  let currentAIn = aIn;
  let currentBIn = bIn;
  while (currentBIn - currentAIn > 1) {
    const whole = Math.floor(currentAIn + (currentBIn - currentAIn) / 2);
    if (holds(whole)) currentBIn = whole;
    else currentAIn = whole;
  }
  return currentBIn;
};

/**
 * The `x` in `[lo, hi]` where the increasing `f` crosses `target`, by Brent's
 * method; widens an infinite bracket by doubling first. Without a crossing, the
 * end nearer the target.
 */
export const crossing = (
  transform: (x: number) => number,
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
    while (transform(lo) > target && Number.isFinite(lo)) {
      width *= 2;
      lo = anchor - width;
    }
  }
  if (!Number.isFinite(hi)) {
    hi = Math.max(1, lo + 1);
    let width = 1;
    while (transform(hi) < target && Number.isFinite(hi)) {
      width *= 2;
      hi = lo + width;
    }
  }
  const result = brent(
    (value) => transform(value) - target,
    lo,
    hi,
    1e-15 * Math.max(1, Math.abs(lo), Math.abs(hi)),
  );
  if (result.converged) return result.root;
  // Rounding can leave both ends on one side of a target that one of them meets.
  return transform(hi) <= target ? hi : transform(lo) >= target ? lo : Number.NaN;
};

/**
 * `∫₀¹ g(u) du` by tanh–sinh quadrature, which tolerates integrable
 * singularities at the ends. `g` receives both `u` and `1 − u`, so it can work
 * from whichever end is nearer without rounding.
 */
export const tanhSinh = (next: (u: number, oneMinusU: number) => number): number => {
  const quotient = 1 / 32;
  let sum = 0;
  for (let row = -160; row <= 160; row++) {
    const firstProduct = row * quotient;
    const secondProduct = (Math.PI / 2) * Math.sinh(firstProduct);
    const cosh = Math.cosh(secondProduct);
    // u = (1 + tanh s) / 2, computed from whichever end is nearer.
    const exponential = Math.exp(-2 * Math.abs(secondProduct));
    const small = exponential / (1 + exponential);
    const difference = secondProduct < 0 ? small : 1 - small;
    const oneMinusU = secondProduct < 0 ? 1 - small : small;
    if (small === 0) continue;
    const weight = (quotient * (Math.PI / 4) * Math.cosh(firstProduct)) / (cosh * cosh);
    const value = next(difference, oneMinusU);
    if (Number.isFinite(value)) sum += weight * value;
  }
  return sum;
};

/** `Σ f(k)` for integers `k` from `lo` to `hi`. */
export const sumOver = (lo: number, hi: number, transform: (k: number) => number): number => {
  let sum = 0;
  for (let inner = lo; inner <= hi; inner++) sum += transform(inner);
  return sum;
};

/** The mass function's running sum from `lo` up to `k`, by direct evaluation. */
export const massBetween = (logMass: (k: number) => number, lo: number, hi: number): number =>
  sumOver(lo, hi, (count) => Math.exp(logMass(count)));

/** A root search's outcome. */
export interface Iterated {
  readonly x: number;
  readonly iterations: number;
  readonly converged: boolean;
}

/** Bisection on a bracket whose ends differ in sign, to within `tolerance`. */
export const bisection = (
  transform: (x: number) => number,
  loIn: number,
  hiIn: number,
  tolerance: number,
  maxIterations: number,
): Iterated => {
  let lo = loIn;
  let hi = hiIn;
  let fLo = transform(lo);
  for (let row = 1; row <= maxIterations; row++) {
    const mid = lo + (hi - lo) / 2;
    const fMid = transform(mid);
    if (fMid === 0 || (hi - lo) / 2 <= tolerance)
      return { x: mid, iterations: row, converged: true };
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
  secondCallback: (x: number) => number,
  x0: number,
  tolerance: number,
  maxIterations: number,
): Iterated => {
  let currentX0 = x0;
  for (let row = 1; row <= maxIterations; row++) {
    const next = secondCallback(currentX0);
    if (!Number.isFinite(next)) return { x: next, iterations: row, converged: false };
    if (Math.abs(next - currentX0) <= tolerance * Math.max(1, Math.abs(next))) {
      return { x: next, iterations: row, converged: true };
    }
    currentX0 = next;
  }
  return { x: currentX0, iterations: maxIterations, converged: false };
};
