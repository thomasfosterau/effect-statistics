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
  transform: (x: number) => number,
  lower: number,
  upper: number,
  tolerance: number,
  maxIterations: number,
): ScalarOutcome => {
  let currentLower = lower;
  let currentUpper = upper;
  let sum = currentLower + CGOLD * (currentUpper - currentLower);
  let weight = sum;
  let value = sum;
  let fx = transform(sum);
  let fw = fx;
  let fv = fx;
  let dimensions = 0;
  let exponent = 0;
  for (let row = 1; row <= maxIterations; row++) {
    const xm = 0.5 * (currentLower + currentUpper);
    const tol1 = tolerance * Math.abs(sum) + 1e-12;
    const tol2 = 2 * tol1;
    if (Math.abs(sum - xm) <= tol2 - 0.5 * (currentUpper - currentLower)) {
      return { x: sum, value: fx, iterations: row, stop: "converged" };
    }
    let golden = true;
    if (Math.abs(exponent) > tol1) {
      const firstProduct = (sum - weight) * (fx - fv);
      let secondProduct = (sum - value) * (fx - fw);
      let difference = (sum - value) * secondProduct - (sum - weight) * firstProduct;
      secondProduct = 2 * (secondProduct - firstProduct);
      if (secondProduct > 0) difference = -difference;
      secondProduct = Math.abs(secondProduct);
      const previous = exponent;
      exponent = dimensions;
      if (
        Math.abs(difference) < Math.abs(0.5 * secondProduct * previous) &&
        difference > secondProduct * (currentLower - sum) &&
        difference < secondProduct * (currentUpper - sum)
      ) {
        dimensions = difference / secondProduct;
        const amount = sum + dimensions;
        if (amount - currentLower < tol2 || currentUpper - amount < tol2)
          dimensions = xm >= sum ? tol1 : -tol1;
        golden = false;
      }
    }
    if (golden) {
      exponent = sum >= xm ? currentLower - sum : currentUpper - sum;
      dimensions = CGOLD * exponent;
    }
    const uniform =
      Math.abs(dimensions) >= tol1 ? sum + dimensions : sum + (dimensions >= 0 ? tol1 : -tol1);
    const fu = transform(uniform);
    if (Number.isNaN(fu)) return { x: sum, value: fx, iterations: row, stop: "notFinite" };
    if (fu <= fx) {
      if (uniform >= sum) currentLower = sum;
      else currentUpper = sum;
      value = weight;
      fv = fw;
      weight = sum;
      fw = fx;
      sum = uniform;
      fx = fu;
    } else {
      if (uniform < sum) currentLower = uniform;
      else currentUpper = uniform;
      if (fu <= fw || weight === sum) {
        value = weight;
        fv = fw;
        weight = uniform;
        fw = fu;
      } else if (fu <= fv || value === sum || value === weight) {
        value = uniform;
        fv = fu;
      }
    }
  }
  return { x: sum, value: fx, iterations: maxIterations, stop: "maxIterations" };
};

/** Indices of `values` in ascending order (insertion sort: the simplex is small). */
const order = (values: Float64Array, index: Uint32Array): void => {
  for (let row = 1; row < index.length; row++) {
    const indexEntry = index[row]!;
    let difference = row - 1;
    while (difference >= 0 && values[index[difference]!]! > values[indexEntry]!) {
      index[difference + 1] = index[difference]!;
      difference--;
    }
    index[difference + 1] = indexEntry;
  }
};

/** `out = c + t·(c − p)`. */
const along = (
  out: Float64Array,
  coefficients: Float64Array,
  probabilities: Float64Array,
  point: number,
): Float64Array => {
  for (let row = 0; row < out.length; row++)
    out[row] = coefficients[row]! + point * (coefficients[row]! - probabilities[row]!);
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
  for (let inner = 1; inner < simplex.length; inner++) {
    const simplexEntry = simplex[index[inner]!]!;
    if (Math.abs(values[index[inner]!]! - fBest) > tolerance * Math.max(1, Math.abs(fBest))) {
      return false;
    }
    for (let row = 0; row < simplexEntry.length; row++) {
      if (Math.abs(simplexEntry[row]! - best[row]!) > tolerance * Math.max(1, Math.abs(best[row]!)))
        return false;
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
  transform: (x: Float64Array) => number,
  x0: Float64Array,
  tolerance: number,
  maxIterations: number,
): Outcome => {
  const count = x0.length;
  const simplex = globalThis.Array.from({ length: count + 1 }, (_, position) => {
    const singular = Float64Array.from(x0);
    if (position > 0) {
      const value = singular[position - 1]!;
      singular[position - 1] = value === 0 ? 0.00025 : 1.05 * value;
    }
    return singular;
  });
  const values = Float64Array.from(simplex, (singular) => transform(singular));
  let evaluations = count + 1;
  const index = Uint32Array.from({ length: count + 1 }, (_, row) => row);
  const centroid = new Float64Array(count);
  const reflected = new Float64Array(count);
  const trial = new Float64Array(count);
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
    const worst = index[count]!;
    centroid.fill(0);
    for (let inner = 0; inner < count; inner++) {
      const simplexEntry = simplex[index[inner]!]!;
      for (let row = 0; row < count; row++) centroid[row]! += simplexEntry[row]! / count;
    }
    const fr = transform(along(reflected, centroid, simplex[worst]!, 1));
    evaluations++;
    const fBest = values[index[0]!]!;
    const fSecond = values[index[count - 1]!]!;
    if (fr < fBest) {
      const fe = transform(along(trial, centroid, simplex[worst]!, 2));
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
      ? transform(along(trial, centroid, simplex[worst]!, 0.5))
      : transform(along(trial, centroid, simplex[worst]!, -0.5));
    evaluations++;
    if (fc < (outside ? fr : values[worst]!)) {
      simplex[worst]!.set(trial);
      values[worst] = fc;
      continue;
    }
    const best = simplex[index[0]!]!;
    for (let inner = 1; inner <= count; inner++) {
      const simplexEntry = simplex[index[inner]!]!;
      for (let row = 0; row < count; row++)
        simplexEntry[row] = best[row]! + 0.5 * (simplexEntry[row]! - best[row]!);
      values[index[inner]!] = transform(simplexEntry);
      evaluations++;
    }
    if (!Number.isFinite(values[index[0]!]!)) return finish(it, "notFinite");
  }
  order(values, index);
  return finish(maxIterations, "maxIterations");
};

export const dot = (left: Float64Array, right: Float64Array): number => {
  let scale = 0;
  for (let row = 0; row < left.length; row++) scale += left[row]! * right[row]!;
  return scale;
};

const maxAbs = (matrix: Float64Array): number => {
  let size = 0;
  for (let row = 0; row < matrix.length; row++) size = Math.max(size, Math.abs(matrix[row]!));
  return size;
};

/** The minimiser of the cubic through `(a, fa, da)` and `(b, fb, db)`, kept inside the interval. */
const cubicStep = (
  first: number,
  fa: number,
  da: number,
  second: number,
  fb: number,
  db: number,
) => {
  const d1 = da + db - (3 * (fa - fb)) / (first - second);
  const radicand = d1 * d1 - da * db;
  const lo = Math.min(first, second);
  const hi = Math.max(first, second);
  if (radicand >= 0) {
    const d2 = Math.sign(second - first) * Math.sqrt(radicand);
    const difference = second - (second - first) * ((db + d2 - d1) / (db - da + 2 * d2));
    if (
      Number.isFinite(difference) &&
      difference > lo + 0.1 * (hi - lo) &&
      difference < hi - 0.1 * (hi - lo)
    )
      return difference;
  }
  return (first + second) / 2;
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
  armijo: (linePoint) => linePoint.value <= start.value + 1e-4 * linePoint.alpha * start.slope,
  curvature: (linePoint) => Math.abs(linePoint.slope) <= -0.9 * start.slope,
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
  for (let row = 0; row < 50; row++) {
    const alpha = cubicStep(lo.alpha, lo.value, lo.slope, hi.alpha, hi.value, hi.slope);
    const linePoint = phi(alpha);
    if (
      !Number.isFinite(linePoint.value) ||
      !tests.armijo(linePoint) ||
      linePoint.value >= lo.value
    ) {
      hi = linePoint;
    } else {
      if (tests.curvature(linePoint)) return Option.some(linePoint);
      if (linePoint.slope * (hi.alpha - lo.alpha) >= 0) hi = lo;
      lo = linePoint;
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
  for (let row = 0; row < 50; row++) {
    const linePoint = phi(alpha);
    if (
      !Number.isFinite(linePoint.value) ||
      !tests.armijo(linePoint) ||
      (row > 0 && linePoint.value >= previous.value)
    ) {
      return zoom(phi, tests, previous, linePoint);
    }
    if (tests.curvature(linePoint)) return Option.some(linePoint);
    if (linePoint.slope >= 0) return zoom(phi, tests, linePoint, previous);
    previous = linePoint;
    alpha *= 2;
  }
  return Option.none();
};

/** Two-loop recursion: `out = −H·g` for the L-BFGS inverse Hessian `H`. */
const twoLoop = (
  gradient: Float64Array,
  singular: ReadonlyArray<Float64Array>,
  responses: ReadonlyArray<Float64Array>,
  rho: ReadonlyArray<number>,
  out: Float64Array,
): Float64Array => {
  const count = singular.length;
  const alphas = new Float64Array(count);
  out.set(gradient);
  for (let inner = count - 1; inner >= 0; inner--) {
    alphas[inner] = rho[inner]! * dot(singular[inner]!, out);
    const yk = responses[inner]!;
    for (let row = 0; row < out.length; row++) out[row]! -= alphas[inner]! * yk[row]!;
  }
  if (count > 0) {
    const gamma =
      dot(singular[count - 1]!, responses[count - 1]!) /
      dot(responses[count - 1]!, responses[count - 1]!);
    for (let row = 0; row < out.length; row++) out[row]! *= gamma;
  }
  for (let inner = 0; inner < count; inner++) {
    const beta = rho[inner]! * dot(responses[inner]!, out);
    const sk = singular[inner]!;
    for (let row = 0; row < out.length; row++) out[row]! += (alphas[inner]! - beta) * sk[row]!;
  }
  for (let row = 0; row < out.length; row++) out[row] = -out[row]!;
  return out;
};

const outcome = (
  design: Float64Array,
  value: number,
  gradient: Float64Array,
  iterations: number,
  evaluations: number,
  stop: Stop,
): Outcome => ({ x: design, value, gradient, iterations, evaluations, stop });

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
  const count = x0.length;
  let design = Float64Array.from(x0);
  let gradient = new Float64Array(count);
  let value = objective(design, gradient);
  let evaluations = 1;
  const singular: Array<Float64Array> = [];
  const responses: Array<Float64Array> = [];
  const rho: Array<number> = [];
  const direction = new Float64Array(count);
  const trial = new Float64Array(count);
  const trialGradient = new Float64Array(count);
  const finish = (iterations: number, stop: Stop): Outcome =>
    outcome(design, value, gradient, iterations, evaluations, stop);
  if (!Number.isFinite(value)) return finish(0, "notFinite");
  observe(design, gradient);
  for (let it = 1; it <= settings.maxIterations; it++) {
    if (maxAbs(gradient) <= settings.gradientTolerance) return finish(it - 1, "converged");
    twoLoop(gradient, singular, responses, rho, direction);
    let slope = dot(gradient, direction);
    if (!(slope < 0)) {
      // The curvature pairs lost positive definiteness: restart along −g.
      singular.length = 0;
      responses.length = 0;
      rho.length = 0;
      for (let row = 0; row < count; row++) direction[row] = -gradient[row]!;
      slope = dot(gradient, direction);
    }
    let lastAlpha = Number.NaN;
    const phi = (alpha: number): LinePoint => {
      for (let row = 0; row < count; row++) trial[row] = design[row]! + alpha * direction[row]!;
      const objectiveValue = objective(trial, trialGradient);
      evaluations++;
      lastAlpha = alpha;
      return { alpha, value: objectiveValue, slope: dot(trialGradient, direction) };
    };
    const alpha0 = Array.isReadonlyArrayEmpty(singular)
      ? Math.min(1, 1 / Math.max(maxAbs(gradient), EPS))
      : 1;
    const step = wolfe(phi, { alpha: 0, value, slope }, alpha0);
    if (Option.isNone(step)) return finish(it, "lineSearch");
    if (lastAlpha !== step.value.alpha) phi(step.value.alpha);
    const sk = new Float64Array(count);
    const yk = new Float64Array(count);
    for (let row = 0; row < count; row++) {
      sk[row] = trial[row]! - design[row]!;
      yk[row] = trialGradient[row]! - gradient[row]!;
    }
    const sy = dot(sk, yk);
    const previous = value;
    design = Float64Array.from(trial);
    gradient = Float64Array.from(trialGradient);
    value = step.value.value;
    observe(design, gradient);
    if (sy > EPS * dot(yk, yk)) {
      if (singular.length === memory) {
        singular.shift();
        responses.shift();
        rho.shift();
      }
      singular.push(sk);
      responses.push(yk);
      rho.push(1 / sy);
    }
    if (maxAbs(gradient) <= settings.gradientTolerance) return finish(it, "converged");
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
const dampedCholesky = (h: Float64Array, count: number): Float64Array => {
  let minDiagonal = Infinity;
  let scale = 0;
  for (let row = 0; row < count; row++) {
    minDiagonal = Math.min(minDiagonal, h[row * count + row]!);
    scale = Math.max(scale, Math.abs(h[row * count + row]!));
  }
  let tau = minDiagonal > 0 ? 0 : -minDiagonal + 1e-3 * Math.max(scale, 1);
  const shifted = new Float64Array(h.length);
  for (;;) {
    shifted.set(h);
    for (let row = 0; row < count; row++) shifted[row * count + row]! += tau;
    const factor = Linalg.cholesky(shifted, count);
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
  const count = x0.length;
  const design = Float64Array.from(x0);
  const gradient = new Float64Array(count);
  const hessian = new Float64Array(count * count);
  let value = objective(design, gradient, hessian);
  let evaluations = 1;
  const trial = new Float64Array(count);
  const trialGradient = new Float64Array(count);
  const trialHessian = new Float64Array(count * count);
  const finish = (iterations: number, stop: Stop) => ({
    ...outcome(design, value, gradient, iterations, evaluations, stop),
    hessian,
  });
  if (!Number.isFinite(value)) return finish(0, "notFinite");
  for (let it = 1; it <= settings.maxIterations; it++) {
    if (maxAbs(gradient) <= settings.gradientTolerance) return finish(it - 1, "converged");
    const dampedCholeskyResult = dampedCholesky(hessian, count);
    const direction = Linalg.backSubstituteTransposed(
      dampedCholeskyResult,
      count,
      Linalg.forwardSubstitute(
        dampedCholeskyResult,
        count,
        Float64Array.from(gradient, (index) => -index),
      ),
    );
    const slope = dot(gradient, direction);
    let alpha = 1;
    let accepted = false;
    for (let inner = 0; inner < 60; inner++) {
      for (let row = 0; row < count; row++) trial[row] = design[row]! + alpha * direction[row]!;
      const objectiveValue = objective(trial, trialGradient, trialHessian);
      evaluations++;
      if (Number.isFinite(objectiveValue) && objectiveValue <= value + 1e-4 * alpha * slope) {
        const previous = value;
        design.set(trial);
        gradient.set(trialGradient);
        hessian.set(trialHessian);
        value = objectiveValue;
        accepted = true;
        if (
          maxAbs(gradient) > settings.gradientTolerance &&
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
    maxAbs(gradient) <= settings.gradientTolerance ? "converged" : "maxIterations",
  );
};

/** Central differences of `transform` at `design` into `out`, each step `relative · max(1, |xᵢ|)`. */
export const centralDifference = (
  transform: (x: Float64Array) => number,
  design: ArrayLike<number>,
  relative: number,
  out: Float64Array,
): Float64Array => {
  const point = Float64Array.from(design);
  for (let row = 0; row < point.length; row++) {
    const xi = point[row]!;
    const product = relative * Math.max(1, Math.abs(xi));
    point[row] = xi + product;
    const up = transform(point);
    point[row] = xi - product;
    const down = transform(point);
    point[row] = xi;
    out[row] = (up - down) / (2 * product);
  }
  return out;
};
