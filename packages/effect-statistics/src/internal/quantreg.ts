/**
 * Exact quantile regression by basis exchange (the simplex method on the
 * least absolute deviations problem, as Barrodale and Roberts): from a basis
 * of `p` observations fitted exactly, move to a neighbouring basis by an
 * exact line search over the residuals' breakpoints until the subgradient
 * condition holds.
 *
 * @internal
 */

import * as Option from "effect/Option";
import * as Linalg from "./linalg.ts";

const EPS = 1e-10;

export interface Solution {
  readonly coefficients: Float64Array;
  /** The observations fitted exactly. */
  readonly basis: Int32Array;
  readonly objective: number;
  readonly iterations: number;
  readonly converged: boolean;
}

const check = (r: number, tau: number) => (r >= 0 ? tau * r : (tau - 1) * r);

/** `β` with `X_h β = y_h`, and the LU of `X_h`. */
const solveBasis = (x: Float64Array, y: ArrayLike<number>, p: number, basis: Int32Array) => {
  const a = new Float64Array(p * p);
  for (let r = 0; r < p; r++) for (let c = 0; c < p; c++) a[r * p + c] = x[basis[r]! * p + c]!;
  const f = Linalg.lu(a, p);
  if (f.singular) return Option.none();
  const beta = Linalg.luSolve(
    f,
    Float64Array.from(basis, (i) => y[i]!),
    1,
    new Float64Array(p),
  );
  return Option.some({ f, beta, a });
};

/** A starting basis: greedily the observations nearest the fit `start`, skipping any that add no rank. */
// fallow-ignore-next-line complexity -- Gram–Schmidt inline, to stay allocation-light
export const initialBasis = (
  x: Float64Array,
  n: number,
  p: number,
  residuals: Float64Array,
): Option.Option<Int32Array> => {
  const order = Array.from({ length: n }, (_, i) => i);
  order.sort((a, b) => Math.abs(residuals[a]!) - Math.abs(residuals[b]!) || a - b);
  const chosen: Array<number> = [];
  const q: Array<Float64Array> = [];
  for (const i of order) {
    if (chosen.length === p) break;
    const v = Float64Array.from(x.subarray(i * p, (i + 1) * p));
    for (const u of q) {
      let d = 0;
      for (let c = 0; c < p; c++) d += u[c]! * v[c]!;
      for (let c = 0; c < p; c++) v[c] = v[c]! - d * u[c]!;
    }
    let norm = 0;
    for (let c = 0; c < p; c++) norm += v[c]! * v[c]!;
    norm = Math.sqrt(norm);
    if (norm < 1e-8) continue;
    q.push(v.map((c) => c / norm));
    chosen.push(i);
  }
  return chosen.length === p ? Option.some(Int32Array.from(chosen)) : Option.none();
};

/** Basis exchange from `start` to the `tau` regression quantile. */
// fallow-ignore-next-line complexity -- the simplex step: optimality test, direction, line search, pivot
export const solve = (
  x: Float64Array,
  y: ArrayLike<number>,
  n: number,
  p: number,
  tau: number,
  start: Int32Array,
  maxIterations: number,
): Option.Option<Solution> => {
  const basis = Int32Array.from(start);
  const inBasis = new Uint8Array(n);
  for (const i of basis) inBasis[i] = 1;
  const residuals = new Float64Array(n);
  const directions = new Float64Array(n);
  // The side a zero residual is on: where it left the basis, else above. This keeps degenerate pivots consistent.
  const side = new Int8Array(n).fill(1);
  const above = (i: number) => residuals[i]! > EPS || (residuals[i]! >= -EPS && side[i]! > 0);
  for (let iteration = 0; iteration < maxIterations; iteration++) {
    const solved = solveBasis(x, y, p, basis);
    if (Option.isNone(solved)) return Option.none();
    const { f, beta, a } = solved.value;
    const g = new Float64Array(p);
    let objective = 0;
    for (let i = 0; i < n; i++) {
      let fit = 0;
      for (let c = 0; c < p; c++) fit += x[i * p + c]! * beta[c]!;
      residuals[i] = y[i]! - fit;
      objective += check(residuals[i]!, tau);
      if (inBasis[i]) continue;
      const psi = above(i) ? tau : tau - 1;
      for (let c = 0; c < p; c++) g[c] = g[c]! + psi * x[i * p + c]!;
    }
    // d solves X_hᵀ d = −g: the basis observations' subgradients.
    const at = new Float64Array(p * p);
    for (let r = 0; r < p; r++) for (let c = 0; c < p; c++) at[r * p + c] = a[c * p + r]!;
    const ft = Linalg.lu(at, p);
    const d = Linalg.luSolve(
      ft,
      g.map((v) => -v),
      1,
      new Float64Array(p),
    );
    let worst = -1;
    let violation = EPS;
    let sign = 0;
    // Bland's rule (the violating observation with the smallest index) so degenerate vertices can't cycle.
    for (let j = 0; j < p; j++) {
      const over = d[j]! - tau;
      const under = tau - 1 - d[j]!;
      if (Math.max(over, under) <= EPS) continue;
      if (worst >= 0 && basis[j]! > basis[worst]!) continue;
      worst = j;
      violation = Math.max(over, under);
      sign = over > under ? 1 : -1;
    }
    if (worst < 0)
      return Option.some({
        coefficients: beta,
        basis,
        objective,
        iterations: iteration,
        converged: true,
      });
    // Move so the leaving observation's residual becomes `sign · t`, the other basis residuals staying zero.
    const e = new Float64Array(p);
    e[worst] = -sign;
    const delta = Linalg.luSolve(f, e, 1, new Float64Array(p));
    const breaks: Array<number> = [];
    for (let i = 0; i < n; i++) {
      if (inBasis[i]) continue;
      let xd = 0;
      for (let c = 0; c < p; c++) xd += x[i * p + c]! * delta[c]!;
      directions[i] = xd;
      if (above(i) ? xd > EPS : xd < -EPS) breaks.push(i);
    }
    const ratio = (i: number) => Math.max(0, residuals[i]! / directions[i]!);
    breaks.sort((s, t) => ratio(s) - ratio(t) || s - t);
    // The objective's slope along the move starts at −violation and rises at each residual crossing zero.
    let slope = -violation;
    let entering = -1;
    for (const i of breaks) {
      slope += Math.abs(directions[i]!);
      if (slope >= 0) {
        entering = i;
        break;
      }
    }
    if (entering < 0) return Option.none();
    inBasis[basis[worst]!] = 0;
    side[basis[worst]!] = sign;
    basis[worst] = entering;
    inBasis[entering] = 1;
  }
  return Option.none();
};
