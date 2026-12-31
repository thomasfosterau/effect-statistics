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

const check = (ratio: number, tau: number) => (ratio >= 0 ? tau * ratio : (tau - 1) * ratio);

/** `β` with `X_h β = y_h`, and the LU of `X_h`. */
const solveBasis = (
  design: Float64Array,
  responses: ArrayLike<number>,
  parameters: number,
  basis: Int32Array,
) => {
  const matrix = new Float64Array(parameters * parameters);
  for (let row = 0; row < parameters; row++)
    for (let column = 0; column < parameters; column++)
      matrix[row * parameters + column] = design[basis[row]! * parameters + column]!;
  const field = Linalg.lu(matrix, parameters);
  if (field.singular) return Option.none();
  const beta = Linalg.luSolve(
    field,
    Float64Array.from(basis, (row) => responses[row]!),
    1,
    new Float64Array(parameters),
  );
  return Option.some({ f: field, beta, a: matrix });
};

/** A starting basis: greedily the observations nearest the fit `start`, skipping any that add no rank. */
// fallow-ignore-next-line complexity -- Gram–Schmidt inline, to stay allocation-light
export const initialBasis = (
  design: Float64Array,
  count: number,
  parameters: number,
  residuals: Float64Array,
): Option.Option<Int32Array> => {
  const order = Array.from({ length: count }, (_, row) => row);
  order.sort(
    (left, right) => Math.abs(residuals[left]!) - Math.abs(residuals[right]!) || left - right,
  );
  const chosen: Array<number> = [];
  const orthogonal: Array<Float64Array> = [];
  for (const row of order) {
    if (chosen.length === parameters) break;
    const vector = Float64Array.from(design.subarray(row * parameters, (row + 1) * parameters));
    for (const upper of orthogonal) {
      let dimensions = 0;
      for (let column = 0; column < parameters; column++)
        dimensions += upper[column]! * vector[column]!;
      for (let column = 0; column < parameters; column++)
        vector[column] = vector[column]! - dimensions * upper[column]!;
    }
    let norm = 0;
    for (let column = 0; column < parameters; column++) norm += vector[column]! * vector[column]!;
    norm = Math.sqrt(norm);
    if (norm < 1e-8) continue;
    orthogonal.push(vector.map((code) => code / norm));
    chosen.push(row);
  }
  return chosen.length === parameters ? Option.some(Int32Array.from(chosen)) : Option.none();
};

/** Basis exchange from `start` to the `tau` regression quantile. */
// fallow-ignore-next-line complexity -- the simplex step: optimality test, direction, line search, pivot
export const solve = (
  design: Float64Array,
  responses: ArrayLike<number>,
  count: number,
  parameters: number,
  tau: number,
  start: Int32Array,
  maxIterations: number,
): Option.Option<Solution> => {
  const basis = Int32Array.from(start);
  const inBasis = new Uint8Array(count);
  for (const row of basis) inBasis[row] = 1;
  const residuals = new Float64Array(count);
  const directions = new Float64Array(count);
  // The side a zero residual is on: where it left the basis, else above. This keeps degenerate pivots consistent.
  const side = new Int8Array(count).fill(1);
  const above = (row: number) =>
    residuals[row]! > EPS || (residuals[row]! >= -EPS && side[row]! > 0);
  for (let iteration = 0; iteration < maxIterations; iteration++) {
    const solved = solveBasis(design, responses, parameters, basis);
    if (Option.isNone(solved)) return Option.none();
    const { f: field, beta, a: matrix } = solved.value;
    const gradient = new Float64Array(parameters);
    let objective = 0;
    for (let row = 0; row < count; row++) {
      let fit = 0;
      for (let column = 0; column < parameters; column++)
        fit += design[row * parameters + column]! * beta[column]!;
      residuals[row] = responses[row]! - fit;
      objective += check(residuals[row]!, tau);
      if (inBasis[row]) continue;
      const psi = above(row) ? tau : tau - 1;
      for (let column = 0; column < parameters; column++)
        gradient[column] = gradient[column]! + psi * design[row * parameters + column]!;
    }
    // d solves X_hᵀ d = −g: the basis observations' subgradients.
    const at = new Float64Array(parameters * parameters);
    for (let row = 0; row < parameters; row++)
      for (let column = 0; column < parameters; column++)
        at[row * parameters + column] = matrix[column * parameters + row]!;
    const ft = Linalg.lu(at, parameters);
    const luSolveResult = Linalg.luSolve(
      ft,
      gradient.map((value) => -value),
      1,
      new Float64Array(parameters),
    );
    let worst = -1;
    let violation = EPS;
    let sign = 0;
    // Bland's rule (the violating observation with the smallest index) so degenerate vertices can't cycle.
    for (let column = 0; column < parameters; column++) {
      const over = luSolveResult[column]! - tau;
      const under = tau - 1 - luSolveResult[column]!;
      if (Math.max(over, under) <= EPS) continue;
      if (worst >= 0 && basis[column]! > basis[worst]!) continue;
      worst = column;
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
    const elements = new Float64Array(parameters);
    elements[worst] = -sign;
    const delta = Linalg.luSolve(field, elements, 1, new Float64Array(parameters));
    const breaks: Array<number> = [];
    for (let row = 0; row < count; row++) {
      if (inBasis[row]) continue;
      let xd = 0;
      for (let column = 0; column < parameters; column++)
        xd += design[row * parameters + column]! * delta[column]!;
      directions[row] = xd;
      if (above(row) ? xd > EPS : xd < -EPS) breaks.push(row);
    }
    const ratio = (row: number) => Math.max(0, residuals[row]! / directions[row]!);
    breaks.sort((left, right) => ratio(left) - ratio(right) || left - right);
    // The objective's slope along the move starts at −violation and rises at each residual crossing zero.
    let slope = -violation;
    let entering = -1;
    for (const row of breaks) {
      slope += Math.abs(directions[row]!);
      if (slope >= 0) {
        entering = row;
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
