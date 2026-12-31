/**
 * Linear mixed models by penalised least squares, as lme4's `lmer`: for
 * each `θ`, solve for `(u, β)` with the sparse factor of `ΛᵀZᵀZΛ + I` and
 * return the profiled (RE)ML deviance. The factor is block-structured: the
 * largest grouping factor's block is block-diagonal (one small block per
 * level), and only the remaining factors' block is dense, through its
 * Schur complement.
 *
 * @internal
 */

import * as Option from "effect/Option";
import * as Linalg from "./linalg.ts";
import { type Factor, positions, zLambda } from "./multilevel.ts";

export interface Data {
  readonly x: Float64Array;
  readonly n: number;
  readonly p: number;
  /** The response less any offset. */
  readonly y: Float64Array;
  readonly factors: ReadonlyArray<Factor>;
  readonly q: number;
  /** The factor whose block is block-diagonal. */
  readonly leading: number;
  /** `u` index → position in the factorisation: the leading factor's first. */
  readonly slot: Int32Array;
  readonly q1: number;
  readonly xtx: Float64Array;
  readonly xty: Float64Array;
}

export const prepare = (
  values: Float64Array,
  count: number,
  columns: number,
  responses: Float64Array,
  factors: ReadonlyArray<Factor>,
  basisStart: number,
): Data => {
  let leading = 0;
  for (let inner = 1; inner < factors.length; inner++)
    if (factors[inner]!.levels * factors[inner]!.r > factors[leading]!.levels * factors[leading]!.r)
      leading = inner;
  const lead = factors[leading]!;
  const q1 = lead.levels * lead.r;
  const slot = new Int32Array(basisStart);
  let next = q1;
  for (let inner = 0; inner < basisStart; inner++) {
    const inLead = inner >= lead.start && inner < lead.start + q1;
    slot[inner] = inLead ? inner - lead.start : next++;
  }
  const xtx = new Float64Array(columns * columns);
  const xty = new Float64Array(columns);
  for (let row = 0; row < count; row++)
    for (let index = 0; index < columns; index++) {
      const xa = values[row * columns + index]!;
      xty[index] = xty[index]! + xa * responses[row]!;
      for (let other = 0; other < columns; other++)
        xtx[index * columns + other] =
          xtx[index * columns + other]! + xa * values[row * columns + other]!;
    }
  return {
    x: values,
    n: count,
    p: columns,
    y: responses,
    factors,
    q: basisStart,
    leading,
    slot,
    q1,
    xtx,
    xty,
  };
};

/** The solution and profiled deviance at one `θ`. */
export interface Solution {
  readonly beta: Float64Array;
  /** Spherical random effects, in `u`'s own order. */
  readonly u: Float64Array;
  /** `|y − Xβ − ZΛu|² + |u|²`. */
  readonly pwrss: number;
  /** `log |L|²`. */
  readonly logDetL: number;
  /** `log |R_X|²`. */
  readonly logDetRX: number;
  /** `(XᵀX − R_ZXᵀR_ZX)⁻¹`: `β`'s covariance over `σ²`. */
  readonly unscaledCovariance: Float64Array;
  readonly deviance: number;
}

interface Factorised {
  /** The leading factor's diagonal blocks' Cholesky factors, `levels × r × r`. */
  readonly blocks: Float64Array;
  /** `L_D⁻¹ C`, `q1 × q2`. */
  readonly c: Float64Array;
  /** The Schur complement's Cholesky factor, `q2 × q2`. */
  readonly s: Float64Array;
  readonly logDet: number;
}

/** Accumulates `ΛᵀZᵀZΛ + I` in its three blocks, `ΛᵀZᵀX` and `ΛᵀZᵀy`, in slot order. */
// fallow-ignore-next-line complexity -- one pass over the rows, scattering into three blocks
const assemble = (data: Data, theta: Float64Array) => {
  const { n: count, p: columns, q: basisStart, q1, slot } = data;
  const lead = data.factors[data.leading]!;
  const leadR = lead.r;
  const q2 = basisStart - q1;
  const zLambdaResult = zLambda(data.factors, count, theta);
  const width = data.factors.reduce((total, factor) => total + factor.r, 0);
  const at = new Int32Array(width);
  const blocks = new Float64Array(lead.levels * leadR * leadR);
  const coefficients = new Float64Array(q1 * q2);
  const offDiagonal = new Float64Array(q2 * q2);
  const vtx = new Float64Array(basisStart * columns);
  const vty = new Float64Array(basisStart);
  for (let level = 0; level < lead.levels; level++)
    for (let index = 0; index < leadR; index++)
      blocks[level * leadR * leadR + index * leadR + index] = 1;
  for (let inner = 0; inner < q2; inner++) offDiagonal[inner * q2 + inner] = 1;
  for (let row = 0; row < count; row++) {
    positions(data.factors, row, at);
    for (let index = 0; index < width; index++) {
      if (at[index]! < 0) continue;
      const sa = slot[at[index]!]!;
      const va = zLambdaResult[row * width + index]!;
      vty[sa] = vty[sa]! + va * data.y[row]!;
      for (let column = 0; column < columns; column++)
        vtx[sa * columns + column] =
          vtx[sa * columns + column]! + va * data.x[row * columns + column]!;
      for (let other = 0; other < width; other++) {
        if (at[other]! < 0) continue;
        const sb = slot[at[other]!]!;
        const product = va * zLambdaResult[row * width + other]!;
        if (sa < q1 && sb < q1) {
          const level = Math.floor(sa / leadR);
          blocks[level * leadR * leadR + (sa % leadR) * leadR + (sb % leadR)] =
            blocks[level * leadR * leadR + (sa % leadR) * leadR + (sb % leadR)]! + product;
        } else if (sa < q1)
          coefficients[sa * q2 + sb - q1] = coefficients[sa * q2 + sb - q1]! + product;
        else if (sb >= q1)
          offDiagonal[(sa - q1) * q2 + sb - q1] = offDiagonal[(sa - q1) * q2 + sb - q1]! + product;
      }
    }
  }
  return { blocks, c: coefficients, e: offDiagonal, vtx, vty, q2, r: leadR, levels: lead.levels };
};

// fallow-ignore-next-line complexity -- block Cholesky: diagonal blocks, off-diagonal solve, Schur complement
const factorise = (parts: ReturnType<typeof assemble>, q1: number): Option.Option<Factorised> => {
  const { blocks, c: coefficients, e: offDiagonal, levels, q2, r: rank } = parts;
  let logDet = 0;
  const factors = new Float64Array(blocks.length);
  for (let level = 0; level < levels; level++) {
    const option = Linalg.cholesky(
      blocks.subarray(level * rank * rank, (level + 1) * rank * rank),
      rank,
    );
    if (Option.isNone(option)) return Option.none();
    factors.set(option.value, level * rank * rank);
    for (let index = 0; index < rank; index++)
      logDet += 2 * Math.log(option.value[index * rank + index]!);
  }
  // C̃ = L_D⁻¹·C, block row by block row.
  const ct = Float64Array.from(coefficients);
  const column = new Float64Array(rank);
  for (let level = 0; level < levels; level++) {
    const lf = factors.subarray(level * rank * rank, (level + 1) * rank * rank);
    for (let innerIndex = 0; innerIndex < q2; innerIndex++) {
      for (let index = 0; index < rank; index++)
        column[index] = ct[(level * rank + index) * q2 + innerIndex]!;
      Linalg.forwardSubstitute(lf, rank, column);
      for (let index = 0; index < rank; index++)
        ct[(level * rank + index) * q2 + innerIndex] = column[index]!;
    }
  }
  const schur = Float64Array.from(offDiagonal);
  for (let index = 0; index < q2; index++)
    for (let other = 0; other <= index; other++) {
      let accumulated = 0;
      for (let inner = 0; inner < q1; inner++)
        accumulated += ct[inner * q2 + index]! * ct[inner * q2 + other]!;
      schur[index * q2 + other] = schur[index * q2 + other]! - accumulated;
      schur[other * q2 + index] = schur[index * q2 + other]!;
    }
  const ls = Linalg.cholesky(schur, q2);
  if (Option.isNone(ls)) return Option.none();
  for (let index = 0; index < q2; index++) logDet += 2 * Math.log(ls.value[index * q2 + index]!);
  return Option.some({ blocks: factors, c: ct, s: ls.value, logDet });
};

/** `L⁻¹·b` in place, for `rightHandSide` of `q` entries in slot order. */
const solveLower = (
  factorised: Factorised,
  rank: number,
  levels: number,
  q1: number,
  q2: number,
  rightHandSide: Float64Array,
): void => {
  for (let level = 0; level < levels; level++)
    Linalg.forwardSubstitute(
      factorised.blocks.subarray(level * rank * rank, (level + 1) * rank * rank),
      rank,
      rightHandSide.subarray(level * rank, (level + 1) * rank),
    );
  const tail = rightHandSide.subarray(q1);
  for (let column = 0; column < q2; column++) {
    let accumulated = 0;
    for (let inner = 0; inner < q1; inner++)
      accumulated += factorised.c[inner * q2 + column]! * rightHandSide[inner]!;
    tail[column] = tail[column]! - accumulated;
  }
  Linalg.forwardSubstitute(factorised.s, q2, tail);
};

/** `L⁻ᵀ·b` in place. */
const solveUpper = (
  factorised: Factorised,
  rank: number,
  levels: number,
  q1: number,
  q2: number,
  rightHandSide: Float64Array,
): void => {
  const tail = rightHandSide.subarray(q1);
  Linalg.backSubstituteTransposed(factorised.s, q2, tail);
  for (let inner = 0; inner < q1; inner++) {
    let accumulated = 0;
    for (let column = 0; column < q2; column++)
      accumulated += factorised.c[inner * q2 + column]! * tail[column]!;
    rightHandSide[inner] = rightHandSide[inner]! - accumulated;
  }
  for (let level = 0; level < levels; level++)
    Linalg.backSubstituteTransposed(
      factorised.blocks.subarray(level * rank * rank, (level + 1) * rank * rank),
      rank,
      rightHandSide.subarray(level * rank, (level + 1) * rank),
    );
};

/** Solves the penalised least squares at `θ` and evaluates the profiled deviance. */
// fallow-ignore-next-line complexity -- lme4's PLS steps in sequence
export const solve = (data: Data, theta: Float64Array, reml: boolean): Option.Option<Solution> => {
  const { n: count, p: columns, q: basisStart, q1 } = data;
  const parts = assemble(data, theta);
  const { levels, q2, r: rank } = parts;
  return Option.flatMap(factorise(parts, q1), (factorised) => {
    const cu = Float64Array.from(parts.vty);
    solveLower(factorised, rank, levels, q1, q2, cu);
    // R_ZX = L⁻¹·ΛᵀZᵀX, column by column.
    const rzx = new Float64Array(basisStart * columns);
    const col = new Float64Array(basisStart);
    for (let column = 0; column < columns; column++) {
      for (let inner = 0; inner < basisStart; inner++)
        col[inner] = parts.vtx[inner * columns + column]!;
      solveLower(factorised, rank, levels, q1, q2, col);
      for (let inner = 0; inner < basisStart; inner++) rzx[inner * columns + column] = col[inner]!;
    }
    const matrix = Float64Array.from(data.xtx);
    const rhs = Float64Array.from(data.xty);
    for (let index = 0; index < columns; index++) {
      for (let inner = 0; inner < basisStart; inner++)
        rhs[index] = rhs[index]! - rzx[inner * columns + index]! * cu[inner]!;
      for (let other = 0; other < columns; other++) {
        let accumulated = 0;
        for (let inner = 0; inner < basisStart; inner++)
          accumulated += rzx[inner * columns + index]! * rzx[inner * columns + other]!;
        matrix[index * columns + other] = matrix[index * columns + other]! - accumulated;
      }
    }
    return Option.map(Linalg.cholesky(matrix, columns), (rx) => {
      const beta = Linalg.backSubstituteTransposed(
        rx,
        columns,
        Linalg.forwardSubstitute(rx, columns, Float64Array.from(rhs)),
      );
      const slotted = Float64Array.from(cu, (index, inner) => {
        let accumulated = index;
        for (let column = 0; column < columns; column++)
          accumulated -= rzx[inner * columns + column]! * beta[column]!;
        return accumulated;
      });
      solveUpper(factorised, rank, levels, q1, q2, slotted);
      const upper = Float64Array.from(
        { length: basisStart },
        (_, index) => slotted[data.slot[index]!]!,
      );
      const pwrss = penalisedResiduals(data, theta, beta, upper);
      let logDetRX = 0;
      for (let index = 0; index < columns; index++)
        logDetRX += 2 * Math.log(rx[index * columns + index]!);
      const identity = new Float64Array(columns * columns);
      for (let index = 0; index < columns; index++) identity[index * columns + index] = 1;
      const unscaledCovariance = new Float64Array(columns * columns);
      for (let column = 0; column < columns; column++) {
        const sliceResult = identity.slice(column * columns, (column + 1) * columns);
        const sol = Linalg.backSubstituteTransposed(
          rx,
          columns,
          Linalg.forwardSubstitute(rx, columns, sliceResult),
        );
        for (let index = 0; index < columns; index++)
          unscaledCovariance[index * columns + column] = sol[index]!;
      }
      const dof = reml ? count - columns : count;
      const deviance =
        factorised.logDet +
        (reml ? logDetRX : 0) +
        dof * (1 + Math.log((2 * Math.PI * pwrss) / dof));
      return {
        beta,
        u: upper,
        pwrss,
        logDetL: factorised.logDet,
        logDetRX,
        unscaledCovariance,
        deviance,
      };
    });
  });
};

/** `|y − Xβ − ZΛu|² + |u|²`, and the fitted values into `fitted` when given. */
export const penalisedResiduals = (
  data: Data,
  theta: Float64Array,
  beta: Float64Array,
  upper: Float64Array,
  fitted?: Float64Array,
): number => {
  const { n: count, p: columns } = data;
  const zLambdaResult = zLambda(data.factors, count, theta);
  const width = data.factors.reduce((result, factor) => result + factor.r, 0);
  const at = new Int32Array(width);
  let total = 0;
  for (let inner = 0; inner < upper.length; inner++) total += upper[inner]! * upper[inner]!;
  for (let row = 0; row < count; row++) {
    positions(data.factors, row, at);
    let mu = 0;
    for (let column = 0; column < columns; column++)
      mu += data.x[row * columns + column]! * beta[column]!;
    for (let index = 0; index < width; index++)
      if (at[index]! >= 0) mu += zLambdaResult[row * width + index]! * upper[at[index]!]!;
    if (fitted !== undefined) fitted[row] = mu;
    const difference = data.y[row]! - mu;
    total += difference * difference;
  }
  return total;
};
