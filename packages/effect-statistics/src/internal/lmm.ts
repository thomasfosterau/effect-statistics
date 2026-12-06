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
  x: Float64Array,
  n: number,
  p: number,
  y: Float64Array,
  factors: ReadonlyArray<Factor>,
  q: number,
): Data => {
  let leading = 0;
  for (let k = 1; k < factors.length; k++)
    if (factors[k]!.levels * factors[k]!.r > factors[leading]!.levels * factors[leading]!.r)
      leading = k;
  const lead = factors[leading]!;
  const q1 = lead.levels * lead.r;
  const slot = new Int32Array(q);
  let next = q1;
  for (let k = 0; k < q; k++) {
    const inLead = k >= lead.start && k < lead.start + q1;
    slot[k] = inLead ? k - lead.start : next++;
  }
  const xtx = new Float64Array(p * p);
  const xty = new Float64Array(p);
  for (let i = 0; i < n; i++)
    for (let a = 0; a < p; a++) {
      const xa = x[i * p + a]!;
      xty[a] = xty[a]! + xa * y[i]!;
      for (let b = 0; b < p; b++) xtx[a * p + b] = xtx[a * p + b]! + xa * x[i * p + b]!;
    }
  return { x, n, p, y, factors, q, leading, slot, q1, xtx, xty };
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
const assemble = (d: Data, theta: Float64Array) => {
  const { n, p, q, q1, slot } = d;
  const lead = d.factors[d.leading]!;
  const r = lead.r;
  const q2 = q - q1;
  const v = zLambda(d.factors, n, theta);
  const width = d.factors.reduce((s, f) => s + f.r, 0);
  const at = new Int32Array(width);
  const blocks = new Float64Array(lead.levels * r * r);
  const c = new Float64Array(q1 * q2);
  const e = new Float64Array(q2 * q2);
  const vtx = new Float64Array(q * p);
  const vty = new Float64Array(q);
  for (let l = 0; l < lead.levels; l++)
    for (let a = 0; a < r; a++) blocks[l * r * r + a * r + a] = 1;
  for (let k = 0; k < q2; k++) e[k * q2 + k] = 1;
  for (let i = 0; i < n; i++) {
    positions(d.factors, i, at);
    for (let a = 0; a < width; a++) {
      if (at[a]! < 0) continue;
      const sa = slot[at[a]!]!;
      const va = v[i * width + a]!;
      vty[sa] = vty[sa]! + va * d.y[i]!;
      for (let j = 0; j < p; j++) vtx[sa * p + j] = vtx[sa * p + j]! + va * d.x[i * p + j]!;
      for (let b = 0; b < width; b++) {
        if (at[b]! < 0) continue;
        const sb = slot[at[b]!]!;
        const w = va * v[i * width + b]!;
        if (sa < q1 && sb < q1) {
          const level = Math.floor(sa / r);
          blocks[level * r * r + (sa % r) * r + (sb % r)] =
            blocks[level * r * r + (sa % r) * r + (sb % r)]! + w;
        } else if (sa < q1) c[sa * q2 + sb - q1] = c[sa * q2 + sb - q1]! + w;
        else if (sb >= q1) e[(sa - q1) * q2 + sb - q1] = e[(sa - q1) * q2 + sb - q1]! + w;
      }
    }
  }
  return { blocks, c, e, vtx, vty, q2, r, levels: lead.levels };
};

// fallow-ignore-next-line complexity -- block Cholesky: diagonal blocks, off-diagonal solve, Schur complement
const factorise = (parts: ReturnType<typeof assemble>, q1: number): Option.Option<Factorised> => {
  const { blocks, c, e, levels, q2, r } = parts;
  let logDet = 0;
  const factors = new Float64Array(blocks.length);
  for (let l = 0; l < levels; l++) {
    const f = Linalg.cholesky(blocks.subarray(l * r * r, (l + 1) * r * r), r);
    if (Option.isNone(f)) return Option.none();
    factors.set(f.value, l * r * r);
    for (let a = 0; a < r; a++) logDet += 2 * Math.log(f.value[a * r + a]!);
  }
  // C̃ = L_D⁻¹·C, block row by block row.
  const ct = Float64Array.from(c);
  const column = new Float64Array(r);
  for (let l = 0; l < levels; l++) {
    const lf = factors.subarray(l * r * r, (l + 1) * r * r);
    for (let j = 0; j < q2; j++) {
      for (let a = 0; a < r; a++) column[a] = ct[(l * r + a) * q2 + j]!;
      Linalg.forwardSubstitute(lf, r, column);
      for (let a = 0; a < r; a++) ct[(l * r + a) * q2 + j] = column[a]!;
    }
  }
  const schur = Float64Array.from(e);
  for (let a = 0; a < q2; a++)
    for (let b = 0; b <= a; b++) {
      let s = 0;
      for (let k = 0; k < q1; k++) s += ct[k * q2 + a]! * ct[k * q2 + b]!;
      schur[a * q2 + b] = schur[a * q2 + b]! - s;
      schur[b * q2 + a] = schur[a * q2 + b]!;
    }
  const ls = Linalg.cholesky(schur, q2);
  if (Option.isNone(ls)) return Option.none();
  for (let a = 0; a < q2; a++) logDet += 2 * Math.log(ls.value[a * q2 + a]!);
  return Option.some({ blocks: factors, c: ct, s: ls.value, logDet });
};

/** `L⁻¹·b` in place, for `b` of `q` entries in slot order. */
const solveLower = (
  f: Factorised,
  r: number,
  levels: number,
  q1: number,
  q2: number,
  b: Float64Array,
): void => {
  for (let l = 0; l < levels; l++)
    Linalg.forwardSubstitute(
      f.blocks.subarray(l * r * r, (l + 1) * r * r),
      r,
      b.subarray(l * r, (l + 1) * r),
    );
  const tail = b.subarray(q1);
  for (let j = 0; j < q2; j++) {
    let s = 0;
    for (let k = 0; k < q1; k++) s += f.c[k * q2 + j]! * b[k]!;
    tail[j] = tail[j]! - s;
  }
  Linalg.forwardSubstitute(f.s, q2, tail);
};

/** `L⁻ᵀ·b` in place. */
const solveUpper = (
  f: Factorised,
  r: number,
  levels: number,
  q1: number,
  q2: number,
  b: Float64Array,
): void => {
  const tail = b.subarray(q1);
  Linalg.backSubstituteTransposed(f.s, q2, tail);
  for (let k = 0; k < q1; k++) {
    let s = 0;
    for (let j = 0; j < q2; j++) s += f.c[k * q2 + j]! * tail[j]!;
    b[k] = b[k]! - s;
  }
  for (let l = 0; l < levels; l++)
    Linalg.backSubstituteTransposed(
      f.blocks.subarray(l * r * r, (l + 1) * r * r),
      r,
      b.subarray(l * r, (l + 1) * r),
    );
};

/** Solves the penalised least squares at `θ` and evaluates the profiled deviance. */
// fallow-ignore-next-line complexity -- lme4's PLS steps in sequence
export const solve = (d: Data, theta: Float64Array, reml: boolean): Option.Option<Solution> => {
  const { n, p, q, q1 } = d;
  const parts = assemble(d, theta);
  const { levels, q2, r } = parts;
  return Option.flatMap(factorise(parts, q1), (f) => {
    const cu = Float64Array.from(parts.vty);
    solveLower(f, r, levels, q1, q2, cu);
    // R_ZX = L⁻¹·ΛᵀZᵀX, column by column.
    const rzx = new Float64Array(q * p);
    const col = new Float64Array(q);
    for (let j = 0; j < p; j++) {
      for (let k = 0; k < q; k++) col[k] = parts.vtx[k * p + j]!;
      solveLower(f, r, levels, q1, q2, col);
      for (let k = 0; k < q; k++) rzx[k * p + j] = col[k]!;
    }
    const m = Float64Array.from(d.xtx);
    const rhs = Float64Array.from(d.xty);
    for (let a = 0; a < p; a++) {
      for (let k = 0; k < q; k++) rhs[a] = rhs[a]! - rzx[k * p + a]! * cu[k]!;
      for (let b = 0; b < p; b++) {
        let s = 0;
        for (let k = 0; k < q; k++) s += rzx[k * p + a]! * rzx[k * p + b]!;
        m[a * p + b] = m[a * p + b]! - s;
      }
    }
    return Option.map(Linalg.cholesky(m, p), (rx) => {
      const beta = Linalg.backSubstituteTransposed(
        rx,
        p,
        Linalg.forwardSubstitute(rx, p, Float64Array.from(rhs)),
      );
      const slotted = Float64Array.from(cu, (c, k) => {
        let s = c;
        for (let j = 0; j < p; j++) s -= rzx[k * p + j]! * beta[j]!;
        return s;
      });
      solveUpper(f, r, levels, q1, q2, slotted);
      const u = Float64Array.from({ length: q }, (_, k) => slotted[d.slot[k]!]!);
      const pwrss = penalisedResiduals(d, theta, beta, u);
      let logDetRX = 0;
      for (let a = 0; a < p; a++) logDetRX += 2 * Math.log(rx[a * p + a]!);
      const identity = new Float64Array(p * p);
      for (let a = 0; a < p; a++) identity[a * p + a] = 1;
      const unscaledCovariance = new Float64Array(p * p);
      for (let j = 0; j < p; j++) {
        const e = identity.slice(j * p, (j + 1) * p);
        const sol = Linalg.backSubstituteTransposed(rx, p, Linalg.forwardSubstitute(rx, p, e));
        for (let a = 0; a < p; a++) unscaledCovariance[a * p + j] = sol[a]!;
      }
      const dof = reml ? n - p : n;
      const deviance =
        f.logDet + (reml ? logDetRX : 0) + dof * (1 + Math.log((2 * Math.PI * pwrss) / dof));
      return { beta, u, pwrss, logDetL: f.logDet, logDetRX, unscaledCovariance, deviance };
    });
  });
};

/** `|y − Xβ − ZΛu|² + |u|²`, and the fitted values into `fitted` when given. */
export const penalisedResiduals = (
  d: Data,
  theta: Float64Array,
  beta: Float64Array,
  u: Float64Array,
  fitted?: Float64Array,
): number => {
  const { n, p } = d;
  const v = zLambda(d.factors, n, theta);
  const width = d.factors.reduce((s, f) => s + f.r, 0);
  const at = new Int32Array(width);
  let total = 0;
  for (let k = 0; k < u.length; k++) total += u[k]! * u[k]!;
  for (let i = 0; i < n; i++) {
    positions(d.factors, i, at);
    let mu = 0;
    for (let j = 0; j < p; j++) mu += d.x[i * p + j]! * beta[j]!;
    for (let a = 0; a < width; a++) if (at[a]! >= 0) mu += v[i * width + a]! * u[at[a]!]!;
    if (fitted !== undefined) fitted[i] = mu;
    const e = d.y[i]! - mu;
    total += e * e;
  }
  return total;
};
