/**
 * WebAssembly SIMD versions of the hottest Linalg kernels, compiled on first
 * use. Where WebAssembly can't compile at runtime (Cloudflare Workers, a
 * strict CSP) or its memory can't grow, each returns false and the caller
 * runs its JS kernel, which gives identical results.
 *
 * @internal
 */

import * as Option from "effect/Option";
import * as Predicate from "effect/Predicate";
import { hex } from "./wasm/kernels.ts";
import * as Load from "./wasm/load.ts";

/** The exports of `kernels.wat`. */
interface Kernels {
  readonly memory: Load.Memory;
  readonly matmul: (
    a: number,
    b: number,
    out: number,
    mb: number,
    k: number,
    n: number,
    nbl: number,
  ) => void;
  readonly subtract: Subtract;
  readonly reflect: Reflect;
  readonly sweep: Sweep;
  readonly project: Project;
  readonly symv: Symv;
  readonly rank2: Rank2;
}

/**
 * `e[k] += Σₘ w[m, k]·d[m]` for `k, m < n`, adding in order of `m`: the product
 * of the symmetric block at `w` (row stride `ld`) and `d`. Offsets and strides
 * are in elements.
 */
export type Symv = (w: number, ld: number, n: number, d: number, e: number) => void;

/**
 * `w[j, k] −= d[j]·e[k] + e[j]·d[k]` for `j, k < n`: the symmetric rank-two
 * update of the block at `w` (row stride `ld`). Offsets and strides are in
 * elements.
 */
export type Rank2 = (w: number, ld: number, n: number, d: number, e: number) => void;

/**
 * `w[k, j] −= g[j]·u[k]` over `rows` rows and `cols` columns of the block at
 * `w` (row stride `ld`), with `g[j] = Σₖ v[k]·w[k, j]` summed in order of `k`.
 * Offsets and strides are in elements.
 */
export type Project = (
  v: number,
  u: number,
  w: number,
  ld: number,
  rows: number,
  cols: number,
) => void;

/**
 * One QL sweep: rotation `r`, from `rows − 2` down to `0`, mixes rows `r` and
 * `r + 1` of the `cols`-wide block at `w` (row stride `ld`) by `rc[r]` and
 * `rs[r]`. Offsets and strides are in elements.
 */
export type Sweep = (
  w: number,
  ld: number,
  cols: number,
  rows: number,
  rc: number,
  rs: number,
) => void;

/**
 * Applies the Householder reflector `I − 2·v·vᵀ` to `cols` columns (an even
 * number) of the row-major block at `w`, `rows` rows of stride `ld`: each
 * column's dot product with `v` in order of row, then the update. Offsets
 * and strides are in elements.
 */
export type Reflect = (v: number, w: number, ld: number, rows: number, cols: number) => void;

/**
 * `c[i, j] -= Σₚ a[i, p] · b[p, j]` for `i < mb`, `j < nb` (multiples of
 * four), `p < k`, subtracting in order of `p`. `a`, `b` and `c` are offsets
 * into the workspace and `lda`, `ldb`, `ldc` their row strides, in elements.
 */
export type Subtract = (
  a: number,
  lda: number,
  b: number,
  ldb: number,
  c: number,
  ldc: number,
  mb: number,
  k: number,
  nb: number,
) => void;

/** Scratch memory for an in-place factorisation, and the block update over it. */
export interface Workspace {
  readonly data: Float64Array;
  readonly subtract: Subtract;
}

/** A WebAssembly workspace, which also applies reflectors. */
export interface SimdWorkspace extends Workspace {
  readonly reflect: Reflect;
  readonly sweep: Sweep;
  readonly project: Project;
  readonly symv: Symv;
  readonly rank2: Rank2;
}

const kernelNames = ["matmul", "subtract", "reflect", "sweep", "project", "symv", "rank2"] as const;

/** Whether `input` has the memory and every kernel `kernels.wat` exports. */
const isKernels = (input: unknown): input is Kernels =>
  Predicate.isObject(input) &&
  Predicate.hasProperty(input, "memory") &&
  kernelNames.every(
    (name) => Predicate.hasProperty(input, name) && Predicate.isFunction(input[name]),
  );

/** The kernels once first used: `None` where they can't compile. */
interface Loaded {
  kernels?: Option.Option<Kernels>;
}

const loaded: Loaded = {};

/** The kernels and their memory as f64s, holding at least `doubles`. */
const reserve = (doubles: number): Option.Option<readonly [Kernels, Float64Array]> =>
  Option.flatMap((loaded.kernels ??= Load.instantiate(hex, isKernels)), (kernels) =>
    Load.reserve(kernels.memory, doubles * 8)
      ? Option.some([kernels, new Float64Array(kernels.memory.buffer, 0, doubles)] as const)
      : Option.none(),
  );

/**
 * `out = a · b` for rows `i < m4` and columns `j < n4` (multiples of four),
 * leaving the rest of `out` to the caller. False if SIMD isn't available.
 */
export const matmulBlocks = (
  matrix: Float64Array,
  rightHandSide: Float64Array,
  inner: number,
  columns: number,
  m4: number,
  n4: number,
  out: Float64Array,
): boolean => {
  const sizeA = m4 * inner;
  const sizeB = inner * columns;
  const sizeOut = m4 * columns;
  const memory = reserve(sizeA + sizeB + sizeOut);
  if (Option.isNone(memory)) return false;
  const [simd, f64] = memory.value;
  f64.set(matrix.subarray(0, sizeA), 0);
  f64.set(rightHandSide.subarray(0, sizeB), sizeA);
  simd.matmul(0, 8 * sizeA, 8 * (sizeA + sizeB), m4, inner, columns, n4);
  out.set(f64.subarray(sizeA + sizeB, sizeA + sizeB + sizeOut));
  return true;
};

/** `doubles` of WebAssembly memory and its SIMD block update, or `None`. */
export const workspace = (doubles: number): Option.Option<SimdWorkspace> =>
  Option.map(reserve(doubles), ([simd, data]) => ({
    data,
    subtract: (leftStart, lda, rightStart, ldb, targetStart, ldc, mb, inner, nb) =>
      simd.subtract(8 * leftStart, lda, 8 * rightStart, ldb, 8 * targetStart, ldc, mb, inner, nb),
    reflect: (vectorStart, workStart, ld, rows, cols) =>
      simd.reflect(8 * vectorStart, 8 * workStart, ld, rows, cols),
    sweep: (workStart, ld, cols, rows, rc, rs) =>
      simd.sweep(8 * workStart, ld, cols, rows, 8 * rc, 8 * rs),
    project: (vectorStart, upperStart, workStart, ld, rows, cols) =>
      simd.project(8 * vectorStart, 8 * upperStart, 8 * workStart, ld, rows, cols),
    symv: (workStart, ld, columns, dataStart, offDiagonalStart) =>
      simd.symv(8 * workStart, ld, columns, 8 * dataStart, 8 * offDiagonalStart),
    rank2: (workStart, ld, columns, dataStart, offDiagonalStart) =>
      simd.rank2(8 * workStart, ld, columns, 8 * dataStart, 8 * offDiagonalStart),
  }));
