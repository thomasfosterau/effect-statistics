/**
 * WebAssembly SIMD versions of the hottest Linalg kernels, compiled on first
 * use. Where WebAssembly can't compile at runtime (Cloudflare Workers, a
 * strict CSP) or its memory can't grow, each returns false and the caller
 * runs its JS kernel, which gives identical results.
 *
 * @internal
 */

import * as Option from "effect/Option";
import * as P from "effect/Predicate";
import { hex } from "./wasm/kernels.ts";

interface Memory {
  readonly buffer: ArrayBuffer;
  grow(pages: number): number;
}

/** The exports of `kernels.wat`. */
interface Kernels {
  readonly memory: Memory;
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
}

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
}

/** A compiled `WebAssembly.Module`, opaque here. */
interface CompiledModule {
  readonly brand?: "WebAssembly.Module";
}

/** The kernels import nothing. */
interface Imports {}

/** The parts of the `WebAssembly` global used here: the package compiles without DOM types. */
interface WebAssemblyApi {
  readonly Module: new (bytes: Uint8Array) => CompiledModule;
  readonly Instance: new (
    module: CompiledModule,
    imports: Imports,
  ) => { readonly exports: Kernels };
}

const bytes = (): Uint8Array => {
  const out = new Uint8Array(hex.length / 2);
  for (let i = 0; i < out.length; i++) out[i] = Number.parseInt(hex.slice(2 * i, 2 * i + 2), 16);
  return out;
};

/** Throws where the embedder forbids compiling WebAssembly from bytes. */
const compile = Option.liftThrowable(
  (api: WebAssemblyApi): Kernels => new api.Instance(new api.Module(bytes()), {}).exports,
);

/** Throws a `RangeError` when the memory can't grow that far. */
const grow = Option.liftThrowable((memory: Memory, pages: number) => memory.grow(pages));

/** Whether `u` looks like the `WebAssembly` global; `compile` catches the rest. */
const isWebAssembly = (u: unknown): u is WebAssemblyApi =>
  P.isObject(u) && P.hasProperty(u, "Module") && P.hasProperty(u, "Instance");

const instantiate = (): Option.Option<Kernels> => {
  const api: unknown = Object.getOwnPropertyDescriptor(globalThis, "WebAssembly")?.value;
  return isWebAssembly(api) ? compile(api) : Option.none();
};

/** The kernels once first used: `None` where they can't compile. */
interface Loaded {
  kernels?: Option.Option<Kernels>;
}

const loaded: Loaded = {};

/** The kernels and their memory as f64s, holding at least `doubles`. */
const reserve = (doubles: number): Option.Option<readonly [Kernels, Float64Array]> =>
  Option.flatMap((loaded.kernels ??= instantiate()), (kernels) => {
    const missing = doubles * 8 - kernels.memory.buffer.byteLength;
    const room = missing > 0 ? grow(kernels.memory, Math.ceil(missing / 65536)) : Option.some(0);
    return Option.map(
      room,
      () => [kernels, new Float64Array(kernels.memory.buffer, 0, doubles)] as const,
    );
  });

/**
 * `out = a · b` for rows `i < m4` and columns `j < n4` (multiples of four),
 * leaving the rest of `out` to the caller. False if SIMD isn't available.
 */
export const matmulBlocks = (
  a: Float64Array,
  b: Float64Array,
  k: number,
  n: number,
  m4: number,
  n4: number,
  out: Float64Array,
): boolean => {
  const sizeA = m4 * k;
  const sizeB = k * n;
  const sizeOut = m4 * n;
  const memory = reserve(sizeA + sizeB + sizeOut);
  if (Option.isNone(memory)) return false;
  const [simd, f64] = memory.value;
  f64.set(a.subarray(0, sizeA), 0);
  f64.set(b.subarray(0, sizeB), sizeA);
  simd.matmul(0, 8 * sizeA, 8 * (sizeA + sizeB), m4, k, n, n4);
  out.set(f64.subarray(sizeA + sizeB, sizeA + sizeB + sizeOut));
  return true;
};

/** `doubles` of WebAssembly memory and its SIMD block update, or `None`. */
export const workspace = (doubles: number): Option.Option<SimdWorkspace> =>
  Option.map(reserve(doubles), ([simd, data]) => ({
    data,
    subtract: (a, lda, b, ldb, c, ldc, mb, k, nb) =>
      simd.subtract(8 * a, lda, 8 * b, ldb, 8 * c, ldc, mb, k, nb),
    reflect: (v, w, ld, rows, cols) => simd.reflect(8 * v, 8 * w, ld, rows, cols),
    sweep: (w, ld, cols, rows, rc, rs) => simd.sweep(8 * w, ld, cols, rows, 8 * rc, 8 * rs),
    project: (v, u, w, ld, rows, cols) => simd.project(8 * v, 8 * u, 8 * w, ld, rows, cols),
  }));
