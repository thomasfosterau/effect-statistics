/**
 * The FFT's Stockham passes in WebAssembly SIMD (`wasm/fft.wat`), for lengths
 * 2ᵃ3ᵇ5ᶜ. Each plan's twiddles live in the module's memory, allocated upwards
 * from 0; the data go above them for the length of a call. `reset` frees
 * every plan's twiddles, for when the plans are dropped.
 *
 * @internal
 */
import * as Option from "effect/Option";
import * as P from "effect/Predicate";
import { hex } from "./wasm/fft.ts";
import * as Load from "./wasm/load.ts";

/** One pass: x → y over m groups of stride s, with twiddles at tw; pointers in bytes. */
type Pass = (
  xr: number,
  xi: number,
  yr: number,
  yi: number,
  m: number,
  s: number,
  tw: number,
) => void;

/** The radices `fft.wat` has a pass for: `pass{p}`. */
export const radices = [2, 3, 4, 5, 7, 11, 13, 17] as const;

/** The exports of `fft.wat`, with its passes indexed by radix. */
interface Exports {
  readonly memory: Load.Memory;
  readonly passes: ReadonlyArray<Pass>;
}

/** The module's exports as instantiated, before their passes are checked. */
interface Module {
  readonly memory: Load.Memory;
}

/** An unscaled forward transform from (xr, xi) into (yr, yi), which may be the same arrays. */
type Transform = (xr: Float64Array, xi: Float64Array, yr: Float64Array, yi: Float64Array) => void;

const isModule = (u: unknown): u is Module => P.isObject(u) && P.hasProperty(u, "memory");

/** A WebAssembly export that is a function; its signature is what `fft.wat` declares. */
const isPass = (u: unknown): u is Pass => P.isFunction(u);

/** The module's memory and passes, if it exports a pass for every radix. */
const exportsOf = (module: Module): Option.Option<Exports> => {
  const passes: Array<Pass> = [];
  for (const p of radices) {
    const name = `pass${p}`;
    if (!P.hasProperty(module, name) || !isPass(module[name])) return Option.none();
    passes[p] = module[name];
  }
  return Option.some({ memory: module.memory, passes });
};

interface State {
  exports?: Option.Option<Exports>;
  /** Bytes of memory the plans' twiddles take. */
  top: number;
}

const state: State = { top: 0 };

const align = (bytes: number): number => Math.ceil(bytes / 16) * 16;

/** Fours before a two, then the odd radices ascending, as the JS plans. */
const order = [4, 2, 3, 5, 7, 11, 13, 17];

/** The radices of n for the SIMD passes, or `None` if n has another prime factor. */
const factor = (n: number): Option.Option<Array<number>> => {
  const out: Array<number> = [];
  let rest = n;
  for (const p of order) for (; rest % p === 0; rest /= p) out.push(p);
  return rest === 1 ? Option.some(out) : Option.none();
};

/** Below this length, copying into and out of the module's memory costs more than SIMD saves. */
const minLength = 100;

/** The SIMD transform of length n, or `None` where WebAssembly or a radix is missing. */
export const plan = (n: number, fallback: Transform): Option.Option<Transform> =>
  n < minLength
    ? Option.none()
    : Option.flatMap(
        (state.exports ??= Option.flatMap(Load.instantiate(hex, isModule), exportsOf)),
        (exports) => Option.flatMap(factor(n), (ps) => build(exports, n, ps, fallback)),
      );

const build = (
  exports: Exports,
  n: number,
  ps: ReadonlyArray<number>,
  fallback: Transform,
): Option.Option<Transform> => {
  const doubles = ps.reduce(
    (total, p, i) => total + 2 * (p - 1) * (n / ps.slice(0, i + 1).reduce((a, b) => a * b, 1)),
    0,
  );
  const base = align(state.top);
  if (!Load.reserve(exports.memory, base + 8 * doubles)) return Option.none();
  state.top = base + 8 * doubles;
  const twiddles = new Float64Array(exports.memory.buffer, base, doubles);
  const passes: Array<{
    readonly run: Pass;
    readonly m: number;
    readonly s: number;
    readonly tw: number;
  }> = [];
  let at = 0;
  let s = 1;
  for (const p of ps) {
    const m = n / (s * p);
    // For r = 1…p−1: m cosines, then m sines, of −2πqr/(pm); qr mod pm keeps the angle exact.
    for (let r = 1; r < p; r++) {
      for (let q = 0; q < m; q++) {
        const angle = (-2 * Math.PI * ((q * r) % (p * m))) / (p * m);
        twiddles[at + 2 * (r - 1) * m + q] = Math.cos(angle);
        twiddles[at + (2 * r - 1) * m + q] = Math.sin(angle);
      }
    }
    passes.push({ run: exports.passes[p]!, m, s, tw: base + 8 * at });
    at += 2 * (p - 1) * m;
    s *= p;
  }
  return Option.some((xr, xi, yr, yi) => {
    const data = align(state.top);
    // The passes may read 16 bytes past the data.
    if (!Load.reserve(exports.memory, data + 32 * n + 16)) return fallback(xr, xi, yr, yi);
    const f64 = new Float64Array(exports.memory.buffer);
    f64.set(xr, data / 8);
    f64.set(xi, data / 8 + n);
    let x = data;
    let y = data + 16 * n;
    for (const { m, run, s: stride, tw } of passes) {
      run(x, x + 8 * n, y, y + 8 * n, m, stride, tw);
      const t = x;
      x = y;
      y = t;
    }
    yr.set(f64.subarray(x / 8, x / 8 + n));
    yi.set(f64.subarray(x / 8 + n, x / 8 + 2 * n));
  });
};

/** Frees every plan's twiddles: call only when no plan from `plan` will run again. */
export const reset = (): void => {
  state.top = 0;
};
