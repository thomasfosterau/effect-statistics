/**
 * The FFT in WebAssembly SIMD (`wasm/fft.wat`): Stockham passes for lengths
 * whose prime factors all have one, and the real transforms' packing around
 * them. A plan keeps its tables in JS and copies them into the module's memory
 * when it runs, unless they are still there from an earlier call; the data go
 * above the tables for the length of a call.
 *
 * @internal
 */
import * as MutableHashMap from "effect/MutableHashMap";
import * as Option from "effect/Option";
import * as Predicate from "effect/Predicate";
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

/** The packing kernels of `fft.wat`, by export name; pointers in bytes, h the half length. */
interface Packing {
  readonly deinterleave: (x: number, re: number, im: number, h: number) => void;
  readonly realPost: (
    zr: number,
    zi: number,
    wr: number,
    wi: number,
    xr: number,
    xi: number,
    h: number,
  ) => void;
  readonly realPre: (
    xr: number,
    xi: number,
    wr: number,
    wi: number,
    zr: number,
    zi: number,
    h: number,
  ) => void;
  readonly interleave: (re: number, im: number, out: number, h: number, by: number) => void;
  readonly scale: (x: number, n: number, by: number) => void;
}

/** The exports of `fft.wat`, with its passes indexed by radix. */
interface Exports extends Packing {
  readonly memory: Load.Memory;
  readonly passes: ReadonlyArray<Pass>;
}

/** The module's exports as instantiated, before their functions are checked. */
interface Module {
  readonly memory: Load.Memory;
}

/** An unscaled forward transform from (xr, xi) into (yr, yi), which may be the same arrays. */
type Transform = (
  xr: Float64Array,
  xi: Float64Array,
  yr: Float64Array,
  yi: Float64Array,
  by: number,
) => void;

/** Two arrays of length n in one allocation. */
interface Halves {
  readonly re: Float64Array;
  readonly im: Float64Array;
}

const isModule = (input: unknown): input is Module =>
  Predicate.isObject(input) && Predicate.hasProperty(input, "memory");

/** A WebAssembly export that is a function; its signature is what `fft.wat` declares. */
const isFunction = <F>(input: unknown): input is F => Predicate.isFunction(input);

/** The export `name`, if it is a function. */
const exported = <F>(module: Module, name: string): Option.Option<F> =>
  Predicate.hasProperty(module, name) && isFunction<F>(module[name])
    ? Option.some(module[name])
    : Option.none();

/** The module's memory and functions, if it exports every one. */
const exportsOf = (module: Module): Option.Option<Exports> =>
  Option.map(
    Option.all({
      deinterleave: exported<Packing["deinterleave"]>(module, "deinterleave"),
      interleave: exported<Packing["interleave"]>(module, "interleave"),
      passes: Option.all(radices.map((radice) => exported<Pass>(module, `pass${radice}`))),
      realPost: exported<Packing["realPost"]>(module, "realPost"),
      realPre: exported<Packing["realPre"]>(module, "realPre"),
      scale: exported<Packing["scale"]>(module, "scale"),
    }),
    ({ passes, ...packing }) => {
      // Indexed by radix.
      const byRadix: Array<Pass> = [];
      radices.forEach((radice, index) => (byRadix[radice] = passes[index]!));
      return { ...packing, memory: module.memory, passes: byRadix };
    },
  );

/** A pass of a plan, its twiddles at `tw` doubles into the plan's table. */
interface Step {
  readonly run: Pass;
  readonly m: number;
  readonly s: number;
  readonly tw: number;
}

/** A complex transform of length n; a real one of length 2n adds its roots to the table. */
interface Plan {
  readonly n: number;
  readonly steps: ReadonlyArray<Step>;
  readonly table: Float64Array;
  /** Where the table is in memory, in bytes, valid while `generation` is current. */
  at: number;
  generation: number;
}

interface State {
  exports?: Option.Option<Exports>;
  /** Bytes of memory the uploaded tables take. */
  top: number;
  /** Bumped when the tables are discarded to make room. */
  generation: number;
}

const state: State = { generation: 0, top: 0 };

/** Tables uploaded beyond this are discarded and uploaded again as plans run. */
const budget = 1 << 24;

const align = (bytes: number): number => Math.ceil(bytes / 16) * 16;

const loaded = (): Option.Option<Exports> =>
  (state.exports ??= Option.flatMap(Load.instantiate(hex, isModule), exportsOf));

/** Fours before a two, then the odd radices ascending, as the JS plans. */
const order = [4, 2, 3, 5, 7, 11, 13, 17];

/** The radices of n for the SIMD passes, or `None` if n has another prime factor. */
const factor = (size: number): Option.Option<Array<number>> => {
  const out: Array<number> = [];
  let rest = size;
  for (const radix of order) for (; rest % radix === 0; rest /= radix) out.push(radix);
  return rest === 1 ? Option.some(out) : Option.none();
};

/** The plan's table in memory, uploading it if an earlier call's copy is gone. */
const locate = (exports: Exports, plan: Plan): boolean => {
  if (plan.generation === state.generation) return true;
  const bytes = 8 * plan.table.length;
  if (align(state.top) + bytes > budget) {
    state.generation++;
    state.top = 0;
  }
  const at = align(state.top);
  if (!Load.reserve(exports.memory, at + bytes)) return false;
  new Float64Array(exports.memory.buffer, at, plan.table.length).set(plan.table);
  state.top = at + bytes;
  plan.at = at;
  plan.generation = state.generation;
  return true;
};

/**
 * Runs the plan's passes from (xr, xi) with (yr, yi) as scratch, all pointers
 * in bytes, and returns where the result is: x if `true`, y otherwise.
 */
const run = (plan: Plan, xr: number, xi: number, yr: number, yi: number): boolean => {
  let inX = true;
  for (const { m: half, run: pass, s: stride, tw } of plan.steps) {
    if (inX) pass(xr, xi, yr, yi, half, stride, plan.at + 8 * tw);
    else pass(yr, yi, xr, xi, half, stride, plan.at + 8 * tw);
    inX = !inX;
  }
  return inX;
};

/** Doubles of table the passes take. */
const twiddleLength = (size: number, ps: ReadonlyArray<number>): number => {
  let total = 0;
  let stride = 1;
  for (const radix of ps) {
    total += 2 * (radix - 1) * (size / (stride * radix));
    stride *= radix;
  }
  return total;
};

/** The passes and twiddles for n, with `extra` more doubles of table after them. */
const makePlan = (
  exports: Exports,
  size: number,
  ps: ReadonlyArray<number>,
  extra: number,
): Plan => {
  const twiddles = twiddleLength(size, ps);
  const table = new Float64Array(twiddles + extra);
  const steps: Array<Step> = [];
  let at = 0;
  let stride = 1;
  for (const radix of ps) {
    const quotient = size / (stride * radix);
    // For r = 1…p−1: m cosines, then m sines, of −2πqr/(pm); qr mod pm keeps the angle exact.
    for (let row = 1; row < radix; row++) {
      for (let position = 0; position < quotient; position++) {
        const angle = (-2 * Math.PI * ((position * row) % (radix * quotient))) / (radix * quotient);
        table[at + 2 * (row - 1) * quotient + position] = Math.cos(angle);
        table[at + (2 * row - 1) * quotient + position] = Math.sin(angle);
      }
    }
    steps.push({ m: quotient, run: exports.passes[radix]!, s: stride, tw: at });
    at += 2 * (radix - 1) * quotient;
    stride *= radix;
  }
  return { at: 0, generation: -1, n: size, steps, table };
};

/** Below this length, copying into and out of the module's memory costs more than SIMD saves. */
const minLength = 100;

/** The SIMD transform of length n, or `None` where WebAssembly or a radix is missing. */
export const plan = (size: number, fallback: Transform): Option.Option<Transform> =>
  size < minLength
    ? Option.none()
    : Option.flatMap(loaded(), (exports) =>
        Option.map(factor(size), (ps) => {
          const made = makePlan(exports, size, ps, 0);
          const stride = align(8 * size);
          return (
            xr: Float64Array,
            xi: Float64Array,
            yr: Float64Array,
            yi: Float64Array,
            by: number,
          ) => {
            if (!locate(exports, made)) return fallback(xr, xi, yr, yi, by);
            const data = align(state.top);
            if (!Load.reserve(exports.memory, data + 4 * stride))
              return fallback(xr, xi, yr, yi, by);
            const f64 = new Float64Array(exports.memory.buffer);
            f64.set(xr, data / 8);
            f64.set(xi, (data + stride) / 8);
            const inX = run(made, data, data + stride, data + 2 * stride, data + 3 * stride);
            const out = inX ? data : data + 2 * stride;
            if (by !== 1) {
              exports.scale(out, size, by);
              exports.scale(out + stride, size, by);
            }
            yr.set(f64.subarray(out / 8, out / 8 + size));
            yi.set(f64.subarray((out + stride) / 8, (out + stride) / 8 + size));
          };
        }),
      );

/** A real transform of length 2h: the complex plan for h, then h + 2 cosines and sines of −2πk/2h. */
interface RealPlan {
  readonly exports: Exports;
  readonly complex: Plan;
  /** Doubles into the table where the cosines start; the sines follow, h + 2 on. */
  readonly roots: number;
}

const realPlans = MutableHashMap.empty<number, Option.Option<RealPlan>>();

const makeRealPlan = (size: number): Option.Option<RealPlan> => {
  const shifted = size >> 1;
  return size < 2 * minLength
    ? Option.none()
    : Option.flatMap(loaded(), (exports) =>
        Option.map(factor(shifted), (ps) => {
          const roots = twiddleLength(shifted, ps);
          const complex = makePlan(exports, shifted, ps, 2 * (shifted + 2));
          for (let inner = 0; inner < shifted + 2; inner++) {
            complex.table[roots + inner] = Math.cos((Math.PI * inner) / shifted);
            complex.table[roots + shifted + 2 + inner] = -Math.sin((Math.PI * inner) / shifted);
          }
          return { complex, exports, roots };
        }),
      );
};

const realPlan = (size: number): Option.Option<RealPlan> =>
  Option.getOrElse(MutableHashMap.get(realPlans, size), () => {
    if (MutableHashMap.size(realPlans) >= 64) MutableHashMap.clear(realPlans);
    const made = makeRealPlan(size);
    MutableHashMap.set(realPlans, size, made);
    return made;
  });

/** A real transform's plan, with its tables and data in memory: six arrays of h + 4 doubles, then the signal. */
interface Workspace {
  readonly exports: Exports;
  readonly complex: Plan;
  readonly h: number;
  readonly f64: Float64Array;
  /** The roots' cosines and sines. */
  readonly wr: number;
  readonly wi: number;
  readonly a: readonly [number, number];
  readonly b: readonly [number, number];
  readonly c: readonly [number, number];
  readonly signal: number;
}

const workspace = (size: number): Option.Option<Workspace> =>
  Option.flatMap(realPlan(size), ({ complex, exports, roots }) => {
    const shifted = size >> 1;
    const product = 8 * (shifted + 4);
    // The data go above the tables, so after `locate` has placed them.
    if (!locate(exports, complex)) return Option.none();
    const data = align(state.top);
    if (!Load.reserve(exports.memory, data + 8 * product)) return Option.none();
    const sum = complex.at + 8 * roots;
    return Option.some({
      a: [data, data + product],
      b: [data + 2 * product, data + 3 * product],
      c: [data + 4 * product, data + 5 * product],
      complex,
      exports,
      f64: new Float64Array(exports.memory.buffer),
      h: shifted,
      signal: data + 6 * product,
      wi: sum + 8 * (shifted + 2),
      wr: sum,
    });
  });

/**
 * The non-negative frequencies of a real signal of length n (padded with
 * zeros), as `Fft.realForward`, or `None` where the SIMD path can't run.
 */
export const realForward = (design: ArrayLike<number>, size: number): Option.Option<Halves> =>
  Option.map(
    workspace(size),
    ({
      a: matrix,
      b: rightHandSide,
      c: coefficients,
      complex,
      exports,
      f64,
      h,
      signal,
      wi,
      wr,
    }) => {
      copy(f64, signal / 8, design, Math.min(design.length, size), size + 4);
      exports.deinterleave(signal, matrix[0], matrix[1], h);
      const scores = run(complex, matrix[0], matrix[1], rightHandSide[0], rightHandSide[1])
        ? matrix
        : rightHandSide;
      exports.realPost(scores[0], scores[1], wr, wi, coefficients[0], coefficients[1], h);
      const both = new Float64Array(2 * (h + 1));
      both.set(f64.subarray(coefficients[0] / 8, coefficients[0] / 8 + h + 1));
      both.set(f64.subarray(coefficients[1] / 8, coefficients[1] / 8 + h + 1), h + 1);
      // X_h = Re Z₀ − Im Z₀, whichever lane wrote it.
      both[h] = f64[scores[0] / 8]! - f64[scores[1] / 8]!;
      both[2 * h + 1] = 0;
      return { im: both.subarray(h + 1), re: both.subarray(0, h + 1) };
    },
  );

/** The first `count` of `from` into `f64` at `at`, then zeros up to `length`. */
const copy = (
  f64: Float64Array,
  at: number,
  from: ArrayLike<number>,
  count: number,
  length: number,
) => {
  if (from instanceof Float64Array) f64.set(from.subarray(0, count), at);
  else for (let inner = 0; inner < count; inner++) f64[at + inner] = from[inner]!;
  f64.fill(0, at + count, at + length);
};

/**
 * The real signal of length n with the non-negative frequencies (re, im),
 * times `by`, its first `keep` samples, as `Kernel.realInverseEven`, or
 * `None` where the SIMD path can't run.
 */
export const realInverse = (
  re: ArrayLike<number>,
  im: ArrayLike<number>,
  size: number,
  by: number,
  keep: number,
): Option.Option<Float64Array> =>
  Option.map(
    workspace(size),
    ({
      a: matrix,
      b: rightHandSide,
      c: coefficients,
      complex,
      exports,
      f64,
      h,
      signal,
      wi,
      wr,
    }) => {
      // The spectrum padded or truncated to h + 1, its imaginary parts at 0 and h ignored.
      const smallest = Math.min(re.length, h + 1);
      copy(f64, coefficients[0] / 8, re, smallest, h + 4);
      copy(f64, coefficients[1] / 8, im, Math.min(im.length, smallest), h + 4);
      f64[coefficients[1] / 8] = 0;
      f64[coefficients[1] / 8 + h] = 0;
      exports.realPre(coefficients[0], coefficients[1], wr, wi, matrix[0], matrix[1], h);
      // The inverse transform is the forward one with re and im swapped.
      const responses = run(complex, matrix[1], matrix[0], rightHandSide[1], rightHandSide[0])
        ? matrix
        : rightHandSide;
      exports.interleave(responses[0], responses[1], signal, h, by);
      return f64.slice(signal / 8, signal / 8 + Math.min(size, keep));
    },
  );
