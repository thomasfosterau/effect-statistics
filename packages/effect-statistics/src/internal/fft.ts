/**
 * FFT kernels: mixed-radix Stockham passes, or Bluestein's chirp-z when n
 * has a large prime factor. Every transform runs the forward kernel: the
 * unscaled inverse of (re, im) is the forward transform of (im, re). Plans
 * are cached per length.
 */
import * as MutableHashMap from "effect/MutableHashMap";
import * as Option from "effect/Option";
import * as Passes from "./fftPasses.ts";
import * as Wasm from "./fftWasm.ts";

/**
 * An unscaled forward transform of one length from (xr, xi) into (yr, yi),
 * which may be the same arrays. The input is left as it was unless it is the output.
 */
/** An unscaled transform from (xr, xi) into (yr, yi), which may be the same arrays. */
type Unscaled = (xr: Float64Array, xi: Float64Array, yr: Float64Array, yi: Float64Array) => void;

/** A transform whose result is multiplied by `by`. */
type Transform = (
  xr: Float64Array,
  xi: Float64Array,
  yr: Float64Array,
  yi: Float64Array,
  by: number,
) => void;

/** `t`, then a pass multiplying its result by `by` unless that is 1. */
const scaling =
  (t: Unscaled): Transform =>
  (xr, xi, yr, yi, by) => {
    t(xr, xi, yr, yi);
    if (by !== 1) scaleSplit({ im: yi, re: yr }, by);
  };

/** One Stockham pass from (xr, xi) into (yr, yi). */
type Pass = (xr: Float64Array, xi: Float64Array, yr: Float64Array, yi: Float64Array) => void;

/** Complex values as parallel real and imaginary arrays. */
export interface Split {
  readonly re: Float64Array;
  readonly im: Float64Array;
}

const plans = MutableHashMap.empty<number, Transform>();
const realPlans = MutableHashMap.empty<number, RealPlan>();
// Lengths are unbounded, so the caches are cleared once they grow past this.
const maxCached = 64;

const cached = <A>(
  cache: MutableHashMap.MutableHashMap<number, A>,
  n: number,
  make: (n: number) => A,
): A =>
  Option.getOrElse(MutableHashMap.get(cache, n), () => {
    if (MutableHashMap.size(cache) >= maxCached) MutableHashMap.clear(cache);
    const plan = make(n);
    MutableHashMap.set(cache, n, plan);
    return plan;
  });

/** The unrolled passes, by radix. */
const unrolled: Array<typeof Passes.radix2> = [];
unrolled[2] = Passes.radix2;
unrolled[3] = Passes.radix3;
unrolled[4] = Passes.radix4;
unrolled[5] = Passes.radix5;
unrolled[7] = Passes.radix7;
unrolled[8] = Passes.radix8;
unrolled[11] = Passes.radix11;
unrolled[13] = Passes.radix13;

/**
 * The radices of n, in pass order. Powers of two go mostly by radix 4: one
 * radix-8 pass replaces a radix-2 one, and two more help while the data stay
 * in cache (measured; beyond that, radix 8's strided streams thrash it).
 */
const factor = (n: number): Array<number> => {
  let rest = n;
  let twos = 0;
  for (; rest % 2 === 0; rest /= 2) twos++;
  const radices = powerOfTwo(twos, n <= 4096);
  for (let p = 3; p * p <= rest; p += 2) {
    for (; rest % p === 0; rest /= p) radices.push(p);
  }
  if (rest > 1) radices.push(rest);
  return radices;
};

/** The radices of 2^twos. */
const powerOfTwo = (twos: number, inCache: boolean): Array<number> => {
  const odd = twos % 2 === 1 && twos >= 3 ? 1 : 0;
  const eights = odd + (inCache && twos - 3 * odd >= 6 ? 2 : 0);
  const rest = twos - 3 * eights;
  return [
    ...Array.from({ length: eights }, () => 8),
    ...Array.from({ length: rest >> 1 }, () => 4),
    ...(rest % 2 === 1 ? [2] : []),
  ];
};

/** Measured ns per point of one pass, by radix; the generic pass costs about 0.85p. */
const unrolledCost: Array<number> = [];
unrolledCost[2] = 1.8;
unrolledCost[3] = 2.5;
unrolledCost[4] = 2;
unrolledCost[5] = 3.2;
unrolledCost[7] = 3.7;
unrolledCost[8] = 2.75;
unrolledCost[11] = 5.1;
unrolledCost[13] = 5.4;

const passCost = (p: number): number => unrolledCost[p] ?? 0.85 * p;

/** The cost of a mixed-radix transform of length n, in passCost units. */
const cost = (n: number): number => n * factor(n).reduce((sum, p) => sum + passCost(p), 0);

/** Every 2ᵃ3ᵇ5ᶜ from n up to the next power of two, smallest first. */
const smoothFrom = (n: number): Array<number> => {
  const limit = 2 ** Math.ceil(Math.log2(n));
  const sizes: Array<number> = [];
  for (let f5 = 1; f5 <= limit; f5 *= 5) {
    for (let f35 = f5; f35 <= limit; f35 *= 3) {
      let size = f35;
      while (size < n) size *= 2;
      if (size <= limit) sizes.push(size);
    }
  }
  return sizes.sort((a, b) => a - b);
};

/** The smallest 2ᵃ3ᵇ5ᶜ at least n. */
export const smooth = (n: number): number => smoothFrom(n)[0]!;

const makePlan = (n: number): Transform => {
  // Bluestein's inner length: the cheapest 2ᵃ3ᵇ5ᶜ at least 2n − 1.
  const m = smoothFrom(2 * n - 1).reduce((best, size) => (cost(size) < cost(best) ? size : best));
  // Its three pointwise products cost about as much as a pass each.
  const bluestein = 2 * cost(m) + 3 * 2 * m;
  return bluestein < cost(n) ? makeBluestein(n, m) : makeStockham(n, factor(n));
};

/** The SIMD transform where it can run, else the JS passes. */
const makeStockham = (n: number, radices: ReadonlyArray<number>): Transform => {
  const js = scaling(makeJsStockham(n, radices));
  return Option.getOrElse(Wasm.plan(n, js), () => js);
};

const makeJsStockham = (n: number, radices: ReadonlyArray<number>): Unscaled => {
  const twiddles = new Float64Array(
    2 * radices.reduce((sum, p, i) => sum + (p - 1) * stride(n, radices, i + 1), 0),
  );
  const passes: Array<Pass> = [];
  let offset = 0;
  let s = 1;
  for (const p of radices) {
    // Runs of length s, m apart; this pass's twiddles W^(qr), q < m, 0 < r < p, start at offset.
    const m = n / (s * p);
    let at = offset;
    for (let q = 0; q < m; q++) {
      for (let r = 1; r < p; r++) {
        // qr mod pm keeps the angle exact.
        const angle = (-2 * Math.PI * ((q * r) % (p * m))) / (p * m);
        twiddles[at++] = Math.cos(angle);
        twiddles[at++] = Math.sin(angle);
      }
    }
    passes.push(pass(p, m, s, twiddles, offset));
    offset = at;
    s *= p;
  }
  const br = new Float64Array(n);
  const bi = new Float64Array(n);
  // Ping-pong between the output and scratch so that the last pass lands in the output.
  const odd = passes.length % 2 === 1;
  return (xr, xi, yr, yi) => {
    let fromR = xr;
    let fromI = xi;
    if (odd && xr === yr) {
      br.set(xr);
      bi.set(xi);
      fromR = br;
      fromI = bi;
    }
    let toR = odd ? yr : br;
    let toI = odd ? yi : bi;
    for (const run of passes) {
      run(fromR, fromI, toR, toI);
      fromR = toR;
      fromI = toI;
      toR = toR === yr ? br : yr;
      toI = toI === yi ? bi : yi;
    }
  };
};

/** The data length m·s left after the first `from` radices. */
const stride = (n: number, radices: ReadonlyArray<number>, from: number): number =>
  radices.slice(0, from).reduce((rest, p) => rest / p, n);

const pass = (p: number, m: number, s: number, twiddles: Float64Array, offset: number): Pass => {
  if (p === 8 && s === 1) {
    return (xr, xi, yr, yi) => Passes.radix8First(xr, xi, yr, yi, m, twiddles, offset);
  }
  if (p === 4 && m === 1) return (xr, xi, yr, yi) => Passes.radix4Last(xr, xi, yr, yi, s);
  const unrolledPass = unrolled[p];
  if (unrolledPass !== undefined) {
    return (xr, xi, yr, yi) => unrolledPass(xr, xi, yr, yi, m, s, twiddles, offset);
  }
  const h = (p - 1) >> 1;
  const roots = new Float64Array(2 * h * h);
  for (let r = 1; r <= h; r++) {
    for (let j = 1; j <= h; j++) {
      // jr mod p keeps the angle exact.
      const angle = (2 * Math.PI * ((j * r) % p)) / p;
      roots[2 * ((r - 1) * h + j - 1)] = Math.cos(angle);
      roots[2 * ((r - 1) * h + j - 1) + 1] = Math.sin(angle);
    }
  }
  const scratch = new Float64Array(4 * p);
  return (xr, xi, yr, yi) =>
    Passes.radixN(xr, xi, yr, yi, m, s, twiddles, offset, p, roots, scratch);
};

/** Bluestein's chirp-z: the length-n DFT as a convolution of smooth length m. */
const makeBluestein = (n: number, m: number): Transform => {
  const wr = new Float64Array(n);
  const wi = new Float64Array(n);
  for (let k = 0; k < n; k++) {
    // k² mod 2n keeps the chirp's angle small and exact.
    const angle = (-Math.PI * ((k * k) % (2 * n))) / n;
    wr[k] = Math.cos(angle);
    wi[k] = Math.sin(angle);
  }
  // The transform of the conjugate chirp, scaled by 1/m.
  const br = new Float64Array(m);
  const bi = new Float64Array(m);
  br[0] = wr[0]! / m;
  bi[0] = -wi[0]! / m;
  for (let k = 1; k < n; k++) {
    br[k] = br[m - k] = wr[k]! / m;
    bi[k] = bi[m - k] = -wi[k]! / m;
  }
  const inner = makeStockham(m, factor(m));
  inner(br, bi, br, bi, 1);
  const ar = new Float64Array(m);
  const ai = new Float64Array(m);
  return scaling((xr, xi, yr, yi) => {
    product(xr, xi, wr, wi, ar, ai, n);
    ar.fill(0, n);
    ai.fill(0, n);
    inner(ar, ai, ar, ai, 1);
    // Multiply by the chirp's transform, then invert by the swap trick.
    product(ar, ai, br, bi, ar, ai, m);
    inner(ai, ar, ai, ar, 1);
    product(ar, ai, wr, wi, yr, yi, n);
  });
};

/**
 * The forward DFT of any length, times `by`, from (xr, xi) into (yr, yi),
 * which may be the same arrays.
 */
export const forward = (
  xr: Float64Array,
  xi: Float64Array,
  yr: Float64Array = xr,
  yi: Float64Array = xi,
  by = 1,
): void => {
  const n = xr.length;
  if (n === 1) {
    yr[0] = xr[0]! * by;
    yi[0] = xi[0]! * by;
  } else if (n > 1) cached(plans, n, makePlan)(xr, xi, yr, yi, by);
};

/** The inverse DFT, times `by`, as `forward`. */
export const inverse = (
  xr: Float64Array,
  xi: Float64Array,
  yr: Float64Array = xr,
  yi: Float64Array = xi,
  by = 1,
): void => forward(xi, xr, yi, yr, by);

/** Fresh arrays holding the transform of `re` and `im` (zero-padded or truncated to `re`'s length). */
export const transformed = (
  re: ArrayLike<number>,
  im: ArrayLike<number>,
  direction: typeof forward,
  by = 1,
): Split => {
  const n = re.length;
  const out = split(n);
  if (re instanceof Float64Array && im instanceof Float64Array && im.length === n) {
    direction(re, im, out.re, out.im, by);
    return out;
  }
  out.re.set(re);
  if (im.length <= n) out.im.set(im);
  else for (let i = 0; i < n; i++) out.im[i] = im[i]!;
  direction(out.re, out.im, out.re, out.im, by);
  return out;
};

interface RealPlan {
  /** e^(−2πik/n) for k ≤ n/2, interleaved (re, im). */
  readonly w: Float64Array;
  /** Scratch: a half spectrum, and two halves for the transforms. */
  readonly xr: Float64Array;
  readonly xi: Float64Array;
  readonly zr: Float64Array;
  readonly zi: Float64Array;
  readonly yr: Float64Array;
  readonly yi: Float64Array;
}

const makeRealPlan = (n: number): RealPlan => {
  const half = n >> 1;
  const w = new Float64Array(2 * (half + 1));
  for (let k = 0; k <= half; k++) {
    w[2 * k] = Math.cos((2 * Math.PI * k) / n);
    w[2 * k + 1] = -Math.sin((2 * Math.PI * k) / n);
  }
  return {
    w,
    xr: new Float64Array(half + 1),
    xi: new Float64Array(half + 1),
    zr: new Float64Array(half),
    zi: new Float64Array(half),
    yr: new Float64Array(half),
    yi: new Float64Array(half),
  };
};

/** Two arrays of length n in one allocation, which is what costs. */
const split = (n: number): Split => {
  const both = new Float64Array(2 * n);
  return { re: both.subarray(0, n), im: both.subarray(n) };
};

/**
 * The non-negative frequencies of a real signal of even length n, through a
 * complex transform of length n/2 over the interleaved even and odd samples.
 */
export const realForwardEven = (x: ArrayLike<number>, n: number): Split =>
  Option.getOrElse(Wasm.realForward(x, n), () => realForwardJs(x, n));

const realForwardJs = (x: ArrayLike<number>, n: number): Split => {
  const half = n >> 1;
  const plan = cached(realPlans, n, makeRealPlan);
  const { w } = plan;
  // Pack the even and odd samples into the plan's scratch, then transform into the result.
  for (let j = 0; j < half; j++) {
    plan.zr[j] = x[2 * j] ?? 0;
    plan.zi[j] = x[2 * j + 1] ?? 0;
  }
  const { im: zi, re: zr } = split(half + 1);
  forward(plan.zr, plan.zi, zr.subarray(0, half), zi.subarray(0, half));
  zr[half] = zr[0]!;
  zi[half] = zi[0]!;
  // Pair k with half − k so both are read before either is written.
  for (let k = 0; 2 * k <= half; k++) {
    const j = half - k;
    const pr = zr[k]!;
    const pi = zi[k]!;
    const qr = zr[j]!;
    const qi = zi[j]!;
    // E = (Zₖ + conj Zⱼ)/2, O = (Zₖ − conj Zⱼ)/2i, Xₖ = E + wᵏ O; Xⱼ mirrors it.
    const er = 0.5 * (pr + qr);
    const ei = 0.5 * (pi - qi);
    const or = 0.5 * (pi + qi);
    const oi = 0.5 * (qr - pr);
    const wr = w[2 * k]!;
    const wi = w[2 * k + 1]!;
    const tr = wr * or - wi * oi;
    const ti = wr * oi + wi * or;
    zr[k] = er + tr;
    zi[k] = ei + ti;
    if (j !== k) {
      // Xⱼ = conj(E) + wʲ conj(O) = conj(E − wᵏ O), as wʲ = −conj(wᵏ).
      zr[j] = er - tr;
      zi[j] = ti - ei;
    }
  }
  return { re: zr, im: zi };
};

/**
 * The real signal of even length n with the non-negative frequencies (re,
 * im)[0..n/2], times `by` (1/n for NumPy's `irfft`), and only its first
 * `keep` samples. Missing frequencies are zero, and the imaginary parts at 0
 * and n/2 are ignored, as `irfft` does.
 */
export const realInverseEven = (
  re: ArrayLike<number>,
  im: ArrayLike<number>,
  n: number,
  by: number,
  keep = n,
): Float64Array =>
  Option.getOrElse(Wasm.realInverse(re, im, n, by, keep), () => realInverseJs(re, im, n, by, keep));

const realInverseJs = (
  re: ArrayLike<number>,
  im: ArrayLike<number>,
  n: number,
  by: number,
  keep: number,
): Float64Array => {
  const half = n >> 1;
  const plan = cached(realPlans, n, makeRealPlan);
  const { w, xi, xr, zi, zr } = plan;
  // The spectrum padded or truncated to half + 1, as irfft reads it.
  const m = Math.min(re.length, half + 1);
  for (let k = 0; k < m; k++) {
    xr[k] = re[k]!;
    xi[k] = im[k] ?? 0;
  }
  xr.fill(0, m);
  xi.fill(0, m);
  xi[0] = 0;
  xi[half] = 0;
  for (let k = 0; 2 * k <= half; k++) {
    const j = half - k;
    const pr = xr[k]!;
    const pi = xi[k]!;
    const qr = xr[j]!;
    const qi = xi[j]!;
    // E = (Xₖ + conj Xⱼ), O = (Xₖ − conj Xⱼ) conj(wᵏ); Zₖ = E + iO (times 2).
    const er = pr + qr;
    const ei = pi - qi;
    const dr = pr - qr;
    const di = pi + qi;
    const wr = w[2 * k]!;
    const wi = w[2 * k + 1]!;
    const or = dr * wr + di * wi;
    const oi = di * wr - dr * wi;
    if (k < half) {
      zr[k] = er - oi;
      zi[k] = ei + or;
    }
    if (j !== k && j < half) {
      // Zⱼ = conj(E) + i conj(O), as wʲ = −conj(wᵏ).
      zr[j] = er + oi;
      zi[j] = -ei + or;
    }
  }
  inverse(zr, zi, plan.yr, plan.yi);
  const out = new Float64Array(Math.min(n, keep));
  for (let j = 0; 2 * j < out.length; j++) {
    out[2 * j] = plan.yr[j]! * by;
    if (2 * j + 1 < out.length) out[2 * j + 1] = plan.yi[j]! * by;
  }
  return out;
};

const scaleSplit = (x: Split, by: number): void => {
  const { im, re } = x;
  for (let i = 0; i < re.length; i++) {
    re[i] = re[i]! * by;
    im[i] = im[i]! * by;
  }
};

/** a ← a · b, elementwise over a's length. */
export const multiply = (a: Split, b: Split): void =>
  product(a.re, a.im, b.re, b.im, a.re, a.im, a.re.length);

/** (or, oi) ← (ar, ai) · (br, bi) for the first n; the output may be either input. */
const product = (
  ar: Float64Array,
  ai: Float64Array,
  br: Float64Array,
  bi: Float64Array,
  or: Float64Array,
  oi: Float64Array,
  n: number,
): void => {
  for (let k = 0; k < n; k++) {
    const xr = ar[k]!;
    const xi = ai[k]!;
    or[k] = xr * br[k]! - xi * bi[k]!;
    oi[k] = xr * bi[k]! + xi * br[k]!;
  }
};

/** The full length-n spectrum of a real signal from its non-negative frequencies. */
export const hermitian = (re: ArrayLike<number>, im: ArrayLike<number>, n: number): Split => {
  const out = { re: new Float64Array(n), im: new Float64Array(n) };
  // The imaginary part at 0 drops out of a real signal.
  for (let k = 1; k < n; k++) {
    const mirrored = !(k < re.length && k <= n - k);
    const j = mirrored ? n - k : k;
    out.re[k] = re[j] ?? 0;
    out.im[k] = mirrored ? -(im[j] ?? 0) : (im[j] ?? 0);
  }
  if (n > 0) out.re[0] = re[0] ?? 0;
  return out;
};

/** The full linear convolution by the direct sum, for short kernels. */
export const convolveDirect = (a: ArrayLike<number>, b: ArrayLike<number>): Float64Array => {
  const [long, short] = a.length >= b.length ? [a, b] : [b, a];
  const out = new Float64Array(a.length + b.length - 1);
  for (let j = 0; j < short.length; j++) {
    const w = short[j]!;
    for (let i = 0; i < long.length; i++) out[i + j] = out[i + j]! + w * long[i]!;
  }
  return out;
};
