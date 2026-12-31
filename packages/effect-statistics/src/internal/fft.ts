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

/** `unscaled`, then a pass multiplying its result by `by` unless that is 1. */
const scaling =
  (unscaled: Unscaled): Transform =>
  (xr, xi, yr, yi, by) => {
    unscaled(xr, xi, yr, yi);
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
  size: number,
  make: (n: number) => A,
): A =>
  Option.getOrElse(MutableHashMap.get(cache, size), () => {
    if (MutableHashMap.size(cache) >= maxCached) MutableHashMap.clear(cache);
    const plan = make(size);
    MutableHashMap.set(cache, size, plan);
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
const factor = (size: number): Array<number> => {
  let rest = size;
  let twos = 0;
  for (; rest % 2 === 0; rest /= 2) twos++;
  const radices = powerOfTwo(twos, size <= 4096);
  for (let term = 3; term * term <= rest; term += 2) {
    for (; rest % term === 0; rest /= term) radices.push(term);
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

const passCost = (radix: number): number => unrolledCost[radix] ?? 0.85 * radix;

/** The cost of a mixed-radix transform of length n, in passCost units. */
const cost = (size: number): number =>
  size * factor(size).reduce((sum, radix) => sum + passCost(radix), 0);

/** Every 2ᵃ3ᵇ5ᶜ from n up to the next power of two, smallest first. */
const smoothFrom = (count: number): Array<number> => {
  const limit = 2 ** Math.ceil(Math.log2(count));
  const sizes: Array<number> = [];
  for (let f5 = 1; f5 <= limit; f5 *= 5) {
    for (let f35 = f5; f35 <= limit; f35 *= 3) {
      let size = f35;
      while (size < count) size *= 2;
      if (size <= limit) sizes.push(size);
    }
  }
  return sizes.sort((left, right) => left - right);
};

/** The smallest 2ᵃ3ᵇ5ᶜ at least n. */
export const smooth = (size: number): number => smoothFrom(size)[0]!;

const makePlan = (count: number): Transform => {
  // Bluestein's inner length: the cheapest 2ᵃ3ᵇ5ᶜ at least 2n − 1.
  const half = smoothFrom(2 * count - 1).reduce((best, size) =>
    cost(size) < cost(best) ? size : best,
  );
  // Its three pointwise products cost about as much as a pass each.
  const bluestein = 2 * cost(half) + 3 * 2 * half;
  return bluestein < cost(count) ? makeBluestein(count, half) : makeStockham(count, factor(count));
};

/** The SIMD transform where it can run, else the JS passes. */
const makeStockham = (size: number, radices: ReadonlyArray<number>): Transform => {
  const js = scaling(makeJsStockham(size, radices));
  return Option.getOrElse(Wasm.plan(size, js), () => js);
};

const makeJsStockham = (size: number, radices: ReadonlyArray<number>): Unscaled => {
  const twiddles = new Float64Array(
    2 *
      radices.reduce(
        (sum, radice, index) => sum + (radice - 1) * stride(size, radices, index + 1),
        0,
      ),
  );
  const passes: Array<Pass> = [];
  let offset = 0;
  let value = 1;
  for (const radice of radices) {
    // Runs of length s, m apart; this pass's twiddles W^(qr), q < m, 0 < r < p, start at offset.
    const quotient = size / (value * radice);
    let at = offset;
    for (let position = 0; position < quotient; position++) {
      for (let row = 1; row < radice; row++) {
        // qr mod pm keeps the angle exact.
        const angle =
          (-2 * Math.PI * ((position * row) % (radice * quotient))) / (radice * quotient);
        twiddles[at++] = Math.cos(angle);
        twiddles[at++] = Math.sin(angle);
      }
    }
    passes.push(pass(radice, quotient, value, twiddles, offset));
    offset = at;
    value *= radice;
  }
  const br = new Float64Array(size);
  const bi = new Float64Array(size);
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
const stride = (size: number, radices: ReadonlyArray<number>, from: number): number =>
  radices.slice(0, from).reduce((rest, radice) => rest / radice, size);

const pass = (
  radix: number,
  half: number,
  value: number,
  twiddles: Float64Array,
  offset: number,
): Pass => {
  if (radix === 8 && value === 1) {
    return (xr, xi, yr, yi) => Passes.radix8First(xr, xi, yr, yi, half, twiddles, offset);
  }
  if (radix === 4 && half === 1)
    return (xr, xi, yr, yi) => Passes.radix4Last(xr, xi, yr, yi, value);
  const unrolledPass = unrolled[radix];
  if (unrolledPass !== undefined) {
    return (xr, xi, yr, yi) => unrolledPass(xr, xi, yr, yi, half, value, twiddles, offset);
  }
  const shifted = (radix - 1) >> 1;
  const roots = new Float64Array(2 * shifted * shifted);
  for (let row = 1; row <= shifted; row++) {
    for (let column = 1; column <= shifted; column++) {
      // jr mod p keeps the angle exact.
      const angle = (2 * Math.PI * ((column * row) % radix)) / radix;
      roots[2 * ((row - 1) * shifted + column - 1)] = Math.cos(angle);
      roots[2 * ((row - 1) * shifted + column - 1) + 1] = Math.sin(angle);
    }
  }
  const scratch = new Float64Array(4 * radix);
  return (xr, xi, yr, yi) =>
    Passes.radixN(xr, xi, yr, yi, half, value, twiddles, offset, radix, roots, scratch);
};

/** Bluestein's chirp-z: the length-n DFT as a convolution of smooth length m. */
const makeBluestein = (size: number, half: number): Transform => {
  const wr = new Float64Array(size);
  const wi = new Float64Array(size);
  for (let frequency = 0; frequency < size; frequency++) {
    // k² mod 2n keeps the chirp's angle small and exact.
    const angle = (-Math.PI * ((frequency * frequency) % (2 * size))) / size;
    wr[frequency] = Math.cos(angle);
    wi[frequency] = Math.sin(angle);
  }
  // The transform of the conjugate chirp, scaled by 1/m.
  const br = new Float64Array(half);
  const bi = new Float64Array(half);
  br[0] = wr[0]! / half;
  bi[0] = -wi[0]! / half;
  for (let frequency = 1; frequency < size; frequency++) {
    br[frequency] = br[half - frequency] = wr[frequency]! / half;
    bi[frequency] = bi[half - frequency] = -wi[frequency]! / half;
  }
  const inner = makeStockham(half, factor(half));
  inner(br, bi, br, bi, 1);
  const ar = new Float64Array(half);
  const ai = new Float64Array(half);
  return scaling((xr, xi, yr, yi) => {
    product(xr, xi, wr, wi, ar, ai, size);
    ar.fill(0, size);
    ai.fill(0, size);
    inner(ar, ai, ar, ai, 1);
    // Multiply by the chirp's transform, then invert by the swap trick.
    product(ar, ai, br, bi, ar, ai, half);
    inner(ai, ar, ai, ar, 1);
    product(ar, ai, wr, wi, yr, yi, size);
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
  const count = xr.length;
  if (count === 1) {
    yr[0] = xr[0]! * by;
    yi[0] = xi[0]! * by;
  } else if (count > 1) cached(plans, count, makePlan)(xr, xi, yr, yi, by);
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
  const count = re.length;
  const out = split(count);
  if (re instanceof Float64Array && im instanceof Float64Array && im.length === count) {
    direction(re, im, out.re, out.im, by);
    return out;
  }
  out.re.set(re);
  if (im.length <= count) out.im.set(im);
  else for (let row = 0; row < count; row++) out.im[row] = im[row]!;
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

const makeRealPlan = (size: number): RealPlan => {
  const half = size >> 1;
  const weights = new Float64Array(2 * (half + 1));
  for (let inner = 0; inner <= half; inner++) {
    weights[2 * inner] = Math.cos((2 * Math.PI * inner) / size);
    weights[2 * inner + 1] = -Math.sin((2 * Math.PI * inner) / size);
  }
  return {
    w: weights,
    xr: new Float64Array(half + 1),
    xi: new Float64Array(half + 1),
    zr: new Float64Array(half),
    zi: new Float64Array(half),
    yr: new Float64Array(half),
    yi: new Float64Array(half),
  };
};

/** Two arrays of length n in one allocation, which is what costs. */
const split = (size: number): Split => {
  const both = new Float64Array(2 * size);
  return { re: both.subarray(0, size), im: both.subarray(size) };
};

/**
 * The non-negative frequencies of a real signal of even length n, through a
 * complex transform of length n/2 over the interleaved even and odd samples.
 */
export const realForwardEven = (design: ArrayLike<number>, size: number): Split =>
  Option.getOrElse(Wasm.realForward(design, size), () => realForwardJs(design, size));

const realForwardJs = (design: ArrayLike<number>, size: number): Split => {
  const half = size >> 1;
  const plan = cached(realPlans, size, makeRealPlan);
  const { w: weights } = plan;
  // Pack the even and odd samples into the plan's scratch, then transform into the result.
  for (let column = 0; column < half; column++) {
    plan.zr[column] = design[2 * column] ?? 0;
    plan.zi[column] = design[2 * column + 1] ?? 0;
  }
  const { im: zi, re: zr } = split(half + 1);
  forward(plan.zr, plan.zi, zr.subarray(0, half), zi.subarray(0, half));
  zr[half] = zr[0]!;
  zi[half] = zi[0]!;
  // Pair k with half − k so both are read before either is written.
  for (let inner = 0; 2 * inner <= half; inner++) {
    const difference = half - inner;
    const pr = zr[inner]!;
    const pi = zi[inner]!;
    const qr = zr[difference]!;
    const qi = zi[difference]!;
    // E = (Zₖ + conj Zⱼ)/2, O = (Zₖ − conj Zⱼ)/2i, Xₖ = E + wᵏ O; Xⱼ mirrors it.
    const er = 0.5 * (pr + qr);
    const ei = 0.5 * (pi - qi);
    const or = 0.5 * (pi + qi);
    const oi = 0.5 * (qr - pr);
    const wr = weights[2 * inner]!;
    const wi = weights[2 * inner + 1]!;
    const tr = wr * or - wi * oi;
    const ti = wr * oi + wi * or;
    zr[inner] = er + tr;
    zi[inner] = ei + ti;
    if (difference !== inner) {
      // Xⱼ = conj(E) + wʲ conj(O) = conj(E − wᵏ O), as wʲ = −conj(wᵏ).
      zr[difference] = er - tr;
      zi[difference] = ti - ei;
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
  size: number,
  by: number,
  keep = size,
): Float64Array =>
  Option.getOrElse(Wasm.realInverse(re, im, size, by, keep), () =>
    realInverseJs(re, im, size, by, keep),
  );

const realInverseJs = (
  re: ArrayLike<number>,
  im: ArrayLike<number>,
  size: number,
  by: number,
  keep: number,
): Float64Array => {
  const half = size >> 1;
  const plan = cached(realPlans, size, makeRealPlan);
  const { w: weights, xi, xr, zi, zr } = plan;
  // The spectrum padded or truncated to half + 1, as irfft reads it.
  const smallest = Math.min(re.length, half + 1);
  for (let inner = 0; inner < smallest; inner++) {
    xr[inner] = re[inner]!;
    xi[inner] = im[inner] ?? 0;
  }
  xr.fill(0, smallest);
  xi.fill(0, smallest);
  xi[0] = 0;
  xi[half] = 0;
  for (let inner = 0; 2 * inner <= half; inner++) {
    const difference = half - inner;
    const pr = xr[inner]!;
    const pi = xi[inner]!;
    const qr = xr[difference]!;
    const qi = xi[difference]!;
    // E = (Xₖ + conj Xⱼ), O = (Xₖ − conj Xⱼ) conj(wᵏ); Zₖ = E + iO (times 2).
    const er = pr + qr;
    const ei = pi - qi;
    const dr = pr - qr;
    const di = pi + qi;
    const wr = weights[2 * inner]!;
    const wi = weights[2 * inner + 1]!;
    const or = dr * wr + di * wi;
    const oi = di * wr - dr * wi;
    if (inner < half) {
      zr[inner] = er - oi;
      zi[inner] = ei + or;
    }
    if (difference !== inner && difference < half) {
      // Zⱼ = conj(E) + i conj(O), as wʲ = −conj(wᵏ).
      zr[difference] = er + oi;
      zi[difference] = -ei + or;
    }
  }
  inverse(zr, zi, plan.yr, plan.yi);
  const out = new Float64Array(Math.min(size, keep));
  for (let column = 0; 2 * column < out.length; column++) {
    out[2 * column] = plan.yr[column]! * by;
    if (2 * column + 1 < out.length) out[2 * column + 1] = plan.yi[column]! * by;
  }
  return out;
};

const scaleSplit = (item: Split, by: number): void => {
  const { im, re } = item;
  for (let row = 0; row < re.length; row++) {
    re[row] = re[row]! * by;
    im[row] = im[row]! * by;
  }
};

/** a ← a · b, elementwise over a's length. */
export const multiply = (left: Split, right: Split): void =>
  product(left.re, left.im, right.re, right.im, left.re, left.im, left.re.length);

/** (or, oi) ← (ar, ai) · (br, bi) for the first n; the output may be either input. */
const product = (
  ar: Float64Array,
  ai: Float64Array,
  br: Float64Array,
  bi: Float64Array,
  or: Float64Array,
  oi: Float64Array,
  size: number,
): void => {
  for (let inner = 0; inner < size; inner++) {
    const xr = ar[inner]!;
    const xi = ai[inner]!;
    or[inner] = xr * br[inner]! - xi * bi[inner]!;
    oi[inner] = xr * bi[inner]! + xi * br[inner]!;
  }
};

/** The full length-n spectrum of a real signal from its non-negative frequencies. */
export const hermitian = (re: ArrayLike<number>, im: ArrayLike<number>, size: number): Split => {
  const out = { re: new Float64Array(size), im: new Float64Array(size) };
  // The imaginary part at 0 drops out of a real signal.
  for (let inner = 1; inner < size; inner++) {
    const mirrored = !(inner < re.length && inner <= size - inner);
    const difference = mirrored ? size - inner : inner;
    out.re[inner] = re[difference] ?? 0;
    out.im[inner] = mirrored ? -(im[difference] ?? 0) : (im[difference] ?? 0);
  }
  if (size > 0) out.re[0] = re[0] ?? 0;
  return out;
};

/** The full linear convolution by the direct sum, for short kernels. */
export const convolveDirect = (left: ArrayLike<number>, right: ArrayLike<number>): Float64Array => {
  const [long, short] = left.length >= right.length ? [left, right] : [right, left];
  const out = new Float64Array(left.length + right.length - 1);
  for (let column = 0; column < short.length; column++) {
    const shortEntry = short[column]!;
    for (let row = 0; row < long.length; row++)
      out[row + column] = out[row + column]! + shortEntry * long[row]!;
  }
  return out;
};
