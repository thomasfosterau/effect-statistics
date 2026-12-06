/**
 * FFT kernels. Every transform runs the forward kernel: the unscaled inverse
 * of (re, im) is the forward transform of (im, re). Plans (bit-reversal
 * pairs, twiddles, Bluestein chirps) are cached per length.
 */
import * as MutableHashMap from "effect/MutableHashMap";
import * as Option from "effect/Option";

interface Pow2Plan {
  /** Index pairs (i, j), i < j, swapped by the bit-reversal permutation. */
  readonly swaps: Uint32Array;
  /** Per radix-4 stage, for each k < q: w¹ᵏ, w²ᵏ, w³ᵏ as (re, im) pairs. */
  readonly twiddles: Float64Array;
  readonly odd: boolean;
}

interface BluesteinPlan {
  readonly m: number;
  /** The chirp e^(−iπk²/n). */
  readonly wr: Float64Array;
  readonly wi: Float64Array;
  /** The transform of the conjugate chirp, scaled by 1/m. */
  readonly br: Float64Array;
  readonly bi: Float64Array;
  readonly ar: Float64Array;
  readonly ai: Float64Array;
}

/** Complex values as parallel real and imaginary arrays. */
export interface Split {
  readonly re: Float64Array;
  readonly im: Float64Array;
}

/** Indexed by log₂ n. */
const pow2Plans: Array<Pow2Plan> = [];
const bluesteinPlans = MutableHashMap.empty<number, BluesteinPlan>();
const realTwiddles = MutableHashMap.empty<number, Float64Array>();
// Arbitrary lengths are unbounded, so their caches are cleared once they grow past this.
const maxCached = 32;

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

const pow2Plan = (n: number): Pow2Plan => {
  const bits = 31 - Math.clz32(n);
  return (pow2Plans[bits] ??= makePow2Plan(n, bits));
};

const makePow2Plan = (n: number, bits: number): Pow2Plan => {
  const swaps: Array<number> = [];
  for (let i = 1; i < n; i++) {
    const j = reverse(i, bits);
    if (i < j) swaps.push(i, j);
  }
  const odd = (bits & 1) === 1;
  // The stages after the first: q = 2, 8, 32, … when log₂ n is odd, else 4, 16, ….
  let size = 0;
  for (let q = odd ? 2 : 4; 4 * q <= n; q *= 4) size += 6 * q;
  const twiddles = new Float64Array(size);
  let at = 0;
  for (let q = odd ? 2 : 4; 4 * q <= n; q *= 4) {
    const step = (-2 * Math.PI) / (4 * q);
    for (let k = 0; k < q; k++) {
      twiddles[at++] = Math.cos(step * k);
      twiddles[at++] = Math.sin(step * k);
      twiddles[at++] = Math.cos(step * 2 * k);
      twiddles[at++] = Math.sin(step * 2 * k);
      twiddles[at++] = Math.cos(step * 3 * k);
      twiddles[at++] = Math.sin(step * 3 * k);
    }
  }
  return { swaps: Uint32Array.from(swaps), twiddles, odd };
};

const reverse = (i: number, bits: number): number => {
  let r = 0;
  for (let b = 0; b < bits; b++) {
    r = (r << 1) | (i & 1);
    i >>= 1;
  }
  return r;
};

/** In-place forward FFT of a power-of-two length: radix-4 decimation in time, after one radix-2 stage when log₂ n is odd. */
const pow2 = (re: Float64Array, im: Float64Array, n: number): void => {
  const { odd, swaps, twiddles } = pow2Plan(n);
  for (let s = 0; s < swaps.length; s += 2) {
    const i = swaps[s]!;
    const j = swaps[s + 1]!;
    const tr = re[i]!;
    re[i] = re[j]!;
    re[j] = tr;
    const ti = im[i]!;
    im[i] = im[j]!;
    im[j] = ti;
  }
  let q: number;
  if (odd) {
    for (let i = 0; i < n; i += 2) {
      const ar = re[i]!;
      const ai = im[i]!;
      const br = re[i + 1]!;
      const bi = im[i + 1]!;
      re[i] = ar + br;
      im[i] = ai + bi;
      re[i + 1] = ar - br;
      im[i + 1] = ai - bi;
    }
    q = 2;
  } else {
    // Sub-blocks in bit-reversed order hold x[4m], x[4m+2], x[4m+1], x[4m+3].
    for (let i = 0; i < n; i += 4) {
      const ar = re[i]!;
      const ai = im[i]!;
      const br = re[i + 1]!;
      const bi = im[i + 1]!;
      const cr = re[i + 2]!;
      const ci = im[i + 2]!;
      const dr = re[i + 3]!;
      const di = im[i + 3]!;
      const sr = ar + br;
      const si = ai + bi;
      const tr = ar - br;
      const ti = ai - bi;
      const ur = cr + dr;
      const ui = ci + di;
      const vr = cr - dr;
      const vi = ci - di;
      re[i] = sr + ur;
      im[i] = si + ui;
      re[i + 1] = tr + vi;
      im[i + 1] = ti - vr;
      re[i + 2] = sr - ur;
      im[i + 2] = si - ui;
      re[i + 3] = tr - vi;
      im[i + 3] = ti + vr;
    }
    q = 4;
  }
  let offset = 0;
  for (; 4 * q <= n; q *= 4) {
    const length = 4 * q;
    for (let start = 0; start < n; start += length) {
      for (let k = 0, t = offset; k < q; k++, t += 6) {
        const i0 = start + k;
        const i1 = i0 + q;
        const i2 = i1 + q;
        const i3 = i2 + q;
        const w1r = twiddles[t]!;
        const w1i = twiddles[t + 1]!;
        const w2r = twiddles[t + 2]!;
        const w2i = twiddles[t + 3]!;
        const w3r = twiddles[t + 4]!;
        const w3i = twiddles[t + 5]!;
        const ar = re[i0]!;
        const ai = im[i0]!;
        const xr = re[i1]!;
        const xi = im[i1]!;
        const br = xr * w2r - xi * w2i;
        const bi = xr * w2i + xi * w2r;
        const yr = re[i2]!;
        const yi = im[i2]!;
        const cr = yr * w1r - yi * w1i;
        const ci = yr * w1i + yi * w1r;
        const zr = re[i3]!;
        const zi = im[i3]!;
        const dr = zr * w3r - zi * w3i;
        const di = zr * w3i + zi * w3r;
        const sr = ar + br;
        const si = ai + bi;
        const tr = ar - br;
        const ti = ai - bi;
        const ur = cr + dr;
        const ui = ci + di;
        const vr = cr - dr;
        const vi = ci - di;
        re[i0] = sr + ur;
        im[i0] = si + ui;
        re[i1] = tr + vi;
        im[i1] = ti - vr;
        re[i2] = sr - ur;
        im[i2] = si - ui;
        re[i3] = tr - vi;
        im[i3] = ti + vr;
      }
    }
    offset += 6 * q;
  }
};

const makeBluesteinPlan = (n: number): BluesteinPlan => {
  let m = 1;
  while (m < 2 * n - 1) m <<= 1;
  const wr = new Float64Array(n);
  const wi = new Float64Array(n);
  for (let k = 0; k < n; k++) {
    // k² mod 2n keeps the chirp's angle small and exact.
    const angle = (-Math.PI * ((k * k) % (2 * n))) / n;
    wr[k] = Math.cos(angle);
    wi[k] = Math.sin(angle);
  }
  const br = new Float64Array(m);
  const bi = new Float64Array(m);
  br[0] = wr[0]! / m;
  bi[0] = -wi[0]! / m;
  for (let k = 1; k < n; k++) {
    br[k] = br[m - k] = wr[k]! / m;
    bi[k] = bi[m - k] = -wi[k]! / m;
  }
  pow2(br, bi, m);
  return { m, wr, wi, br, bi, ar: new Float64Array(m), ai: new Float64Array(m) };
};

/** Bluestein's chirp-z: the length-n DFT as a convolution of power-of-two length. */
const bluestein = (re: Float64Array, im: Float64Array, n: number): void => {
  const { ai, ar, bi, br, m, wi, wr } = cached(bluesteinPlans, n, makeBluesteinPlan);
  for (let k = 0; k < n; k++) {
    const xr = re[k]!;
    const xi = im[k]!;
    ar[k] = xr * wr[k]! - xi * wi[k]!;
    ai[k] = xr * wi[k]! + xi * wr[k]!;
  }
  ar.fill(0, n);
  ai.fill(0, n);
  pow2(ar, ai, m);
  // Multiply by the chirp's transform, then invert by the swap trick.
  for (let k = 0; k < m; k++) {
    const xr = ar[k]!;
    const xi = ai[k]!;
    ar[k] = xr * br[k]! - xi * bi[k]!;
    ai[k] = xr * bi[k]! + xi * br[k]!;
  }
  pow2(ai, ar, m);
  for (let k = 0; k < n; k++) {
    const xr = ar[k]!;
    const xi = ai[k]!;
    re[k] = xr * wr[k]! - xi * wi[k]!;
    im[k] = xr * wi[k]! + xi * wr[k]!;
  }
};

/** In-place forward DFT of any length, unscaled. */
export const forward = (re: Float64Array, im: Float64Array): void => {
  const n = re.length;
  if (n <= 1) return;
  if ((n & (n - 1)) === 0) pow2(re, im, n);
  else bluestein(re, im, n);
};

/** In-place inverse DFT of any length, unscaled. */
export const inverse = (re: Float64Array, im: Float64Array): void => forward(im, re);

/** e^(−2πik/n) for k ≤ n/2, interleaved (re, im). */
const makeRealPlan = (n: number): Float64Array => {
  const half = n >> 1;
  const w = new Float64Array(2 * (half + 1));
  for (let k = 0; k <= half; k++) {
    w[2 * k] = Math.cos((2 * Math.PI * k) / n);
    w[2 * k + 1] = -Math.sin((2 * Math.PI * k) / n);
  }
  return w;
};

/**
 * The non-negative frequencies of a real signal of even length n, through a
 * complex transform of length n/2 over the interleaved even and odd samples.
 */
export const realForwardEven = (x: ArrayLike<number>, n: number): Split => {
  const half = n >> 1;
  const zr = new Float64Array(half + 1);
  const zi = new Float64Array(half + 1);
  for (let j = 0; j < half; j++) {
    zr[j] = x[2 * j] ?? 0;
    zi[j] = x[2 * j + 1] ?? 0;
  }
  forward(zr.subarray(0, half), zi.subarray(0, half));
  zr[half] = zr[0]!;
  zi[half] = zi[0]!;
  const w = cached(realTwiddles, n, makeRealPlan);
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
 * im)[0..n/2], unscaled: n times NumPy's `irfft`. Missing frequencies are
 * zero, and the imaginary parts at 0 and n/2 are ignored, as `irfft` does.
 */
export const realInverseEven = (
  re: ArrayLike<number>,
  im: ArrayLike<number>,
  n: number,
): Float64Array => {
  const half = n >> 1;
  const zr = new Float64Array(half);
  const zi = new Float64Array(half);
  const w = cached(realTwiddles, n, makeRealPlan);
  const spectrum = (k: number, part: ArrayLike<number>) => (k < re.length ? (part[k] ?? 0) : 0);
  for (let k = 0; 2 * k <= half; k++) {
    const j = half - k;
    const pr = spectrum(k, re);
    const pi = k === 0 ? 0 : spectrum(k, im);
    const qr = spectrum(j, re);
    const qi = j === half ? 0 : spectrum(j, im);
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
  inverse(zr, zi);
  const out = new Float64Array(n);
  for (let j = 0; j < half; j++) {
    out[2 * j] = zr[j]!;
    out[2 * j + 1] = zi[j]!;
  }
  return out;
};

/** Fresh arrays holding `re` and `im`, the latter truncated or zero-padded to `re`'s length. */
export const copy = (re: ArrayLike<number>, im: ArrayLike<number>): Split => {
  const n = re.length;
  const out = { re: new Float64Array(n), im: new Float64Array(n) };
  out.re.set(re);
  const m = Math.min(n, im.length);
  for (let i = 0; i < m; i++) out.im[i] = im[i]!;
  return out;
};

export const scale = (x: Float64Array, by: number): Float64Array => {
  for (let i = 0; i < x.length; i++) x[i] = x[i]! * by;
  return x;
};

/** a ← a · b, elementwise over a's length. */
export const multiply = (a: Split, b: Split): void => {
  const { im: ai, re: ar } = a;
  const { im: bi, re: br } = b;
  for (let k = 0; k < ar.length; k++) {
    const xr = ar[k]!;
    const xi = ai[k]!;
    ar[k] = xr * br[k]! - xi * bi[k]!;
    ai[k] = xr * bi[k]! + xi * br[k]!;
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
