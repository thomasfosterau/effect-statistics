/**
 * The discrete Fourier transform of any length (radix-2, or Bluestein's
 * chirp-z for other lengths), real transforms and convolution, matching
 * NumPy's `fft`, `rfft`, `irfft` and `convolve`. Complex data are split into
 * real and imaginary arrays.
 *
 * @example
 * ```ts
 * import * as Fft from "@thomasfosterau/effect-statistics/Fft"
 *
 * Fft.convolve([1, 2, 3], [0, 1, 0.5]) // [0, 1, 2.5, 4, 1.5]
 * ```
 *
 * @since 0.3.0
 */
import * as Kernel from "./internal/numerics.ts";

/**
 * Complex values as parallel real and imaginary arrays.
 *
 * @category models
 * @since 0.3.0
 */
export interface Complex {
  readonly re: Float64Array;
  readonly im: Float64Array;
}

const transformed = (re: ArrayLike<number>, im: ArrayLike<number>, sign: number): Complex => {
  const out = {
    re: Float64Array.from(re),
    im: Float64Array.from({ length: re.length }, (_, i) => im[i] ?? 0),
  };
  Kernel.transform(out.re, out.im, sign);
  return out;
};

/**
 * The forward transform Xₖ = Σⱼ xⱼ e^(−2πijk/n), as NumPy's `fft`.
 *
 * @example
 * ```ts
 * import * as Fft from "@thomasfosterau/effect-statistics/Fft"
 *
 * Fft.forward([1, 1, 1, 1], [0, 0, 0, 0]).re // [4, 0, 0, 0]
 * ```
 *
 * @category transforms
 * @since 0.3.0
 */
export const forward = (re: ArrayLike<number>, im: ArrayLike<number>): Complex =>
  transformed(re, im, -1);

/**
 * The inverse transform, scaled by 1/n, so `inverse(forward(x))` is `x`, as
 * NumPy's `ifft`.
 *
 * @example
 * ```ts
 * import * as Fft from "@thomasfosterau/effect-statistics/Fft"
 *
 * Fft.inverse([4, 0, 0, 0], [0, 0, 0, 0]).re // [1, 1, 1, 1]
 * ```
 *
 * @category transforms
 * @since 0.3.0
 */
export const inverse = (re: ArrayLike<number>, im: ArrayLike<number>): Complex => {
  const out = transformed(re, im, 1);
  const n = out.re.length;
  return { re: out.re.map((v) => v / n), im: out.im.map((v) => v / n) };
};

/**
 * The transform of real data: the n/2 + 1 non-negative frequencies, as
 * NumPy's `rfft`.
 *
 * @example
 * ```ts
 * import * as Fft from "@thomasfosterau/effect-statistics/Fft"
 *
 * Fft.realForward([1, 0, -1, 0]).re // [0, 2, 0]
 * ```
 *
 * @category transforms
 * @since 0.3.0
 */
export const realForward = (x: ArrayLike<number>): Complex => {
  const full = transformed(x, new Float64Array(x.length), -1);
  const half = Math.floor(x.length / 2) + 1;
  return { re: full.re.slice(0, half), im: full.im.slice(0, half) };
};

/**
 * The real signal of length `n` (default 2(m − 1)) with the given
 * non-negative frequencies, as NumPy's `irfft`.
 *
 * @example
 * ```ts
 * import * as Fft from "@thomasfosterau/effect-statistics/Fft"
 *
 * Fft.realInverse([0, 2, 0], [0, 0, 0]) // [1, 0, -1, 0]
 * ```
 *
 * @category transforms
 * @since 0.3.0
 */
export const realInverse = (
  re: ArrayLike<number>,
  im: ArrayLike<number>,
  n = 2 * (re.length - 1),
): Float64Array => {
  // Rebuild the Hermitian spectrum; the imaginary parts at 0 (and n/2) drop out of a real signal.
  const full = Float64Array.from({ length: n }, (_, k) =>
    k < re.length && k <= n - k ? (re[k] ?? 0) : (re[n - k] ?? 0),
  );
  const fullIm = Float64Array.from({ length: n }, (_, k) =>
    k === 0 || 2 * k === n ? 0 : k < re.length && k <= n - k ? (im[k] ?? 0) : -(im[n - k] ?? 0),
  );
  return inverse(full, fullIm).re;
};

/**
 * The full linear convolution of `a` and `b` (length a + b − 1) through the
 * FFT, as NumPy's `convolve(a, b)`.
 *
 * @example
 * ```ts
 * import * as Fft from "@thomasfosterau/effect-statistics/Fft"
 *
 * Fft.convolve([1, 1], [1, 1]) // [1, 2, 1]
 * ```
 *
 * @category convolution
 * @since 0.3.0
 */
export const convolve = (a: ArrayLike<number>, b: ArrayLike<number>): Float64Array => {
  const length = a.length + b.length - 1;
  const size = 2 ** Math.ceil(Math.log2(Math.max(length, 1)));
  const pad = (x: ArrayLike<number>) => Float64Array.from({ length: size }, (_, i) => x[i] ?? 0);
  const fa = forward(pad(a), new Float64Array(size));
  const fb = forward(pad(b), new Float64Array(size));
  const product = inverse(
    fa.re.map((r, k) => r * (fb.re[k] ?? 0) - (fa.im[k] ?? 0) * (fb.im[k] ?? 0)),
    fa.re.map((r, k) => r * (fb.im[k] ?? 0) + (fa.im[k] ?? 0) * (fb.re[k] ?? 0)),
  );
  return product.re.slice(0, length);
};
