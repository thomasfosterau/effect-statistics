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
import * as Kernel from "./internal/fft.ts";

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
export const forward = (re: ArrayLike<number>, im: ArrayLike<number>): Complex => {
  const out = Kernel.copy(re, im);
  Kernel.forward(out.re, out.im);
  return out;
};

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
  const out = Kernel.copy(re, im);
  Kernel.inverse(out.re, out.im);
  Kernel.scale(out.re, 1 / out.re.length);
  Kernel.scale(out.im, 1 / out.im.length);
  return out;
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
  const n = x.length;
  if (n >= 2 && n % 2 === 0) return Kernel.realForwardEven(x, n);
  const full = Kernel.copy(x, []);
  Kernel.forward(full.re, full.im);
  const half = Math.floor(n / 2) + 1;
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
  if (n >= 2 && n % 2 === 0) return Kernel.scale(Kernel.realInverseEven(re, im, n), 1 / n);
  const full = Kernel.hermitian(re, im, n);
  return inverse(full.re, full.im).re;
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
  if (length <= 1)
    return Float64Array.of((a[0] ?? 0) * (b[0] ?? 0)).subarray(0, Math.max(length, 0));
  const size = 2 ** Math.ceil(Math.log2(length));
  const fa = Kernel.realForwardEven(a, size);
  const fb = Kernel.realForwardEven(b, size);
  Kernel.multiply(fa, fb);
  return Kernel.scale(Kernel.realInverseEven(fa.re, fa.im, size), 1 / size).slice(0, length);
};
