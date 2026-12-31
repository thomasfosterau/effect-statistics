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
  return Kernel.transformed(re, im, Kernel.forward);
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
  return Kernel.transformed(re, im, Kernel.inverse, 1 / re.length);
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
export const realForward = (design: ArrayLike<number>): Complex => {
  const count = design.length;
  if (count >= 2 && count % 2 === 0) return Kernel.realForwardEven(design, count);
  const full = Kernel.transformed(design, [], Kernel.forward);
  const half = Math.floor(count / 2) + 1;
  return { re: full.re.slice(0, half), im: full.im.slice(0, half) };
};

/**
 * The real signal of length `product` (default 2(m − 1)) with the given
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
  product = 2 * (re.length - 1),
): Float64Array => {
  if (product >= 2 && product % 2 === 0)
    return Kernel.realInverseEven(re, im, product, 1 / product);
  const full = Kernel.hermitian(re, im, product);
  return inverse(full.re, full.im).re;
};

/**
 * The full linear convolution of `left` and `right` (length a + b − 1) through the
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
export const convolve = (left: ArrayLike<number>, right: ArrayLike<number>): Float64Array => {
  const length = left.length + right.length - 1;
  if (length <= 1) {
    return Float64Array.of((left[0] ?? 0) * (right[0] ?? 0)).subarray(0, Math.max(length, 0));
  }
  // An even 2ᵃ3ᵇ5ᶜ: its real transform is a smooth complex one of half the length.
  const size = 2 * Kernel.smooth(Math.ceil(length / 2));
  // Measured costs in ns: about 1.9 per multiply-add, 3.5 · size · log₂ size for the three transforms.
  if (1.9 * left.length * right.length < 3.5 * size * Math.log2(size) + 5000) {
    return Kernel.convolveDirect(left, right);
  }
  const fa = Kernel.realForwardEven(left, size);
  const fb = Kernel.realForwardEven(right, size);
  Kernel.multiply(fa, fb);
  return Kernel.realInverseEven(fa.re, fa.im, size, 1 / size, length);
};
