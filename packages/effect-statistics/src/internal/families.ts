/**
 * Kernels for the families whose CDFs need more than a special function: the
 * von Mises (SciPy's CDF, Best and Fisher's sampler as NumPy's), the
 * skew-normal tail, and the Bartlett and LKJ matrix samplers.
 *
 * @internal
 */
import { tanhSinh } from "./search.ts";
import { standardGamma, standardNormal } from "./sampling.ts";
import { LN_SQRT_2PI, besselI0e, logNormalCdf, normalCdf, owensT } from "./special.ts";

interface Uniform {
  readonly nextDouble: () => number;
}

const cdfSeries = (component: number, value: number, probability: number): number => {
  const sine = Math.sin(value);
  const cosine = Math.cos(value);
  let sn = Math.sin(probability * value);
  let cn = Math.cos(probability * value);
  let correlation = 0;
  let variance = 0;
  for (let count = probability - 1; count > 0; count--) {
    const next = sn * cosine - cn * sine;
    cn = cn * cosine + sn * sine;
    sn = next;
    correlation = 1 / ((2 * count) / component + correlation);
    variance = correlation * (sn / count + variance);
  }
  return Math.min(1, Math.max(0, 0.5 + value / (2 * Math.PI) + variance / Math.PI));
};

/** `P(X ≤ x)` for `x ∈ [−π, π]` under the von Mises with mean 0 and concentration `k`. */
export const vonMisesCdf = (component: number, value: number): number =>
  component < 50
    ? cdfSeries(component, value, Math.ceil(28 + 0.5 * component - 100 / (component + 5)))
    : normalCdf((Math.sqrt(2 / Math.PI) / besselI0e(component)) * Math.sin(value / 2));

/** `E[|X|ᵐ]` under the von Mises with mean 0 and concentration `k`, by quadrature. */
export const vonMisesMoment = (component: number, mean: number): number =>
  tanhSinh((left, right) => {
    // 2 sin²(πu/2) from whichever end is nearer.
    const half = left < 0.5 ? Math.sin((Math.PI * left) / 2) : Math.cos((Math.PI * right) / 2);
    return (Math.PI * left) ** mean * Math.exp(-2 * component * half * half);
  }) / besselI0e(component);

/** One draw from the von Mises with mean 0 and concentration `k` (Best and Fisher). */
export const vonMises = (uniform: Uniform, component: number): number => {
  if (component < 1e-8) return Math.PI * (2 * uniform.nextDouble() - 1);
  if (component > 1e6) {
    const product =
      Math.sqrt(-2 * Math.log(1 - uniform.nextDouble())) *
      Math.cos(2 * Math.PI * uniform.nextDouble());
    const quotient = product / Math.sqrt(component);
    return quotient - 2 * Math.PI * Math.round(quotient / (2 * Math.PI));
  }
  let spread: number;
  if (component < 1e-5) spread = 1 / component + component;
  else {
    const sum = 1 + Math.sqrt(1 + 4 * component * component);
    const rho = (sum - Math.sqrt(2 * sum)) / (2 * component);
    spread = (1 + rho * rho) / (2 * rho);
  }
  let weight: number;
  for (;;) {
    const cosine = Math.cos(Math.PI * uniform.nextDouble());
    weight = (1 + spread * cosine) / (spread + cosine);
    const product = component * (spread - weight);
    const drawn = uniform.nextDouble();
    if (product * (2 - product) - drawn >= 0 || Math.log(product / drawn) + 1 - product >= 0) break;
  }
  const angle = Math.acos(Math.max(-1, Math.min(1, weight)));
  return uniform.nextDouble() < 0.5 ? -angle : angle;
};

/** `ln` of the standard skew-normal density with shape `a`. */
const logSkewNormal = (statistic: number, amount: number): number =>
  Math.LN2 - (statistic * statistic) / 2 - LN_SQRT_2PI + logNormalCdf(amount * statistic);

/**
 * `P(X ≤ z)` for the standard skew-normal with shape `a`: `Φ(z) − 2T(z, a)`,
 * except where `z` and `a` pull opposite ways and the difference would
 * cancel, where it integrates the density instead.
 */
export const skewNormalCdf = (zScore: number, amount: number): number => {
  if (Number.isNaN(zScore)) return Number.NaN;
  if (zScore === -Infinity) return 0;
  if (zScore === Infinity) return 1;
  if (!(zScore < 0 && amount * zScore < -0.5))
    return Math.min(1, Math.max(0, normalCdf(zScore) - 2 * owensT(zScore, amount)));
  const top = logSkewNormal(zScore, amount);
  if (top === -Infinity) return 0;
  // t = z − s with s = u / (r(1 − u)), where r ≈ the log density's slope at z.
  const difference = 1 - zScore * (1 + amount * amount);
  const integral = tanhSinh(
    (left, right) =>
      Math.exp(logSkewNormal(zScore - left / (difference * right), amount) - top) / (right * right),
  );
  return (Math.exp(top) * integral) / difference;
};

/**
 * One Wishart draw `(L·A)(L·A)ᵀ` into `out` (row-major `p × p`), where `L`
 * is the scale's Cholesky factor and `A` is Bartlett's lower-triangular
 * matrix: square roots of chi-squares on the diagonal, normals below.
 */
export const wishart = (
  uniform: Uniform,
  lower: Float64Array,
  probability: number,
  df: number,
  out: Float64Array,
): Float64Array => {
  return gram(bartlettTimes(uniform, lower, probability, df), probability, out);
};

/** Bartlett's `A`, lower-triangular and row-major. */
const bartlett = (uniform: Uniform, probability: number, df: number): Float64Array => {
  const matrix = new Float64Array(probability * probability);
  for (let row = 0; row < probability; row++) {
    matrix[row * probability + row] = Math.sqrt(2 * standardGamma(uniform, (df - row) / 2));
    for (let column = 0; column < row; column++)
      matrix[row * probability + column] = standardNormal(uniform);
  }
  return matrix;
};

/** `L·A` for lower-triangular `L` and Bartlett's `A`. */
const bartlettTimes = (
  uniform: Uniform,
  lower: Float64Array,
  probability: number,
  df: number,
): Float64Array => {
  const bartlettResult = bartlett(uniform, probability, df);
  const rightHandSide = new Float64Array(probability * probability);
  for (let row = 0; row < probability; row++)
    for (let column = 0; column <= row; column++) {
      let spread = 0;
      for (let inner = column; inner <= row; inner++)
        spread += lower[row * probability + inner]! * bartlettResult[inner * probability + column]!;
      rightHandSide[row * probability + column] = spread;
    }
  return rightHandSide;
};

/**
 * One inverse-Wishart draw `(C·A⁻ᵀ)(C·A⁻ᵀ)ᵀ` into `out`, where `C` is the
 * scale's Cholesky factor: the inverse of a Wishart draw with scale `Ψ⁻¹`,
 * without inverting a full matrix.
 */
export const inverseWishart = (
  uniform: Uniform,
  coefficients: Float64Array,
  probability: number,
  df: number,
  out: Float64Array,
): Float64Array => {
  const lowerInverseResult = lowerInverse(bartlett(uniform, probability, df), probability);
  // G = C·Tᵀ: (C·Tᵀ)[i][j] = Σ_k C[i][k]·T[j][k], with k ≤ min(i, j).
  const gradient = new Float64Array(probability * probability);
  for (let row = 0; row < probability; row++)
    for (let column = 0; column < probability; column++) {
      let spread = 0;
      for (let inner = 0; inner <= Math.min(row, column); inner++)
        spread +=
          coefficients[row * probability + inner]! *
          lowerInverseResult[column * probability + inner]!;
      gradient[row * probability + column] = spread;
    }
  return gram(gradient, probability, out);
};

/** The inverse of a lower-triangular matrix, by forward substitution column by column. */
const lowerInverse = (matrix: Float64Array, probability: number): Float64Array => {
  const target = new Float64Array(probability * probability);
  for (let column = 0; column < probability; column++) {
    target[column * probability + column] = 1 / matrix[column * probability + column]!;
    for (let row = column + 1; row < probability; row++) {
      let spread = 0;
      for (let inner = column; inner < row; inner++)
        spread += matrix[row * probability + inner]! * target[inner * probability + column]!;
      target[row * probability + column] = -spread / matrix[row * probability + row]!;
    }
  }
  return target;
};

/** `out = G·Gᵀ`, symmetric. */
const gram = (gradient: Float64Array, probability: number, out: Float64Array): Float64Array => {
  for (let row = 0; row < probability; row++)
    for (let column = 0; column <= row; column++) {
      let spread = 0;
      for (let inner = 0; inner < probability; inner++)
        spread += gradient[row * probability + inner]! * gradient[column * probability + inner]!;
      out[row * probability + column] = spread;
      out[column * probability + row] = spread;
    }
  return out;
};

/**
 * One LKJ correlation matrix into `out`, through the Cholesky factor of
 * canonical partial correlations drawn as Stan's `lkj_corr_cholesky_rng`.
 * `beta(a, a)` draws one symmetric beta on `[0, 1]`.
 */
export const lkj = (
  beta: (a: number) => number,
  dimensions: number,
  eta: number,
  out: Float64Array,
): Float64Array => {
  const lower = new Float64Array(dimensions * dimensions);
  const remaining = new Float64Array(dimensions).fill(1);
  lower[0] = 1;
  let alpha = eta + 0.5 * (dimensions - 1);
  for (let row = 0; row < dimensions - 1; row++) {
    alpha -= 0.5;
    for (let column = row + 1; column < dimensions; column++) {
      const cpc = 2 * beta(alpha) - 1;
      lower[column * dimensions + row] = cpc * Math.sqrt(remaining[column]!);
      remaining[column] = remaining[column]! * (1 - cpc * cpc);
    }
    lower[(row + 1) * dimensions + row + 1] = Math.sqrt(remaining[row + 1]!);
  }
  for (let row = 0; row < dimensions; row++)
    for (let column = 0; column <= row; column++) {
      let spread = 0;
      for (let inner = 0; inner <= column; inner++)
        spread += lower[row * dimensions + inner]! * lower[column * dimensions + inner]!;
      out[row * dimensions + column] = row === column ? 1 : spread;
      out[column * dimensions + row] = row === column ? 1 : spread;
    }
  return out;
};

/** Draws until `draw` gives a positive value. */
export const positive = (draw: () => number): number => {
  for (;;) {
    const component = draw();
    if (component > 0) return component;
  }
};
