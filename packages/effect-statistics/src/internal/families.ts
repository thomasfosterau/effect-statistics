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

const cdfSeries = (k: number, x: number, p: number): number => {
  const s = Math.sin(x);
  const c = Math.cos(x);
  let sn = Math.sin(p * x);
  let cn = Math.cos(p * x);
  let r = 0;
  let v = 0;
  for (let n = p - 1; n > 0; n--) {
    const next = sn * c - cn * s;
    cn = cn * c + sn * s;
    sn = next;
    r = 1 / ((2 * n) / k + r);
    v = r * (sn / n + v);
  }
  return Math.min(1, Math.max(0, 0.5 + x / (2 * Math.PI) + v / Math.PI));
};

/** `P(X ≤ x)` for `x ∈ [−π, π]` under the von Mises with mean 0 and concentration `k`. */
export const vonMisesCdf = (k: number, x: number): number =>
  k < 50
    ? cdfSeries(k, x, Math.ceil(28 + 0.5 * k - 100 / (k + 5)))
    : normalCdf((Math.sqrt(2 / Math.PI) / besselI0e(k)) * Math.sin(x / 2));

/** `E[|X|ᵐ]` under the von Mises with mean 0 and concentration `k`, by quadrature. */
export const vonMisesMoment = (k: number, m: number): number =>
  tanhSinh((u, v) => {
    // 2 sin²(πu/2) from whichever end is nearer.
    const half = u < 0.5 ? Math.sin((Math.PI * u) / 2) : Math.cos((Math.PI * v) / 2);
    return (Math.PI * u) ** m * Math.exp(-2 * k * half * half);
  }) / besselI0e(k);

/** One draw from the von Mises with mean 0 and concentration `k` (Best and Fisher). */
export const vonMises = (u: Uniform, k: number): number => {
  if (k < 1e-8) return Math.PI * (2 * u.nextDouble() - 1);
  if (k > 1e6) {
    const z = Math.sqrt(-2 * Math.log(1 - u.nextDouble())) * Math.cos(2 * Math.PI * u.nextDouble());
    const x = z / Math.sqrt(k);
    return x - 2 * Math.PI * Math.round(x / (2 * Math.PI));
  }
  let s: number;
  if (k < 1e-5) s = 1 / k + k;
  else {
    const r = 1 + Math.sqrt(1 + 4 * k * k);
    const rho = (r - Math.sqrt(2 * r)) / (2 * k);
    s = (1 + rho * rho) / (2 * rho);
  }
  let w: number;
  for (;;) {
    const z = Math.cos(Math.PI * u.nextDouble());
    w = (1 + s * z) / (s + z);
    const y = k * (s - w);
    const v = u.nextDouble();
    if (y * (2 - y) - v >= 0 || Math.log(y / v) + 1 - y >= 0) break;
  }
  const angle = Math.acos(Math.max(-1, Math.min(1, w)));
  return u.nextDouble() < 0.5 ? -angle : angle;
};

/** `ln` of the standard skew-normal density with shape `a`. */
const logSkewNormal = (t: number, a: number): number =>
  Math.LN2 - (t * t) / 2 - LN_SQRT_2PI + logNormalCdf(a * t);

/**
 * `P(X ≤ z)` for the standard skew-normal with shape `a`: `Φ(z) − 2T(z, a)`,
 * except where `z` and `a` pull opposite ways and the difference would
 * cancel, where it integrates the density instead.
 */
export const skewNormalCdf = (z: number, a: number): number => {
  if (Number.isNaN(z)) return Number.NaN;
  if (z === -Infinity) return 0;
  if (z === Infinity) return 1;
  if (!(z < 0 && a * z < -0.5)) return Math.min(1, Math.max(0, normalCdf(z) - 2 * owensT(z, a)));
  const top = logSkewNormal(z, a);
  if (top === -Infinity) return 0;
  // t = z − s with s = u / (r(1 − u)), where r ≈ the log density's slope at z.
  const r = 1 - z * (1 + a * a);
  const integral = tanhSinh((u, v) => Math.exp(logSkewNormal(z - u / (r * v), a) - top) / (v * v));
  return (Math.exp(top) * integral) / r;
};

/**
 * One Wishart draw `(L·A)(L·A)ᵀ` into `out` (row-major `p × p`), where `L`
 * is the scale's Cholesky factor and `A` is Bartlett's lower-triangular
 * matrix: square roots of chi-squares on the diagonal, normals below.
 */
export const wishart = (
  u: Uniform,
  l: Float64Array,
  p: number,
  df: number,
  out: Float64Array,
): Float64Array => {
  return gram(bartlettTimes(u, l, p, df), p, out);
};

/** Bartlett's `A`, lower-triangular and row-major. */
const bartlett = (u: Uniform, p: number, df: number): Float64Array => {
  const a = new Float64Array(p * p);
  for (let i = 0; i < p; i++) {
    a[i * p + i] = Math.sqrt(2 * standardGamma(u, (df - i) / 2));
    for (let j = 0; j < i; j++) a[i * p + j] = standardNormal(u);
  }
  return a;
};

/** `L·A` for lower-triangular `L` and Bartlett's `A`. */
const bartlettTimes = (u: Uniform, l: Float64Array, p: number, df: number): Float64Array => {
  const a = bartlett(u, p, df);
  const b = new Float64Array(p * p);
  for (let i = 0; i < p; i++)
    for (let j = 0; j <= i; j++) {
      let s = 0;
      for (let k = j; k <= i; k++) s += l[i * p + k]! * a[k * p + j]!;
      b[i * p + j] = s;
    }
  return b;
};

/**
 * One inverse-Wishart draw `(C·A⁻ᵀ)(C·A⁻ᵀ)ᵀ` into `out`, where `C` is the
 * scale's Cholesky factor: the inverse of a Wishart draw with scale `Ψ⁻¹`,
 * without inverting a full matrix.
 */
export const inverseWishart = (
  u: Uniform,
  c: Float64Array,
  p: number,
  df: number,
  out: Float64Array,
): Float64Array => {
  const t = lowerInverse(bartlett(u, p, df), p);
  // G = C·Tᵀ: (C·Tᵀ)[i][j] = Σ_k C[i][k]·T[j][k], with k ≤ min(i, j).
  const g = new Float64Array(p * p);
  for (let i = 0; i < p; i++)
    for (let j = 0; j < p; j++) {
      let s = 0;
      for (let k = 0; k <= Math.min(i, j); k++) s += c[i * p + k]! * t[j * p + k]!;
      g[i * p + j] = s;
    }
  return gram(g, p, out);
};

/** The inverse of a lower-triangular matrix, by forward substitution column by column. */
const lowerInverse = (a: Float64Array, p: number): Float64Array => {
  const t = new Float64Array(p * p);
  for (let j = 0; j < p; j++) {
    t[j * p + j] = 1 / a[j * p + j]!;
    for (let i = j + 1; i < p; i++) {
      let s = 0;
      for (let k = j; k < i; k++) s += a[i * p + k]! * t[k * p + j]!;
      t[i * p + j] = -s / a[i * p + i]!;
    }
  }
  return t;
};

/** `out = G·Gᵀ`, symmetric. */
const gram = (g: Float64Array, p: number, out: Float64Array): Float64Array => {
  for (let i = 0; i < p; i++)
    for (let j = 0; j <= i; j++) {
      let s = 0;
      for (let k = 0; k < p; k++) s += g[i * p + k]! * g[j * p + k]!;
      out[i * p + j] = s;
      out[j * p + i] = s;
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
  d: number,
  eta: number,
  out: Float64Array,
): Float64Array => {
  const l = new Float64Array(d * d);
  const remaining = new Float64Array(d).fill(1);
  l[0] = 1;
  let alpha = eta + 0.5 * (d - 1);
  for (let i = 0; i < d - 1; i++) {
    alpha -= 0.5;
    for (let j = i + 1; j < d; j++) {
      const cpc = 2 * beta(alpha) - 1;
      l[j * d + i] = cpc * Math.sqrt(remaining[j]!);
      remaining[j] = remaining[j]! * (1 - cpc * cpc);
    }
    l[(i + 1) * d + i + 1] = Math.sqrt(remaining[i + 1]!);
  }
  for (let i = 0; i < d; i++)
    for (let j = 0; j <= i; j++) {
      let s = 0;
      for (let k = 0; k <= j; k++) s += l[i * d + k]! * l[j * d + k]!;
      out[i * d + j] = i === j ? 1 : s;
      out[j * d + i] = i === j ? 1 : s;
    }
  return out;
};

/** Draws until `draw` gives a positive value. */
export const positive = (draw: () => number): number => {
  for (;;) {
    const k = draw();
    if (k > 0) return k;
  }
};
