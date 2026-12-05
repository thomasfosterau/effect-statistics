/** Kernels for quadrature, interpolation and the FFT. */
import { upperBound } from "./summary.ts";

const XGK = [
  0.9914553711208126, 0.9491079123427585, 0.8648644233597691, 0.7415311855993945,
  0.5860872354676911, 0.4058451513773972, 0.20778495500789848, 0,
];
const WGK = [
  0.022935322010529224, 0.06309209262997856, 0.10479001032225019, 0.14065325971552592,
  0.1690047266392679, 0.19035057806478542, 0.20443294007529889, 0.20948214108472782,
];
const WG = [0.1294849661688697, 0.27970539148927664, 0.3818300505051189, 0.4179591836734694];

interface Segment {
  readonly a: number;
  readonly b: number;
  readonly value: number;
  readonly error: number;
}

/** The 15-point Kronrod estimate over [a, b], with QUADPACK's error estimate from the embedded 7-point Gauss rule. */
const kronrod15 = (f: (x: number) => number, a: number, b: number): Segment => {
  const centre = (a + b) / 2;
  const half = (b - a) / 2;
  const fc = f(centre);
  let kronrod = fc * WGK[7]!;
  let gauss = fc * WG[3]!;
  const values = new Float64Array(15);
  values[7] = fc;
  for (let j = 0; j < 7; j++) {
    const dx = half * XGK[j]!;
    const f1 = f(centre - dx);
    const f2 = f(centre + dx);
    values[j] = f1;
    values[14 - j] = f2;
    kronrod += WGK[j]! * (f1 + f2);
    if (j % 2 === 1) gauss += WG[(j - 1) / 2]! * (f1 + f2);
  }
  const mean = kronrod / 2;
  let asc = WGK[7]! * Math.abs(fc - mean);
  for (let j = 0; j < 7; j++) {
    asc += WGK[j]! * (Math.abs(values[j]! - mean) + Math.abs(values[14 - j]! - mean));
  }
  const resasc = asc * Math.abs(half);
  let error = Math.abs((kronrod - gauss) * half);
  if (resasc !== 0 && error !== 0) error = resasc * Math.min(1, (200 * error) / resasc) ** 1.5;
  return { a, b, value: kronrod * half, error };
};

export interface Adaptive {
  readonly value: number;
  readonly error: number;
  readonly intervals: number;
  readonly converged: boolean;
}

/** Bisects the segment with the largest error until the total error meets the tolerance. */
export const adaptive = (
  f: (x: number) => number,
  a: number,
  b: number,
  absolute: number,
  relative: number,
  limit: number,
): Adaptive => {
  const segments: Array<Segment> = [kronrod15(f, a, b)];
  for (;;) {
    let value = 0;
    let error = 0;
    let worst = 0;
    for (let i = 0; i < segments.length; i++) {
      value += segments[i]!.value;
      error += segments[i]!.error;
      if (segments[i]!.error > segments[worst]!.error) worst = i;
    }
    if (error <= Math.max(absolute, relative * Math.abs(value)) || segments.length >= limit) {
      return { value, error, intervals: segments.length, converged: segments.length < limit };
    }
    const s = segments[worst]!;
    const mid = (s.a + s.b) / 2;
    segments[worst] = kronrod15(f, s.a, mid);
    segments.push(kronrod15(f, mid, s.b));
  }
};

/** Gauss–Legendre nodes and weights on [−1, 1], by Newton's method on Pₙ. */
export const legendre = (n: number): readonly [Float64Array, Float64Array] => {
  const x = new Float64Array(n);
  const w = new Float64Array(n);
  for (let i = 0; i < Math.ceil(n / 2); i++) {
    let z = Math.cos((Math.PI * (i + 0.75)) / (n + 0.5));
    let derivative = 0;
    for (let iteration = 0; iteration < 100; iteration++) {
      let p1 = 1;
      let p2 = 0;
      for (let j = 1; j <= n; j++) {
        const p3 = p2;
        p2 = p1;
        p1 = ((2 * j - 1) * z * p2 - (j - 1) * p3) / j;
      }
      derivative = (n * (z * p1 - p2)) / (z * z - 1);
      const step = p1 / derivative;
      z -= step;
      if (Math.abs(step) < 1e-16) break;
    }
    if (n === 1) derivative = 1;
    x[i] = -z;
    x[n - 1 - i] = z;
    w[i] = 2 / ((1 - z * z) * derivative * derivative);
    w[n - 1 - i] = w[i]!;
  }
  return [x, w];
};

/** Gauss–Hermite nodes and weights for the weight e^(−x²), by Newton's method on the orthonormal Hermite functions. */
// fallow-ignore-next-line complexity -- the initial guesses differ for the first few roots
export const hermite = (n: number): readonly [Float64Array, Float64Array] => {
  const x = new Float64Array(n);
  const w = new Float64Array(n);
  const pim4 = 0.7511255444649425;
  let z = 0;
  for (let i = 0; i < Math.ceil(n / 2); i++) {
    if (i === 0) z = Math.sqrt(2 * n + 1) - 1.85575 * (2 * n + 1) ** -0.16667;
    else if (i === 1) z -= (1.14 * n ** 0.426) / z;
    else if (i === 2) z = 1.86 * z - 0.86 * x[n - 1]!;
    else if (i === 3) z = 1.91 * z - 0.91 * x[n - 2]!;
    else z = 2 * z - x[n - i + 1]!;
    let pp = 0;
    for (let iteration = 0; iteration < 100; iteration++) {
      let p1 = pim4;
      let p2 = 0;
      for (let j = 1; j <= n; j++) {
        const p3 = p2;
        p2 = p1;
        p1 = z * Math.sqrt(2 / j) * p2 - Math.sqrt((j - 1) / j) * p3;
      }
      pp = Math.sqrt(2 * n) * p2;
      const step = p1 / pp;
      z -= step;
      if (Math.abs(step) <= 1e-15 * Math.max(1, Math.abs(z))) break;
    }
    x[n - 1 - i] = z;
    x[i] = -z;
    w[i] = 2 / (pp * pp);
    w[n - 1 - i] = w[i]!;
  }
  if (n % 2 === 1) x[(n - 1) / 2] = 0;
  return [x, w];
};

/** The index of the knot interval for `t`, clamped to the end intervals so they extrapolate. */
export const interval = (xs: ArrayLike<number>, t: number): number =>
  Math.min(Math.max(upperBound(xs, t) - 1, 0), xs.length - 2);

/** SciPy's PCHIP slopes: weighted harmonic means of the secants, zero at extrema, with its one-sided end rule. */
// fallow-ignore-next-line complexity -- Fritsch–Butland's cases and the end rule as SciPy writes them
export const pchipSlopes = (xs: ArrayLike<number>, ys: ArrayLike<number>): Float64Array => {
  const n = xs.length;
  const h = new Float64Array(n - 1);
  const m = new Float64Array(n - 1);
  for (let i = 0; i < n - 1; i++) {
    h[i] = xs[i + 1]! - xs[i]!;
    m[i] = (ys[i + 1]! - ys[i]!) / h[i]!;
  }
  const d = new Float64Array(n);
  if (n === 2) return d.fill(m[0]!);
  for (let k = 1; k < n - 1; k++) {
    const m0 = m[k - 1]!;
    const m1 = m[k]!;
    if (m0 === 0 || m1 === 0 || Math.sign(m0) !== Math.sign(m1)) continue;
    const w1 = 2 * h[k]! + h[k - 1]!;
    const w2 = h[k]! + 2 * h[k - 1]!;
    d[k] = (w1 + w2) / (w1 / m0 + w2 / m1);
  }
  const edge = (h0: number, h1: number, m0: number, m1: number) => {
    const e = ((2 * h0 + h1) * m0 - h0 * m1) / (h0 + h1);
    if (Math.sign(e) !== Math.sign(m0)) return 0;
    if (Math.sign(m0) !== Math.sign(m1) && Math.abs(e) > 3 * Math.abs(m0)) return 3 * m0;
    return e;
  };
  d[0] = edge(h[0]!, h[1]!, m[0]!, m[1]!);
  d[n - 1] = edge(h[n - 2]!, h[n - 3]!, m[n - 2]!, m[n - 3]!);
  return d;
};

/** Second derivatives of the natural cubic spline through the points (tridiagonal, Thomas's algorithm). */
export const naturalSecondDerivatives = (
  xs: ArrayLike<number>,
  ys: ArrayLike<number>,
): Float64Array => {
  const n = xs.length;
  const m = new Float64Array(n);
  if (n < 3) return m;
  const c = new Float64Array(n);
  const r = new Float64Array(n);
  for (let i = 1; i < n - 1; i++) {
    const h0 = xs[i]! - xs[i - 1]!;
    const h1 = xs[i + 1]! - xs[i]!;
    const rhs = 6 * ((ys[i + 1]! - ys[i]!) / h1 - (ys[i]! - ys[i - 1]!) / h0);
    const diag = 2 * (h0 + h1) - h0 * c[i - 1]!;
    c[i] = h1 / diag;
    r[i] = (rhs - h0 * r[i - 1]!) / diag;
  }
  for (let i = n - 2; i >= 1; i--) m[i] = r[i]! - c[i]! * m[i + 1]!;
  return m;
};

/**
 * The fitted values of the cubic smoothing spline minimising
 * Σ wᵢ(yᵢ − g(xᵢ))² + λ∫g″², by Reinsch's algorithm: a banded solve of
 * (R + λQᵀW⁻¹Q)γ = Qᵀy, then g = y − λW⁻¹Qγ.
 */
// fallow-ignore-next-line complexity -- assembling and factorising the pentadiagonal system
export const smoothingValues = (
  xs: ArrayLike<number>,
  ys: ArrayLike<number>,
  weights: ArrayLike<number>,
  lambda: number,
): Float64Array => {
  const n = xs.length;
  const g = Float64Array.from(ys);
  if (n < 3) return g;
  const k = n - 2;
  const h = new Float64Array(n - 1);
  for (let i = 0; i < n - 1; i++) h[i] = xs[i + 1]! - xs[i]!;
  // Column j of Q has entries at rows j, j + 1, j + 2.
  const q0 = new Float64Array(k);
  const q1 = new Float64Array(k);
  const q2 = new Float64Array(k);
  for (let j = 0; j < k; j++) {
    q0[j] = 1 / h[j]!;
    q1[j] = -1 / h[j]! - 1 / h[j + 1]!;
    q2[j] = 1 / h[j + 1]!;
  }
  const iw = (i: number) => 1 / weights[i]!;
  // Bands of the symmetric matrix A = R + λQᵀW⁻¹Q: diagonal, first and second off-diagonals.
  const a0 = new Float64Array(k);
  const a1 = new Float64Array(k);
  const a2 = new Float64Array(k);
  const rhs = new Float64Array(k);
  for (let j = 0; j < k; j++) {
    a0[j] =
      (h[j]! + h[j + 1]!) / 3 +
      lambda * (q0[j]! ** 2 * iw(j) + q1[j]! ** 2 * iw(j + 1) + q2[j]! ** 2 * iw(j + 2));
    if (j + 1 < k) {
      a1[j] =
        h[j + 1]! / 6 +
        lambda * (q1[j]! * q0[j + 1]! * iw(j + 1) + q2[j]! * q1[j + 1]! * iw(j + 2));
    }
    if (j + 2 < k) a2[j] = lambda * q2[j]! * q0[j + 2]! * iw(j + 2);
    rhs[j] = q0[j]! * ys[j]! + q1[j]! * ys[j + 1]! + q2[j]! * ys[j + 2]!;
  }
  // LDLᵀ with bandwidth 2.
  const d = new Float64Array(k);
  const l1 = new Float64Array(k);
  const l2 = new Float64Array(k);
  for (let j = 0; j < k; j++) {
    const back1 = j >= 1 ? l1[j - 1]! : 0;
    const back2 = j >= 2 ? l2[j - 2]! : 0;
    d[j] =
      a0[j]! - (j >= 1 ? back1 * back1 * d[j - 1]! : 0) - (j >= 2 ? back2 * back2 * d[j - 2]! : 0);
    if (j + 1 < k) l1[j] = (a1[j]! - (j >= 1 ? l2[j - 1]! * back1 * d[j - 1]! : 0)) / d[j]!;
    if (j + 2 < k) l2[j] = a2[j]! / d[j]!;
  }
  const gamma = new Float64Array(k);
  for (let j = 0; j < k; j++) {
    gamma[j] =
      rhs[j]! -
      (j >= 1 ? l1[j - 1]! * gamma[j - 1]! : 0) -
      (j >= 2 ? l2[j - 2]! * gamma[j - 2]! : 0);
  }
  for (let j = 0; j < k; j++) gamma[j] = gamma[j]! / d[j]!;
  for (let j = k - 1; j >= 0; j--) {
    gamma[j] =
      gamma[j]! -
      (j + 1 < k ? l1[j]! * gamma[j + 1]! : 0) -
      (j + 2 < k ? l2[j]! * gamma[j + 2]! : 0);
  }
  for (let j = 0; j < k; j++) {
    g[j] = g[j]! - lambda * iw(j) * q0[j]! * gamma[j]!;
    g[j + 1] = g[j + 1]! - lambda * iw(j + 1) * q1[j]! * gamma[j]!;
    g[j + 2] = g[j + 2]! - lambda * iw(j + 2) * q2[j]! * gamma[j]!;
  }
  return g;
};

/** In-place iterative radix-2 FFT; `sign` is −1 forward, +1 inverse (unscaled). Length a power of two. */
const radix2 = (re: Float64Array, im: Float64Array, sign: number): void => {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      const tr = re[i]!;
      re[i] = re[j]!;
      re[j] = tr;
      const ti = im[i]!;
      im[i] = im[j]!;
      im[j] = ti;
    }
  }
  for (let size = 2; size <= n; size <<= 1) {
    const angle = (sign * 2 * Math.PI) / size;
    const half = size >> 1;
    for (let start = 0; start < n; start += size) {
      for (let k = 0; k < half; k++) {
        const wr = Math.cos(angle * k);
        const wi = Math.sin(angle * k);
        const a = start + k;
        const b = a + half;
        const xr = re[b]! * wr - im[b]! * wi;
        const xi = re[b]! * wi + im[b]! * wr;
        re[b] = re[a]! - xr;
        im[b] = im[a]! - xi;
        re[a] = re[a]! + xr;
        im[a] = im[a]! + xi;
      }
    }
  }
};

/** In-place DFT of any length: radix-2 for powers of two, Bluestein's chirp-z otherwise. */
export const transform = (re: Float64Array, im: Float64Array, sign: number): void => {
  const n = re.length;
  if (n <= 1) return;
  if ((n & (n - 1)) === 0) {
    radix2(re, im, sign);
    return;
  }
  let m = 1;
  while (m < 2 * n - 1) m <<= 1;
  const cr = new Float64Array(n);
  const ci = new Float64Array(n);
  for (let k = 0; k < n; k++) {
    // k² mod 2n keeps the chirp's angle small and exact.
    const angle = (sign * Math.PI * ((k * k) % (2 * n))) / n;
    cr[k] = Math.cos(angle);
    ci[k] = Math.sin(angle);
  }
  const ar = new Float64Array(m);
  const ai = new Float64Array(m);
  const br = new Float64Array(m);
  const bi = new Float64Array(m);
  for (let k = 0; k < n; k++) {
    ar[k] = re[k]! * cr[k]! - im[k]! * ci[k]!;
    ai[k] = re[k]! * ci[k]! + im[k]! * cr[k]!;
  }
  br[0] = cr[0]!;
  bi[0] = -ci[0]!;
  for (let k = 1; k < n; k++) {
    br[k] = br[m - k] = cr[k]!;
    bi[k] = bi[m - k] = -ci[k]!;
  }
  radix2(ar, ai, -1);
  radix2(br, bi, -1);
  for (let k = 0; k < m; k++) {
    const r = ar[k]! * br[k]! - ai[k]! * bi[k]!;
    ai[k] = ar[k]! * bi[k]! + ai[k]! * br[k]!;
    ar[k] = r;
  }
  radix2(ar, ai, 1);
  for (let k = 0; k < n; k++) {
    const r = ar[k]! / m;
    const i = ai[k]! / m;
    re[k] = r * cr[k]! - i * ci[k]!;
    im[k] = r * ci[k]! + i * cr[k]!;
  }
};
