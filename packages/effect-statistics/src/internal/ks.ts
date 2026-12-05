/** Distributions of the Kolmogorov–Smirnov statistics, as R's `ks.test` computes them. */

const multiply = (a: Float64Array, b: Float64Array, m: number): Float64Array => {
  const c = new Float64Array(m * m);
  for (let i = 0; i < m; i++) {
    for (let k = 0; k < m; k++) {
      const aik = a[i * m + k]!;
      if (aik === 0) continue;
      for (let j = 0; j < m; j++) c[i * m + j] = c[i * m + j]! + aik * b[k * m + j]!;
    }
  }
  return c;
};

interface Scaled {
  readonly v: Float64Array;
  readonly e: number;
}

/** Aⁿ with a decimal exponent kept aside, so the entries don't overflow. */
const power = (a: Float64Array, m: number, n: number): Scaled => {
  if (n === 1) return { v: a, e: 0 };
  const half = power(a, m, Math.floor(n / 2));
  const square = multiply(half.v, half.v, m);
  let v = n % 2 === 0 ? square : multiply(a, square, m);
  let e = 2 * half.e;
  const centre = Math.floor(m / 2);
  if (v[centre * m + centre]! > 1e140) {
    v = v.map((x) => x * 1e-140);
    e += 140;
  }
  return { v, e };
};

/**
 * P(Dₙ < d) for the one-sample statistic, exactly (Marsaglia, Tsang and
 * Wang, 2003).
 */
// fallow-ignore-next-line complexity -- Marsaglia, Tsang and Wang's algorithm, step for step
export const kolmogorovExact = (n: number, d: number): number => {
  const k = Math.floor(n * d) + 1;
  const m = 2 * k - 1;
  const h = k - n * d;
  const a = new Float64Array(m * m);
  for (let i = 0; i < m; i++) {
    for (let j = 0; j < m; j++) a[i * m + j] = i - j + 1 < 0 ? 0 : 1;
  }
  for (let i = 0; i < m; i++) {
    a[i * m] = a[i * m]! - h ** (i + 1);
    a[(m - 1) * m + i] = a[(m - 1) * m + i]! - h ** (m - i);
  }
  a[(m - 1) * m] = a[(m - 1) * m]! + (2 * h - 1 > 0 ? (2 * h - 1) ** m : 0);
  for (let i = 0; i < m; i++) {
    for (let j = 0; j < m; j++) {
      for (let g = 1; g <= i - j + 1; g++) a[i * m + j] = a[i * m + j]! / g;
    }
  }
  const q = power(a, m, n);
  let s = q.v[(k - 1) * m + k - 1]!;
  let e = q.e;
  for (let i = 1; i <= n; i++) {
    s = (s * i) / n;
    if (s < 1e-140) {
      s *= 1e140;
      e -= 140;
    }
  }
  return s * 10 ** e;
};

/** P(K ≤ x) for Kolmogorov's limiting distribution. */
export const kolmogorovLimit = (x: number): number => {
  if (x <= 0) return 0;
  if (x < 1) {
    const w = (-Math.PI * Math.PI) / (8 * x * x);
    let s = 0;
    for (let k = 1; k < 20; k += 2) s += Math.exp(k * k * w);
    return (Math.sqrt(2 * Math.PI) / x) * s;
  }
  let s = 0;
  let sign = 1;
  for (let k = 1; k <= 100; k++) {
    const term = Math.exp(-2 * k * k * x * x);
    s += sign * term;
    sign = -sign;
    if (term < 1e-17) break;
  }
  return 1 - 2 * s;
};

/**
 * P(D < d) for the two-sample statistic with sizes m and n and no ties,
 * exactly, by counting lattice paths.
 */
export const smirnovExact = (sizeA: number, sizeB: number, d: number): number => {
  const m = Math.min(sizeA, sizeB);
  const n = Math.max(sizeA, sizeB);
  const q = (0.5 + Math.floor(d * m * n - 1e-7)) / (m * n);
  const u = new Float64Array(n + 1);
  for (let j = 0; j <= n; j++) u[j] = j / n > q ? 0 : 1;
  for (let i = 1; i <= m; i++) {
    const w = i / (i + n);
    u[0] = i / m > q ? 0 : w * u[0]!;
    for (let j = 1; j <= n; j++) {
      u[j] = Math.abs(i / m - j / n) > q ? 0 : w * u[j]! + u[j - 1]!;
    }
  }
  return u[n]!;
};

/** The one-sample statistic sup |Fₙ − F| of sorted `x`. */
export const oneSampleStatistic = (sorted: Float64Array, cdf: (x: number) => number): number => {
  const n = sorted.length;
  let d = 0;
  for (let i = 0; i < n; i++) {
    const f = cdf(sorted[i]!);
    d = Math.max(d, (i + 1) / n - f, f - i / n);
  }
  return d;
};

/** The two-sample statistic sup |Fₘ − Gₙ| of sorted `a` and `b`. */
export const twoSampleStatistic = (a: Float64Array, b: Float64Array): number => {
  const m = a.length;
  const n = b.length;
  let i = 0;
  let j = 0;
  let d = 0;
  while (i < m && j < n) {
    const v = Math.min(a[i]!, b[j]!);
    while (i < m && a[i]! <= v) i++;
    while (j < n && b[j]! <= v) j++;
    d = Math.max(d, Math.abs(i / m - j / n));
  }
  return d;
};
