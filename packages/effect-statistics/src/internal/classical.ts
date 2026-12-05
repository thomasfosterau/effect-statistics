/** Kernels for the classical tests: exact null distributions of rank statistics, ties, Shapiro–Wilk (Royston, as R's `swilk.c`), Anderson–Darling and p-value adjustment. */
import * as Special from "./special.ts";

/** Counts of the Mann–Whitney U over 0 … m·n: the Gaussian binomial coefficient [m + n choose m]. */
export const mannWhitneyCounts = (m: number, n: number): Float64Array => {
  const size = m * n + 1;
  let p = new Float64Array(size);
  p[0] = 1;
  for (let i = 1; i <= m; i++) {
    // Multiply by (1 − q^(n + i)), then divide by (1 − q^i).
    const times = new Float64Array(size);
    for (let k = 0; k < size; k++) {
      times[k] = p[k]! - (k >= n + i ? p[k - n - i]! : 0);
    }
    const divided = new Float64Array(size);
    for (let k = 0; k < size; k++) divided[k] = times[k]! + (k >= i ? divided[k - i]! : 0);
    p = divided;
  }
  return p;
};

/** Counts of the signed-rank sum over 0 … n(n + 1)/2: subsets of 1 … n by their sum. */
export const signedRankCounts = (n: number): Float64Array => {
  const size = (n * (n + 1)) / 2 + 1;
  const c = new Float64Array(size);
  c[0] = 1;
  for (let i = 1; i <= n; i++) {
    for (let s = size - 1; s >= i; s--) c[s] = c[s]! + c[s - i]!;
  }
  return c;
};

/** Counts of permutations of n by their number of inversions (Mahonian numbers). */
export const inversionCounts = (n: number): Float64Array => {
  const size = (n * (n - 1)) / 2 + 1;
  let c = new Float64Array(size);
  c[0] = 1;
  for (let k = 2; k <= n; k++) {
    const next = new Float64Array(size);
    let window = 0;
    for (let s = 0; s < size; s++) {
      window += c[s]!;
      if (s >= k) window -= c[s - k]!;
      next[s] = window;
    }
    c = next;
  }
  return c;
};

/** P(X ≤ x) from counts over 0 … max. */
export const lowerTail = (counts: Float64Array, x: number): number => {
  let total = 0;
  let below = 0;
  for (let k = 0; k < counts.length; k++) {
    total += counts[k]!;
    if (k <= x) below += counts[k]!;
  }
  return below / total;
};

const EDGEWORTH = [
  0.2274, 0.2531, 0.1745, 0.0758, 0.1033, 0.3932, 0.0879, 0.0151, 0.0072, 0.0831, 0.0131, 4.6e-4,
] as const;

/** P(D ≥ d) for Spearman's D = Σ(rank differences)² under independence: exact up to n = 9, then Edgeworth (AS 89). */
// fallow-ignore-next-line complexity -- AS 89 as R's prho.c runs it
export const spearmanUpper = (n: number, d: number): number => {
  if (d <= 0) return 1;
  const max = (n * (n * n - 1)) / 3;
  if (d > max) return 0;
  if (n <= 9) {
    // Heap's algorithm over every permutation.
    const perm = Int32Array.from({ length: n }, (_, i) => i);
    const state = new Int32Array(n);
    const sumSq = () => {
      let s = 0;
      for (let i = 0; i < n; i++) s += (i - perm[i]!) ** 2;
      return s;
    };
    let count = sumSq() >= d ? 1 : 0;
    let total = 1;
    let i = 0;
    while (i < n) {
      if (state[i]! < i) {
        const j = i % 2 === 0 ? 0 : state[i]!;
        const t = perm[j]!;
        perm[j] = perm[i]!;
        perm[i] = t;
        if (sumSq() >= d) count++;
        total++;
        state[i] = state[i]! + 1;
        i = 0;
      } else {
        state[i] = 0;
        i++;
      }
    }
    return count / total;
  }
  const [c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11, c12] = EDGEWORTH;
  const b = 1 / n;
  const x = ((6 * (d - 1) * b) / (n * n - 1) - 1) * Math.sqrt(1 / b - 1);
  let y = x * x;
  const u =
    x *
    b *
    (c1 +
      b * (c2 + c3 * b) +
      y *
        (-c4 +
          b * (c5 + c6 * b) -
          y * b * (c7 + c8 * b - y * (c9 - c10 * b + y * b * (c11 - c12 * y)))));
  y = u / Math.exp(y / 2);
  return Math.min(1, Math.max(0, y + Special.normalCdf(-x)));
};

const poly = (c: ReadonlyArray<number>, x: number): number => {
  const n = c.length;
  if (n === 1) return c[0]!;
  let p = x * c[n - 1]!;
  for (let j = n - 2; j > 0; j--) p = (p + c[j]!) * x;
  return c[0]! + p;
};

const SW = {
  g: [-2.273, 0.459],
  c1: [0, 0.221157, -0.147981, -2.07119, 4.434685, -2.706056],
  c2: [0, 0.042981, -0.293762, -1.752461, 5.682633, -3.582633],
  c3: [0.544, -0.39978, 0.025054, -6.714e-4],
  c4: [1.3822, -0.77857, 0.062767, -0.0020322],
  c5: [-1.5861, -0.31082, -0.083751, 0.0038915],
  c6: [-0.4803, -0.082676, 0.0030302],
} as const;

/** The half of Royston's coefficients `a[1 … n/2]`, as `swilk.c` normalises them. */
const coefficients = (n: number): Float64Array => {
  const half = Math.floor(n / 2);
  const a = new Float64Array(half + 1);
  if (n === 3) {
    a[1] = Math.SQRT1_2;
    return a;
  }
  const an25 = n + 0.25;
  let summ2 = 0;
  for (let i = 1; i <= half; i++) {
    a[i] = Special.normalQuantile((i - 0.375) / an25);
    summ2 += a[i]! * a[i]!;
  }
  summ2 *= 2;
  const ssumm2 = Math.sqrt(summ2);
  const rsn = 1 / Math.sqrt(n);
  const a1 = poly(SW.c1, rsn) - a[1]! / ssumm2;
  let first = 2;
  let fac: number;
  if (n > 5) {
    first = 3;
    const a2 = -a[2]! / ssumm2 + poly(SW.c2, rsn);
    fac = Math.sqrt(
      (summ2 - 2 * a[1]! * a[1]! - 2 * a[2]! * a[2]!) / (1 - 2 * a1 * a1 - 2 * a2 * a2),
    );
    a[2] = a2;
  } else {
    fac = Math.sqrt((summ2 - 2 * a[1]! * a[1]!) / (1 - 2 * a1 * a1));
  }
  a[1] = a1;
  for (let i = first; i <= half; i++) a[i] = -a[i]! / fac;
  return a;
};

export interface ShapiroWilk {
  readonly w: number;
  readonly pValue: number;
}

/** W and its p-value for sorted `x` (3 ≤ n ≤ 5000), as R's `swilk`. */
// fallow-ignore-next-line complexity -- Royston's algorithm as swilk.c writes it
export const shapiroWilk = (x: Float64Array): ShapiroWilk => {
  const n = x.length;
  const a = coefficients(n);
  const range = x[n - 1]! - x[0]!;
  // The full antisymmetric coefficient vector, and its mean.
  const coef = new Float64Array(n);
  let sa = 0;
  for (let i = 0; i < n; i++) {
    const j = n - 1 - i;
    coef[i] = i < j ? -a[1 + i]! : i > j ? a[1 + j]! : 0;
    sa += coef[i]!;
  }
  sa /= n;
  let sx = 0;
  for (let i = 0; i < n; i++) sx += x[i]! / range;
  sx /= n;
  let ssa = 0;
  let ssx = 0;
  let sax = 0;
  for (let i = 0; i < n; i++) {
    const asa = coef[i]! - sa;
    const xsx = x[i]! / range - sx;
    ssa += asa * asa;
    ssx += xsx * xsx;
    sax += asa * xsx;
  }
  const ssassx = Math.sqrt(ssa * ssx);
  const w1 = ((ssassx - sax) * (ssassx + sax)) / (ssa * ssx);
  const w = 1 - w1;
  if (n === 3) {
    const pw = 1.90985931710274 * (Math.asin(Math.sqrt(w)) - 1.0471975511966);
    return { w, pValue: Math.max(0, pw) };
  }
  let y = Math.log(w1);
  const lnN = Math.log(n);
  let m: number;
  let s: number;
  if (n <= 11) {
    const gamma = poly(SW.g, n);
    if (y >= gamma) return { w, pValue: 1e-99 };
    y = -Math.log(gamma - y);
    m = poly(SW.c3, n);
    s = Math.exp(poly(SW.c4, n));
  } else {
    m = poly(SW.c5, lnN);
    s = Math.exp(poly(SW.c6, lnN));
  }
  return { w, pValue: Special.normalCdf(-(y - m) / s) };
};

/** Average ranks (1-based), as R's `rank`. */
export const ranks = (x: ArrayLike<number>): Float64Array => {
  const n = x.length;
  const order = Array.from({ length: n }, (_, i) => i).sort((i, j) => x[i]! - x[j]!);
  const r = new Float64Array(n);
  let i = 0;
  while (i < n) {
    let j = i;
    while (j + 1 < n && x[order[j + 1]!] === x[order[i]!]) j++;
    const average = (i + j) / 2 + 1;
    for (let k = i; k <= j; k++) r[order[k]!] = average;
    i = j + 1;
  }
  return r;
};

/** Σ (t³ − t) over the groups of tied values. */
export const tieSum = (x: ArrayLike<number>): number => {
  let total = 0;
  for (const t of tieSizes(x)) total += t * t * t - t;
  return total;
};

/** The sizes of the groups of equal values. */
export const tieSizes = (x: ArrayLike<number>): Array<number> => {
  const v = Float64Array.from(x).sort();
  const sizes: Array<number> = [];
  let start = 0;
  for (let i = 1; i <= v.length; i++) {
    if (i === v.length || v[i] !== v[start]) {
      sizes.push(i - start);
      start = i;
    }
  }
  return sizes;
};

/** Kendall's S: concordant minus discordant pairs, ties counting zero. */
export const kendallS = (x: ArrayLike<number>, y: ArrayLike<number>): number => {
  let s = 0;
  for (let i = 0; i < x.length; i++) {
    for (let j = i + 1; j < x.length; j++) s += Math.sign(x[i]! - x[j]!) * Math.sign(y[i]! - y[j]!);
  }
  return s;
};

/** The Anderson–Darling A² of sorted `x` against the normal with its own mean and sd. */
export const andersonDarling = (x: Float64Array): number => {
  const n = x.length;
  let mean = 0;
  for (let i = 0; i < n; i++) mean += x[i]!;
  mean /= n;
  let ss = 0;
  for (let i = 0; i < n; i++) ss += (x[i]! - mean) ** 2;
  const sd = Math.sqrt(ss / (n - 1));
  let h = 0;
  for (let i = 0; i < n; i++) {
    const lo = Special.normalCdf((x[i]! - mean) / sd);
    const hi = Special.normalCdf(-(x[n - 1 - i]! - mean) / sd);
    h += (2 * i + 1) * (Math.log(lo) + Math.log(hi));
  }
  return -n - h / n;
};

export type Adjustment =
  | "bonferroni"
  | "holm"
  | "hochberg"
  | "benjaminiHochberg"
  | "benjaminiYekutieli";

/** Adjusted p-values, as R's `p.adjust`. */
export const adjust = (p: ArrayLike<number>, method: Adjustment): Float64Array => {
  const n = p.length;
  const out = new Float64Array(n);
  if (method === "bonferroni") {
    for (let i = 0; i < n; i++) out[i] = Math.min(1, n * p[i]!);
    return out;
  }
  const ascending = Array.from({ length: n }, (_, i) => i).sort((i, j) => p[i]! - p[j]!);
  if (method === "holm") {
    let running = 0;
    for (let k = 0; k < n; k++) {
      const i = ascending[k]!;
      running = Math.max(running, (n - k) * p[i]!);
      out[i] = Math.min(1, running);
    }
    return out;
  }
  let harmonic = 1;
  if (method === "benjaminiYekutieli") {
    harmonic = 0;
    for (let k = 1; k <= n; k++) harmonic += 1 / k;
  }
  let running = Number.POSITIVE_INFINITY;
  for (let k = n - 1; k >= 0; k--) {
    const i = ascending[k]!;
    const factor = method === "hochberg" ? n - k : (harmonic * n) / (k + 1);
    running = Math.min(running, factor * p[i]!);
    out[i] = Math.min(1, running);
  }
  return out;
};
