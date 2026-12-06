/** Gaussian kernel density sums and the Sheather–Jones bandwidth's pair counts, as R computes them. */

const INV_SQRT_2PI = 1 / Math.sqrt(2 * Math.PI);

/** (1/nh) Σ φ((x − xᵢ)/h) at each point. */
export const density1 = (
  data: ArrayLike<number>,
  h: number,
  at: ArrayLike<number>,
): Float64Array => {
  const n = data.length;
  const out = new Float64Array(at.length);
  for (let p = 0; p < at.length; p++) {
    let s = 0;
    for (let i = 0; i < n; i++) {
      const z = (at[p]! - data[i]!) / h;
      s += Math.exp(-0.5 * z * z);
    }
    out[p] = (s * INV_SQRT_2PI) / (n * h);
  }
  return out;
};

/** A bivariate Gaussian kernel with covariance `[[a, b], [b, c]]`, averaged over the data. */
export const density2 = (
  xs: ArrayLike<number>,
  ys: ArrayLike<number>,
  a: number,
  b: number,
  c: number,
  at: ArrayLike<number>,
): Float64Array => {
  const n = xs.length;
  const det = a * c - b * b;
  const norm = 1 / (2 * Math.PI * Math.sqrt(det) * n);
  const points = at.length / 2;
  const out = new Float64Array(points);
  for (let p = 0; p < points; p++) {
    let s = 0;
    for (let i = 0; i < n; i++) {
      const dx = at[2 * p]! - xs[i]!;
      const dy = at[2 * p + 1]! - ys[i]!;
      s += Math.exp((-0.5 * (c * dx * dx - 2 * b * dx * dy + a * dy * dy)) / det);
    }
    out[p] = s * norm;
  }
  return out;
};

export interface PairCounts {
  readonly width: number;
  readonly counts: Float64Array;
}

/** R's `bw_den`: pairs of points counted by how many bins apart they are. */
export const pairCounts = (x: ArrayLike<number>, bins: number): PairCounts => {
  const n = x.length;
  let lo = Infinity;
  let hi = -Infinity;
  for (let i = 0; i < n; i++) {
    lo = Math.min(lo, x[i]!);
    hi = Math.max(hi, x[i]!);
  }
  const width = ((hi - lo) * 1.01) / bins;
  const counts = new Float64Array(bins);
  const bin = Int32Array.from({ length: n }, (_, i) => Math.trunc(x[i]! / width));
  for (let i = 1; i < n; i++) {
    for (let j = 0; j < i; j++) {
      const k = Math.abs(bin[i]! - bin[j]!);
      if (k < bins) counts[k] = counts[k]! + 1;
    }
  }
  return { width, counts };
};

/** R's `bw_phi4` (order 4) and `bw_phi6` (order 6): binned estimates of density functionals. */
export const phi = (n: number, pairs: PairCounts, h: number, order: 4 | 6): number => {
  let sum = 0;
  const { counts, width } = pairs;
  for (let i = 0; i < counts.length; i++) {
    let delta = (i * width) / h;
    delta *= delta;
    if (delta >= 1000) break;
    const poly =
      order === 4
        ? delta * delta - 6 * delta + 3
        : delta * delta * delta - 15 * delta * delta + 45 * delta - 15;
    sum += Math.exp(-delta / 2) * poly * counts[i]!;
  }
  sum = order === 4 ? 2 * sum + 3 * n : 2 * sum - 15 * n;
  return sum / (n * (n - 1) * h ** (order + 1) * Math.sqrt(2 * Math.PI));
};
