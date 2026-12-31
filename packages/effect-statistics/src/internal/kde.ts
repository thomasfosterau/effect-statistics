/** Gaussian kernel density sums and the Sheather–Jones bandwidth's pair counts, as R computes them. */

const INV_SQRT_2PI = 1 / Math.sqrt(2 * Math.PI);

/** (1/nh) Σ φ((x − xᵢ)/h) at each point. */
export const density1 = (
  data: ArrayLike<number>,
  h: number,
  at: ArrayLike<number>,
): Float64Array => {
  const count = data.length;
  const out = new Float64Array(at.length);
  for (let term = 0; term < at.length; term++) {
    let scale = 0;
    for (let row = 0; row < count; row++) {
      const quotient = (at[term]! - data[row]!) / h;
      scale += Math.exp(-0.5 * quotient * quotient);
    }
    out[term] = (scale * INV_SQRT_2PI) / (count * h);
  }
  return out;
};

/** A bivariate Gaussian kernel with covariance `[[a, b], [b, c]]`, averaged over the data. */
export const density2 = (
  xs: ArrayLike<number>,
  ys: ArrayLike<number>,
  first: number,
  second: number,
  third: number,
  at: ArrayLike<number>,
): Float64Array => {
  const count = xs.length;
  const det = first * third - second * second;
  const norm = 1 / (2 * Math.PI * Math.sqrt(det) * count);
  const points = at.length / 2;
  const out = new Float64Array(points);
  for (let term = 0; term < points; term++) {
    let scale = 0;
    for (let row = 0; row < count; row++) {
      const dx = at[2 * term]! - xs[row]!;
      const dy = at[2 * term + 1]! - ys[row]!;
      scale += Math.exp((-0.5 * (third * dx * dx - 2 * second * dx * dy + first * dy * dy)) / det);
    }
    out[term] = scale * norm;
  }
  return out;
};

export interface PairCounts {
  readonly width: number;
  readonly counts: Float64Array;
}

/** R's `bw_den`: pairs of points counted by how many bins apart they are. */
export const pairCounts = (design: ArrayLike<number>, bins: number): PairCounts => {
  const count = design.length;
  let lo = Infinity;
  let hi = -Infinity;
  for (let row = 0; row < count; row++) {
    lo = Math.min(lo, design[row]!);
    hi = Math.max(hi, design[row]!);
  }
  const width = ((hi - lo) * 1.01) / bins;
  const counts = new Float64Array(bins);
  const bin = Int32Array.from({ length: count }, (_, row) => Math.trunc(design[row]! / width));
  for (let row = 1; row < count; row++) {
    for (let column = 0; column < row; column++) {
      const magnitude = Math.abs(bin[row]! - bin[column]!);
      if (magnitude < bins) counts[magnitude] = counts[magnitude]! + 1;
    }
  }
  return { width, counts };
};

/** R's `bw_phi4` (order 4) and `bw_phi6` (order 6): binned estimates of density functionals. */
export const phi = (count: number, pairs: PairCounts, h: number, order: 4 | 6): number => {
  let sum = 0;
  const { counts, width } = pairs;
  for (let row = 0; row < counts.length; row++) {
    let delta = (row * width) / h;
    delta *= delta;
    if (delta >= 1000) break;
    const poly =
      order === 4
        ? delta * delta - 6 * delta + 3
        : delta * delta * delta - 15 * delta * delta + 45 * delta - 15;
    sum += Math.exp(-delta / 2) * poly * counts[row]!;
  }
  sum = order === 4 ? 2 * sum + 3 * count : 2 * sum - 15 * count;
  return sum / (count * (count - 1) * h ** (order + 1) * Math.sqrt(2 * Math.PI));
};
