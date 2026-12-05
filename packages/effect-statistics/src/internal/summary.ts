/**
 * Descriptive-statistics kernels: two-pass weighted moments, selection,
 * Hyndman–Fan quantiles, histograms, the Gini coefficient and grouped
 * reductions over an integer key column.
 *
 * @internal
 */

/** Central moments about the weighted mean, with the weight totals they need. */
export interface Accumulated {
  /** The number of observations (weights > 0). */
  readonly count: number;
  /** `Σ w`. */
  readonly weight: number;
  /** `Σ w²`. */
  readonly weight2: number;
  readonly mean: number;
  /** `Σ w (x − mean)²`. */
  readonly m2: number;
  /** `Σ w (x − mean)³`. */
  readonly m3: number;
  /** `Σ w (x − mean)⁴`. */
  readonly m4: number;
}

/** The moments of `values` (weighted by `weights`, if given), in two passes for stability. */
// fallow-ignore-next-line complexity -- one pass per moment over typed arrays, weighted and unweighted
export const accumulate = (values: ArrayLike<number>, weights?: ArrayLike<number>): Accumulated => {
  const n = values.length;
  let count = 0;
  let weight = 0;
  let weight2 = 0;
  let sum = 0;
  for (let i = 0; i < n; i++) {
    const w = weights === undefined ? 1 : weights[i]!;
    if (w === 0) continue;
    count++;
    weight += w;
    weight2 += w * w;
    sum += w * values[i]!;
  }
  let mean = weight > 0 ? sum / weight : Number.NaN;
  // A second pass corrects the mean's rounding, then takes the central sums.
  let correction = 0;
  let m2 = 0;
  let m3 = 0;
  let m4 = 0;
  for (let i = 0; i < n; i++) {
    const w = weights === undefined ? 1 : weights[i]!;
    if (w === 0) continue;
    const d = values[i]! - mean;
    correction += w * d;
  }
  if (weight > 0) mean += correction / weight;
  for (let i = 0; i < n; i++) {
    const w = weights === undefined ? 1 : weights[i]!;
    if (w === 0) continue;
    const d = values[i]! - mean;
    const d2 = d * d;
    m2 += w * d2;
    m3 += w * d2 * d;
    m4 += w * d2 * d2;
  }
  return { count, weight, weight2, mean, m2, m3, m4 };
};

/** Combines two summaries (Pébay's pairwise formulas, with weights for counts). */
export const combine = (a: Accumulated, b: Accumulated): Accumulated => {
  if (a.weight === 0) return b;
  if (b.weight === 0) return a;
  const n = a.weight + b.weight;
  const na = a.weight;
  const nb = b.weight;
  const delta = b.mean - a.mean;
  const d2 = delta * delta;
  const mean = a.mean + (delta * nb) / n;
  const m2 = a.m2 + b.m2 + (d2 * na * nb) / n;
  const m3 =
    a.m3 +
    b.m3 +
    (d2 * delta * na * nb * (na - nb)) / (n * n) +
    (3 * delta * (na * b.m2 - nb * a.m2)) / n;
  const m4 =
    a.m4 +
    b.m4 +
    (d2 * d2 * na * nb * (na * na - na * nb + nb * nb)) / (n * n * n) +
    (6 * d2 * (na * na * b.m2 + nb * nb * a.m2)) / (n * n) +
    (4 * delta * (na * b.m3 - nb * a.m3)) / n;
  return {
    count: a.count + b.count,
    weight: n,
    weight2: a.weight2 + b.weight2,
    mean,
    m2,
    m3,
    m4,
  };
};

/** Swaps `xs[i]` and `xs[j]`. */
const swap = (xs: Float64Array, i: number, j: number): void => {
  const t = xs[i]!;
  xs[i] = xs[j]!;
  xs[j] = t;
};

/**
 * Rearranges `xs[lo..hi]` so `xs[k]` holds the value it would sorted, with
 * nothing larger before it and nothing smaller after (Hoare's quickselect,
 * median-of-three pivots).
 */
// fallow-ignore-next-line complexity -- Hoare's quickselect, kept as one loop
const select = (xs: Float64Array, k: number, loIn = 0, hiIn = xs.length - 1): number => {
  let lo = loIn;
  let hi = hiIn;
  while (hi > lo) {
    const mid = lo + ((hi - lo) >> 1);
    if (xs[mid]! < xs[lo]!) swap(xs, mid, lo);
    if (xs[hi]! < xs[lo]!) swap(xs, hi, lo);
    if (xs[hi]! < xs[mid]!) swap(xs, hi, mid);
    const pivot = xs[mid]!;
    let i = lo;
    let j = hi;
    while (i <= j) {
      while (xs[i]! < pivot) i++;
      while (xs[j]! > pivot) j--;
      if (i <= j) swap(xs, i++, j--);
    }
    if (k <= j) hi = j;
    else if (k >= i) lo = i;
    else break;
  }
  return xs[k]!;
};

/** The smallest value in `xs[from..]`. */
const minFrom = (xs: Float64Array, from: number, to: number): number => {
  let min = Infinity;
  for (let i = from; i <= to; i++) if (xs[i]! < min) min = xs[i]!;
  return min;
};

/** Hyndman and Fan's `m` for the continuous types 4–9. */
const offset = (type: number, p: number): number =>
  type === 5
    ? 0.5
    : type === 6
      ? p
      : type === 7
        ? 1 - p
        : type === 8
          ? (p + 1) / 3
          : type === 9
            ? p / 4 + 3 / 8
            : 0;

/** The 1-based order statistic `j` and interpolation weight `γ` of Hyndman and Fan's type. */
// fallow-ignore-next-line complexity -- one branch per Hyndman–Fan type
const position = (type: number, n: number, p: number): readonly [number, number] => {
  const m = type === 3 ? -0.5 : type <= 2 ? 0 : offset(type, p);
  const np = n * p + m;
  // Guard against rounding just below an integer, as R does.
  const j = Math.floor(np + 4 * Number.EPSILON * Math.max(1, Math.abs(np)));
  const g = np - j;
  const exact = Math.abs(g) < 4 * Number.EPSILON * Math.max(1, Math.abs(np));
  // Types 1–3 step between order statistics; 4–9 interpolate.
  const gamma =
    type === 1
      ? exact
        ? 0
        : 1
      : type === 2
        ? exact
          ? 0.5
          : 1
        : type === 3
          ? exact && j % 2 === 0
            ? 0
            : 1
          : exact
            ? 0
            : g;
  return [j, gamma];
};

/**
 * The `p` quantile of `xs` (modified in place) by Hyndman and Fan's `type`,
 * selecting the two order statistics it needs rather than sorting.
 */
export const quantileInPlace = (xs: Float64Array, p: number, type: number): number => {
  const n = xs.length;
  if (n === 0) return Number.NaN;
  const [j, gamma] = position(type, n, p);
  // Order statistics are 1-based; clamp to the sample.
  const lower = Math.min(n, Math.max(1, j)) - 1;
  const upper = Math.min(n, Math.max(1, j + 1)) - 1;
  const a = select(xs, lower);
  if (gamma === 0 || upper === lower) return a;
  const b = upper === lower + 1 ? minFrom(xs, upper, n - 1) : select(xs, upper);
  return gamma === 1 ? b : a + gamma * (b - a);
};

/** The quantile of an already sorted array. */
export const quantileSorted = (sorted: ArrayLike<number>, p: number, type: number): number => {
  const n = sorted.length;
  if (n === 0) return Number.NaN;
  const [j, gamma] = position(type, n, p);
  const a = sorted[Math.min(n, Math.max(1, j)) - 1]!;
  const b = sorted[Math.min(n, Math.max(1, j + 1)) - 1]!;
  return gamma === 0 ? a : gamma === 1 ? b : a + gamma * (b - a);
};

/** Indices that sort `values` ascending (stable). */
export const argsort = (values: ArrayLike<number>): Uint32Array => {
  const order = Array.from({ length: values.length }, (_, i) => i);
  order.sort((i, j) => values[i]! - values[j]! || i - j);
  return Uint32Array.from(order);
};

/** The weighted inverted-CDF quantile: the smallest `x` whose cumulative weight reaches `p · Σw`. */
export const weightedQuantile = (
  values: ArrayLike<number>,
  weights: ArrayLike<number>,
  order: Uint32Array,
  total: number,
  p: number,
): number => {
  const target = p * total;
  let cumulative = 0;
  let last = Number.NaN;
  for (let k = 0; k < order.length; k++) {
    const i = order[k]!;
    const w = weights[i]!;
    if (w === 0) continue;
    cumulative += w;
    last = values[i]!;
    if (cumulative >= target * (1 - 1e-15)) return last;
  }
  return last;
};

/** Counts (or weights) of `values` falling in each bin of `edges`; the last bin is closed. */
// fallow-ignore-next-line complexity -- per-row loop with a uniform-bin fast path
export const histogram = (
  values: ArrayLike<number>,
  edges: Float64Array,
  weights?: ArrayLike<number>,
): Float64Array => {
  const bins = edges.length - 1;
  const counts = new Float64Array(bins);
  const lo = edges[0]!;
  const hi = edges[bins]!;
  const uniform = isUniform(edges);
  const width = (hi - lo) / bins;
  for (let i = 0; i < values.length; i++) {
    const x = values[i]!;
    if (!(x >= lo && x <= hi)) continue;
    let b = uniform ? Math.floor((x - lo) / width) : upperBound(edges, x) - 1;
    // Correct rounding at the edges, and close the last bin.
    if (b >= bins) b = bins - 1;
    if (uniform && b > 0 && x < edges[b]!) b--;
    if (uniform && b < bins - 1 && x >= edges[b + 1]!) b++;
    counts[b]! += weights === undefined ? 1 : weights[i]!;
  }
  return counts;
};

const isUniform = (edges: Float64Array): boolean => {
  const bins = edges.length - 1;
  const width = (edges[bins]! - edges[0]!) / bins;
  for (let i = 1; i < bins; i++) {
    if (Math.abs(edges[i]! - (edges[0]! + i * width)) > 1e-12 * Math.max(1, Math.abs(width) * bins))
      return false;
  }
  return true;
};

/** The first index in sorted `xs` whose value is greater than `x`. */
export const upperBound = (xs: ArrayLike<number>, x: number): number => {
  let lo = 0;
  let hi = xs.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (xs[mid]! <= x) lo = mid + 1;
    else hi = mid;
  }
  return lo;
};

/** A Lorenz curve: cumulative population and value shares, from `(0, 0)`. */
export interface Lorenz {
  readonly population: Float64Array;
  readonly share: Float64Array;
}

/**
 * The Lorenz curve of `values` weighted by `weights` (population sizes).
 * Unweighted values sort natively, without an index permutation.
 */
export const lorenz = (values: ArrayLike<number>, weights?: ArrayLike<number>): Lorenz => {
  const n = values.length;
  const sorted = weights === undefined ? Float64Array.from(values).sort() : undefined;
  const order = sorted === undefined ? argsort(values) : undefined;
  const population = new Float64Array(n + 1);
  const share = new Float64Array(n + 1);
  let w = 0;
  let total = 0;
  for (let k = 0; k < n; k++) {
    const i = order === undefined ? k : order[k]!;
    const wi = weights === undefined ? 1 : weights[i]!;
    w += wi;
    total += wi * (sorted === undefined ? values[i]! : sorted[k]!);
    population[k + 1] = w;
    share[k + 1] = total;
  }
  for (let k = 1; k <= n; k++) {
    population[k]! /= w;
    share[k]! /= total;
  }
  return { population, share };
};

/** The smallest and largest of `values` (`[Infinity, −Infinity]` when empty). */
export const extent = (values: ArrayLike<number>): readonly [number, number] => {
  let lo = Infinity;
  let hi = -Infinity;
  for (let i = 0; i < values.length; i++) {
    const x = values[i]!;
    if (x < lo) lo = x;
    if (x > hi) hi = x;
  }
  return [lo, hi];
};

/** `1 − Σ (Pₖ − Pₖ₋₁)(Lₖ + Lₖ₋₁)`: twice the area between the Lorenz curve and equality. */
export const gini = (curve: Lorenz): number => {
  let area = 0;
  for (let k = 1; k < curve.population.length; k++) {
    area +=
      (curve.population[k]! - curve.population[k - 1]!) * (curve.share[k]! + curve.share[k - 1]!);
  }
  return 1 - area;
};

/** Per-group weighted sums and total weights. */
export interface GroupSums {
  readonly sums: Float64Array;
  readonly weights: Float64Array;
}

/** Per-group sums of `values · weights` and of `weights`, by an integer key in `[0, groups)`. */
export const groupSums = (
  keys: ArrayLike<number>,
  groups: number,
  values?: ArrayLike<number>,
  weights?: ArrayLike<number>,
): GroupSums => {
  const sums = new Float64Array(groups);
  const totals = new Float64Array(groups);
  for (let i = 0; i < keys.length; i++) {
    const g = keys[i]!;
    if (!(g >= 0 && g < groups)) continue;
    const w = weights === undefined ? 1 : weights[i]!;
    totals[g]! += w;
    if (values !== undefined) sums[g]! += w * values[i]!;
  }
  return { sums, weights: totals };
};

/** Values arranged by group, and where each group starts. */
export interface Grouped {
  readonly sorted: Float64Array;
  readonly starts: Int32Array;
}

/** `values` arranged by group (a counting sort), with each group's start offset. */
export const byGroup = (
  keys: ArrayLike<number>,
  values: ArrayLike<number>,
  groups: number,
): Grouped => {
  const starts = new Int32Array(groups + 1);
  for (let i = 0; i < keys.length; i++) {
    const g = keys[i]!;
    if (g >= 0 && g < groups) starts[g + 1]!++;
  }
  for (let g = 0; g < groups; g++) starts[g + 1]! += starts[g]!;
  const cursor = starts.slice(0, groups);
  const sorted = new Float64Array(starts[groups]!);
  for (let i = 0; i < keys.length; i++) {
    const g = keys[i]!;
    if (g >= 0 && g < groups) sorted[cursor[g]!++] = values[i]!;
  }
  return { sorted, starts };
};

/** A sorted copy. */
export const sortedCopy = (values: ArrayLike<number>): Float64Array =>
  Float64Array.from(values).sort();
