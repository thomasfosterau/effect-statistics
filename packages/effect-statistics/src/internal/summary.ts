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

/** `values` as a `Float64Array`, copying only when it is another kind of array. */
export const toFloat64 = (values: ArrayLike<number>): Float64Array =>
  values instanceof Float64Array ? values : new Float64Array(values);

/**
 * `Σ (xs[i] − shift)` in four interleaved lanes: independent additions
 * pipeline, and indexing by `k << 2` lets V8 drop the bounds checks.
 */
const shiftedSum = (xs: Float64Array, shift: number): number => {
  let a = 0;
  let b = 0;
  let c = 0;
  let d = 0;
  const quads = xs.length >> 2;
  for (let k = 0; k < quads; k++) {
    const i = k << 2;
    a += xs[i]! - shift;
    b += xs[i + 1]! - shift;
    c += xs[i + 2]! - shift;
    d += xs[i + 3]! - shift;
  }
  for (let i = quads << 2; i < xs.length; i++) a += xs[i]! - shift;
  return a + b + (c + d);
};

/** The mean, corrected by a second pass over the deviations from the first. */
export const mean = (xs: Float64Array): number => {
  const n = xs.length;
  if (n === 0) return Number.NaN;
  const first = shiftedSum(xs, 0) / n;
  return first + shiftedSum(xs, first) / n;
};

/**
 * `Σ d`, `Σ d²`, `Σ d³` and `Σ d⁴` for `d = xs[i] − shift`, in two lanes
 * (more lanes spill registers).
 */
const powerSums = (xs: Float64Array, shift: number): readonly [number, number, number, number] => {
  let s1 = 0;
  let s2 = 0;
  let s3 = 0;
  let s4 = 0;
  let t1 = 0;
  let t2 = 0;
  let t3 = 0;
  let t4 = 0;
  const pairs = xs.length >> 1;
  for (let k = 0; k < pairs; k++) {
    const i = k << 1;
    const d = xs[i]! - shift;
    const d2 = d * d;
    s1 += d;
    s2 += d2;
    s3 += d2 * d;
    s4 += d2 * d2;
    const e = xs[i + 1]! - shift;
    const e2 = e * e;
    t1 += e;
    t2 += e2;
    t3 += e2 * e;
    t4 += e2 * e2;
  }
  if ((xs.length & 1) === 1) {
    const d = xs[xs.length - 1]! - shift;
    const d2 = d * d;
    s1 += d;
    s2 += d2;
    s3 += d2 * d;
    s4 += d2 * d2;
  }
  return [s1 + t1, s2 + t2, s3 + t3, s4 + t4];
};

/**
 * Unweighted moments in two passes: a provisional mean, then power sums
 * about it, re-centred on the corrected mean `shift + δ` by the binomial
 * expansion (δ is a rounding error, so nothing cancels).
 */
const unweighted = (xs: Float64Array): Accumulated => {
  const n = xs.length;
  if (n === 0) {
    const nan = Number.NaN;
    return { count: 0, weight: 0, weight2: 0, mean: nan, m2: 0, m3: 0, m4: 0 };
  }
  const shift = shiftedSum(xs, 0) / n;
  const [s1, s2, s3, s4] = powerSums(xs, shift);
  const delta = s1 / n;
  const delta2 = delta * delta;
  return {
    count: n,
    weight: n,
    weight2: n,
    mean: shift + delta,
    m2: s2 - s1 * delta,
    m3: s3 - 3 * delta * s2 + 2 * n * delta2 * delta,
    m4: s4 - 4 * delta * s3 + 6 * delta2 * s2 - 3 * n * delta2 * delta2,
  };
};

/** Weighted moments: the weighted mean, corrected by a second pass, then central sums. */
// fallow-ignore-next-line complexity -- one pass per moment, skipping zero weights
const weighted = (values: Float64Array, weights: Float64Array): Accumulated => {
  const n = values.length;
  let count = 0;
  let weight = 0;
  let weight2 = 0;
  let sum = 0;
  for (let i = 0; i < n; i++) {
    const w = weights[i]!;
    if (w === 0) continue;
    count++;
    weight += w;
    weight2 += w * w;
    sum += w * values[i]!;
  }
  let mean = weight > 0 ? sum / weight : Number.NaN;
  let correction = 0;
  for (let i = 0; i < n; i++) {
    const w = weights[i]!;
    if (w !== 0) correction += w * (values[i]! - mean);
  }
  if (weight > 0) mean += correction / weight;
  let m2 = 0;
  let m3 = 0;
  let m4 = 0;
  for (let i = 0; i < n; i++) {
    const w = weights[i]!;
    if (w === 0) continue;
    const d = values[i]! - mean;
    const d2 = d * d;
    m2 += w * d2;
    m3 += w * d2 * d;
    m4 += w * d2 * d2;
  }
  return { count, weight, weight2, mean, m2, m3, m4 };
};

/** The moments of `values` (weighted by `weights`, if given), in two passes for stability. */
export const accumulate = (values: ArrayLike<number>, weights?: ArrayLike<number>): Accumulated =>
  weights === undefined
    ? unweighted(toFloat64(values))
    : weighted(toFloat64(values), toFloat64(weights));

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
 * Rearranges `xs[left..right]` so `xs[k]` holds the value it would sorted,
 * with nothing larger before it and nothing smaller after (Floyd and
 * Rivest's SELECT: it first recurses on a sample around `k`, so the
 * partitions that follow shrink fast, about `n + min(k, n − k)` comparisons).
 */
// fallow-ignore-next-line complexity -- Floyd–Rivest SELECT, kept as one loop
const select = (xs: Float64Array, k: number, leftIn = 0, rightIn = xs.length - 1): number => {
  let left = leftIn;
  let right = rightIn;
  while (right > left) {
    if (right - left > 600) {
      const n = right - left + 1;
      const m = k - left + 1;
      const z = Math.log(n);
      const s = 0.5 * Math.exp((2 * z) / 3);
      const sd = 0.5 * Math.sqrt((z * s * (n - s)) / n) * (m - n / 2 < 0 ? -1 : 1);
      select(
        xs,
        k,
        Math.max(left, Math.floor(k - (m * s) / n + sd)),
        Math.min(right, Math.floor(k + ((n - m) * s) / n + sd)),
      );
    }
    const pivot = xs[k]!;
    let i = left;
    let j = right;
    swap(xs, left, k);
    if (xs[right]! > pivot) swap(xs, left, right);
    while (i < j) {
      swap(xs, i, j);
      i++;
      j--;
      while (xs[i]! < pivot) i++;
      while (xs[j]! > pivot) j--;
    }
    if (xs[left] === pivot) swap(xs, left, j);
    else {
      j++;
      swap(xs, j, right);
    }
    if (j <= k) left = j + 1;
    if (k <= j) right = j - 1;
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

/** Check before selection or sorting because comparisons with NaN cannot order the sample. */
export const hasNaN = (values: ArrayLike<number>): boolean => {
  for (let i = 0; i < values.length; i++) if (Number.isNaN(values[i])) return true;
  return false;
};

/**
 * The `p` quantile of `xs` (modified in place) by Hyndman and Fan's `type`,
 * selecting the two order statistics it needs rather than sorting.
 */
export const quantileInPlace = (xs: Float64Array, p: number, type: number): number => {
  const n = xs.length;
  if (n === 0 || hasNaN(xs)) return Number.NaN;
  const [j, gamma] = position(type, n, p);
  // Order statistics are 1-based; clamp to the sample.
  const lower = Math.min(n, Math.max(1, j)) - 1;
  const upper = Math.min(n, Math.max(1, j + 1)) - 1;
  const a = select(xs, lower);
  if (gamma === 0 || upper === lower) return a;
  const b = upper === lower + 1 ? minFrom(xs, upper, n - 1) : select(xs, upper);
  return gamma === 1 ? b : a + gamma * (b - a);
};

/**
 * Puts each of the ascending `ranks` (repeats allowed) of `xs` in its sorted
 * place, so each selection only searches what lies above the last (as
 * NumPy's `partition` with several `kth`).
 */
const selectRanks = (xs: Float64Array, ranks: Int32Array): void => {
  let from = 0;
  let previous = -1;
  for (const k of ranks) {
    // The next rank up is the minimum of what lies above, a single scan.
    if (k === previous + 1 && previous >= 0) swap(xs, k, minIndex(xs, k, xs.length - 1));
    else if (k !== previous) select(xs, k, from, xs.length - 1);
    from = k + 1;
    previous = k;
  }
};

/** Several quantiles of `xs` (rearranged in place), selecting only the order statistics they need. */
export const quantilesInPlace = (
  xs: Float64Array,
  ps: ArrayLike<number>,
  type: number,
): Float64Array => {
  const n = xs.length;
  const m = ps.length;
  const out = new Float64Array(m);
  if (n === 0 || hasNaN(xs)) return out.fill(Number.NaN);
  // Lower ranks in [0, m), upper in [m, 2m).
  const ranks = new Int32Array(2 * m);
  const gammas = new Float64Array(m);
  for (let q = 0; q < m; q++) {
    const [j, gamma] = position(type, n, ps[q]!);
    ranks[q] = Math.min(n, Math.max(1, j)) - 1;
    ranks[m + q] = Math.min(n, Math.max(1, j + 1)) - 1;
    gammas[q] = gamma;
  }
  selectRanks(xs, ranks.slice().sort());
  for (let q = 0; q < m; q++) {
    const a = xs[ranks[q]!]!;
    const b = xs[ranks[m + q]!]!;
    const gamma = gammas[q]!;
    out[q] = gamma === 0 ? a : gamma === 1 ? b : a + gamma * (b - a);
  }
  return out;
};

/** The index of the smallest value in `xs[from..to]`. */
const minIndex = (xs: Float64Array, from: number, to: number): number => {
  let at = from;
  for (let i = from + 1; i <= to; i++) if (xs[i]! < xs[at]!) at = i;
  return at;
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
  // One loop per case, so none tests per row what it was given.
  if (weights !== undefined) weightedGroupSums(keys, toFloat64(weights), sums, totals, values);
  else if (values === undefined) groupCounts(keys, totals);
  else unweightedGroupSums(keys, toFloat64(values), sums, totals);
  return { sums, weights: totals };
};

const weightedGroupSums = (
  keys: ArrayLike<number>,
  weights: Float64Array,
  sums: Float64Array,
  totals: Float64Array,
  values?: ArrayLike<number>,
): void => {
  const xs = values === undefined ? undefined : toFloat64(values);
  for (let i = 0; i < keys.length; i++) {
    const g = keys[i]!;
    if (!(g >= 0 && g < totals.length)) continue;
    const w = weights[i]!;
    totals[g]! += w;
    if (xs !== undefined) sums[g]! += w * xs[i]!;
  }
};

const groupCounts = (keys: ArrayLike<number>, totals: Float64Array): void => {
  for (let i = 0; i < keys.length; i++) {
    const g = keys[i]!;
    if (g >= 0 && g < totals.length) totals[g]!++;
  }
};

const unweightedGroupSums = (
  keys: ArrayLike<number>,
  xs: Float64Array,
  sums: Float64Array,
  totals: Float64Array,
): void => {
  for (let i = 0; i < keys.length; i++) {
    const g = keys[i]!;
    if (!(g >= 0 && g < totals.length)) continue;
    totals[g]!++;
    sums[g]! += xs[i]!;
  }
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
