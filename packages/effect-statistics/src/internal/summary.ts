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
  let first = 0;
  let second = 0;
  let third = 0;
  let dimensions = 0;
  const quads = xs.length >> 2;
  for (let inner = 0; inner < quads; inner++) {
    const shifted = inner << 2;
    first += xs[shifted]! - shift;
    second += xs[shifted + 1]! - shift;
    third += xs[shifted + 2]! - shift;
    dimensions += xs[shifted + 3]! - shift;
  }
  for (let row = quads << 2; row < xs.length; row++) first += xs[row]! - shift;
  return first + second + (third + dimensions);
};

/**
 * The mean for when the usual sums aren't finite. Every double times 2⁻¹⁰²⁴ is
 * below 1, so finite samples can't overflow, while an infinity stays one.
 */
const rescaledMean = (xs: Float64Array, total: number, weights?: Float64Array): number => {
  const shiftedMean = (shift: number): number => {
    let sum = 0;
    for (let row = 0; row < xs.length; row++) {
      const weight = weights === undefined ? 1 : weights[row]!;
      if (weight !== 0) sum += weight * (xs[row]! * 2 ** -1024 - shift);
    }
    return sum / total;
  };
  const first = shiftedMean(0);
  if (!Number.isFinite(first)) return first;
  // In two steps, as 2¹⁰²⁴ overflows; rounding can take the largest double past itself.
  const centre = (first + shiftedMean(first)) * 2 ** 512 * 2 ** 512;
  return Math.max(-Number.MAX_VALUE, Math.min(Number.MAX_VALUE, centre));
};

/** The mean, corrected by a second pass over the deviations from the first. */
export const mean = (xs: Float64Array): number => {
  const count = xs.length;
  if (count === 0) return Number.NaN;
  const first = shiftedSum(xs, 0) / count;
  const centre = first + shiftedSum(xs, first) / count;
  return Number.isFinite(centre) ? centre : rescaledMean(xs, count);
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
  for (let inner = 0; inner < pairs; inner++) {
    const shifted = inner << 1;
    const firstDifference = xs[shifted]! - shift;
    const d2 = firstDifference * firstDifference;
    s1 += firstDifference;
    s2 += d2;
    s3 += d2 * firstDifference;
    s4 += d2 * d2;
    const secondDifference = xs[shifted + 1]! - shift;
    const e2 = secondDifference * secondDifference;
    t1 += secondDifference;
    t2 += e2;
    t3 += e2 * secondDifference;
    t4 += e2 * e2;
  }
  if ((xs.length & 1) === 1) {
    const difference = xs[xs.length - 1]! - shift;
    const d2 = difference * difference;
    s1 += difference;
    s2 += d2;
    s3 += d2 * difference;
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
  const count = xs.length;
  if (count === 0) {
    const nan = Number.NaN;
    return { count: 0, weight: 0, weight2: 0, mean: nan, m2: 0, m3: 0, m4: 0 };
  }
  const first = shiftedSum(xs, 0) / count;
  const shift = Number.isFinite(first) ? first : rescaledMean(xs, count);
  const [s1, s2, s3, s4] = powerSums(xs, shift);
  const delta = s1 / count;
  const delta2 = delta * delta;
  const centre = shift + delta;
  return {
    count,
    weight: count,
    weight2: count,
    mean: Number.isFinite(centre) ? centre : rescaledMean(xs, count),
    m2: s2 - s1 * delta,
    m3: s3 - 3 * delta * s2 + 2 * count * delta2 * delta,
    m4: s4 - 4 * delta * s3 + 6 * delta2 * s2 - 3 * count * delta2 * delta2,
  };
};

/** Weighted moments: the weighted mean, corrected by a second pass, then central sums. */
// fallow-ignore-next-line complexity -- one pass per moment, skipping zero weights
const weighted = (values: Float64Array, weights: Float64Array): Accumulated => {
  const valuesLength = values.length;
  let count = 0;
  let weight = 0;
  let weight2 = 0;
  let sum = 0;
  for (let row = 0; row < valuesLength; row++) {
    const value = weights[row]!;
    if (value === 0) continue;
    count++;
    weight += value;
    weight2 += value * value;
    sum += value * values[row]!;
  }
  const first = weight > 0 ? sum / weight : Number.NaN;
  let correction = 0;
  for (let row = 0; row < valuesLength; row++) {
    const value = weights[row]!;
    if (value !== 0) correction += value * (values[row]! - first);
  }
  let centre = first + correction / weight;
  // Weights that overflow leave nothing to divide by.
  if (!Number.isFinite(centre) && weight < Infinity) {
    centre = rescaledMean(values, weight, weights);
  }
  let m2 = 0;
  let m3 = 0;
  let m4 = 0;
  for (let row = 0; row < valuesLength; row++) {
    const value = weights[row]!;
    if (value === 0) continue;
    const difference = values[row]! - centre;
    const d2 = difference * difference;
    m2 += value * d2;
    m3 += value * d2 * difference;
    m4 += value * d2 * d2;
  }
  return { count, weight, weight2, mean: centre, m2, m3, m4 };
};

const areFinite = ({ m2, m3, m4 }: Accumulated): boolean =>
  Number.isFinite(m2) && Number.isFinite(m3) && Number.isFinite(m4);

/**
 * `usual`, the moments of `xs`, with its central sums replaced where they
 * overflowed: taken of `xs` scaled by a power of two, which is exact, and
 * scaled back. One that really exceeds the largest double is then infinite.
 */
const withRescaledSums = (
  usual: Accumulated,
  xs: Float64Array,
  accumulateScaled: (scaled: Float64Array) => Accumulated,
): Accumulated => {
  const [lo, hi] = extent(xs);
  // Scaled back, any rounding error would be huge.
  if (lo === hi) return { ...usual, mean: lo, m2: 0, m3: 0, m4: 0 };
  // The logarithm of the largest double rounds up to 1024.
  const scale = 2 ** Math.min(1023, Math.floor(Math.log2(Math.max(-lo, hi))));
  const { m2, m3, m4 } = accumulateScaled(xs.map((value) => value / scale));
  // One factor at a time: a power of `scale` can overflow, and 0 times that is `NaN`.
  return {
    ...usual,
    m2: m2 * scale * scale,
    m3: m3 * scale * scale * scale,
    m4: m4 * scale * scale * scale * scale,
  };
};

/** The moments of `values` (weighted by `weights`, if given), in two passes for stability. */
export const accumulate = (values: ArrayLike<number>, weights?: ArrayLike<number>): Accumulated => {
  const xs = toFloat64(values);
  if (weights === undefined) {
    const usual = unweighted(xs);
    return areFinite(usual) || !Number.isFinite(usual.mean)
      ? usual
      : withRescaledSums(usual, xs, unweighted);
  }
  const ws = toFloat64(weights);
  const usual = weighted(xs, ws);
  if (areFinite(usual) || !Number.isFinite(usual.mean)) return usual;
  const kept = ws.filter((weight) => weight !== 0);
  return withRescaledSums(
    usual,
    xs.filter((_, row) => ws[row] !== 0),
    (scaled) => weighted(scaled, kept),
  );
};

/** Combines two summaries (Pébay's pairwise formulas, with weights for counts). */
export const combine = (left: Accumulated, right: Accumulated): Accumulated => {
  if (left.weight === 0) return right;
  if (right.weight === 0) return left;
  const sum = left.weight + right.weight;
  const na = left.weight;
  const nb = right.weight;
  const delta = right.mean - left.mean;
  const d2 = delta * delta;
  const shifted = left.mean + (delta * nb) / sum;
  // `delta` overflows between means of large magnitude, and is `NaN` between equal infinities.
  const centre = Number.isFinite(shifted)
    ? shifted
    : left.mean * (na / sum) + right.mean * (nb / sum);
  const m2 = left.m2 + right.m2 + (d2 * na * nb) / sum;
  const m3 =
    left.m3 +
    right.m3 +
    (d2 * delta * na * nb * (na - nb)) / (sum * sum) +
    (3 * delta * (na * right.m2 - nb * left.m2)) / sum;
  const m4 =
    left.m4 +
    right.m4 +
    (d2 * d2 * na * nb * (na * na - na * nb + nb * nb)) / (sum * sum * sum) +
    (6 * d2 * (na * na * right.m2 + nb * nb * left.m2)) / (sum * sum) +
    (4 * delta * (na * right.m3 - nb * left.m3)) / sum;
  return {
    count: left.count + right.count,
    weight: sum,
    weight2: left.weight2 + right.weight2,
    mean: centre,
    m2,
    m3,
    m4,
  };
};

/**
 * A copy scaled to a largest magnitude in `[1, 2)`, so that its squares and
 * sums neither overflow nor underflow. The factor is a power of two, so the
 * scaling is exact.
 */
const scaled = (values: ArrayLike<number>): Float64Array => {
  const out = Float64Array.from(values);
  let largest = 0;
  for (let row = 0; row < out.length; row++) largest = Math.max(largest, Math.abs(out[row]!));
  const factor = 2 ** Math.min(1023, -Math.floor(Math.log2(largest)));
  for (let row = 0; row < out.length; row++) out[row]! *= factor;
  return out;
};

/** The deviations of `values` from their mean, up to a positive factor. */
const centred = (values: ArrayLike<number>, weights?: Float64Array): Float64Array => {
  const out = scaled(values);
  const centre = weights === undefined ? mean(out) : accumulate(out, weights).mean;
  for (let row = 0; row < out.length; row++) out[row]! -= centre;
  return out;
};

const isConstant = (values: ArrayLike<number>): boolean => {
  for (let row = 1; row < values.length; row++) if (values[row] !== values[0]) return false;
  return true;
};

const allFinite = (values: ArrayLike<number>): boolean => {
  for (let row = 0; row < values.length; row++) if (!Number.isFinite(values[row])) return false;
  return true;
};

/**
 * Pearson's correlation, in `[-1, 1]`, or `NaN` when a sample is constant or
 * holds a value that is not finite.
 */
export const correlation = (xs: ArrayLike<number>, ys: ArrayLike<number>): number =>
  allFinite(xs) && allFinite(ys) ? finiteCorrelation(xs, ys) : Number.NaN;

/** `correlation`, weighted. Observations of weight 0 count only if they are not finite. */
export const weightedCorrelation = (
  xs: ArrayLike<number>,
  ys: ArrayLike<number>,
  weights: ArrayLike<number>,
): number => {
  if (!allFinite(xs) || !allFinite(ys)) return Number.NaN;
  // Left in, an extreme value of weight 0 would set the scale for the others.
  const weighs = (_: number, row: number) => weights[row]! > 0;
  return finiteCorrelation(
    Float64Array.from(xs).filter(weighs),
    Float64Array.from(ys).filter(weighs),
    scaled(Float64Array.from(weights).filter(weighs)),
  );
};

const finiteCorrelation = (
  xs: ArrayLike<number>,
  ys: ArrayLike<number>,
  weights?: Float64Array,
): number => {
  if (isConstant(xs) || isConstant(ys)) return Number.NaN;
  // The second pass removes the rounding error of the first mean, which is
  // large next to the deviations when they are small next to the values.
  const dx = centred(centred(xs, weights), weights);
  const dy = centred(centred(ys, weights), weights);
  let sxx = 0;
  let sxy = 0;
  let syy = 0;
  for (let row = 0; row < dx.length; row++) {
    const weight = weights === undefined ? 1 : weights[row]!;
    sxx += weight * dx[row]! * dx[row]!;
    sxy += weight * dx[row]! * dy[row]!;
    syy += weight * dy[row]! * dy[row]!;
  }
  return Math.max(-1, Math.min(1, sxy / Math.sqrt(sxx * syy)));
};

/** Swaps `xs[i]` and `xs[j]`. */
const swap = (xs: Float64Array, row: number, column: number): void => {
  const point = xs[row]!;
  xs[row] = xs[column]!;
  xs[column] = point;
};

/**
 * Rearranges `xs[left..right]` so `xs[k]` holds the value it would sorted,
 * with nothing larger before it and nothing smaller after (Floyd and
 * Rivest's SELECT: it first recurses on a sample around `k`, so the
 * partitions that follow shrink fast, about `n + min(k, n − k)` comparisons).
 */
// fallow-ignore-next-line complexity -- Floyd–Rivest SELECT, kept as one loop
const select = (xs: Float64Array, count: number, leftIn = 0, rightIn = xs.length - 1): number => {
  let left = leftIn;
  let right = rightIn;
  while (right > left) {
    if (right - left > 600) {
      const firstSum = right - left + 1;
      const secondSum = count - left + 1;
      const logarithm = Math.log(firstSum);
      const product = 0.5 * Math.exp((2 * logarithm) / 3);
      const sd =
        0.5 *
        Math.sqrt((logarithm * product * (firstSum - product)) / firstSum) *
        (secondSum - firstSum / 2 < 0 ? -1 : 1);
      select(
        xs,
        count,
        Math.max(left, Math.floor(count - (secondSum * product) / firstSum + sd)),
        Math.min(right, Math.floor(count + ((firstSum - secondSum) * product) / firstSum + sd)),
      );
    }
    const pivot = xs[count]!;
    let currentLeft = left;
    let currentRight = right;
    swap(xs, left, count);
    if (xs[right]! > pivot) swap(xs, left, right);
    while (currentLeft < currentRight) {
      swap(xs, currentLeft, currentRight);
      currentLeft++;
      currentRight--;
      while (xs[currentLeft]! < pivot) currentLeft++;
      while (xs[currentRight]! > pivot) currentRight--;
    }
    if (xs[left] === pivot) swap(xs, left, currentRight);
    else {
      currentRight++;
      swap(xs, currentRight, right);
    }
    if (currentRight <= count) left = currentRight + 1;
    if (count <= currentRight) right = currentRight - 1;
  }
  return xs[count]!;
};

/** The smallest value in `xs[from..]`. */
const minFrom = (xs: Float64Array, from: number, to: number): number => {
  let min = Infinity;
  for (let row = from; row <= to; row++) if (xs[row]! < min) min = xs[row]!;
  return min;
};

/** Hyndman and Fan's `m` for the continuous types 4–9. */
const offset = (type: number, parameters: number): number =>
  type === 5
    ? 0.5
    : type === 6
      ? parameters
      : type === 7
        ? 1 - parameters
        : type === 8
          ? (parameters + 1) / 3
          : type === 9
            ? parameters / 4 + 3 / 8
            : 0;

/** The 1-based order statistic `j` and interpolation weight `γ` of Hyndman and Fan's type. */
// fallow-ignore-next-line complexity -- one branch per Hyndman–Fan type
const position = (type: number, count: number, parameters: number): readonly [number, number] => {
  const offsetValue = type === 3 ? -0.5 : type <= 2 ? 0 : offset(type, parameters);
  const np = count * parameters + offsetValue;
  // Guard against rounding just below an integer, as R does.
  const whole = Math.floor(np + 4 * Number.EPSILON * Math.max(1, Math.abs(np)));
  const difference = np - whole;
  const exact = Math.abs(difference) < 4 * Number.EPSILON * Math.max(1, Math.abs(np));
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
          ? exact && whole % 2 === 0
            ? 0
            : 1
          : exact
            ? 0
            : difference;
  return [whole, gamma];
};

/**
 * `first + gamma · (second − first)`, or the weighted sum where that
 * difference isn't finite: between equal infinities, or an infinity and a
 * finite value, the sum is the infinity. Between opposite ones it is `NaN`.
 */
const interpolate = (first: number, second: number, gamma: number): number => {
  if (gamma === 0) return first;
  if (gamma === 1) return second;
  const difference = second - first;
  return Number.isFinite(difference)
    ? first + gamma * difference
    : (1 - gamma) * first + gamma * second;
};

/** Check before selection or sorting because comparisons with NaN cannot order the sample. */
export const hasNaN = (values: ArrayLike<number>): boolean => {
  for (let row = 0; row < values.length; row++) if (Number.isNaN(values[row])) return true;
  return false;
};

/**
 * The `p` quantile of `xs` (modified in place) by Hyndman and Fan's `type`,
 * selecting the two order statistics it needs rather than sorting.
 */
export const quantileInPlace = (xs: Float64Array, parameters: number, type: number): number => {
  const count = xs.length;
  if (count === 0 || hasNaN(xs)) return Number.NaN;
  const [column, gamma] = position(type, count, parameters);
  // Order statistics are 1-based; clamp to the sample.
  const lower = Math.min(count, Math.max(1, column)) - 1;
  const upper = Math.min(count, Math.max(1, column + 1)) - 1;
  const selectValue = select(xs, lower);
  if (gamma === 0 || upper === lower) return selectValue;
  const minFromValue = upper === lower + 1 ? minFrom(xs, upper, count - 1) : select(xs, upper);
  return interpolate(selectValue, minFromValue, gamma);
};

/**
 * Puts each of the ascending `ranks` (repeats allowed) of `xs` in its sorted
 * place, so each selection only searches what lies above the last (as
 * NumPy's `partition` with several `kth`).
 */
const selectRanks = (xs: Float64Array, ranks: Int32Array): void => {
  let from = 0;
  let previous = -1;
  for (const rank of ranks) {
    // The next rank up is the minimum of what lies above, a single scan.
    if (rank === previous + 1 && previous >= 0) swap(xs, rank, minIndex(xs, rank, xs.length - 1));
    else if (rank !== previous) select(xs, rank, from, xs.length - 1);
    from = rank + 1;
    previous = rank;
  }
};

/** Several quantiles of `xs` (rearranged in place), selecting only the order statistics they need. */
export const quantilesInPlace = (
  xs: Float64Array,
  ps: ArrayLike<number>,
  type: number,
): Float64Array => {
  const firstCount = xs.length;
  const secondCount = ps.length;
  const out = new Float64Array(secondCount);
  if (firstCount === 0 || hasNaN(xs)) return out.fill(Number.NaN);
  // Lower ranks in [0, m), upper in [m, 2m).
  const ranks = new Int32Array(2 * secondCount);
  const gammas = new Float64Array(secondCount);
  for (let value = 0; value < secondCount; value++) {
    const [column, gamma] = position(type, firstCount, ps[value]!);
    ranks[value] = Math.min(firstCount, Math.max(1, column)) - 1;
    ranks[secondCount + value] = Math.min(firstCount, Math.max(1, column + 1)) - 1;
    gammas[value] = gamma;
  }
  selectRanks(xs, ranks.slice().sort());
  for (let value = 0; value < secondCount; value++) {
    out[value] = interpolate(xs[ranks[value]!]!, xs[ranks[secondCount + value]!]!, gammas[value]!);
  }
  return out;
};

/** The index of the smallest value in `xs[from..to]`. */
const minIndex = (xs: Float64Array, from: number, to: number): number => {
  let at = from;
  for (let row = from + 1; row <= to; row++) if (xs[row]! < xs[at]!) at = row;
  return at;
};

/** The quantile of an already sorted array; `NaN` when it ends in one, as a typed array sorts it. */
export const quantileSorted = (
  sorted: ArrayLike<number>,
  parameters: number,
  type: number,
): number => {
  const count = sorted.length;
  if (count === 0 || Number.isNaN(sorted[count - 1]!)) return Number.NaN;
  const [column, gamma] = position(type, count, parameters);
  const firstSortedEntry = sorted[Math.min(count, Math.max(1, column)) - 1]!;
  const secondSortedEntry = sorted[Math.min(count, Math.max(1, column + 1)) - 1]!;
  return interpolate(firstSortedEntry, secondSortedEntry, gamma);
};

/** Indices that sort `values` ascending (stable). */
export const argsort = (values: ArrayLike<number>): Uint32Array => {
  const order = Array.from({ length: values.length }, (_, row) => row);
  order.sort((row, right) => values[row]! - values[right]! || row - right);
  return Uint32Array.from(order);
};

/** The weighted inverted-CDF quantile: the smallest `x` whose cumulative weight reaches `p · Σw`. */
export const weightedQuantile = (
  values: ArrayLike<number>,
  weights: ArrayLike<number>,
  order: Uint32Array,
  total: number,
  parameters: number,
): number => {
  const target = parameters * total;
  let cumulative = 0;
  let last = Number.NaN;
  for (let inner = 0; inner < order.length; inner++) {
    const orderEntry = order[inner]!;
    const weight = weights[orderEntry]!;
    if (weight === 0) continue;
    cumulative += weight;
    last = values[orderEntry]!;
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
  for (let row = 0; row < values.length; row++) {
    const value = values[row]!;
    if (!(value >= lo && value <= hi)) continue;
    let whole = uniform ? Math.floor((value - lo) / width) : upperBound(edges, value) - 1;
    // Correct rounding at the edges, and close the last bin.
    if (whole >= bins) whole = bins - 1;
    if (uniform && whole > 0 && value < edges[whole]!) whole--;
    if (uniform && whole < bins - 1 && value >= edges[whole + 1]!) whole++;
    counts[whole]! += weights === undefined ? 1 : weights[row]!;
  }
  return counts;
};

const isUniform = (edges: Float64Array): boolean => {
  const bins = edges.length - 1;
  const width = (edges[bins]! - edges[0]!) / bins;
  for (let row = 1; row < bins; row++) {
    if (
      Math.abs(edges[row]! - (edges[0]! + row * width)) >
      1e-12 * Math.max(1, Math.abs(width) * bins)
    )
      return false;
  }
  return true;
};

/** The first index in sorted `xs` whose value is greater than `x`. */
export const upperBound = (xs: ArrayLike<number>, value: number): number => {
  let lo = 0;
  let hi = xs.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (xs[mid]! <= value) lo = mid + 1;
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
  const count = values.length;
  const sorted = weights === undefined ? Float64Array.from(values).sort() : undefined;
  const order = sorted === undefined ? argsort(values) : undefined;
  const population = new Float64Array(count + 1);
  const share = new Float64Array(count + 1);
  let weight = 0;
  let total = 0;
  for (let inner = 0; inner < count; inner++) {
    const orderEntry = order === undefined ? inner : order[inner]!;
    const wi = weights === undefined ? 1 : weights[orderEntry]!;
    weight += wi;
    total += wi * (sorted === undefined ? values[orderEntry]! : sorted[inner]!);
    population[inner + 1] = weight;
    share[inner + 1] = total;
  }
  for (let inner = 1; inner <= count; inner++) {
    population[inner]! /= weight;
    share[inner]! /= total;
  }
  return { population, share };
};

/** The smallest and largest of `values` (`[Infinity, −Infinity]` when empty). */
export const extent = (values: ArrayLike<number>): readonly [number, number] => {
  let lo = Infinity;
  let hi = -Infinity;
  for (let row = 0; row < values.length; row++) {
    const value = values[row]!;
    if (value < lo) lo = value;
    if (value > hi) hi = value;
  }
  return [lo, hi];
};

/** `1 − Σ (Pₖ − Pₖ₋₁)(Lₖ + Lₖ₋₁)`: twice the area between the Lorenz curve and equality. */
export const gini = (curve: Lorenz): number => {
  let area = 0;
  for (let inner = 1; inner < curve.population.length; inner++) {
    area +=
      (curve.population[inner]! - curve.population[inner - 1]!) *
      (curve.share[inner]! + curve.share[inner - 1]!);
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
  for (let row = 0; row < keys.length; row++) {
    const key = keys[row]!;
    if (!(key >= 0 && key < totals.length)) continue;
    const weight = weights[row]!;
    totals[key]! += weight;
    if (xs !== undefined) sums[key]! += weight * xs[row]!;
  }
};

const groupCounts = (keys: ArrayLike<number>, totals: Float64Array): void => {
  for (let row = 0; row < keys.length; row++) {
    const key = keys[row]!;
    if (key >= 0 && key < totals.length) totals[key]!++;
  }
};

const unweightedGroupSums = (
  keys: ArrayLike<number>,
  xs: Float64Array,
  sums: Float64Array,
  totals: Float64Array,
): void => {
  for (let row = 0; row < keys.length; row++) {
    const key = keys[row]!;
    if (!(key >= 0 && key < totals.length)) continue;
    totals[key]!++;
    sums[key]! += xs[row]!;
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
  for (let row = 0; row < keys.length; row++) {
    const key = keys[row]!;
    if (key >= 0 && key < groups) starts[key + 1]!++;
  }
  for (let group = 0; group < groups; group++) starts[group + 1]! += starts[group]!;
  const cursor = starts.slice(0, groups);
  const sorted = new Float64Array(starts[groups]!);
  for (let row = 0; row < keys.length; row++) {
    const key = keys[row]!;
    if (key >= 0 && key < groups) sorted[cursor[key]!++] = values[row]!;
  }
  return { sorted, starts };
};

/** A sorted copy. */
export const sortedCopy = (values: ArrayLike<number>): Float64Array =>
  Float64Array.from(values).sort();

/** A sorted copy with any NaN first, as Effect's `Order.Number` sorts it, rather than last. */
export const sortedNaNFirst = (values: ArrayLike<number>): Float64Array => {
  const sorted = sortedCopy(values);
  const count = sorted.length;
  let finish = count;
  while (finish > 0 && Number.isNaN(sorted[finish - 1]!)) finish--;
  if (finish === count) return sorted;
  sorted.copyWithin(count - finish, 0, finish);
  return sorted.fill(Number.NaN, 0, count - finish);
};
