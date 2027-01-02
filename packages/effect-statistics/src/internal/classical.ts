/** Kernels for the classical tests: exact null distributions of rank statistics, ties, Shapiro–Wilk (Royston, as R's `swilk.c`), Anderson–Darling and p-value adjustment. */
import * as Special from "./special.ts";
import { hasNaN } from "./summary.ts";

/** Counts of the Mann–Whitney U over 0 … m·n: the Gaussian binomial coefficient [m + n choose m]. */
export const mannWhitneyCounts = (left: number, right: number): Float64Array => {
  const size = left * right + 1;
  let probabilities = new Float64Array(size);
  probabilities[0] = 1;
  for (let row = 1; row <= left; row++) {
    // Multiply by (1 − q^(n + i)), then divide by (1 − q^i).
    const times = new Float64Array(size);
    for (let inner = 0; inner < size; inner++) {
      times[inner] =
        probabilities[inner]! - (inner >= right + row ? probabilities[inner - right - row]! : 0);
    }
    const divided = new Float64Array(size);
    for (let inner = 0; inner < size; inner++)
      divided[inner] = times[inner]! + (inner >= row ? divided[inner - row]! : 0);
    probabilities = divided;
  }
  return probabilities;
};

/** Counts of the signed-rank sum over 0 … n(n + 1)/2: subsets of 1 … n by their sum. */
export const signedRankCounts = (count: number): Float64Array => {
  const size = (count * (count + 1)) / 2 + 1;
  const values = new Float64Array(size);
  values[0] = 1;
  for (let row = 1; row <= count; row++) {
    for (let step = size - 1; step >= row; step--)
      values[step] = values[step]! + values[step - row]!;
  }
  return values;
};

/** Counts of permutations of n by their number of inversions (Mahonian numbers). */
export const inversionCounts = (count: number): Float64Array => {
  const size = (count * (count - 1)) / 2 + 1;
  let values = new Float64Array(size);
  values[0] = 1;
  for (let inner = 2; inner <= count; inner++) {
    const next = new Float64Array(size);
    let window = 0;
    for (let step = 0; step < size; step++) {
      window += values[step]!;
      if (step >= inner) window -= values[step - inner]!;
      next[step] = window;
    }
    values = next;
  }
  return values;
};

/** P(X ≤ x) from counts over 0 … max; `NaN` at a `NaN`. */
export const lowerTail = (counts: Float64Array, value: number): number => {
  if (Number.isNaN(value)) return Number.NaN;
  let total = 0;
  let below = 0;
  for (let inner = 0; inner < counts.length; inner++) {
    total += counts[inner]!;
    if (inner <= value) below += counts[inner]!;
  }
  return below / total;
};

const EDGEWORTH = [
  0.2274, 0.2531, 0.1745, 0.0758, 0.1033, 0.3932, 0.0879, 0.0151, 0.0072, 0.0831, 0.0131, 4.6e-4,
] as const;

/** Counts of Spearman's D = Σ(i − πᵢ)² over 0 … (n³ − n)/3, from every permutation by Heap's algorithm. */
const spearmanCounts = (amount: number): Float64Array => {
  const counts = new Float64Array((amount * (amount * amount - 1)) / 3 + 1);
  const perm = Int32Array.from({ length: amount }, (_, index) => index);
  const state = new Int32Array(amount);
  let spread = 0;
  counts[0] = 1;
  let row = 0;
  while (row < amount) {
    if (state[row]! < row) {
      const other = row % 2 === 0 ? 0 : state[row]!;
      const otherEntry = perm[other]!;
      const rowEntry = perm[row]!;
      // Σ(i − πᵢ)² changes only through its cross terms when two entries swap.
      spread += 2 * (row - other) * (rowEntry - otherEntry);
      perm[other] = rowEntry;
      perm[row] = otherEntry;
      counts[spread] = counts[spread]! + 1;
      state[row] = state[row]! + 1;
      row = 0;
    } else {
      state[row] = 0;
      row++;
    }
  }
  return counts;
};

/** `spearmanCounts` by n, each counted on first use: n ≤ 9 keeps this under 700 numbers. */
const spearmanTables: Array<Float64Array> = [];

/** P(D ≥ d) for Spearman's D = Σ(rank differences)² under independence: exact up to n = 9, then Edgeworth (AS 89). */
// fallow-ignore-next-line complexity -- AS 89 as R's prho.c runs it
export const spearmanUpper = (amount: number, dimensions: number): number => {
  if (dimensions <= 0) return 1;
  const max = (amount * (amount * amount - 1)) / 3;
  if (dimensions > max) return 0;
  if (amount <= 9) {
    const counts = (spearmanTables[amount] ??= spearmanCounts(amount));
    let total = 0;
    let above = 0;
    for (let spread = 0; spread < counts.length; spread++) {
      total += counts[spread]!;
      if (spread >= dimensions) above += counts[spread]!;
    }
    return above / total;
  }
  const [c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11, c12] = EDGEWORTH;
  const quotient = 1 / amount;
  const product =
    ((6 * (dimensions - 1) * quotient) / (amount * amount - 1) - 1) * Math.sqrt(1 / quotient - 1);
  let response = product * product;
  const thirdProduct =
    product *
    quotient *
    (c1 +
      quotient * (c2 + c3 * quotient) +
      response *
        (-c4 +
          quotient * (c5 + c6 * quotient) -
          response *
            quotient *
            (c7 +
              c8 * quotient -
              response * (c9 - c10 * quotient + response * quotient * (c11 - c12 * response)))));
  response = thirdProduct / Math.exp(response / 2);
  return Math.min(1, Math.max(0, response + Special.normalCdf(-product)));
};

const poly = (code: ReadonlyArray<number>, value: number): number => {
  const count = code.length;
  if (count === 1) return code[0]!;
  let product = value * code[count - 1]!;
  for (let column = count - 2; column > 0; column--) product = (product + code[column]!) * value;
  return code[0]! + product;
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
const coefficients = (count: number): Float64Array => {
  const half = Math.floor(count / 2);
  const matrix = new Float64Array(half + 1);
  if (count === 3) {
    matrix[1] = Math.SQRT1_2;
    return matrix;
  }
  const an25 = count + 0.25;
  let summ2 = 0;
  for (let row = 1; row <= half; row++) {
    matrix[row] = Special.normalQuantile((row - 0.375) / an25);
    summ2 += matrix[row]! * matrix[row]!;
  }
  summ2 *= 2;
  const ssumm2 = Math.sqrt(summ2);
  const rsn = 1 / Math.sqrt(count);
  const a1 = poly(SW.c1, rsn) - matrix[1]! / ssumm2;
  let first = 2;
  let fac: number;
  if (count > 5) {
    first = 3;
    const a2 = -matrix[2]! / ssumm2 + poly(SW.c2, rsn);
    fac = Math.sqrt(
      (summ2 - 2 * matrix[1]! * matrix[1]! - 2 * matrix[2]! * matrix[2]!) /
        (1 - 2 * a1 * a1 - 2 * a2 * a2),
    );
    matrix[2] = a2;
  } else {
    fac = Math.sqrt((summ2 - 2 * matrix[1]! * matrix[1]!) / (1 - 2 * a1 * a1));
  }
  matrix[1] = a1;
  for (let row = first; row <= half; row++) matrix[row] = -matrix[row]! / fac;
  return matrix;
};

export interface ShapiroWilk {
  readonly w: number;
  readonly pValue: number;
}

/** W and its p-value for sorted `design` (3 ≤ n ≤ 5000), as R's `swilk`. */
// fallow-ignore-next-line complexity -- Royston's algorithm as swilk.c writes it
export const shapiroWilk = (design: Float64Array): ShapiroWilk => {
  const count = design.length;
  const coefficientsResult = coefficients(count);
  const range = design[count - 1]! - design[0]!;
  // The full antisymmetric coefficient vector, and its mean.
  const coef = new Float64Array(count);
  let sa = 0;
  for (let row = 0; row < count; row++) {
    const column = count - 1 - row;
    coef[row] =
      row < column
        ? -coefficientsResult[1 + row]!
        : row > column
          ? coefficientsResult[1 + column]!
          : 0;
    sa += coef[row]!;
  }
  sa /= count;
  let sx = 0;
  for (let row = 0; row < count; row++) sx += design[row]! / range;
  sx /= count;
  let ssa = 0;
  let ssx = 0;
  let sax = 0;
  for (let row = 0; row < count; row++) {
    const asa = coef[row]! - sa;
    const xsx = design[row]! / range - sx;
    ssa += asa * asa;
    ssx += xsx * xsx;
    sax += asa * xsx;
  }
  const ssassx = Math.sqrt(ssa * ssx);
  const w1 = ((ssassx - sax) * (ssassx + sax)) / (ssa * ssx);
  const difference = 1 - w1;
  if (count === 3) {
    const pw = 1.90985931710274 * (Math.asin(Math.sqrt(difference)) - 1.0471975511966);
    return { w: difference, pValue: Math.max(0, pw) };
  }
  let logarithm = Math.log(w1);
  const lnN = Math.log(count);
  let mean: number;
  let spread: number;
  if (count <= 11) {
    const gamma = poly(SW.g, count);
    if (logarithm >= gamma) return { w: difference, pValue: 1e-99 };
    logarithm = -Math.log(gamma - logarithm);
    mean = poly(SW.c3, count);
    spread = Math.exp(poly(SW.c4, count));
  } else {
    mean = poly(SW.c5, lnN);
    spread = Math.exp(poly(SW.c6, lnN));
  }
  return { w: difference, pValue: Special.normalCdf(-(logarithm - mean) / spread) };
};

/** Average ranks (1-based), as R's `rank`; all `NaN` when any value is. */
export const ranks = (design: ArrayLike<number>): Float64Array => {
  const count = design.length;
  if (hasNaN(design)) return new Float64Array(count).fill(Number.NaN);
  const order = Array.from({ length: count }, (_, index) => index).sort(
    (left, right) => design[left]! - design[right]!,
  );
  const residuals = new Float64Array(count);
  let row = 0;
  while (row < count) {
    let column = row;
    while (column + 1 < count && design[order[column + 1]!] === design[order[row]!]) column++;
    const average = (row + column) / 2 + 1;
    for (let inner = row; inner <= column; inner++) residuals[order[inner]!] = average;
    row = column + 1;
  }
  return residuals;
};

/** Σ (t³ − t) over the groups of tied values. */
export const tieSum = (design: ArrayLike<number>): number => {
  let total = 0;
  for (const tieSize of tieSizes(design)) total += tieSize * tieSize * tieSize - tieSize;
  return total;
};

/** The sizes of the groups of equal values. */
export const tieSizes = (design: ArrayLike<number>): Array<number> => {
  const sortResult = Float64Array.from(design).sort();
  const sizes: Array<number> = [];
  let start = 0;
  for (let row = 1; row <= sortResult.length; row++) {
    if (row === sortResult.length || sortResult[row] !== sortResult[start]) {
      sizes.push(row - start);
      start = row;
    }
  }
  return sizes;
};

/** Kendall's S: concordant minus discordant pairs, ties counting zero. */
export const kendallS = (left: ArrayLike<number>, right: ArrayLike<number>): number => {
  let spread = 0;
  for (let row = 0; row < left.length; row++) {
    for (let column = row + 1; column < left.length; column++)
      spread += Math.sign(left[row]! - left[column]!) * Math.sign(right[row]! - right[column]!);
  }
  return spread;
};

/** The Anderson–Darling A² of sorted `design` against the normal with its own mean and sd. */
export const andersonDarling = (design: Float64Array): number => {
  const count = design.length;
  let mean = 0;
  for (let row = 0; row < count; row++) mean += design[row]!;
  mean /= count;
  let ss = 0;
  for (let row = 0; row < count; row++) ss += (design[row]! - mean) ** 2;
  const sd = Math.sqrt(ss / (count - 1));
  let step = 0;
  for (let row = 0; row < count; row++) {
    const lo = Special.normalCdf((design[row]! - mean) / sd);
    const hi = Special.normalCdf(-(design[count - 1 - row]! - mean) / sd);
    step += (2 * row + 1) * (Math.log(lo) + Math.log(hi));
  }
  return -count - step / count;
};

export type Adjustment =
  | "bonferroni"
  | "holm"
  | "hochberg"
  | "benjaminiHochberg"
  | "benjaminiYekutieli";

/** Adjusted p-values, as R's `p.adjust`. */
export const adjust = (probabilities: ArrayLike<number>, method: Adjustment): Float64Array => {
  const count = probabilities.length;
  const out = new Float64Array(count);
  if (method === "bonferroni") {
    for (let row = 0; row < count; row++) out[row] = Math.min(1, count * probabilities[row]!);
    return out;
  }
  const ascending = Array.from({ length: count }, (_, row) => row).sort(
    (row, right) => probabilities[row]! - probabilities[right]!,
  );
  if (method === "holm") {
    let running = 0;
    for (let inner = 0; inner < count; inner++) {
      const ascendingEntry = ascending[inner]!;
      running = Math.max(running, (count - inner) * probabilities[ascendingEntry]!);
      out[ascendingEntry] = Math.min(1, running);
    }
    return out;
  }
  let harmonic = 1;
  if (method === "benjaminiYekutieli") {
    harmonic = 0;
    for (let inner = 1; inner <= count; inner++) harmonic += 1 / inner;
  }
  let running = Number.POSITIVE_INFINITY;
  for (let inner = count - 1; inner >= 0; inner--) {
    const ascendingEntry = ascending[inner]!;
    const factor = method === "hochberg" ? count - inner : (harmonic * count) / (inner + 1);
    running = Math.min(running, factor * probabilities[ascendingEntry]!);
    out[ascendingEntry] = Math.min(1, running);
  }
  return out;
};
