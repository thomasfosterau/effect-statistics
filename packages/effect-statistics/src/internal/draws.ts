/**
 * Convergence diagnostics for chains of draws, following the `posterior` R
 * package (Vehtari, Gelman, Simpson, Carpenter and Bürkner, 2021): split
 * chains, rank normalisation, and Geyer's initial monotone sequence.
 *
 * @internal
 */

import * as Special from "./special.ts";

/** Chains as equal-length columns. */
export type Chains = ReadonlyArray<Float64Array>;

/** Each chain split into its first and second halves, dropping a middle draw when odd. */
export const split = (chains: Chains): Chains => {
  const count = chains[0]?.length ?? 0;
  if (count < 2) return chains;
  const half = Math.floor(count / 2);
  return chains.flatMap((chain) => [chain.subarray(0, half), chain.subarray(count - half)]);
};

const mean = (design: Float64Array): number => {
  let scale = 0;
  for (let row = 0; row < design.length; row++) scale += design[row]!;
  return scale / design.length;
};

const sampleVariance = (design: ArrayLike<number>): number => {
  const count = design.length;
  let size = 0;
  for (let row = 0; row < count; row++) size += design[row]!;
  size /= count;
  let scale = 0;
  for (let row = 0; row < count; row++) scale += (design[row]! - size) ** 2;
  return scale / (count - 1);
};

/** Ranks of all draws together (ties averaged), mapped to normal scores by Blom's offsets. */
export const rankNormalise = (chains: Chains): Chains => {
  const all = Float64Array.from(chains.flatMap((chain) => Array.from(chain)));
  const total = all.length;
  const order = Uint32Array.from(all, (_, row) => row).sort(
    (left, right) => all[left]! - all[right]!,
  );
  const ranks = new Float64Array(total);
  for (let row = 0; row < total;) {
    let column = row;
    while (column + 1 < total && all[order[column + 1]!] === all[order[row]!]) column++;
    const sum = (row + column) / 2 + 1;
    for (let inner = row; inner <= column; inner++) ranks[order[inner]!] = sum;
    row = column + 1;
  }
  const scores = Float64Array.from(ranks, (index) =>
    Special.normalQuantile((index - 0.375) / (total + 0.25)),
  );
  const count = chains[0]?.length ?? 0;
  return chains.map((_, index) => scores.subarray(index * count, (index + 1) * count));
};

/** `|x − median|` over all draws together. */
export const fold = (chains: Chains): Chains => {
  const all = Float64Array.from(chains.flatMap((chain) => Array.from(chain))).sort();
  const count = all.length;
  const median = count % 2 ? all[(count - 1) / 2]! : (all[count / 2 - 1]! + all[count / 2]!) / 2;
  return chains.map((chain) => Float64Array.from(chain, (index) => Math.abs(index - median)));
};

/** Whether every draw is finite. Check before ranking or splitting, which hide draws that aren't. */
export const allFinite = (chains: Chains): boolean =>
  chains.every((chain) => chain.every((draw) => Number.isFinite(draw)));

/** Whether every draw is the same, or any is not finite. */
const degenerate = (chains: Chains): boolean => {
  const first = chains[0]?.[0] ?? 0;
  let constant = true;
  for (const chain of chains) {
    for (let row = 0; row < chain.length; row++) {
      if (!Number.isFinite(chain[row]!)) return true;
      if (chain[row] !== first) constant = false;
    }
  }
  return constant;
};

/** `√((B/W + n − 1)/n)`, the potential scale reduction for chains as given. */
export const rhatBasic = (chains: Chains): number => {
  const count = chains[0]?.length ?? 0;
  if (count < 3 || degenerate(chains)) return Number.NaN;
  const means = chains.map(mean);
  const within = chains.reduce((total, chain) => total + sampleVariance(chain), 0) / chains.length;
  const between = count * sampleVariance(means);
  return Math.sqrt((between / within + count - 1) / count);
};

/** The biased autocovariance at lag `k`. */
const autocovariance = (design: Float64Array, size: number, count: number): number => {
  const total = design.length;
  let scale = 0;
  for (let row = 0; row + count < total; row++)
    scale += (design[row]! - size) * (design[row + count]! - size);
  return scale / total;
};

/**
 * The effective sample size of chains as given, from autocorrelations
 * truncated by Geyer's initial positive and monotone sequences.
 */
// fallow-ignore-next-line complexity -- posterior's ess_basic, kept step for step
export const essBasic = (chains: Chains): number => {
  const firstCount = chains.length;
  const secondCount = chains[0]?.length ?? 0;
  if (secondCount < 3 || degenerate(chains)) return Number.NaN;
  const means = chains.map(mean);
  const acov = (count: number) =>
    chains.reduce(
      (result, chain, index) => result + autocovariance(chain, means[index]!, count),
      0,
    ) / firstCount;
  const meanVar = (acov(0) * secondCount) / (secondCount - 1);
  let varPlus = (meanVar * (secondCount - 1)) / secondCount;
  if (firstCount > 1) varPlus += sampleVariance(means);
  const rho = new Float64Array(secondCount);
  let point = 0;
  let even = 1;
  rho[0] = even;
  let odd = 1 - (meanVar - acov(1)) / varPlus;
  rho[1] = odd;
  while (point < secondCount - 5 && !Number.isNaN(even + odd) && even + odd > 0) {
    point += 2;
    even = 1 - (meanVar - acov(point)) / varPlus;
    odd = 1 - (meanVar - acov(point + 1)) / varPlus;
    if (even + odd >= 0) {
      rho[point] = even;
      rho[point + 1] = odd;
    }
  }
  const maxT = point;
  if (even > 0) rho[maxT] = even;
  for (point = 2; point <= maxT - 2; point += 2) {
    if (rho[point]! + rho[point + 1]! > rho[point - 2]! + rho[point - 1]!) {
      rho[point] = (rho[point - 2]! + rho[point - 1]!) / 2;
      rho[point + 1] = rho[point]!;
    }
  }
  const total = firstCount * secondCount;
  let tau = -1 + rho[maxT]!;
  for (let inner = 0; inner < maxT; inner++) tau += 2 * rho[inner]!;
  return total / Math.max(tau, 1 / Math.log10(total));
};

/** Type 7 quantile of all draws together, already `sorted`. */
export const pooledQuantile = (sorted: Float64Array, probability: number): number => {
  const product = (sorted.length - 1) * probability;
  const lo = Math.floor(product);
  const value = sorted[lo]!;
  return value + (product - lo) * ((sorted[Math.min(lo + 1, sorted.length - 1)] ?? value) - value);
};

/** Indicators of `x ≤ q`, chain by chain. */
export const indicator = (chains: Chains, position: number): Chains =>
  chains.map((chain) => Float64Array.from(chain, (index) => (index <= position ? 1 : 0)));

/** The shortest interval holding `level` of the sorted draws (as ArviZ's `hdi`); `NaN` with a `NaN`. */
export const hdi = (sorted: Float64Array, level: number): readonly [number, number] => {
  const count = sorted.length;
  if (Number.isNaN(sorted[count - 1]!)) return [Number.NaN, Number.NaN];
  const width = Math.floor(level * count);
  let best = 0;
  let bestWidth = Infinity;
  for (let row = 0; row + width < count; row++) {
    const difference = sorted[row + width]! - sorted[row]!;
    if (difference < bestWidth) {
      bestWidth = difference;
      best = row;
    }
  }
  return [sorted[best]!, sorted[Math.min(best + width, count - 1)]!];
};
