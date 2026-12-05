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
  const n = chains[0]?.length ?? 0;
  if (n < 2) return chains;
  const half = Math.floor(n / 2);
  return chains.flatMap((c) => [c.subarray(0, half), c.subarray(n - half)]);
};

const mean = (x: Float64Array): number => {
  let s = 0;
  for (let i = 0; i < x.length; i++) s += x[i]!;
  return s / x.length;
};

const sampleVariance = (x: ArrayLike<number>): number => {
  const n = x.length;
  let m = 0;
  for (let i = 0; i < n; i++) m += x[i]!;
  m /= n;
  let s = 0;
  for (let i = 0; i < n; i++) s += (x[i]! - m) ** 2;
  return s / (n - 1);
};

/** Ranks of all draws together (ties averaged), mapped to normal scores by Blom's offsets. */
export const rankNormalise = (chains: Chains): Chains => {
  const all = Float64Array.from(chains.flatMap((c) => Array.from(c)));
  const total = all.length;
  const order = Array.from({ length: total }, (_, i) => i).sort((a, b) => all[a]! - all[b]!);
  const ranks = new Float64Array(total);
  for (let i = 0; i < total;) {
    let j = i;
    while (j + 1 < total && all[order[j + 1]!] === all[order[i]!]) j++;
    const r = (i + j) / 2 + 1;
    for (let k = i; k <= j; k++) ranks[order[k]!] = r;
    i = j + 1;
  }
  const z = Float64Array.from(ranks, (r) => Special.normalQuantile((r - 0.375) / (total + 0.25)));
  const n = chains[0]?.length ?? 0;
  return chains.map((_, c) => z.subarray(c * n, (c + 1) * n));
};

/** `|x − median|` over all draws together. */
export const fold = (chains: Chains): Chains => {
  const all = Float64Array.from(chains.flatMap((c) => Array.from(c))).sort();
  const m = all.length;
  const median = m % 2 ? all[(m - 1) / 2]! : (all[m / 2 - 1]! + all[m / 2]!) / 2;
  return chains.map((c) => Float64Array.from(c, (x) => Math.abs(x - median)));
};

/** Whether every draw is the same, or any is not finite. */
const degenerate = (chains: Chains): boolean => {
  const first = chains[0]?.[0] ?? 0;
  let constant = true;
  for (const c of chains) {
    for (let i = 0; i < c.length; i++) {
      if (!Number.isFinite(c[i]!)) return true;
      if (c[i] !== first) constant = false;
    }
  }
  return constant;
};

/** `√((B/W + n − 1)/n)`, the potential scale reduction for chains as given. */
export const rhatBasic = (chains: Chains): number => {
  const n = chains[0]?.length ?? 0;
  if (n < 3 || degenerate(chains)) return Number.NaN;
  const means = chains.map(mean);
  const within = chains.reduce((s, c) => s + sampleVariance(c), 0) / chains.length;
  const between = n * sampleVariance(means);
  return Math.sqrt((between / within + n - 1) / n);
};

/** The biased autocovariance at lag `k`. */
const autocovariance = (x: Float64Array, m: number, k: number): number => {
  const n = x.length;
  let s = 0;
  for (let i = 0; i + k < n; i++) s += (x[i]! - m) * (x[i + k]! - m);
  return s / n;
};

/**
 * The effective sample size of chains as given, from autocorrelations
 * truncated by Geyer's initial positive and monotone sequences.
 */
// fallow-ignore-next-line complexity -- posterior's ess_basic, kept step for step
export const essBasic = (chains: Chains): number => {
  const m = chains.length;
  const n = chains[0]?.length ?? 0;
  if (n < 3 || degenerate(chains)) return Number.NaN;
  const means = chains.map(mean);
  const acov = (k: number) =>
    chains.reduce((s, c, j) => s + autocovariance(c, means[j]!, k), 0) / m;
  const meanVar = (acov(0) * n) / (n - 1);
  let varPlus = (meanVar * (n - 1)) / n;
  if (m > 1) varPlus += sampleVariance(means);
  const rho = new Float64Array(n);
  let t = 0;
  let even = 1;
  rho[0] = even;
  let odd = 1 - (meanVar - acov(1)) / varPlus;
  rho[1] = odd;
  while (t < n - 5 && !Number.isNaN(even + odd) && even + odd > 0) {
    t += 2;
    even = 1 - (meanVar - acov(t)) / varPlus;
    odd = 1 - (meanVar - acov(t + 1)) / varPlus;
    if (even + odd >= 0) {
      rho[t] = even;
      rho[t + 1] = odd;
    }
  }
  const maxT = t;
  if (even > 0) rho[maxT] = even;
  for (t = 2; t <= maxT - 2; t += 2) {
    if (rho[t]! + rho[t + 1]! > rho[t - 2]! + rho[t - 1]!) {
      rho[t] = (rho[t - 2]! + rho[t - 1]!) / 2;
      rho[t + 1] = rho[t]!;
    }
  }
  const total = m * n;
  let tau = -1 + rho[maxT]!;
  for (let k = 0; k < maxT; k++) tau += 2 * rho[k]!;
  return total / Math.max(tau, 1 / Math.log10(total));
};

/** Type 7 quantile of all draws together. */
export const pooledQuantile = (chains: Chains, p: number): number => {
  const all = Float64Array.from(chains.flatMap((c) => Array.from(c))).sort();
  const h = (all.length - 1) * p;
  const lo = Math.floor(h);
  return all[lo]! + (h - lo) * ((all[Math.min(lo + 1, all.length - 1)] ?? all[lo]!) - all[lo]!);
};

/** Indicators of `x ≤ q`, chain by chain. */
export const indicator = (chains: Chains, q: number): Chains =>
  chains.map((c) => Float64Array.from(c, (x) => (x <= q ? 1 : 0)));

/** The shortest interval holding `level` of the sorted draws (as ArviZ's `hdi`). */
export const hdi = (sorted: Float64Array, level: number): readonly [number, number] => {
  const n = sorted.length;
  const width = Math.floor(level * n);
  let best = 0;
  let bestWidth = Infinity;
  for (let i = 0; i + width < n; i++) {
    const w = sorted[i + width]! - sorted[i]!;
    if (w < bestWidth) {
      bestWidth = w;
      best = i;
    }
  }
  return [sorted[best]!, sorted[Math.min(best + width, n - 1)]!];
};
