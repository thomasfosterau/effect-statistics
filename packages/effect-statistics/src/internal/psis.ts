/** Pareto-smoothed importance sampling, as the `loo` R package (version 2.6) computes it. */
import * as Special from "./special.ts";

/** Zhang and Stephens's generalized Pareto fit to sorted exceedances, with `loo`'s weakly informative prior on k. */
const gpdFit = (x: Float64Array) => {
  const n = x.length;
  const m = 30 + Math.floor(Math.sqrt(n));
  const xstar = x[Math.floor(n / 4 + 0.5) - 1]!;
  const theta = new Float64Array(m);
  const profile = new Float64Array(m);
  for (let j = 0; j < m; j++) {
    theta[j] = 1 / x[n - 1]! + (1 - Math.sqrt(m / (j + 0.5))) / 3 / xstar;
    const a = -theta[j]!;
    let k = 0;
    for (let i = 0; i < n; i++) k += Math.log1p(a * x[i]!);
    k /= n;
    profile[j] = n * (Math.log(a / k) - k - 1);
  }
  const total = Special.logSumExp(profile);
  let thetaHat = 0;
  for (let j = 0; j < m; j++) thetaHat += theta[j]! * Math.exp(profile[j]! - total);
  let k = 0;
  for (let i = 0; i < n; i++) k += Math.log1p(-thetaHat * x[i]!);
  k /= n;
  const sigma = -k / thetaHat;
  const adjusted = (k * n) / (n + 10) + (10 * 0.5) / (n + 10);
  return { k: Number.isNaN(adjusted) ? Number.POSITIVE_INFINITY : adjusted, sigma };
};

/** Replaces the `tail` largest of `lw` with generalized Pareto quantiles, in place, and returns the fit's k. */
const smoothTail = (lw: Float64Array, tail: number): number => {
  const s = lw.length;
  const order = Array.from({ length: s }, (_, i) => i).sort((a, b) => lw[a]! - lw[b]!);
  const tailValues = Float64Array.from({ length: tail }, (_, j) => lw[order[s - tail + j]!]!);
  if (Math.abs(tailValues[tail - 1]! - tailValues[0]!) < 2.220446049250313e-16 / 100) {
    return Number.POSITIVE_INFINITY;
  }
  const cutoff = Math.exp(lw[order[s - tail - 1]!]!);
  const fit = gpdFit(tailValues.map((v) => Math.exp(v) - cutoff));
  if (!Number.isFinite(fit.k) || !(fit.sigma > 0)) return fit.k;
  for (let j = 0; j < tail; j++) {
    const q = (fit.sigma * Math.expm1(-fit.k * Math.log1p(-(j + 0.5) / tail))) / fit.k;
    lw[order[s - tail + j]!] = Math.log(q + cutoff);
  }
  return fit.k;
};

export interface Smoothed {
  /** Normalised log weights. */
  readonly logWeights: Float64Array;
  readonly k: number;
}

/** PSIS log weights for `logRatios`, normalised to sum to one, and the tail's Pareto k. */
export const psis = (logRatios: ArrayLike<number>, relativeEfficiency: number): Smoothed => {
  const s = logRatios.length;
  let max = Number.NEGATIVE_INFINITY;
  for (let i = 0; i < s; i++) max = Math.max(max, logRatios[i]!);
  const lw = Float64Array.from(logRatios, (r) => r - max);
  const tail = Math.ceil(Math.min(0.2 * s, 3 * Math.sqrt(s / relativeEfficiency)));
  const k = tail >= 5 ? smoothTail(lw, tail) : Number.POSITIVE_INFINITY;
  for (let i = 0; i < s; i++) if (lw[i]! > 0) lw[i] = 0;
  const total = Special.logSumExp(lw);
  for (let i = 0; i < s; i++) lw[i] = lw[i]! - total;
  return { logWeights: lw, k };
};

/** log Σ exp(a + b), elementwise sums. */
export const logSumExpSum = (a: ArrayLike<number>, b: ArrayLike<number>): number =>
  Special.logSumExp(Float64Array.from(a, (v, i) => v + b[i]!));
