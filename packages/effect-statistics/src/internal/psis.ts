/** Pareto-smoothed importance sampling, as the `loo` R package (version 2.6) computes it. */
import * as Special from "./special.ts";

/** Zhang and Stephens's generalized Pareto fit to sorted exceedances, with `loo`'s weakly informative prior on k. */
const gpdFit = (design: Float64Array) => {
  const firstCount = design.length;
  const sum = 30 + Math.floor(Math.sqrt(firstCount));
  const xstar = design[Math.floor(firstCount / 4 + 0.5) - 1]!;
  const theta = new Float64Array(sum);
  const profile = new Float64Array(sum);
  for (let column = 0; column < sum; column++) {
    theta[column] = 1 / design[firstCount - 1]! + (1 - Math.sqrt(sum / (column + 0.5))) / 3 / xstar;
    const amount = -theta[column]!;
    let count = 0;
    for (let row = 0; row < firstCount; row++) count += Math.log1p(amount * design[row]!);
    count /= firstCount;
    profile[column] = firstCount * (Math.log(amount / count) - count - 1);
  }
  const total = Special.logSumExp(profile);
  let thetaHat = 0;
  for (let column = 0; column < sum; column++)
    thetaHat += theta[column]! * Math.exp(profile[column]! - total);
  let secondCount = 0;
  for (let row = 0; row < firstCount; row++) secondCount += Math.log1p(-thetaHat * design[row]!);
  secondCount /= firstCount;
  const sigma = -secondCount / thetaHat;
  const adjusted = (secondCount * firstCount) / (firstCount + 10) + (10 * 0.5) / (firstCount + 10);
  return { k: Number.isNaN(adjusted) ? Number.POSITIVE_INFINITY : adjusted, sigma };
};

/** Replaces the `tail` largest of `lw` with generalized Pareto quantiles, in place, and returns the fit's k. */
const smoothTail = (lw: Float64Array, tail: number): number => {
  const length = lw.length;
  const order = Array.from({ length }, (_, row) => row).sort(
    (left, right) => lw[left]! - lw[right]!,
  );
  const tailValues = Float64Array.from(
    { length: tail },
    (_, innerIndex) => lw[order[length - tail + innerIndex]!]!,
  );
  if (Math.abs(tailValues[tail - 1]! - tailValues[0]!) < 2.220446049250313e-16 / 100) {
    return Number.POSITIVE_INFINITY;
  }
  const cutoff = Math.exp(lw[order[length - tail - 1]!]!);
  const fit = gpdFit(tailValues.map((tailValue) => Math.exp(tailValue) - cutoff));
  if (!Number.isFinite(fit.k) || !(fit.sigma > 0)) return fit.k;
  for (let column = 0; column < tail; column++) {
    const quotient = (fit.sigma * Math.expm1(-fit.k * Math.log1p(-(column + 0.5) / tail))) / fit.k;
    lw[order[length - tail + column]!] = Math.log(quotient + cutoff);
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
  const length = logRatios.length;
  let max = Number.NEGATIVE_INFINITY;
  for (let row = 0; row < length; row++) max = Math.max(max, logRatios[row]!);
  const lw = Float64Array.from(logRatios, (index) => index - max);
  const tail = Math.ceil(Math.min(0.2 * length, 3 * Math.sqrt(length / relativeEfficiency)));
  const positiveinfinity = tail >= 5 ? smoothTail(lw, tail) : Number.POSITIVE_INFINITY;
  for (let row = 0; row < length; row++) if (lw[row]! > 0) lw[row] = 0;
  const total = Special.logSumExp(lw);
  for (let row = 0; row < length; row++) lw[row] = lw[row]! - total;
  return { logWeights: lw, k: positiveinfinity };
};

/** log Σ exp(a + b), elementwise sums. */
export const logSumExpSum = (left: ArrayLike<number>, right: ArrayLike<number>): number =>
  Special.logSumExp(Float64Array.from(left, (index, row) => index + right[row]!));
