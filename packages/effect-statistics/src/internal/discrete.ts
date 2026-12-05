/**
 * Discrete samplers that walk a mass function outward from its mode.
 *
 * @internal
 */
import type { Uniform, Writable } from "./sampling.ts";
import { binomial } from "./sampling.ts";

/** A hypergeometric distribution's support and the mass and CDF at its mode. */
export interface Hypergeometric {
  readonly population: number;
  readonly successes: number;
  readonly draws: number;
  readonly lo: number;
  readonly hi: number;
  readonly mode: number;
  readonly massAtMode: number;
  readonly cdfAtMode: number;
}

/** `P(k + 1) / P(k)`. */
const ratioUp = (d: Hypergeometric, k: number): number =>
  ((d.successes - k) * (d.draws - k)) / ((k + 1) * (d.population - d.successes - d.draws + k + 1));

/** Inversion, walking from the mode: `O(sd)` steps per draw. */
export const hypergeometric = (u: Uniform, d: Hypergeometric): number => {
  const v = u.nextDouble();
  let k = d.mode;
  let mass = d.massAtMode;
  let cdf = d.cdfAtMode;
  if (v <= cdf) {
    // Step down while v is at or below the CDF one step lower.
    while (k > d.lo && v <= cdf - mass) {
      cdf -= mass;
      mass /= ratioUp(d, k - 1);
      k -= 1;
    }
    return k;
  }
  while (k < d.hi && v > cdf) {
    mass *= ratioUp(d, k);
    k += 1;
    cdf += mass;
  }
  return k;
};

/** Counts in each category of `n` trials, by a chain of conditional binomials. */
export const multinomial = (
  u: Uniform,
  n: number,
  probabilities: ArrayLike<number>,
  out: Writable,
): void => {
  let remaining = n;
  let mass = 1;
  const last = probabilities.length - 1;
  for (let i = 0; i < last; i++) {
    const p = probabilities[i]!;
    const share = mass > 0 ? Math.min(1, p / mass) : 1;
    const k = remaining > 0 && p > 0 ? binomial(u, remaining, share) : 0;
    out[i] = k;
    remaining -= k;
    mass -= p;
  }
  out[last] = remaining;
};
