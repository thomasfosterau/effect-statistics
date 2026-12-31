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
const ratioUp = (data: Hypergeometric, count: number): number =>
  ((data.successes - count) * (data.draws - count)) /
  ((count + 1) * (data.population - data.successes - data.draws + count + 1));

/** Inversion, walking from the mode: `O(sd)` steps per draw. */
export const hypergeometric = (uniform: Uniform, data: Hypergeometric): number => {
  const drawn = uniform.nextDouble();
  let mode = data.mode;
  let mass = data.massAtMode;
  let cdf = data.cdfAtMode;
  if (drawn <= cdf) {
    // Step down while v is at or below the CDF one step lower.
    while (mode > data.lo && drawn <= cdf - mass) {
      cdf -= mass;
      mass /= ratioUp(data, mode - 1);
      mode -= 1;
    }
    return mode;
  }
  while (mode < data.hi && drawn > cdf) {
    mass *= ratioUp(data, mode);
    mode += 1;
    cdf += mass;
  }
  return mode;
};

/** Counts in each category of `count` trials, by a chain of conditional binomials. */
export const multinomial = (
  uniform: Uniform,
  count: number,
  probabilities: ArrayLike<number>,
  out: Writable,
): void => {
  let remaining = count;
  let mass = 1;
  const last = probabilities.length - 1;
  for (let row = 0; row < last; row++) {
    const probability = probabilities[row]!;
    const share = mass > 0 ? Math.min(1, probability / mass) : 1;
    const position = remaining > 0 && probability > 0 ? binomial(uniform, remaining, share) : 0;
    out[row] = position;
    remaining -= position;
    mass -= probability;
  }
  out[last] = remaining;
};
