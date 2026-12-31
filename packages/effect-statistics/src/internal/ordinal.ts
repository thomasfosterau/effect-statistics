/**
 * The proportional-odds (cumulative link) log-likelihood, as MASS's `polr`:
 * `P(Y ≤ k) = F(ζ_k − xβ)`, with its gradient in `(β, ζ)`.
 *
 * @internal
 */

import * as Special from "./special.ts";

export interface Link {
  readonly cdf: (x: number) => number;
  readonly density: (x: number) => number;
}

export const links = {
  logit: { cdf: Special.expit, density: (value) => Special.expit(value) * Special.expit(-value) },
  probit: {
    cdf: Special.normalCdf,
    density: (value) => Math.exp(-0.5 * value * value - Special.LN_SQRT_2PI),
  },
  cloglog: {
    cdf: (value) => -Math.expm1(-Math.exp(value)),
    density: (value) => Math.exp(value - Math.exp(value)),
  },
} satisfies Record<string, Link>;

export interface Data {
  /** Row-major `n × p`. */
  readonly x: Float64Array;
  readonly n: number;
  readonly p: number;
  /** Categories from 0 to `k − 1`. */
  readonly y: Int32Array;
  readonly k: number;
  readonly weights: Float64Array;
  readonly link: Link;
}

/** The log-likelihood at `(β, ζ)` (`p + k − 1` entries), writing its gradient into `gradient`. */
// fallow-ignore-next-line complexity -- one pass per row over the categories, the likelihood and gradient together
export const logLikelihood = (data: Data, theta: Float64Array, gradient: Float64Array): number => {
  const { x: design, n: firstCount, p: parameters, k: secondCount, link } = data;
  gradient.fill(0);
  let total = 0;
  for (let row = 0; row < firstCount; row++) {
    const weight = data.weights[row]!;
    if (weight === 0) continue;
    let eta = 0;
    for (let index = 0; index < parameters; index++)
      eta += design[row * parameters + index]! * theta[index]!;
    const code = data.y[row]!;
    const upper =
      code < secondCount - 1 ? theta[parameters + code]! - eta : Number.POSITIVE_INFINITY;
    const lower = code > 0 ? theta[parameters + code - 1]! - eta : Number.NEGATIVE_INFINITY;
    const fu = code < secondCount - 1 ? link.cdf(upper) : 1;
    const fl = code > 0 ? link.cdf(lower) : 0;
    const prob = Math.max(fu - fl, 1e-300);
    total += weight * Math.log(prob);
    const du = code < secondCount - 1 ? link.density(upper) : 0;
    const dl = code > 0 ? link.density(lower) : 0;
    for (let index = 0; index < parameters; index++)
      gradient[index] =
        gradient[index]! - (weight * (du - dl) * design[row * parameters + index]!) / prob;
    if (code < secondCount - 1)
      gradient[parameters + code] = gradient[parameters + code]! + (weight * du) / prob;
    if (code > 0)
      gradient[parameters + code - 1] = gradient[parameters + code - 1]! - (weight * dl) / prob;
  }
  return total;
};
