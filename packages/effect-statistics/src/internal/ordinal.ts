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
  logit: { cdf: Special.expit, density: (x) => Special.expit(x) * Special.expit(-x) },
  probit: { cdf: Special.normalCdf, density: (x) => Math.exp(-0.5 * x * x - Special.LN_SQRT_2PI) },
  cloglog: { cdf: (x) => -Math.expm1(-Math.exp(x)), density: (x) => Math.exp(x - Math.exp(x)) },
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
export const logLikelihood = (d: Data, theta: Float64Array, gradient: Float64Array): number => {
  const { x, n, p, k, link } = d;
  gradient.fill(0);
  let total = 0;
  for (let i = 0; i < n; i++) {
    const w = d.weights[i]!;
    if (w === 0) continue;
    let eta = 0;
    for (let a = 0; a < p; a++) eta += x[i * p + a]! * theta[a]!;
    const c = d.y[i]!;
    const upper = c < k - 1 ? theta[p + c]! - eta : Number.POSITIVE_INFINITY;
    const lower = c > 0 ? theta[p + c - 1]! - eta : Number.NEGATIVE_INFINITY;
    const fu = c < k - 1 ? link.cdf(upper) : 1;
    const fl = c > 0 ? link.cdf(lower) : 0;
    const prob = Math.max(fu - fl, 1e-300);
    total += w * Math.log(prob);
    const du = c < k - 1 ? link.density(upper) : 0;
    const dl = c > 0 ? link.density(lower) : 0;
    for (let a = 0; a < p; a++) gradient[a] = gradient[a]! - (w * (du - dl) * x[i * p + a]!) / prob;
    if (c < k - 1) gradient[p + c] = gradient[p + c]! + (w * du) / prob;
    if (c > 0) gradient[p + c - 1] = gradient[p + c - 1]! - (w * dl) / prob;
  }
  return total;
};
