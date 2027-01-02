import * as Search from "../search.ts";
import * as Special from "../special.ts";
import { require, type Univariate, univariate } from "./model.ts";
import { normals } from "./normal.ts";

/**
 * `distribution` conditioned on `lower ≤ X ≤ upper`. Draws by inversion,
 * from whichever tail holds the interval, so a truncation far into a tail
 * stays accurate. Its mean and variance are computed when it is built: by
 * the normal's closed form, by summing the mass function for a discrete
 * distribution, and by tanh–sinh quadrature of the quantile otherwise.
 *
 * Throws a `ParameterError` unless `lower < upper` (or `≤` for a discrete
 * distribution) and the interval has positive probability.
 *
 * @example
 * ```ts
 * import * as Distribution from "@thomasfosterau/effect-statistics/Distribution"
 *
 * // A swing that cannot exceed ±20 points.
 * const swing = Distribution.truncated(Distribution.normal(0, 8), -20, 20)
 * swing.cdf(20) // 1
 * ```
 *
 * @category combinators
 * @since 0.2.0
 */
export const truncated = (distribution: Univariate, lower: number, upper: number): Univariate => {
  const tag = `Truncated${distribution._tag}`;
  const currentDistribution = distribution;
  const lo = Math.max(
    currentDistribution.discrete ? Math.ceil(lower) : lower,
    currentDistribution.support[0],
  );
  const hi = Math.min(
    currentDistribution.discrete ? Math.floor(upper) : upper,
    currentDistribution.support[1],
  );
  require(currentDistribution.discrete
    ? lo <= hi
    : lo < hi, tag, `needs lower < upper within the support, got [${lower}, ${upper}]`);
  // Below `lo`: P(X < lo), and P(X > hi) above.
  const cdfBelow = currentDistribution.discrete
    ? currentDistribution.cdf(lo - 1)
    : currentDistribution.cdf(lo);
  const survivalBelow = currentDistribution.discrete
    ? currentDistribution.survival(lo - 1)
    : currentDistribution.survival(lo);
  const cdfAbove = currentDistribution.cdf(hi);
  const survivalAbove = currentDistribution.survival(hi);
  // Work from the upper tail when the interval lies above the median.
  const upperTail = cdfBelow > 0.5;
  const mass = upperTail ? survivalBelow - survivalAbove : cdfAbove - cdfBelow;
  require(mass > 0, tag, `the interval [${lower}, ${upper}] has zero probability`);
  const logMass = Math.log(mass);
  const clamp = (value: number) => Math.min(hi, Math.max(lo, value));
  const quantileAt = (value: number, oneMinusU: number) =>
    clamp(
      upperTail
        ? currentDistribution.inverseSurvival(survivalAbove + oneMinusU * mass)
        : currentDistribution.quantile(cdfBelow + value * mass),
    );
  const cdf = (value: number) =>
    upperTail
      ? (survivalBelow - currentDistribution.survival(value)) / mass
      : (currentDistribution.cdf(value) - cdfBelow) / mass;
  const survival = (value: number) =>
    upperTail
      ? (currentDistribution.survival(value) - survivalAbove) / mass
      : (cdfAbove - currentDistribution.cdf(value)) / mass;
  const moments = truncatedMoments(currentDistribution, lo, hi, quantileAt, logMass);
  return univariate({
    tag,
    discrete: currentDistribution.discrete,
    support: [lo, hi],
    mean: moments.mean,
    variance: moments.variance,
    sample: (source) => {
      const drawn = source.nextDouble();
      return quantileAt(drawn, 1 - drawn);
    },
    logDensity: (value) => currentDistribution.logDensity(value) - logMass,
    cdf,
    survival,
    quantile: (probability) => quantileAt(probability, 1 - probability),
    inverseSurvival: (quantile) => quantileAt(1 - quantile, quantile),
  });
};

interface Moments {
  readonly mean: number;
  readonly variance: number;
}

/** The standard normal density, zero at the infinities. */
const phi = (value: number): number =>
  Number.isFinite(value) ? Math.exp(-0.5 * value * value - Special.LN_SQRT_2PI) : 0;

/** `z φ(z)`, zero at the infinities. */
const zPhi = (value: number): number => (Number.isFinite(value) ? value * phi(value) : 0);

const truncatedMoments = (
  data: Univariate,
  lo: number,
  hi: number,
  quantileAt: (u: number, oneMinusU: number) => number,
  logMass: number,
): Moments => {
  if (normals.has(data)) {
    const sd = Math.sqrt(data.variance);
    if (sd === 0) return { mean: data.mean, variance: 0 };
    const lower = (lo - data.mean) / sd;
    const upper = (hi - data.mean) / sd;
    const zScore = Math.exp(logMass);
    const shift = (phi(lower) - phi(upper)) / zScore;
    return {
      mean: data.mean + sd * shift,
      variance: data.variance * (1 + (zPhi(lower) - zPhi(upper)) / zScore - shift * shift),
    };
  }
  if (data.discrete) {
    // Sum over the central range holding all but about 1e-15 of the mass.
    const from = quantileAt(1e-16, 1 - 1e-16);
    const to = quantileAt(1 - 1e-16, 1e-16);
    const weight = (component: number) => Math.exp(data.logDensity(component) - logMass);
    const mean = Search.sumOver(from, to, (component) => component * weight(component));
    const second = Search.sumOver(
      from,
      to,
      (component) => (component - mean) * (component - mean) * weight(component),
    );
    return { mean, variance: second };
  }
  const mean = Search.tanhSinh(quantileAt);
  const variance = Search.tanhSinh((left, right) => {
    const difference = quantileAt(left, right) - mean;
    return difference * difference;
  });
  return { mean, variance };
};
