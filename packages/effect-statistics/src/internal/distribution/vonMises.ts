import * as Families from "../families.ts";
import * as Special from "../special.ts";
import { require, type Univariate, univariate } from "./model.ts";

/**
 * The von Mises distribution on the circle, with mean direction `μ` and
 * concentration `κ`, as a distribution on `[μ − π, μ + π]`: density
 * `e^{κ cos(x − μ)} / 2π I₀(κ)`. Uniform at `κ = 0`. Its variance and
 * kurtosis are those of the angle on that interval, not circular ones. The
 * CDF is SciPy's (Hill's series, a normal approximation from `κ = 50`); the
 * sampler is Best and Fisher's.
 *
 * Throws a `ParameterError` unless `mean` is finite and `concentration`
 * finite and non-negative.
 *
 * @example
 * ```ts
 * import * as Distribution from "@thomasfosterau/effect-statistics/Distribution"
 *
 * // Wind direction, in radians from north.
 * Distribution.vonMises(Math.PI / 4, 2).density(Math.PI / 4)
 * ```
 *
 * @category constructors
 * @since 0.3.0
 */
export const vonMises = (mean: number, concentration: number): Univariate => {
  require(Number.isFinite(mean), "VonMises", `mean must be finite, got ${mean}`);
  require(Number.isFinite(concentration) &&
    concentration >= 0, "VonMises", `concentration must be finite and >= 0, got ${concentration}`);
  const currentConcentration = concentration;
  const i0e = Special.besselI0e(currentConcentration);
  const logNormaliser = Math.log(2 * Math.PI * i0e);
  const m2 = Families.vonMisesMoment(currentConcentration, 2);
  return univariate({
    tag: "VonMises",
    discrete: false,
    support: [mean - Math.PI, mean + Math.PI],
    mean,
    variance: m2,
    median: mean,
    mode: currentConcentration > 0 ? mean : Number.NaN,
    skewness: 0,
    kurtosis: Families.vonMisesMoment(currentConcentration, 4) / (m2 * m2) - 3,
    entropy:
      currentConcentration * (1 - Special.besselI1e(currentConcentration) / i0e) + logNormaliser,
    sample: (source) => mean + Families.vonMises(source, currentConcentration),
    logDensity: (value) => currentConcentration * (Math.cos(value - mean) - 1) - logNormaliser,
    cdf: (value) => Families.vonMisesCdf(currentConcentration, value - mean),
    survival: (value) => Families.vonMisesCdf(currentConcentration, mean - value),
  });
};
