/**
 * Probability distributions: sampling, log densities, CDFs and quantiles.
 * Continuous families (normal, lognormal, Student-t, gamma, exponential, beta,
 * uniform, Pareto), discrete ones (binomial, Poisson, negative binomial,
 * hypergeometric, categorical), multivariate ones (Dirichlet, multinomial,
 * Dirichlet-multinomial), and truncation and mixtures of any univariate
 * family. A distribution is a value; drawing takes any source of uniform
 * doubles, such as an effect-ext `Random` generator, synchronously or in bulk
 * into a typed array, or runs as an `Effect` drawing from Effect's `Random`
 * service.
 *
 * @example
 * ```ts
 * import { Effect, Random } from "effect"
 * import { philox } from "@thomasfosterau/effect-ext/Random"
 * import * as Distribution from "@thomasfosterau/effect-statistics/Distribution"
 *
 * const height = Distribution.normal(170, 10)
 * height.cdf(180) // 0.841…
 * height.quantile(0.975) // 189.6…
 *
 * // Any `{ nextDouble(): number }` is a source, such as effect-ext's seeded generators.
 * const source = philox(1)
 * height.sample(source)
 * height.fill(source, new Float64Array(1000))
 *
 * // Or as an Effect, from Effect's seeded Random service.
 * Effect.runSync(Distribution.sample(height).pipe(Random.withSeed("census")))
 * ```
 *
 * @since 0.1.0
 */
import * as Effect from "effect/Effect";
import * as Random from "effect/Random";
import {
  type Distribution,
  ParameterError,
  type Source,
  type Univariate,
} from "./internal/distribution/model.ts";

export type {
  Source,
  WritableArray,
  Distribution,
  Univariate,
  Multivariate,
  Dirichlet,
} from "./internal/distribution/model.ts";
export { ParameterError } from "./internal/distribution/model.ts";
export { normal, lognormal } from "./internal/distribution/normal.ts";
export { uniform, triangular } from "./internal/distribution/bounded.ts";
export {
  exponential,
  gamma,
  chiSquared,
  chi,
  inverseGamma,
} from "./internal/distribution/gamma.ts";
export { beta, betaPrime, f } from "./internal/distribution/beta.ts";
export { studentT } from "./internal/distribution/studentT.ts";
export {
  pareto,
  weibull,
  gumbel,
  generalisedExtremeValue,
  generalisedPareto,
} from "./internal/distribution/extremeValue.ts";
export {
  binomial,
  poisson,
  negativeBinomial,
  hypergeometric,
  geometric,
  betaBinomial,
  categorical,
} from "./internal/distribution/discrete.ts";
export { logistic, cauchy, laplace } from "./internal/distribution/locationScale.ts";
export { vonMises } from "./internal/distribution/vonMises.ts";
export { skewNormal } from "./internal/distribution/skewNormal.ts";
export { zeroInflated, hurdle } from "./internal/distribution/inflated.ts";
export { truncated } from "./internal/distribution/truncated.ts";
export { mixture } from "./internal/distribution/mixture.ts";
export { affine, exp } from "./internal/distribution/transformed.ts";
export { product } from "./internal/distribution/product.ts";
export { dirichlet, multinomial, dirichletMultinomial } from "./internal/distribution/simplex.ts";
export { multivariateNormal, multivariateT } from "./internal/distribution/elliptical.ts";
export type { MatrixVariate } from "./internal/distribution/matrix.ts";
export { wishart, inverseWishart, lkj, matrixNormal } from "./internal/distribution/matrix.ts";

/**
 * A `Source` drawing from Effect's `Random` service.
 *
 * @example
 * ```ts
 * import { Effect, Random } from "effect"
 * import * as Distribution from "@thomasfosterau/effect-statistics/Distribution"
 *
 * const program = Effect.map(Effect.service(Random.Random), (random) =>
 *   Distribution.poisson(3).fill(Distribution.fromRandom(random), new Int32Array(10)),
 * )
 * Effect.runSync(program.pipe(Random.withSeed(1)))
 * ```
 *
 * @category interop
 * @since 0.1.0
 */
export const fromRandom = (random: Random.Random): Source => ({
  nextDouble: () => random.nextDoubleUnsafe(),
});

const withSource = <A>(transform: (source: Source) => A): Effect.Effect<A> =>
  Effect.map(Effect.service(Random.Random), (random) => transform(fromRandom(random)));

/**
 * One draw, as an `Effect` drawing from Effect's `Random` service: seed it
 * with `Random.withSeed`, or effect-ext's `Random.withGenerator`.
 *
 * @example
 * ```ts
 * import { Effect, Random } from "effect"
 * import * as Distribution from "@thomasfosterau/effect-statistics/Distribution"
 *
 * const shock = Distribution.sample(Distribution.normal(0, 0.02))
 * Effect.runSync(shock.pipe(Random.withSeed("2026")))
 * ```
 *
 * @category effects
 * @since 0.1.0
 */
export const sample = <A>(distribution: Distribution<A>): Effect.Effect<A> =>
  withSource(distribution.sample);

/**
 * `count` independent draws into a new `Float64Array`, as an `Effect` drawing
 * from Effect's `Random` service.
 *
 * Dies with a `ParameterError` unless `count` is a non-negative safe integer.
 *
 * @example
 * ```ts
 * import { Effect, Random } from "effect"
 * import * as Distribution from "@thomasfosterau/effect-statistics/Distribution"
 *
 * const turnout = Distribution.samples(Distribution.beta(30, 12), 151)
 * Effect.runSync(turnout.pipe(Random.withSeed(7)))
 * ```
 *
 * @category effects
 * @since 0.1.0
 */
export const samples = (distribution: Univariate, count: number): Effect.Effect<Float64Array> =>
  Number.isSafeInteger(count) && count >= 0
    ? withSource((source) => distribution.fill(source, new Float64Array(count)))
    : Effect.die(
        new ParameterError({
          distribution: distribution._tag,
          reason: `sample count must be a non-negative safe integer, got ${count}`,
        }),
      );
