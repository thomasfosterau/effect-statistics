/**
 * Variational inference: normal approximations to a posterior, fitted in a
 * fraction of an MCMC run's time. ADVI maximises the evidence lower bound
 * by stochastic gradients; Pathfinder reads approximations off an L-BFGS
 * path. Both work on unconstrained coordinates and take a log density with
 * its gradient, as `Autodiff.objective` builds one.
 *
 * @since 0.3.0
 */
import * as Array from "effect/Array";
import * as Option from "effect/Option";
import * as Schema from "effect/Schema";
import type { Source } from "./Distribution.ts";
import * as Draws from "./Draws.ts";
import * as Kernel from "./internal/variational.ts";
import * as Linalg from "./Linalg.ts";

/**
 * A log density that also writes its gradient, as for `Mcmc.nuts`.
 *
 * @category models
 * @since 0.3.0
 */
export type GradientLogDensity = (x: Float64Array, gradient: Float64Array) => number;

/**
 * A normal approximation `N(mean, covariance)` to a posterior, its evidence
 * lower bound (higher is better; the gap to the log evidence is the
 * KL divergence to the posterior), and draws from it.
 *
 * @category models
 * @since 0.3.0
 */
export interface Approximation {
  readonly mean: Float64Array;
  readonly covariance: Linalg.Matrix;
  /** The lower Cholesky factor of `covariance`. */
  readonly factor: Linalg.Matrix;
  readonly elbo: number;
  readonly draws: Draws.Draws;
}

/**
 * A variational fit could not start or found no usable approximation: a
 * defect in the caller's model or start.
 *
 * @example
 * ```ts
 * import * as Random from "@thomasfosterau/effect-ext/Random"
 * import * as Variational from "@thomasfosterau/effect-statistics/Variational"
 *
 * Variational.advi(() => 0, [0], { parameters: [], source: Random.philox(1) }) // throws a VariationalError
 * ```
 *
 * @category errors
 * @since 0.3.0
 */
export class VariationalError extends Schema.TaggedError<
  VariationalError,
  { readonly brand: unique symbol }
>()("VariationalError", {
  /** What was wrong. */
  reason: Schema.String,
}) {
  /** The reason. */
  override get message(): string {
    return this.reason;
  }
}

/**
 * Options shared by the variational methods.
 *
 * @category models
 * @since 0.3.0
 */
export interface VariationalOptions {
  /** The parameters' names, one per coordinate. */
  readonly parameters: ReadonlyArray<string>;
  /** The randomness for the gradient estimates and the draws. */
  readonly source: Source;
  /** Draws from the approximation to return. Default 1000. */
  readonly draws?: number;
  /** Draws for the reported ELBO. Default 1000. */
  readonly elboDraws?: number;
}

/**
 * Options for `advi`.
 *
 * @category models
 * @since 0.3.0
 */
export interface AdviOptions extends VariationalOptions {
  /** `"meanField"` (independent coordinates, the default) or `"fullRank"`. */
  readonly family?: "meanField" | "fullRank";
  /** Gradient steps. Default 5000. */
  readonly iterations?: number;
  /** Monte Carlo draws per gradient estimate. Default 4. */
  readonly samples?: number;
  /** Adam's step size. Default 0.05. */
  readonly learningRate?: number;
}

const require = (condition: boolean, reason: string): void => {
  if (!condition) throw new VariationalError({ reason });
};

const approximation = (
  logDensity: GradientLogDensity,
  normal: Kernel.Normal,
  options: VariationalOptions,
): Approximation => {
  const length = normal.mean.length;
  const draws = options.draws ?? 1000;
  const standard = new Float64Array(length);
  const data = new Float64Array(draws * length);
  Array.forEach(Array.range(0, draws - 1), (row) =>
    Kernel.drawNormal(
      normal,
      options.source,
      standard,
      data.subarray(row * length, (row + 1) * length),
    ),
  );
  const factor = Linalg.make(length, length, normal.factor);
  return {
    mean: normal.mean,
    covariance: Linalg.multiply(factor, Linalg.transpose(factor)),
    factor,
    elbo: Kernel.elbo(logDensity, normal, options.elboDraws ?? 1000, options.source),
    draws: Draws.make(1, draws, options.parameters, data),
  };
};

/**
 * Automatic differentiation variational inference (Kucukelbir et al., 2017):
 * the normal that maximises the ELBO, by Adam on reparameterisation gradients
 * with the second half's iterates averaged. A mean-field fit gets the means
 * of a near-normal posterior right but understates variances where
 * coordinates are correlated; a full-rank fit captures the correlations at
 * `O(d²)` parameters.
 *
 * @example
 * ```ts
 * import * as Random from "@thomasfosterau/effect-ext/Random"
 * import * as Autodiff from "@thomasfosterau/effect-statistics/Autodiff"
 * import * as Variational from "@thomasfosterau/effect-statistics/Variational"
 *
 * const ys = [1.2, 0.4, 2.2, 1.9, 0.8]
 * const logDensity = Autodiff.objective((t, [mu, logSigma]) =>
 *   t.sum(ys.map((y) => Autodiff.normalLogDensity(t, t.constant(y), mu, t.exp(logSigma)))),
 * )
 * const fit = Variational.advi(logDensity, [0, 0], {
 *   parameters: ["mu", "logSigma"],
 *   family: "fullRank",
 *   source: Random.philox(1),
 * })
 * fit.mean // ≈ [1.3, …]
 * ```
 *
 * @category fitting
 * @since 0.3.0
 */
export const advi = (
  logDensity: GradientLogDensity,
  start: ArrayLike<number>,
  options: AdviOptions,
): Approximation => {
  require(options.parameters.length === start.length, `needs ${start.length} parameter names`);
  const normal = Kernel.advi(
    logDensity,
    Float64Array.from(start),
    {
      fullRank: options.family === "fullRank",
      iterations: options.iterations ?? 5000,
      samples: options.samples ?? 4,
      learningRate: options.learningRate ?? 0.05,
    },
    options.source,
  );
  return approximation(logDensity, normal, options);
};

/**
 * Options for `pathfinder`.
 *
 * @category models
 * @since 0.3.0
 */
export interface PathfinderOptions extends VariationalOptions {
  /** L-BFGS correction pairs, which also shape each approximation. Default 5. */
  readonly history?: number;
  /** Draws for each iterate's ELBO estimate. Default 25. */
  readonly pathElboDraws?: number;
  /** Default 1000. */
  readonly maxIterations?: number;
}

/**
 * A Pathfinder fit: the best approximation along the path, which L-BFGS
 * iterate it was formed at, and how many were formed.
 *
 * @category models
 * @since 0.3.0
 */
export interface PathfinderFit extends Approximation {
  readonly iteration: number;
  readonly approximations: number;
}

/**
 * Single-path Pathfinder (Zhang, Carpenter, Gelman and Vehtari, 2022), as
 * Stan implements it: L-BFGS climbs the log density, and at each iterate the
 * L-BFGS inverse Hessian (from the last `history` pairs and a diagonal
 * updated along the way) gives a normal around a Newton step; the one with
 * the highest estimated ELBO is returned. It takes a few hundred gradients,
 * and its draws make good starting points for `Mcmc.nuts`. Forms each
 * covariance densely, so suits up to a few hundred parameters.
 *
 * @example
 * ```ts
 * import * as Random from "@thomasfosterau/effect-ext/Random"
 * import * as Variational from "@thomasfosterau/effect-statistics/Variational"
 *
 * // A correlated normal, written by hand.
 * const logDensity: Variational.GradientLogDensity = (x, g) => {
 *   const a = x[0] ?? 0
 *   const b = x[1] ?? 0
 *   g[0] = -(a - 0.9 * b) / 0.19
 *   g[1] = -(b - 0.9 * a) / 0.19
 *   return -(a * a - 1.8 * a * b + b * b) / 0.38
 * }
 * Variational.pathfinder(logDensity, [3, -2], {
 *   parameters: ["a", "b"],
 *   source: Random.philox(2),
 * }).covariance // ≈ [[1, 0.9], [0.9, 1]]
 * ```
 *
 * @category fitting
 * @since 0.3.0
 */
export const pathfinder = (
  logDensity: GradientLogDensity,
  start: ArrayLike<number>,
  options: PathfinderOptions,
): PathfinderFit => {
  require(options.parameters.length === start.length, `needs ${start.length} parameter names`);
  const points = Kernel.pathfinder(
    logDensity,
    Float64Array.from(start),
    {
      history: options.history ?? 5,
      elboDraws: options.pathElboDraws ?? 25,
      maxIterations: options.maxIterations ?? 1000,
      gradientTolerance: 1e-8,
      valueTolerance: 1e-12,
    },
    options.source,
  );
  const best = Array.reduce(points, Option.none<Kernel.PathPoint>(), (accumulated, point) =>
    Option.isSome(accumulated) && !(point.elbo > accumulated.value.elbo)
      ? accumulated
      : Option.some(point),
  );
  if (Option.isNone(best)) throw new VariationalError({ reason: "L-BFGS formed no approximation" });
  return {
    ...approximation(logDensity, best.value, options),
    iteration: best.value.iteration,
    approximations: points.length,
  };
};
