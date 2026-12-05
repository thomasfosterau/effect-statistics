/**
 * Statistics for Effect: probability distributions, and in time descriptive
 * statistics, linear algebra, optimisation and models. Each module is also its
 * own subpath (`@thomasfosterau/effect-statistics/Distribution`).
 *
 * @since 0.1.0
 */

/**
 * Probability distributions to sample from, synchronously, in bulk or as an
 * `Effect`.
 *
 * @since 0.1.0
 */
export * as Distribution from "./Distribution.ts";

/**
 * Generalised linear models: least squares, logistic, probit and Poisson
 * regression, multinomial logit and sandwich standard errors.
 *
 * @since 0.2.0
 */
export * as Glm from "./Glm.ts";

/**
 * Dense linear algebra: products, LU, Cholesky, QR, the symmetric
 * eigendecomposition, solves and least squares.
 *
 * @since 0.2.0
 */
export * as Linalg from "./Linalg.ts";

/**
 * Minimisation: Brent's method, Nelder–Mead, L-BFGS and damped Newton, with
 * typed failures when a search stops short.
 *
 * @since 0.2.0
 */
export * as Optimise from "./Optimise.ts";

/**
 * Root finding: bisection, Brent's method and fixed-point iteration.
 *
 * @since 0.2.0
 */
export * as Roots from "./Roots.ts";

/**
 * Special functions: gamma, beta and their incomplete forms, the error
 * function and the normal quantile.
 *
 * @since 0.2.0
 */
export * as Special from "./Special.ts";

/**
 * Descriptive statistics: mergeable weighted moments, quantiles, histograms,
 * covariance, the Gini coefficient and grouped reductions.
 *
 * @since 0.2.0
 */
export * as Summary from "./Summary.ts";
