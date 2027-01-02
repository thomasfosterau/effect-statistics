/**
 * Statistics for Effect: probability distributions, and in time descriptive
 * statistics, linear algebra, optimisation and models. Each module is also its
 * own subpath (`@thomasfosterau/effect-statistics/Distribution`).
 *
 * @since 0.1.0
 */

/**
 * Reverse-mode automatic differentiation on a typed-array tape, with
 * log densities of the distribution families.
 *
 * @since 0.3.0
 */
export * as Autodiff from "./Autodiff.ts";

/**
 * k-means, optimal one-dimensional k-means and Gaussian mixtures by EM.
 *
 * @since 0.3.0
 */
export * as Cluster from "./Cluster.ts";

/**
 * Probability distributions to sample from, synchronously, in bulk or as an
 * `Effect`.
 *
 * @since 0.1.0
 */
export * as Distribution from "./Distribution.ts";

/**
 * Draws from simulations and posteriors: intervals, event probabilities,
 * count distributions, and R-hat and effective sample sizes.
 *
 * @since 0.2.0
 */
export * as Draws from "./Draws.ts";

/**
 * The FFT of any length, real transforms and convolution.
 *
 * @since 0.3.0
 */
export * as Fft from "./Fft.ts";

/**
 * Model formulas to design matrices, as R's model.matrix and lme4.
 *
 * @since 0.3.0
 */
export * as Formula from "./Formula.ts";

/**
 * Generalised linear models: least squares, logistic, probit and Poisson
 * regression, multinomial logit and sandwich standard errors.
 *
 * @since 0.2.0
 */
export * as Glm from "./Glm.ts";

/**
 * Numerical integration: adaptive Gauss–Kronrod quadrature, and Gauss–Legendre
 * and Gauss–Hermite rules.
 *
 * @since 0.3.0
 */
export * as Integrate from "./Integrate.ts";

/**
 * Interpolation: linear, PCHIP, natural cubic and smoothing splines.
 *
 * @since 0.3.0
 */
export * as Interpolate from "./Interpolate.ts";

/**
 * Kernel density estimates in one and two dimensions, with Silverman's,
 * Scott's and Sheather and Jones's bandwidths.
 *
 * @since 0.3.0
 */
export * as Kde from "./Kde.ts";

/**
 * Dense linear algebra: products, LU, Cholesky, QR, the symmetric
 * eigendecomposition, solves and least squares.
 *
 * @since 0.2.0
 */
export * as Linalg from "./Linalg.ts";

/**
 * Markov chain Monte Carlo: adaptive Metropolis, slice sampling, NUTS and
 * HMC, blocked Gibbs, and Pólya-Gamma Gibbs for logistic and multinomial
 * logit models with random intercepts.
 *
 * @since 0.2.0
 */
export * as Mcmc from "./Mcmc.ts";

/**
 * Monte Carlo simulation with a random stream keyed by each draw, so
 * slices of a run reproduce the whole, and early stopping at a precision.
 *
 * @since 0.2.0
 */
export * as MonteCarlo from "./MonteCarlo.ts";

/**
 * Multilevel regression and post-stratification, configured as data: the
 * outcome, effects, fitting method (Laplace, MCMC or variational), raking and
 * cells.
 *
 * @since 0.2.0
 */
export * as Mrp from "./Mrp.ts";

/**
 * Multilevel generalised linear models by the Laplace approximation, as
 * lme4's glmer fits them, with approximate posterior draws.
 *
 * @since 0.2.0
 */
export * as Multilevel from "./Multilevel.ts";

/**
 * Principal components and maximum-likelihood factor analysis with varimax.
 *
 * @since 0.3.0
 */
export * as Multivariate from "./Multivariate.ts";

/**
 * Minimisation: Brent's method, Nelder–Mead, L-BFGS and damped Newton, with
 * typed failures when a search stops short.
 *
 * @since 0.2.0
 */
export * as Optimise from "./Optimise.ts";

/**
 * Resampling: bootstrap intervals (percentile, basic, BCa), the jackknife,
 * permutation tests and Monte Carlo tests.
 *
 * @since 0.3.0
 */
export * as Resample from "./Resample.ts";

/**
 * Root finding: bisection, Brent's method and fixed-point iteration.
 *
 * @since 0.2.0
 */
export * as Roots from "./Roots.ts";

/**
 * Scores for probabilistic forecasts: Brier and log scores, CRPS for a
 * normal or from draws, interval scores and calibration tables.
 *
 * @since 0.2.0
 */
export * as Scoring from "./Scoring.ts";

/**
 * Sequential Monte Carlo: likelihood-tempered SMC with an evidence estimate,
 * and the bootstrap particle filter.
 *
 * @since 0.3.0
 */
export * as Smc from "./Smc.ts";

/**
 * Special functions: gamma, beta and their incomplete forms, the error
 * function and the normal quantile.
 *
 * @since 0.2.0
 */
export * as Special from "./Special.ts";

/**
 * Linear Gaussian state-space models: the Kalman filter and smoother,
 * forecasts, maximum-likelihood fitting and a local level with house effects.
 *
 * @since 0.2.0
 */
export * as StateSpace from "./StateSpace.ts";

/**
 * Descriptive statistics: mergeable weighted moments, quantiles, histograms,
 * covariance, the Gini coefficient and grouped reductions.
 *
 * @since 0.2.0
 */
export * as Summary from "./Summary.ts";

/**
 * Survey weights: raking, calibration and post-stratification, Kish's
 * effective sample size, and post-stratified cell estimates.
 *
 * @since 0.2.0
 */
export * as Survey from "./Survey.ts";

/**
 * Survival analysis for right-censored times: Kaplan–Meier, log-rank, Cox and parametric models.
 *
 * @since 0.3.0
 */
export * as Survival from "./Survival.ts";

/**
 * Classical tests and intervals: t-tests, chi-squared and
 * Kolmogorov–Smirnov tests, Wilson and Clopper–Pearson intervals.
 *
 * @since 0.2.0
 */
export * as Test from "./Test.ts";

/**
 * Variational inference: mean-field and full-rank ADVI, and Pathfinder's
 * normal approximations along an L-BFGS path.
 *
 * @since 0.3.0
 */
export * as Variational from "./Variational.ts";

/**
 * Model comparison and checking: PSIS-LOO, WAIC, cross-validation and
 * posterior predictive p-values.
 *
 * @since 0.3.0
 */
export * as Validation from "./Validation.ts";

/**
 * Fitting distributions to data: maximum likelihood and the method of
 * moments, returning the fitted distribution and its log-likelihood.
 *
 * @since 0.3.0
 */
export * as Fit from "./Fit.ts";

/**
 * Design-based estimates with linearisation or replicate-weight variance, as R's `survey`.
 *
 * @since 0.3.0
 */
export * as SurveyDesign from "./SurveyDesign.ts";

/**
 * Non-linear least squares by Levenberg–Marquardt.
 *
 * @since 0.3.0
 */
export * as Nls from "./Nls.ts";

/**
 * Penalised least squares: ridge, the lasso and the elastic net, and the
 * regularisation path.
 *
 * @since 0.3.0
 */
export * as Penalised from "./Penalised.ts";

/**
 * Ordinal regression: proportional odds and cumulative link models, as MASS's polr.
 *
 * @since 0.3.0
 */
export * as Ordinal from "./Ordinal.ts";

/**
 * Exact linear quantile regression, as quantreg's rq.
 *
 * @since 0.3.0
 */
export * as QuantileRegression from "./QuantileRegression.ts";

/**
 * ARIMA and seasonal ARIMA with regressors, by exact maximum likelihood as R's `arima`.
 *
 * @since 0.3.0
 */
export * as Arima from "./Arima.ts";

/**
 * Exponential smoothing state-space models with additive errors.
 *
 * @since 0.3.0
 */
export * as Ets from "./Ets.ts";

/**
 * Finite discrete-time Markov chains.
 *
 * @since 0.3.0
 */
export * as MarkovChain from "./MarkovChain.ts";

/**
 * Structural time-series models (level, trend, seasonal) as R's `StructTS`.
 *
 * @since 0.3.0
 */
export * as Structural from "./Structural.ts";

/**
 * Differencing, autocorrelations and simulated correlated shocks.
 *
 * @since 0.3.0
 */
export * as TimeSeries from "./TimeSeries.ts";

/**
 * Vector autoregressions: estimation, lag selection, forecasts, impulse responses.
 *
 * @since 0.3.0
 */
export * as Var from "./Var.ts";

/**
 * Quasi-Monte Carlo: Sobol and Halton sequences, Latin hypercubes and
 * discrepancy measures.
 *
 * @since 0.3.0
 */
export * as Qmc from "./Qmc.ts";
