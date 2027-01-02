# @thomasfosterau/effect-statistics

The core of [effect-statistics](../../README.md), with no native or platform dependencies, so it runs on every JavaScript runtime.

| Module               | What it holds                                                                                                                                                                                                                                  |
| -------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `Distribution`       | Univariate, multivariate, truncated and mixture distributions: sampling, log densities, CDFs, survival functions and quantiles                                                                                                                 |
| `Special`            | Gamma and beta functions, their regularised incomplete forms and inverses, the error function, the normal quantile, `logSumExp` and friends                                                                                                    |
| `Summary`            | Mergeable weighted moments, quantiles of all nine Hyndman–Fan types by selection, weighted quantiles, ECDF, histograms, covariance, Lorenz and Gini, grouped reductions by an integer key                                                      |
| `Linalg`             | Dense matrices: products, LU, Cholesky, Householder QR, symmetric eigendecomposition (Jacobi), solves, least squares, inverses, determinants                                                                                                   |
| `Roots`              | Bisection, Brent's method and fixed-point iteration, reporting convergence                                                                                                                                                                     |
| `Optimise`           | Minimisation: Brent's method on an interval, Nelder–Mead, L-BFGS with a strong Wolfe line search, damped Newton; numerical gradients and Hessians                                                                                              |
| `Glm`                | Generalised linear models by IRLS (Gaussian, binomial with trials, Poisson; identity, log, logit, probit, cloglog), weights and offsets, sandwich standard errors, multinomial logit, separation as a typed error                              |
| `Draws`              | Chains × draws × named parameters: central and HDI intervals, event probabilities, count distributions; rank-normalised split R-hat, bulk and tail ESS and MCSE as in R's `posterior`                                                          |
| `MonteCarlo`         | Simulation into `Draws` with a stream keyed by draw (slices reproduce the whole run), and stopping at a target standard error                                                                                                                  |
| `Multilevel`         | Mixed models as lme4 fits them: linear by REML or ML (`lmer`), binomial and Poisson by Laplace or adaptive quadrature (`glmer`); crossed or nested factors, correlated slopes, prediction and posterior `Draws`                                |
| `Mcmc`               | Adaptive random-walk Metropolis, slice sampling, and Pólya-Gamma Gibbs for logistic models with random intercepts; several keyed chains into `Draws`                                                                                           |
| `Survey`             | Raking, linear, bounded and raking-ratio calibration, post-stratification (as R's `survey`), Kish's effective sample size and design effect, post-stratified cell estimates and their `Draws` by area                                          |
| `Mrp`                | Multilevel regression and post-stratification as a Schema config: Laplace, Gibbs, NUTS or variational fits, cell predictions per draw, area and overall estimates, raked direct estimates                                                      |
| `StateSpace`         | Linear Gaussian state-space models: Kalman filter and smoother over scalar observations (several or none a step), forecasts, maximum-likelihood fitting, and a local level with house effects for poll aggregation                             |
| `Integrate`          | Adaptive Gauss–Kronrod quadrature over finite or infinite ranges; Gauss–Legendre and Gauss–Hermite rules                                                                                                                                       |
| `Interpolate`        | Linear, monotone cubic (PCHIP), natural cubic and smoothing splines                                                                                                                                                                            |
| `Fft`                | FFT of any length (radix-2, Bluestein), real transforms, convolution                                                                                                                                                                           |
| `Autodiff`           | Reverse-mode automatic differentiation on a typed-array tape (no allocation per operation), gradients of the special functions, log densities of the families, and `Optimise` objectives                                                       |
| `Resample`           | Bootstrap (percentile, basic, BCa), jackknife, permutation and Monte Carlo tests over keyed streams                                                                                                                                            |
| `Variational`        | ADVI (mean-field and full-rank) and single-path Pathfinder: normal approximations to a posterior, with their ELBO and draws                                                                                                                    |
| `Smc`                | Likelihood-tempered SMC with adaptive temperatures and an evidence estimate, and the bootstrap particle filter for non-linear state-space models                                                                                               |
| `Validation`         | PSIS-LOO, WAIC, K-fold and leave-one-group-out cross-validation, model differences, posterior predictive checks                                                                                                                                |
| `Formula`            | Model formulas (`y ~ x * region + (1                                                                                                                                                                                                           | seat)`) to a response, R's `model.matrix`and lme4's random terms for`Multilevel` |
| `Fit`                | Maximum-likelihood fits (closed form, Newton or Nelder–Mead) for the normal, lognormal, exponential, uniform, Pareto, gamma, beta, Student-t, Poisson, binomial and negative binomial, the method of moments, and a generic fit for any family |
| `vonMises`           | Best and Fisher's rejection sampler, as NumPy's                                                                                                                                                                                                |
| `skewNormal`         | `δ·                                                                                                                                                                                                                                            | U                                                                                | + √(1 − δ²)·V`for standard normals`U`, `V` |
| `betaBinomial`       | A binomial of a beta draw                                                                                                                                                                                                                      |
| `lkj`                | Canonical partial correlations, as Stan's `lkj_corr_cholesky_rng`                                                                                                                                                                              |
| `matrixNormal`       | `M + A·Z·Bᵀ` through both Cholesky factors                                                                                                                                                                                                     |
| `Multivariate`       | Principal components (scikit-learn's `PCA`, R's `prcomp`) and maximum-likelihood factor analysis with varimax (R's `factanal`)                                                                                                                 |
| `Cluster`            | k-means with k-means++ restarts, optimal 1D k-means for map classes (Ckmeans.1d.dp), Gaussian mixtures by EM with four covariance forms                                                                                                        |
| `Kde`                | Gaussian kernel density estimates in one and two dimensions; Silverman's, Scott's and Sheather–Jones bandwidths, as R's                                                                                                                        |
| `Survival`           | Kaplan–Meier and Nelson–Aalen (`survfit`), log-rank and Peto–Peto tests (`survdiff`), Cox proportional hazards with strata (`coxph`), Weibull, exponential, log-normal and log-logistic AFT models (`survreg`)                                 |
| `SurveyDesign`       | Survey designs: means, totals, ratios, quantiles and GLMs with design-based SEs (linearisation, JK1/JKn/BRR/bootstrap)                                                                                                                         |
| `Penalised`          | Ridge, lasso and elastic net by coordinate descent, with the regularisation path                                                                                                                                                               |
| `Nls`                | Non-linear least squares (Levenberg–Marquardt), as R's nls                                                                                                                                                                                     |
| `Ordinal`            | Proportional-odds, probit and complementary log-log cumulative link models (MASS's `polr`)                                                                                                                                                     |
| `QuantileRegression` | Exact linear quantile regression by the simplex method (quantreg's `rq`)                                                                                                                                                                       |
| `Arima`              | ARIMA/SARIMAX by exact likelihood, forecasts (R's `arima`)                                                                                                                                                                                     |
| `Ets`                | Exponential smoothing (ETS) with trend, damping and seasonality                                                                                                                                                                                |
| `Structural`         | Structural time-series models on the `StateSpace` filter                                                                                                                                                                                       |
| `Var`                | VAR: fits, lag selection, forecasts, impulse responses                                                                                                                                                                                         |
| `MarkovChain`        | Markov chains: stationary distributions, absorption, estimation, simulation                                                                                                                                                                    |
| `TimeSeries`         | Differencing, ACF/PACF, correlated AR(1) and random-walk shocks                                                                                                                                                                                |
| `Qmc`                | Sobol (scrambled or not) and Halton sequences, Latin hypercubes, discrepancy; keyed QMC streams                                                                                                                                                |

A distribution is a value with `sample(source)` and, for numbers, `fill(source, typedArray)`, `mean`, `variance`, `logDensity`, `density`, `cdf`, `survival`, `quantile` and `inverseSurvival`. Densities use Loader's saddle-point method (as R's `dbinom` does), and CDFs and quantiles go through the incomplete gamma and beta functions, so they stay accurate in the tails and for large parameters; the tests check them against SciPy and mpmath. A source is anything with `nextDouble()`: effect-ext's `Random` generators, or Effect's `Random` service through `Distribution.fromRandom`. `Distribution.sample` and `Distribution.samples` run as Effects that draw from the `Random` service, so `Random.withSeed` (or effect-ext's `Random.withGenerator`) makes them reproducible.

```ts
import * as Random from "@thomasfosterau/effect-ext/Random";
import * as Distribution from "@thomasfosterau/effect-statistics/Distribution";

const source = Random.philox(1);
Distribution.binomial(1_000_000, 0.52).sample(source); // exact for any n
Distribution.categorical([0.45, 0.35, 0.2]).fill(source, new Uint8Array(10_000));
```

| Distribution                       | Algorithm                                                                        |
| ---------------------------------- | -------------------------------------------------------------------------------- |
| `normal`                           | Box–Muller; a fill uses both values of each pair                                 |
| `gamma`                            | Marsaglia and Tsang, boosted by `U^(1/shape)` below shape 1                      |
| `beta`                             | Jöhnk (in log space for tiny shapes) when both shapes are at most 1, else gammas |
| `binomial`                         | Beta-distributed order statistics (Knuth) down to `n·p < 30`, then inversion     |
| `poisson`                          | Multiplying uniforms below 10, Hörmann's PTRS from 10                            |
| `categorical`                      | Vose's alias table: one double per draw                                          |
| `dirichlet`                        | Normalised gammas, or beta stick-breaking when every alpha is below 0.1          |
| `lognormal`, `studentT`            | `exp` of a normal; a normal over the root of a scaled chi-squared                |
| `uniform`, `exponential`, `pareto` | Inversion                                                                        |
| `negativeBinomial`                 | Gamma–Poisson mixture (any real `r > 0`)                                         |
| `hypergeometric`                   | Inversion walking out from the mode: about one standard deviation of steps       |
| `multinomial`                      | Conditional binomials; `dirichletMultinomial` draws its probabilities first      |
| `truncated`                        | Inversion from whichever tail holds the interval                                 |
| `mixture`                          | An alias table picks the component                                               |

`Linalg` works in f64 at the sizes models use (up to about a thousand). Operations that can fail on a valid input return a `Result` (`SingularMatrixError`, `NotPositiveDefiniteError`); a shape mismatch throws a `DimensionError`. `Distribution.multivariateNormal` and `multivariateT` sample through the Cholesky factor.

`Glm` fits match R's `glm`, `sandwich::vcovHC` and `nnet::multinom` (`tests/fixtures/glm.json`, from R 4.3). Fitting is IRLS as in R's `glm.fit`, with the same starting values and link clamps; probit and cloglog converge only linearly, so pass a smaller `tolerance` for more digits.

`Draws`' diagnostics match R's `posterior` 1.5 (`tests/fixtures/draws.json`). `MonteCarlo` takes a stream factory rather than a generator: key it by the draw (effect-ext's `Random.philox(seed, { stream: draw })`), and any split of a run across workers reproduces it.

`Multilevel` matches lme4's `glmer` (Laplace, `nAGQ = 1`) on `cbpp`, correlated random slopes, two crossed factors and a Poisson model with an offset (`tests/fixtures/multilevel.json`). The fixtures were fitted with `tolPwrss = 1e-13`: at lme4's default tolerance its conditional modes stop early and its log-likelihood is about 3e-4 lower. `fitLinear` matches `lmer` on `sleepstudy` (REML and ML), `Penicillin` (crossed) and `Pastes` (nested), and `quadraturePoints` matches `glmer`'s `nAGQ` on `cbpp` and `grouseticks` (`tests/fixtures/multilevel-lme4.json`). Under quadrature lme4 reports its log-likelihood less the saturated model's; ours is the full log-likelihood. `fitLinear` factors the largest grouping factor block by block and the rest densely, so one large factor scales; the GLMMs still hold the random effects densely, which suits a few hundred levels in all.

`Mcmc`'s samplers recover an exact logistic posterior (by quadrature) and the Pólya-Gamma Gibbs sampler with random intercepts matches rstanarm's `stan_glmer` with the same priors (`tests/fixtures/mcmc.json`), each within Monte Carlo error.

`Summary` works on plain arrays and typed arrays. Its timings over a million rows are in `tests/bench/summary.bench.ts` (`vp run bench`).

Each module is also importable by its own subpath, such as `@thomasfosterau/effect-statistics/Distribution`.
