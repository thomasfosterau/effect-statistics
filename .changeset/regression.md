---
"@thomasfosterau/effect-statistics": minor
---

`Glm` gains the gamma, inverse Gaussian and negative binomial families, the inverse, inverse-square and square-root links, `fitNegativeBinomial` (θ by maximum likelihood, as `glm.nb`), `predictInterval` (confidence and prediction intervals), `influence` (leverages, residuals, Cook's distance) and `generalisedLeastSquares`. New `Penalised` (ridge, lasso, elastic net and its path) and `Nls` (Levenberg–Marquardt) modules, the Tweedie family (`variancePower` in (1, 2), with the compound Poisson–gamma log-likelihood), `Ordinal` (cumulative link models, as `polr`) and `QuantileRegression` (exact regression quantiles, as `rq`). Fits match R.
