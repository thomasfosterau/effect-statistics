---
"@thomasfosterau/effect-statistics": minor
---

Add `Special` (gamma, beta and their incomplete forms with inverses, error functions, the normal quantile, `logSumExp`), and complete `Distribution`: every univariate distribution now has `logDensity`, `density`, `cdf`, `survival`, `quantile`, `inverseSurvival`, `discrete` and `support`. New families: `lognormal`, `uniform`, `exponential`, `studentT`, `pareto`, `negativeBinomial`, `hypergeometric`, `multinomial` and `dirichletMultinomial`, plus the `truncated` and `mixture` combinators. `Dirichlet` gains `logDensity` and is now a `Multivariate`.
