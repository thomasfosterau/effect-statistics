---
"@thomasfosterau/effect-statistics": minor
---

Add `Optimise` (Brent's minimum on an interval, Nelder–Mead, L-BFGS with a strong Wolfe line search, damped Newton, numerical gradients and Hessians, with a `NotConvergedError` when a search stops short) and `Glm` (Gaussian, binomial and Poisson GLMs by IRLS with identity, log, logit, probit and cloglog links, prior weights, offsets and binomial trials; HC0, HC1 and HC3 sandwich standard errors; multinomial logit; a `SeparationError` when the estimates diverge; results as a `Summary` schema).
