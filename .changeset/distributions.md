---
"@thomasfosterau/effect-statistics": minor
---

First release: the `Distribution` module. Normal, gamma, beta, Dirichlet, binomial, Poisson and categorical (Vose alias table) distributions as values, sampled from any `Source` (`{ nextDouble(): number }`, such as effect-ext's `Random` generators) one draw at a time or in bulk into typed arrays, or as Effects drawing from Effect's `Random` service (`sample`, `samples`, `fromRandom`). Parameters outside a distribution's domain throw a `ParameterError`.
