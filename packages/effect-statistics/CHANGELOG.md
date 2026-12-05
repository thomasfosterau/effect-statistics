# @thomasfosterau/effect-statistics

## 0.1.0

### Minor Changes

- [#1](https://github.com/thomasfosterau/effect-statistics/pull/1) [`9e6e808`](https://github.com/thomasfosterau/effect-statistics/commit/9e6e8081294781ddd5c50fe56bad9148da9c842d) Thanks [@thomasfosterau](https://github.com/thomasfosterau)! - First release: the `Distribution` module. Normal, gamma, beta, Dirichlet, binomial, Poisson and categorical (Vose alias table) distributions as values, sampled from any `Source` (`{ nextDouble(): number }`, such as effect-ext's `Random` generators) one draw at a time or in bulk into typed arrays, or as Effects drawing from Effect's `Random` service (`sample`, `samples`, `fromRandom`). Parameters outside a distribution's domain throw a `ParameterError`.
