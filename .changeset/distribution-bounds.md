---
"@thomasfosterau/effect-statistics": patch
---

Fix wrong distribution quantiles, densities and CDFs at the edges. Binomial quantiles are right for `p` close to 1. `skewNormal`, `vonMises` and gamma-family `inverseSurvival` keep small probabilities instead of reaching `Infinity` or `NaN`. Mixture quantiles are no longer `NaN` when a weight is 0 or 1 or the components nearly coincide, and a mixture's `support` leaves out components of zero weight. Densities are 0 at `±Infinity`, quantiles never leave the support, and CDFs never leave `[0, 1]`. Root searches with function values below about `1e-160` no longer stop early.
