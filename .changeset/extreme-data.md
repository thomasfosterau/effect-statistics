---
"@thomasfosterau/effect-statistics": patch
---

`Summary.correlation` and `Test.pearsonTest` keep their digits on very large and very small samples, where they used to return 0 or `Infinity`, and a correlation is always in `[-1, 1]` or `NaN`. Weights that sum to 1 or less no longer make a weighted correlation `NaN` or flip its sign. Quantiles between equal infinities, or an infinity and a finite value, are the infinity rather than `NaN`.

`Draws.rhat`, `essBulk` and `essTail` return `NaN` when a draw is `NaN` or infinite, and the quantiles of `Draws.summarise` and `Draws.interval` return `NaN` when a draw is `NaN`, where they used to return ordinary numbers.
