---
"@thomasfosterau/effect-statistics": patch
---

`Survival.logRank` no longer slows with the square of the number of distinct times, and takes more than about 100,000 rows without overflowing the stack. `Arima.fit` differences the series once, rather than once per row, when it has a mean or regressors.
