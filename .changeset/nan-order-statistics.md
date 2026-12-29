---
"@thomasfosterau/effect-statistics": patch
---

Propagate `NaN` observations through `Summary` quantiles, the median and the empirical CDF, including weighted samples. For grouped quantiles, only the affected group returns `NaN`.
