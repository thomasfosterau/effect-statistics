---
"@thomasfosterau/effect-statistics": patch
---

`Test.kolmogorovSmirnovTwoSample` returns a `NaN` statistic and p-value when either sample holds a `NaN`. It used to never return.
