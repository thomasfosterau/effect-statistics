---
"@thomasfosterau/effect-statistics": patch
---

`Summary.trimmedMean` returns `NaN` when any value is `NaN`. It used to drop a `NaN` with the smallest values and return an ordinary number.
