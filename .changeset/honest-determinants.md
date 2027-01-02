---
"@thomasfosterau/effect-statistics": patch
---

`Linalg.determinant` no longer returns `0` for a matrix that holds a `NaN` or an infinity (the result isn't finite), or for an invertible matrix whose entries differ widely in size. A matrix that is singular only up to rounding may now give a tiny number instead of `0`. The determinant from `Linalg.lu` no longer overflows or underflows part-way through its product.

`Validation.posteriorPredictiveP` is `NaN` when the observed statistic or a replicate is. `Kde.silverman` returns R's fallback bandwidth for constant data instead of `0`, so `Kde.density` is finite there.
