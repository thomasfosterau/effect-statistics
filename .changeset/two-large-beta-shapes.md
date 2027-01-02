---
"@thomasfosterau/effect-statistics": patch
---

Fix `f`, `beta` and `betaPrime` when both shapes are very large. Their CDFs, survival functions and quantiles lost digits from shapes of about `1e5` and were wrong from about `1e14`; they are now as accurate as the value they are given allows, and about 40% faster there. Their entropies and log densities keep their digits, and their variance, skewness and kurtosis no longer overflow to `NaN`.
