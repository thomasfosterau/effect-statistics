---
"@thomasfosterau/effect-statistics": patch
---

Compute small Kolmogorov–Smirnov p-values from the upper tail instead of as `1 − CDF`. They used to lose digits below about `1e-12` and then come out as exactly 0, which broke `log(p)` and p-value adjustments; they now keep their precision, exact and asymptotic, down to the smallest double.
