---
"@thomasfosterau/effect-statistics": patch
---

`Special.erf`, `erfc`, `normalCdf` and `normalQuantile` (and everything built on them, such as the normal distribution's `cdf` and `quantile`) use Cephes' rational approximations instead of series, continued fractions and Newton steps: about 10× faster, and more accurate in the `erfc` tail (relative error below 3e-15, was up to 1.5e-13).
