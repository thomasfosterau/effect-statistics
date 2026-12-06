---
"@thomasfosterau/effect-statistics": minor
---

New `Resample` module: bootstrap replicates and intervals (percentile, basic, BCa), the jackknife, permutation tests (independent groups and paired, exact when small) and Monte Carlo tests. Statistics see resamples as indices; each resample draws from its own keyed stream, so slices run on separate workers join to the same result. Intervals and p-values match SciPy.
