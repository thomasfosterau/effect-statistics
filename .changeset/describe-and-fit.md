---
"@thomasfosterau/effect-statistics": minor
---

Describe and fit distributions: every univariate distribution now has `median`, `mode`, `skewness`, `kurtosis` and `entropy` (in closed form for the named families, exact for mixtures' moments, numerical otherwise); `Distribution.affine`, `exp` and `product` build new distributions from old; and the new `Fit` module fits families by maximum likelihood or the method of moments, matching SciPy and R.
