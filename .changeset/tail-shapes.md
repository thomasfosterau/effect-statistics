---
"@thomasfosterau/effect-statistics": patch
---

Fix wrong finite results in heavy tails and at extreme shapes. The moments, CDF and density of `generalisedExtremeValue` keep their digits as the shape approaches 0, and so do the moments of `weibull` at a large shape. Student-t, F, beta and beta prime quantiles are right for tiny probabilities with few degrees of freedom or one large shape; they could be many orders of magnitude off. The gamma, chi-squared, chi, inverse gamma and Poisson CDFs are right, and much faster, for shapes above `1e5`; from about `1e9` they were wrong. The variance, skewness and kurtosis of `chi` are right for many degrees of freedom.
