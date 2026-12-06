---
"@thomasfosterau/effect-statistics": patch
---

The incomplete gamma and beta functions (and their inverses) remember `ln Γ(a)` and `ln B(a, b)` for the last shape they saw, so repeated calls with one shape, as every gamma, beta, Student t, F and chi-squared CDF and quantile makes, are 1.5–2× faster.
