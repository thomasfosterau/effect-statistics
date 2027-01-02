---
"@thomasfosterau/effect-statistics": patch
---

Fix CDFs, survival functions and quantiles that lost digits, and then were wrong, when one beta shape is very large: Student-t and F with many degrees of freedom, beta and beta prime, and binomial and negative binomial with very many trials or successes. Student-t at `1e14` degrees of freedom was off by 0.2%, and by `1e18` its tail was 0; it now meets the normal. The entropies of Student-t, F and beta prime keep their digits there too. `Fit.lognormal` returns a `FitError` when every value is the same, and `Fit.exponential` when the mean is too close to 0 for a finite rate, rather than throwing.
