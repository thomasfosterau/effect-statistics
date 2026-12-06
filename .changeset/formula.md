---
"@thomasfosterau/effect-statistics": minor
---

Add `Formula`: Wilkinson model formulas (`y ~ x * region + log(income) + (1 | seat)`) to a response and a design matrix as R's `model.matrix` builds it (treatment or sum contrasts, R's coding of factors in interactions), with lme4's random terms ready for `Multilevel`.
