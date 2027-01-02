---
"@thomasfosterau/effect-statistics": patch
---

Category and group codes are checked before they are used. `Glm.multinomialLogit` rejects outcomes of `NaN` and fractions, which it read as category 0, and `Ordinal.fit` rejects categories beyond `categories`. `Multilevel.fit` and `fitLinear`, `Mcmc.logistic` and `multinomialLogit`, and `Mrp.run` reject levels that are `NaN`, fractions or beyond the count; one such `Mcmc.logistic` call never finished. `Survival.cox` rejects strata that aren't integers from 0, whose rows it left out. A negative level still means a row without a group, now documented in `Mcmc` and `Mrp` as well as `Multilevel`.

These functions, and `Ordinal.fit`, `SurveyDesign.make`, `Fit.uniform`, `Fit.pareto` and `Draws.countDistribution`, no longer overflow the call stack on inputs of around 125,000 rows or more.
