---
"@thomasfosterau/effect-statistics": patch
---

`Glm.fit` is 1.5–1.7× faster: the null deviance of a model with an intercept and no offset is taken at the weighted mean of `y`, as R's `glm.fit` does, instead of fitting the intercept-only model by IRLS; each IRLS step whitens the design and the working response in one pass; and nothing is rescaled when there are no `trials`.
