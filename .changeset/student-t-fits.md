---
"@thomasfosterau/effect-statistics": patch
---

`Fit.studentT` no longer throws on finite samples. One without heavier tails than a normal's gets a near-normal fit whose `df` is capped at 1e8; such fits used to throw or return an arbitrary `df`, often so large that the fitted distribution's CDF was wrong. A sample of identical values gives a `FitError`.
