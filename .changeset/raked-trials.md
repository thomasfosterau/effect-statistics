---
"@thomasfosterau/effect-statistics": patch
---

Fix `Mrp.run`'s raked `direct` estimates when `outcome.trials` is set. Each row now counts as its number of trials while raking, so counted rows give the same estimates as one row per respondent. The model's own estimates are unchanged.
