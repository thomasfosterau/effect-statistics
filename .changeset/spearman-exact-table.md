---
"@thomasfosterau/effect-statistics": patch
---

`Test.spearmanTest` no longer enumerates every permutation on each exact call (9 observations or fewer, no ties): it counts them once per sample size and reuses the counts. P-values are unchanged.
