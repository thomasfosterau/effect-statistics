---
"@thomasfosterau/effect-statistics": patch
---

A `NaN` in the input makes every rank from `Summary.ranks` `NaN`, where ordinary values used to get wrong ranks. `Test.mannWhitney`, `wilcoxonSignedRank`, `pairedWilcoxon`, `kruskalWallis`, `spearmanTest` and `kendallTest` then return a `NaN` p-value instead of a finite wrong one.
