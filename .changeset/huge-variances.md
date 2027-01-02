---
"@thomasfosterau/effect-statistics": patch
---

`Summary.moments` no longer gives `NaN` central sums for finite samples of very large values. Identical values have a variance of 0, and a variance past the largest double is `Infinity`.
