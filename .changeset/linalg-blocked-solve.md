---
"@thomasfosterau/effect-statistics": patch
---

`Linalg.inverse` and `Linalg.solveMatrix` run their substitutions in blocks of four rows on the SIMD kernel: `inverse` at 100 × 100 takes about a third of the time. Back-substitution now subtracts each row's terms beyond its block before those inside it, which can change the last bit of a result.
