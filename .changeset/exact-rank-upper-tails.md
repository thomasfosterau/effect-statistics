---
"@thomasfosterau/effect-statistics": patch
---

Compute the exact upper-tail p-values of `Test.mannWhitney`, `Test.wilcoxonSignedRank` and `Test.kendallTest` from the mirrored lower tail instead of as `1 − CDF`. Small ones used to lose digits and reach exactly 0; they now equal the p-value of the mirrored test.
