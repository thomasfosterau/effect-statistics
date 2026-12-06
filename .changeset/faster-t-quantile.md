---
"@thomasfosterau/effect-statistics": patch
---

`Distribution.studentT`'s `quantile` and `inverseSurvival` are 3× to 40× faster and more accurate: closed forms for ν = 1, 2 and 4, and otherwise Hill's approximation polished by one Halley step, instead of inverting the incomplete beta function.
