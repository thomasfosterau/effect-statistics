---
"@thomasfosterau/effect-statistics": patch
---

`Summary.mean`, `moments`, `combine` and `add`, and the mean in `Draws.summarise`, give an infinite mean for a sample that holds an infinity, where they used to give `NaN`. Opposite infinities still give `NaN`.
