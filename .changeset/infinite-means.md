---
"@thomasfosterau/effect-statistics": patch
---

`Summary.mean`, `moments`, `combine` and `add`, and the mean in `Draws.summarise`, give an infinite mean for a sample that holds an infinity, and the right finite one for a finite sample whose sum overflows. Both used to give `NaN`. Opposite infinities still do.
