---
"@thomasfosterau/effect-statistics": patch
---

`Linalg.lu` unpacks `L` and `U` with typed-array copies instead of a closure per entry: about 300 µs less at 100 × 100.
