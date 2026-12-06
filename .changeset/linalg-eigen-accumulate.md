---
"@thomasfosterau/effect-statistics": patch
---

`Linalg.eigenSymmetric` accumulates the tridiagonalising reflections on WebAssembly SIMD where available: about 1.4× faster again at 50 × 50 and 1.5× at 100 × 100, with the same bits.
