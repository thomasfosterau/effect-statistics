---
"@thomasfosterau/effect-statistics": patch
---

`Linalg.eigenSymmetric` applies each QL sweep's rotations to the eigenvectors column by column, on WebAssembly SIMD where available: about 1.6× faster at 50 × 50 and 1.7× at 100 × 100, with the same bits.
