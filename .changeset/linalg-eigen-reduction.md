---
"@thomasfosterau/effect-statistics": patch
---

`Linalg.eigenSymmetric` and `Linalg.eigenvaluesSymmetric` reduce to tridiagonal form faster: four rows of the symmetric product at a time in JS, and with WebAssembly SIMD the product and rank-two update over the whole symmetric block. Results are bit-identical.
