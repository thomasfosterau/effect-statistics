---
"@thomasfosterau/effect-statistics": patch
---

`Linalg.qr` and `Linalg.leastSquares` apply their Householder reflections in WebAssembly SIMD for matrices of at least 8 columns and 2048 entries: about 1.9× faster at 1000 × 20, with bit-for-bit identical results. Least squares now carries `b` through the factorisation as an extra column, and `qr` forms `Q` in the same kernel.
