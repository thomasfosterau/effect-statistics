---
"@thomasfosterau/effect-statistics": patch
---

`Linalg.cholesky` (and the models that factor covariance and precision matrices) runs its block updates in the WebAssembly SIMD kernel from order 48 up: about 1.4× faster at 100 × 100, with bit-for-bit identical results. Smaller matrices, and runtimes without WebAssembly, keep the JS factorisation.
