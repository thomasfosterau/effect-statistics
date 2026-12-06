---
"@thomasfosterau/effect-statistics": patch
---

LU (`Linalg.lu`, `solve`, `solveMatrix`, `inverse`, `determinant`) is blocked like LAPACK's `dgetrf`, with the trailing updates in the WebAssembly SIMD kernel: `solve` is about 2.7× faster at 100 × 100 and 3.5× at 300 × 300. Results are bit-for-bit unchanged, and unchanged in speed where WebAssembly isn't available. A singular matrix is now reported as soon as its first negligible pivot appears.
