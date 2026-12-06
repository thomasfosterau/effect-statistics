---
"@thomasfosterau/effect-statistics": patch
---

LU, `Linalg.solve`, `Linalg.inverse` and Cholesky are 1.5–1.8× faster: elimination, substitution and the Cholesky dot products now work on four rows per pass. Every entry gets the same operations in the same order, so results are bit-for-bit unchanged.
