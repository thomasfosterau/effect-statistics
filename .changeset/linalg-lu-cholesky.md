---
"@thomasfosterau/effect-statistics": patch
---

LU, `Linalg.solve` and `Linalg.inverse` are 1.5–1.8× faster and Cholesky 2.2× faster: elimination and substitution work on four rows per pass, and Cholesky computes 4 × 4 blocks of its dot products in registers. Every entry gets the same operations in the same order, so results are bit-for-bit unchanged.
