---
"@thomasfosterau/effect-statistics": minor
---

`Linalg.eigenSymmetric` now tridiagonalises and runs implicit QL instead of cyclic Jacobi rotations: about 6× faster at 50 × 50 and 8× at 100 × 100, with the same values to rounding. New `Linalg.eigenvaluesSymmetric` skips the eigenvectors and is about three times faster again. Factor analysis and varimax rotation in `Multivariate` use the faster path too.
