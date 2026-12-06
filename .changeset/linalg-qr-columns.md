---
"@thomasfosterau/effect-statistics": patch
---

`Linalg.qr` is about 2.4× faster and `Linalg.leastSquares` 3.6× faster: Householder QR now works on a column-major copy, four columns to a pass, and least squares applies the reflections to `b` instead of forming `Q`. `Glm.fit` gains about 1.7× from the same change. Results agree with before to rounding (about 1e-15).
