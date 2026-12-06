---
"@thomasfosterau/effect-statistics": patch
---

Faster `Linalg.qr` and `Linalg.leastSquares`: the SIMD reflection takes eight columns per pass over the reflector, building a reflector copies and sums its squares in one pass, and the residual sum of squares no longer allocates. Results are bit-identical.
