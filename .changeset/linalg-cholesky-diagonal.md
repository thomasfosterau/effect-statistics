---
"@thomasfosterau/effect-statistics": patch
---

Faster `Linalg.cholesky` from 48 × 48 up: each diagonal block's terms from earlier columns join the SIMD block update instead of running as scalar dot products. Results are bit-identical.
