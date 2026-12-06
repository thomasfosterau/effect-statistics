---
"@thomasfosterau/effect-statistics": patch
---

`Linalg.multiply` and `Linalg.multiplyVector` are about 3× faster: products run through a register-blocked 4 × 4 kernel over packed column panels. Each entry still sums in the same order, so results are bit-for-bit unchanged, except that a zero no longer skips an infinite or NaN partner (`0 · ∞` is now `NaN`, as in BLAS).
