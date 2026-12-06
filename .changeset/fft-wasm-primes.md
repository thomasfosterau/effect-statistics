---
"@thomasfosterau/effect-statistics": patch
---

`Fft` runs the SIMD passes for prime factors 7, 11, 13 and 17 as well, so lengths built from them are 40–60% faster (4095 85 → 43 µs, 4352 127 → 50 µs).
