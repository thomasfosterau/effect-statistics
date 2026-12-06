---
"@thomasfosterau/effect-statistics": patch
---

`Fft` is faster again, now 2–3× off NumPy rather than 18–70×: a mixed-radix Stockham kernel (unrolled radices 2, 3, 4, 5, 7, 8, 11 and 13) that reads typed-array inputs directly, Bluestein's chirp-z only for lengths with a large prime factor, and `convolve` over smooth transform lengths, or by the direct sum for short kernels.
