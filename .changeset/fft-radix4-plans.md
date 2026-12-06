---
"@thomasfosterau/effect-statistics": patch
---

`Fft` is 6–30× faster: a mixed-radix Stockham kernel (unrolled radices 2, 3, 4, 5, 7, 8, 11 and 13) with cached plans, Bluestein's chirp-z only for lengths with a large prime factor, real transforms through a half-length complex transform, and real-FFT convolution. Results agree with NumPy to within 1e-15 relative.
