---
"@thomasfosterau/effect-statistics": patch
---

`Fft` is 6–11× faster: cached twiddle and bit-reversal plans with a radix-4 kernel, real transforms through a half-length complex transform, cached Bluestein chirps, and real-FFT convolution. Results agree with NumPy to within 2e-15 relative.
