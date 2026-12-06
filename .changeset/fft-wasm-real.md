---
"@thomasfosterau/effect-statistics": patch
---

`Fft.realForward`, `Fft.realInverse` and `Fft.convolve` pack and unpack real signals in WebAssembly SIMD around the complex transform: `realForward` and `realInverse` of 4096 points take about 18 µs (from 23 and 33), and `convolve` of 4096 by 257 points 76 µs (from 110).
