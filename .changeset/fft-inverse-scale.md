---
"@thomasfosterau/effect-statistics": patch
---

`Fft.inverse` scales by 1/n as the transform's result leaves WebAssembly memory rather than in a separate pass: 4096 points take about 28 µs, the same as `Fft.forward` (from 36).
