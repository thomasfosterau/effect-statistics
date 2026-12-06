---
"@thomasfosterau/effect-statistics": patch
---

`Fft` runs 2ᵃ3ᵇ5ᶜ lengths from 100 points up through WebAssembly SIMD passes, 30–50% faster (a 4096-point transform 61 → 35 µs). Where WebAssembly can't compile at runtime, such as on Cloudflare Workers, it runs the JS passes as before.
