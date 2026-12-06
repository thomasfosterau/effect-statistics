---
"@thomasfosterau/effect-statistics": patch
---

Matrix products (`Linalg.multiply` and every model that multiplies matrices) run in a WebAssembly SIMD kernel where the runtime allows it: about 3× faster than the JS kernel, and 10× faster than 0.1.0 at 100 × 100. Where WebAssembly can't compile at runtime, as on Cloudflare Workers, the JS kernel runs instead. Both give bit-for-bit identical results.
