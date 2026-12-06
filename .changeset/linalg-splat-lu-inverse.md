---
"@thomasfosterau/effect-statistics": patch
---

Faster `Linalg.multiply`, `lu`, `solve` and `inverse`: the SIMD kernels load broadcast operands in one instruction, LU swaps rows by block copy, and `inverse` skips the half of `L⁻¹` that is zero. Results are bit-identical.
