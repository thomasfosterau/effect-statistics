---
"@thomasfosterau/effect-statistics": patch
---

`Fft` is 20–40% faster on lengths with a prime factor above 13: the generic radix pass reads tabulated roots two rows at a time, and Bluestein's inner length is the cheapest smooth size rather than the smallest.
