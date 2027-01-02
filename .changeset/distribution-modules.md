---
"@thomasfosterau/effect-statistics": patch
---

The `Distribution` and `Mrp` examples draw from a seeded source instead of `Math.random`, and `Mrp`'s shows a run on Effect's `Random` service, reproducible with `Random.withSeed`. Inside the package, the distribution families and the linear algebra kernels are now separate modules; the public API is unchanged.
