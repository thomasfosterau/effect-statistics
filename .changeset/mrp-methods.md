---
"@thomasfosterau/effect-statistics": minor
---

Add `nuts`, `advi` and `pathfinder` to `Mrp.Method`, so an MRP model can be fitted with NUTS or a variational approximation by changing only its config. `Mrp.Estimates`' `method` can now hold those names too, so an exhaustive match on either needs the new cases.
