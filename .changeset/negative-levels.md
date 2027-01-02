---
"@thomasfosterau/effect-statistics": minor
---

**Breaking:** a negative group level is now an error in `Multilevel` (`predict` included), `Mcmc` and `Mrp`, rather than a row without a group. Drop those rows, or give them a level of their own. In `Multilevel.predict`, a level past those the fit saw still contributes no effect.
