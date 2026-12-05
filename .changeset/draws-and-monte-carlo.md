---
"@thomasfosterau/effect-statistics": minor
---

Add `Draws` (chains × draws × named parameters: central and highest-density intervals, event probabilities, count distributions, and rank-normalised split R-hat, bulk and tail effective sample sizes and Monte Carlo standard errors as R's `posterior` computes them) and `MonteCarlo` (simulation into `Draws` with a random stream keyed by each draw, so slices of a run reproduce the whole, and `runUntil` to stop at a target standard error).
