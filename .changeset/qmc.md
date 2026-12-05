---
"@thomasfosterau/effect-statistics": minor
---

New `Qmc` module: Sobol (up to 1024 dimensions, optionally scrambled) and Halton sequences, Latin hypercube samples and discrepancy measures, matching SciPy's `qmc`, and `stream` to drive `MonteCarlo.run` with quasi-random points. `MonteCarlo` gains variance reduction: `antithetic` and `stratified` streams, `controlVariate` and `importance` estimates.
