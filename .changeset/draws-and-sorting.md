---
"@thomasfosterau/effect-statistics": patch
---

`Draws.summarise` ranks and sorts each parameter's draws once rather than once per diagnostic. `Summary.trimmedMean` and `winsorizedMean`, `Scoring.crpsDraws`, `Resample.interval`, `Fit.studentT` and the Kolmogorov–Smirnov, Anderson–Darling and Shapiro–Wilk tests sort typed arrays natively. Results are unchanged.
