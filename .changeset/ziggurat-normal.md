---
"@thomasfosterau/effect-statistics": patch
---

Normal draws use Marsaglia and Tsang's ziggurat (256 layers, as NumPy) instead of Box–Muller: twice as fast, and 1.5–1.7× faster gamma, beta, Student t, chi-squared and Dirichlet draws, which are built on it. Seeded draws from these distributions (and the samplers built on them, such as `Mcmc`) change.
