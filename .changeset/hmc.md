---
"@thomasfosterau/effect-statistics": minor
---

Add Hamiltonian samplers to `Mcmc`: `nuts` (multinomial NUTS with the generalised U-turn criterion) and `hmc`, with Stan's step-size heuristic, dual averaging and windowed diagonal or dense metric adaptation; and `gibbs`, which composes `nutsUpdate`, `sliceUpdate` and `conditionalUpdate` by block.
