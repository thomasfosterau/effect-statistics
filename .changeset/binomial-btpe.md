---
"@thomasfosterau/effect-statistics": patch
---

`Distribution.binomial` samples by BTPE (Kachitvichyanukul and Schmeiser, as NumPy and R do) when `n · min(p, 1 − p) ≥ 30`, set up once per distribution: 6× faster at `n = 1000` and constant time for any `n`, instead of splitting `n` by beta order statistics. Seeded binomial draws (and those of `betaBinomial` and `multinomial`) change.
