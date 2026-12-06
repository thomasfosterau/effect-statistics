---
"@thomasfosterau/effect-statistics": patch
---

Faster `Summary` reductions: `mean` and `moments` without weights run over a `Float64Array` in unrolled lanes (16× and 9× faster on a million values), `quantile` and `median` select by Floyd and Rivest's algorithm, `quantiles` selects the order statistics it needs instead of sorting (5× faster), and grouped sums no longer branch per row.
