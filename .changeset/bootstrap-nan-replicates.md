---
"@thomasfosterau/effect-statistics": patch
---

`Resample.interval` and `bootstrap` return `NaN` bounds when a replicate is `NaN`, where they used to return ordinary-looking finite ones. The infinite bound of a one-sided interval stays.
