# @thomasfosterau/effect-statistics

The core of [effect-statistics](../../README.md), with no native or platform dependencies, so it runs on every JavaScript runtime.

| Module         | What it holds                                                                                                 |
| -------------- | ------------------------------------------------------------------------------------------------------------- |
| `Distribution` | Normal, gamma, beta, Dirichlet, binomial, Poisson and categorical (alias table) distributions, to sample from |

A distribution is a value with `sample(source)` and, for numbers, `fill(source, typedArray)`, `mean` and `variance`. A source is anything with `nextDouble()`: effect-ext's `Random` generators, or Effect's `Random` service through `Distribution.fromRandom`. `Distribution.sample` and `Distribution.samples` run as Effects that draw from the `Random` service, so `Random.withSeed` (or effect-ext's `Random.withGenerator`) makes them reproducible.

```ts
import * as Distribution from "@thomasfosterau/effect-statistics/Distribution";

const source = { nextDouble: Math.random };
Distribution.binomial(1_000_000, 0.52).sample(source); // exact for any n
Distribution.categorical([0.45, 0.35, 0.2]).fill(source, new Uint8Array(10_000));
```

| Distribution  | Algorithm                                                                        |
| ------------- | -------------------------------------------------------------------------------- |
| `normal`      | Box–Muller; a fill uses both values of each pair                                 |
| `gamma`       | Marsaglia and Tsang, boosted by `U^(1/shape)` below shape 1                      |
| `beta`        | Jöhnk (in log space for tiny shapes) when both shapes are at most 1, else gammas |
| `binomial`    | Beta-distributed order statistics (Knuth) down to `n·p < 30`, then inversion     |
| `poisson`     | Multiplying uniforms below 10, Hörmann's PTRS from 10                            |
| `categorical` | Vose's alias table: one double per draw                                          |
| `dirichlet`   | Normalised gammas, or beta stick-breaking when every alpha is below 0.1          |

Each module is also importable by its own subpath, such as `@thomasfosterau/effect-statistics/Distribution`.
