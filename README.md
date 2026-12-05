# effect-statistics

An experimental statistics library for [Effect](https://effect.website): probability distributions and sampling first, then descriptive statistics, linear algebra, optimisation, Monte Carlo and models.

> [!CAUTION]
> Experimental and pre-1.0, largely written with Claude Code. Nothing is published yet, and the API will change.

| Package                                                           | What it is                                       |
| ----------------------------------------------------------------- | ------------------------------------------------ |
| [`@thomasfosterau/effect-statistics`](packages/effect-statistics) | Distributions: sampling, in bulk or as an Effect |

```ts
import { Distribution } from "@thomasfosterau/effect-statistics";
import { Effect, Random } from "effect";

// A thousand vote shares for three parties, reproducibly.
const shares = Distribution.dirichlet([45, 35, 20]);
const draws = Effect.map(Effect.service(Random.Random), (random) => {
  const source = Distribution.fromRandom(random);
  return Array.from({ length: 1000 }, () => shares.sample(source));
}).pipe(Random.withSeed("election"));
```

Any `{ nextDouble(): number }` is a source of randomness, so the seeded generators in [effect-ext](https://github.com/thomasfosterau/effect-ext)'s `Random` (Philox, PCG32) plug straight in. See [docs/CONTRIBUTING.md](docs/CONTRIBUTING.md) to contribute; agents also read [AGENTS.md](AGENTS.md).

## License

[MIT](LICENSE.md)
