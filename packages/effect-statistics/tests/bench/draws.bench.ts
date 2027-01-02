import { it } from "@effect/vitest";
import * as Draws from "../../src/Draws.ts";
import * as Resample from "../../src/Resample.ts";
import * as Scoring from "../../src/Scoring.ts";
import { seeded } from "../helpers/source.ts";

// Stan's default 4 chains × 1000 draws, each autocorrelated.
const source = seeded(5);
const chain = () => {
  const values = new Float64Array(1000);
  for (let step = 1; step < values.length; step++) {
    values[step] = 0.5 * (values[step - 1] ?? 0) + source.nextDouble() - 0.5;
  }
  return values;
};
const draws = Draws.fromChains(
  ["x"],
  Array.from({ length: 4 }, () => [chain()]),
);
const pooled = Draws.values(draws, "x");
let sink = 0;

it("Draws", async ({ bench }) => {
  await bench.compare(
    bench("Draws.summarise (4 × 1000)", () => {
      sink += Draws.summarise(draws)[0]?.rhat ?? 0;
    }),
    bench("Draws.rhat (4 × 1000)", () => {
      sink += Draws.rhat(draws, "x");
    }),
    bench("Scoring.crpsDraws (4000)", () => {
      sink += Scoring.crpsDraws(pooled, 0.1);
    }),
    bench("Resample.interval percentile (4000)", () => {
      sink += Resample.interval(pooled, 0).lower;
    }),
  );
  return sink;
});
