import { it } from "@effect/vitest";
import * as Special from "../../src/Special.ts";

// Each benchmark evaluates a function over the same 1,000 points. The loops
// are written out rather than shared, so each call site stays monomorphic.
const points = Float64Array.from({ length: 1000 }, (_, row) => (row + 0.5) / 1000);
let sink = 0;

it("Special", async ({ bench }) => {
  await bench.compare(
    bench("logGamma", () => {
      for (const point of points) sink += Special.logGamma(point * 50);
    }),
    bench("digamma", () => {
      for (const point of points) sink += Special.digamma(point * 50);
    }),
    bench("gammaP (a = 5)", () => {
      for (const point of points) sink += Special.gammaP(5, point * 10);
    }),
    bench("betaI (2, 3)", () => {
      for (const point of points) sink += Special.betaI(2, 3, point);
    }),
    bench("betaIInverse (2, 3)", () => {
      for (const point of points) sink += Special.betaIInverse(2, 3, point);
    }),
    bench("erf", () => {
      for (const point of points) sink += Special.erf(4 * point - 2);
    }),
    bench("normalQuantile", () => {
      for (const point of points) sink += Special.normalQuantile(point);
    }),
  );
  return sink;
});
