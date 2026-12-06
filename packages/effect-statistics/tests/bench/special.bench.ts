import { it } from "@effect/vitest";
import * as Special from "../../src/Special.ts";

// Each benchmark evaluates a function over the same 1,000 points. The loops
// are written out rather than shared, so each call site stays monomorphic.
const points = Float64Array.from({ length: 1000 }, (_, i) => (i + 0.5) / 1000);
let sink = 0;

it("Special", async ({ bench }) => {
  await bench.compare(
    bench("logGamma", () => {
      for (const p of points) sink += Special.logGamma(p * 50);
    }),
    bench("digamma", () => {
      for (const p of points) sink += Special.digamma(p * 50);
    }),
    bench("gammaP (a = 5)", () => {
      for (const p of points) sink += Special.gammaP(5, p * 10);
    }),
    bench("betaI (2, 3)", () => {
      for (const p of points) sink += Special.betaI(2, 3, p);
    }),
    bench("betaIInverse (2, 3)", () => {
      for (const p of points) sink += Special.betaIInverse(2, 3, p);
    }),
    bench("erf", () => {
      for (const p of points) sink += Special.erf(4 * p - 2);
    }),
    bench("normalQuantile", () => {
      for (const p of points) sink += Special.normalQuantile(p);
    }),
  );
  return sink;
});
