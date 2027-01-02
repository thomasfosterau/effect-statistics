import { it } from "@effect/vitest";
import * as Summary from "../../src/Summary.ts";
import { seeded } from "../helpers/source.ts";

// The summary kernels over a million rows in 150 groups.
const rows = 1_000_000;
const groups = 150;
const source = seeded(1);
const keys = Int32Array.from({ length: rows }, () => Math.floor(source.nextDouble() * groups));
const values = Float64Array.from({ length: rows }, () => source.nextDouble() * 100_000);
// The robust means sort: a smaller sample keeps their rounds short.
const sample = values.slice(0, 100_000);
let sink = 0;

it("Summary", async ({ bench }) => {
  await bench.compare(
    bench("groupMean", () => {
      sink += Summary.groupMean(keys, values, groups)[0] ?? 0;
    }),
    bench("groupQuantile (median)", () => {
      sink += Summary.groupQuantile(keys, values, groups, 0.5)[0] ?? 0;
    }),
    bench("moments", () => {
      sink += Summary.moments(values).m2;
    }),
    bench("median (selection)", () => {
      sink += Summary.median(values);
    }),
    bench("quantiles (sort, 3 at once)", () => {
      sink += Summary.quantiles(values, [0.1, 0.5, 0.9])[0] ?? 0;
    }),
    bench("trimmedMean", () => {
      sink += Summary.trimmedMean(sample, 0.1);
    }),
    bench("gini", () => {
      sink += Summary.gini(values);
    }),
    bench("histogram (auto)", () => {
      sink += Summary.histogram(values).counts[0] ?? 0;
    }),
  );
  return sink;
});
