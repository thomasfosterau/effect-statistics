import { it } from "@effect/vitest";
import * as Test from "../../src/Test.ts";

// The exact Spearman p-value at its largest n, as in a loop over many small samples.
const left = [1.2, 3.4, 2.2, 5.1, 4, 0.3, 2.9, 6.4, 1.7];
const right = [0.8, 2.9, 3.5, 4.1, 3, 1.1, 2.2, 3.9, 5.6];
let sink = 0;

it("Classical tests", async ({ bench }) => {
  await bench.compare(
    bench("spearmanTest exact (9)", () => {
      sink += Test.spearmanTest(left, right).pValue;
    }),
    bench("spearmanTest t approximation (9)", () => {
      sink += Test.spearmanTest(left, right, { exact: false }).pValue;
    }),
  );
  return sink;
});
