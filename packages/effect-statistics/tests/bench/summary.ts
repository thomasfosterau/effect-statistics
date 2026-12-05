/**
 * Timings for the summary kernels over a million rows: run with
 * `node --experimental-strip-types tests/bench/summary.ts` from the package.
 */
import * as Arr from "effect/Array";
import * as Effect from "effect/Effect";
import * as Summary from "../../src/Summary.ts";
import { seeded } from "../helpers/source.ts";

const rows = 1_000_000;
const groups = 150;
const source = seeded(1);
const keys = Int32Array.from({ length: rows }, () => Math.floor(source.nextDouble() * groups));
const values = Float64Array.from({ length: rows }, () => source.nextDouble() * 100_000);

const time = (name: string, run: () => void, repeats = 10) =>
  Effect.sync(() => {
    run();
    const start = performance.now();
    Arr.forEach(Arr.range(1, repeats), run);
    return (performance.now() - start) / repeats;
  }).pipe(Effect.flatMap((ms) => Effect.logInfo(`${name.padEnd(28)} ${ms.toFixed(2)} ms`)));

const cases: ReadonlyArray<readonly [string, () => void]> = [
  [
    "groupMean",
    () => {
      Summary.groupMean(keys, values, groups);
    },
  ],
  [
    "groupQuantile (median)",
    () => {
      Summary.groupQuantile(keys, values, groups, 0.5);
    },
  ],
  [
    "moments",
    () => {
      Summary.moments(values);
    },
  ],
  [
    "median (selection)",
    () => {
      Summary.median(values);
    },
  ],
  [
    "quantiles (sort, 3 at once)",
    () => {
      Summary.quantiles(values, [0.1, 0.5, 0.9]);
    },
  ],
  [
    "gini",
    () => {
      Summary.gini(values);
    },
  ],
  [
    "histogram (auto)",
    () => {
      Summary.histogram(values);
    },
  ],
];

Effect.runSync(
  Effect.forEach(cases, ([name, run]) => time(name, run), { concurrency: 1, discard: true }),
);
