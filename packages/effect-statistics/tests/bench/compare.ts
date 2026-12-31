/**
 * Compares two sets of `vp run bench` JSON reports and prints a Markdown
 * comment: `node tests/bench/compare.ts <base dir> <head dir>`. Each directory
 * holds one report per round. A benchmark's time is its fastest round, and the
 * spread between rounds is its noise: a change must exceed both sides' noise.
 */
import { readdirSync, readFileSync } from "node:fs";
import { cpus } from "node:os";
import { join } from "node:path";
import { argv, env, version } from "node:process";
import * as Array from "effect/Array";
import * as Console from "effect/Console";
import * as Effect from "effect/Effect";
import * as Option from "effect/Option";
import * as Order from "effect/Order";
import * as Record from "effect/Record";
import * as Schema from "effect/Schema";

const Report = Schema.fromJsonString(
  Schema.Struct({
    testResults: Schema.Array(
      Schema.Struct({
        assertionResults: Schema.Array(
          Schema.Struct({
            fullName: Schema.String,
            benchmarks: Schema.optional(
              Schema.Array(
                Schema.Struct({
                  tasks: Schema.Array(
                    Schema.Struct({
                      name: Schema.String,
                      latency: Schema.Struct({ p50: Schema.Finite, rme: Schema.Finite }),
                    }),
                  ),
                }),
              ),
            ),
          }),
        ),
      }),
    ),
  }),
);

/** One benchmark in one round. */
interface Timing {
  readonly group: string;
  readonly name: string;
  /** The median time per call, in milliseconds. */
  readonly median: number;
  /** The relative margin of error of the mean, in percent. */
  readonly rme: number;
}

/** One benchmark over every round on one side. */
interface Summary {
  readonly group: string;
  readonly name: string;
  /** The fastest round's median time per call, in milliseconds. */
  readonly median: number;
  /**
   * How far the rounds spread (the middle round / fastest − 1, so one cold or
   * interrupted round doesn't count), or a single round's margin of error if
   * larger: what an unchanged benchmark moves by.
   */
  readonly noise: number;
}

interface Row {
  readonly group: string;
  readonly name: string;
  readonly base: Option.Option<Summary>;
  readonly head: Option.Option<Summary>;
  /** `head / base − 1`, when both sides ran it. */
  readonly change: Option.Option<number>;
}

const timingsOf = (file: string): ReadonlyArray<Timing> =>
  Array.flatMap(Schema.decodeSync(Report)(readFileSync(file, "utf8")).testResults, (result) =>
    Array.flatMap(result.assertionResults, (test) =>
      Array.flatMap(test.benchmarks ?? [], (benchmark) =>
        Array.map(benchmark.tasks, (task) => ({
          group: test.fullName,
          name: task.name,
          median: task.latency.p50,
          rme: task.latency.rme,
        })),
      ),
    ),
  );

const keyOf = (benchmark: { readonly group: string; readonly name: string }) =>
  `${benchmark.group}\u0000${benchmark.name}`;

const summarise = (dir: string): Record.ReadonlyRecord<string, Summary> => {
  const files: ReadonlyArray<string> = readdirSync(dir);
  const rounds = Array.groupBy(
    Array.flatMap(
      Array.filter(files, (file) => file.endsWith(".json")),
      (file: string) => timingsOf(join(dir, file)),
    ),
    keyOf,
  );
  return Record.map(rounds, (timings) => {
    const medians = Array.sort(
      Array.map(timings, (timing) => timing.median),
      Order.Number,
    );
    const fastest = Array.headNonEmpty(medians);
    const middle = medians[Math.floor(medians.length / 2)] ?? fastest;
    const first = Array.headNonEmpty(timings);
    return {
      group: first.group,
      name: first.name,
      median: fastest,
      noise: Math.max(middle / fastest - 1, first.rme / 100),
    };
  });
};

// Editing a module can move V8's inlining and code layout, shifting an
// unchanged function by around 10% in every round alike, which the spread
// between rounds can't see; below 15% a change is within that.
const threshold = Number(env["BENCH_THRESHOLD"] ?? "0.15");

const significant = (row: Row) =>
  Option.match(Option.all([row.change, row.base, row.head]), {
    onNone: () => false,
    onSome: ([change, base, head]) =>
      Math.abs(change) > Math.max(threshold, base.noise + head.noise),
  });

const formatTime = (ms: number) =>
  ms >= 1000
    ? `${(ms / 1000).toFixed(2)} s`
    : ms >= 1
      ? `${ms.toFixed(2)} ms`
      : `${(ms * 1000).toFixed(1)} µs`;

const percent = (value: number) => `${(value * 100).toFixed(1)}%`;

const marker = (row: Row) =>
  Option.match(row.change, {
    onNone: () => (Option.isNone(row.base) ? "🆕 new" : "removed"),
    onSome: (change) => {
      const text = `${change > 0 ? "+" : ""}${percent(change)}`;
      return significant(row) ? `${change > 0 ? "🔴" : "🟢"} ${text}` : text;
    },
  });

const cell = (summary: Option.Option<Summary>) =>
  Option.match(summary, {
    onNone: () => "–",
    onSome: (source) => `${formatTime(source.median)} ±${percent(source.noise)}`,
  });

const tableOf = (rows: ReadonlyArray<Row>) => [
  "| Benchmark | trunk | PR | Change |",
  "| --- | ---: | ---: | ---: |",
  ...Array.map(
    rows,
    (row) =>
      `| ${row.group} › ${row.name} | ${cell(row.base)} | ${cell(row.head)} | ${marker(row)} |`,
  ),
];

const [baseDir = "results/base", headDir = "results/head"] = argv.slice(2);
const base = summarise(baseDir);
const head = summarise(headDir);

// Every benchmark either side ran, in the PR's order.
const rows: ReadonlyArray<Row> = Array.map(
  Array.dedupeWith(
    [...Record.values(head), ...Record.values(base)],
    (left, right) => keyOf(left) === keyOf(right),
  ),
  (summary) => {
    const firstOption = Record.get(base, keyOf(summary));
    const secondOption = Record.get(head, keyOf(summary));
    return {
      group: summary.group,
      name: summary.name,
      base: firstOption,
      head: secondOption,
      change: Option.map(
        Option.all([firstOption, secondOption]),
        ([other, h]) => h.median / other.median - 1,
      ),
    };
  },
);

const changed = Array.sort(
  Array.filter(rows, significant),
  Order.mapInput(Order.Number, (row: Row) => -Math.abs(Option.getOrElse(row.change, () => 0))),
);
const slower = Array.filter(changed, (row) => Option.exists(row.change, (code) => code > 0)).length;
const bar = `${(threshold * 100).toFixed(0)}%`;

const lines = [
  "<!-- benchmark-comparison -->",
  "### Benchmarks against trunk",
  "",
  Array.isReadonlyArrayEmpty(changed)
    ? `No benchmark moved by more than ${bar} and its noise.`
    : `${slower} slower and ${changed.length - slower} faster by more than ${bar} and their noise.`,
  "",
  ...(Array.isReadonlyArrayEmpty(changed) ? [] : [...tableOf(changed), ""]),
  "<details><summary>All benchmarks</summary>",
  "",
  ...tableOf(rows),
  "",
  "</details>",
  "",
  `<sub>Median time per call in the fastest of ${env["BENCH_ROUNDS"] ?? "several"} rounds, alternating trunk and the PR on one runner (${cpus()[0]?.model ?? "unknown CPU"}, Node ${version}). ± is the noise: the spread between rounds, or one round's margin of error.</sub>`,
];

Effect.runSync(Console.log(lines.join("\n")));
