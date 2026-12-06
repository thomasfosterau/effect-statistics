/**
 * Turns the harnesses' results into a Markdown table:
 * `node tests/peers/report.ts <results dir>`. Each cell is a library's time per
 * call and how many times effect-statistics' time it is; ⚠️ marks a result
 * that doesn't agree with effect-statistics', so the cases compare like work.
 */
import { readdirSync, readFileSync } from "node:fs";
import { cpus } from "node:os";
import { join } from "node:path";
import { argv } from "node:process";
import * as Arr from "effect/Array";
import * as Console from "effect/Console";
import * as Effect from "effect/Effect";
import * as Option from "effect/Option";
import * as Order from "effect/Order";
import * as Schema from "effect/Schema";

const Run = Schema.fromJsonString(
  Schema.Struct({
    library: Schema.String,
    version: Schema.String,
    results: Schema.Array(
      Schema.Struct({
        case: Schema.String,
        ms: Schema.Finite,
        value: Schema.OptionFromNullOr(Schema.Finite),
      }),
    ),
  }),
);
type Run = typeof Run.Type;

const ours = "effect-statistics";
// Iterative methods stop at their own tolerances; everything else should agree closely.
const tolerance = (name: string) => (name.startsWith("optimise.") ? 1e-4 : 1e-8);

const [dir = "results"] = argv.slice(2);
const files: ReadonlyArray<string> = readdirSync(dir);
const runs = Arr.sort(
  Arr.map(
    Arr.filter(files, (file) => file.endsWith(".json")),
    (file: string) => Schema.decodeSync(Run)(readFileSync(join(dir, file), "utf8")),
  ),
  // effect-statistics first, then the others by name.
  Order.mapInput(
    Order.Tuple([Order.Boolean, Order.String]),
    (run: Run) => [run.library !== ours, run.library] as const,
  ),
);

const resultOf = (run: Run, name: string) =>
  Arr.findFirst(run.results, (result) => result.case === name);

const formatTime = (ms: number) =>
  ms >= 1000
    ? `${(ms / 1000).toFixed(2)} s`
    : ms >= 1
      ? `${ms.toFixed(2)} ms`
      : `${(ms * 1000).toFixed(1)} µs`;

const reference = Arr.findFirst(runs, (run) => run.library === ours);
const names = Option.match(reference, {
  onNone: () => Arr.dedupe(Arr.flatMap(runs, (run) => Arr.map(run.results, (r) => r.case))),
  onSome: (run) => Arr.map(run.results, (r) => r.case),
});

const agrees = (name: string, value: Option.Option<number>, expected: Option.Option<number>) =>
  Option.match(Option.all([value, expected]), {
    onNone: () => true,
    onSome: ([v, e]) => Math.abs(v - e) <= tolerance(name) * Math.max(1, Math.abs(e)),
  });

const row = (name: string) => {
  const base = Option.flatMap(reference, (run) => resultOf(run, name));
  const times = Arr.map(runs, (run) => Option.map(resultOf(run, name), (r) => r.ms));
  const fastest = Arr.reduce(times, Number.POSITIVE_INFINITY, (min, t) =>
    Option.match(t, { onNone: () => min, onSome: (ms) => Math.min(min, ms) }),
  );
  const cells = Arr.map(runs, (run) =>
    Option.match(resultOf(run, name), {
      onNone: () => "–",
      onSome: (result) => {
        const time = formatTime(result.ms);
        const shown = result.ms === fastest ? `**${time}**` : time;
        return Option.match(base, {
          onNone: () => shown,
          onSome: (b) =>
            run.library === ours
              ? shown
              : `${shown} · ${(result.ms / b.ms).toFixed(2)}×${agrees(name, result.value, b.value) ? "" : " ⚠️"}`,
        });
      },
    }),
  );
  return `| ${name} | ${cells.join(" | ")} |`;
};

// The geometric mean over the shared cases of a library's time over ours.
const geometricMean = (run: Run) =>
  Option.flatMap(reference, (ref) => {
    const ratios = Arr.getSomes(
      Arr.map(ref.results, (b) => Option.map(resultOf(run, b.case), (r) => Math.log(r.ms / b.ms))),
    );
    return Arr.isReadonlyArrayNonEmpty(ratios)
      ? Option.some(Math.exp(Arr.reduce(ratios, 0, (s, x) => s + x) / ratios.length))
      : Option.none();
  });

const overall = Arr.getSomes(
  Arr.map(
    Arr.filter(runs, (run) => run.library !== ours),
    (run) => Option.map(geometricMean(run), (g) => `${run.library} ${g.toFixed(2)}×`),
  ),
);

const lines = [
  "### effect-statistics against Python, R and Julia",
  "",
  "Each cell is the median time per call, then that time as a multiple of effect-statistics': below 1× the other library is faster. The fastest in each row is bold. ⚠️ marks a result that disagrees with effect-statistics', so that case isn't comparing like work.",
  "",
  ...(Arr.isReadonlyArrayEmpty(overall)
    ? []
    : [`Geometric mean over all cases: ${overall.join(", ")}.`, ""]),
  `| Case | ${Arr.map(runs, (run) => run.library).join(" | ")} |`,
  `| --- | ${Arr.map(runs, () => "---:").join(" | ")} |`,
  ...Arr.map(names, row),
  "",
  ...Arr.map(runs, (run) => `- **${run.library}**: ${run.version}`),
  `- One runner (${cpus()[0]?.model ?? "unknown CPU"}), one thread each: BLAS, FFTW and OpenMP are pinned to a single thread.`,
];

Effect.runSync(Console.log(lines.join("\n")));
