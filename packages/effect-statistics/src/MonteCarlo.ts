/**
 * Monte Carlo simulation of independent draws. Each draw takes its own
 * random stream, keyed by the draw's index, so a run split into slices (one
 * per worker, say) gives exactly the draws of a single run.
 *
 * @example
 * ```ts
 * import * as Random from "@thomasfosterau/effect-ext/Random"
 * import * as Draws from "@thomasfosterau/effect-statistics/Draws"
 * import * as MonteCarlo from "@thomasfosterau/effect-statistics/MonteCarlo"
 *
 * // π from the share of uniform points inside the unit circle.
 * const run = MonteCarlo.run({
 *   draws: 10_000,
 *   parameters: ["inside"],
 *   stream: (draw) => Random.philox(2026, { stream: draw }),
 *   step: (source, out) => {
 *     out[0] = Math.hypot(source.nextDouble(), source.nextDouble()) < 1 ? 4 : 0
 *   },
 * })
 * Draws.summarise(run)[0]?.mean // ≈ 3.14
 * ```
 *
 * @since 0.2.0
 */
import * as Arr from "effect/Array";
import * as Result from "effect/Result";
import type { Source } from "./Distribution.ts";
import * as Draws from "./Draws.ts";
import * as Summary from "./internal/summary.ts";
import { NotConvergedError } from "./Optimise.ts";

/**
 * A simulation: how many draws, the names of what each draw records, a
 * random stream for each draw, and the step that fills one draw's row.
 *
 * @category models
 * @since 0.2.0
 */
export interface Simulation {
  /** The names of the values each draw writes, in row order. */
  readonly parameters: ReadonlyArray<string>;
  /**
   * The random stream for draw `i`. Key it by `i` alone (for instance
   * effect-ext's `Random.philox(seed, { stream: i })`), so a draw is the same
   * however the run is split.
   */
  readonly stream: (draw: number) => Source;
  /** Simulates draw `draw` from `source`, writing its values into `out`. */
  readonly step: (source: Source, out: Float64Array, draw: number) => void;
}

/**
 * A simulation run for a fixed number of draws, optionally starting at draw
 * `from` (to run one slice of a larger run).
 *
 * @category models
 * @since 0.2.0
 */
export interface RunOptions extends Simulation {
  readonly draws: number;
  /** The first draw's index. Default 0. */
  readonly from?: number;
}

/**
 * Runs `draws` draws (from index `from`) into one chain of `Draws`.
 * `run({ ...s, draws: 500, from: 0 })` joined with `run({ ...s, draws: 500,
 * from: 500 })` by `Draws.concat` equals `run({ ...s, draws: 1000 })`.
 *
 * @example
 * ```ts
 * import * as Random from "@thomasfosterau/effect-ext/Random"
 * import * as MonteCarlo from "@thomasfosterau/effect-statistics/MonteCarlo"
 *
 * MonteCarlo.run({
 *   draws: 1000,
 *   parameters: ["u"],
 *   stream: (draw) => Random.philox(1, { stream: draw }),
 *   step: (source, out) => {
 *     out[0] = source.nextDouble()
 *   },
 * }).draws // 1000
 * ```
 *
 * @category running
 * @since 0.2.0
 */
export const run = (options: RunOptions): Draws.Draws => {
  const k = options.parameters.length;
  const from = options.from ?? 0;
  const out = Draws.make(1, options.draws, options.parameters);
  Arr.forEach(Arr.range(0, options.draws - 1), (i) => {
    if (i >= options.draws) return;
    const draw = from + i;
    options.step(options.stream(draw), out.data.subarray(i * k, (i + 1) * k), draw);
  });
  return out;
};

/**
 * How precisely to estimate, for `runUntil`.
 *
 * @category models
 * @since 0.2.0
 */
export interface PrecisionOptions extends Simulation {
  /** The parameter whose mean to pin down. */
  readonly parameter: string;
  /** The standard error of its mean to reach: `sd / √n` over the independent draws. */
  readonly standardError: number;
  /** Draws per batch between checks. Default 1000. */
  readonly batch?: number;
  /** Give up after this many draws. Default 1,000,000. */
  readonly maxDraws?: number;
}

/**
 * Runs batches of draws until the mean of `parameter` has the requested
 * standard error, then stops. The draws taken are those of `run` with the
 * same simulation, so a result is reproducible. Fails with a
 * `NotConvergedError` after `maxDraws` draws.
 *
 * @example
 * ```ts
 * import * as Random from "@thomasfosterau/effect-ext/Random"
 * import * as MonteCarlo from "@thomasfosterau/effect-statistics/MonteCarlo"
 *
 * MonteCarlo.runUntil({
 *   parameters: ["u"],
 *   parameter: "u",
 *   standardError: 0.001,
 *   stream: (draw) => Random.philox(1, { stream: draw }),
 *   step: (source, out) => {
 *     out[0] = source.nextDouble()
 *   },
 * })
 * ```
 *
 * @category running
 * @since 0.2.0
 */
export const runUntil = (
  options: PrecisionOptions,
): Result.Result<Draws.Draws, NotConvergedError> => {
  const batch = options.batch ?? 1000;
  const maxDraws = options.maxDraws ?? 1_000_000;
  const p = options.parameters.indexOf(options.parameter);
  if (p < 0) throw new Draws.DrawsError({ reason: `no parameter ${options.parameter}` });
  const k = options.parameters.length;
  const loop = (
    parts: ReadonlyArray<Draws.Draws>,
    moments: Summary.Accumulated,
    taken: number,
  ): Result.Result<Draws.Draws, NotConvergedError> => {
    const size = Math.min(batch, maxDraws - taken);
    const part = run({ ...options, draws: size, from: taken });
    const column = Float64Array.from({ length: size }, (_, i) => part.data[i * k + p] ?? 0);
    const merged = Summary.combine(moments, Summary.accumulate(column));
    const all = [...parts, part];
    const n = taken + size;
    const se = n > 1 ? Math.sqrt(merged.m2 / (n - 1) / n) : Infinity;
    if (se <= options.standardError) return Result.succeed(Draws.concat(all));
    if (n >= maxDraws) {
      return Result.fail(
        new NotConvergedError({
          method: "MonteCarlo.runUntil",
          reason: "maxIterations",
          iterations: n,
          value: se,
        }),
      );
    }
    return loop(all, merged, n);
  };
  return loop([], Summary.accumulate([]), 0);
};
