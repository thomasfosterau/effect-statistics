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
import * as Array from "effect/Array";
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
  const length = options.parameters.length;
  const from = options.from ?? 0;
  const out = Draws.make(1, options.draws, options.parameters);
  Array.forEach(Array.range(0, options.draws - 1), (row) => {
    if (row >= options.draws) return;
    const draw = from + row;
    options.step(options.stream(draw), out.data.subarray(row * length, (row + 1) * length), draw);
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
  const found = options.parameters.indexOf(options.parameter);
  if (found < 0) throw new Draws.DrawsError({ reason: `no parameter ${options.parameter}` });
  const length = options.parameters.length;
  const loop = (
    parts: ReadonlyArray<Draws.Draws>,
    moments: Summary.Accumulated,
    taken: number,
  ): Result.Result<Draws.Draws, NotConvergedError> => {
    const size = Math.min(batch, maxDraws - taken);
    const part = run({ ...options, draws: size, from: taken });
    const column = Float64Array.from(
      { length: size },
      (_, row) => part.data[row * length + found] ?? 0,
    );
    const merged = Summary.combine(moments, Summary.accumulate(column));
    const all = [...parts, part];
    const sum = taken + size;
    const se = sum > 1 ? Math.sqrt(merged.m2 / (sum - 1) / sum) : Infinity;
    if (se <= options.standardError) return Result.succeed(Draws.concat(all));
    if (sum >= maxDraws) {
      return Result.fail(
        new NotConvergedError({
          method: "MonteCarlo.runUntil",
          reason: "maxIterations",
          iterations: sum,
          value: se,
        }),
      );
    }
    return loop(all, merged, sum);
  };
  return loop([], Summary.accumulate([]), 0);
};

/**
 * Antithetic streams: draws `2k` and `2k + 1` share stream `k`, the second
 * reading `1 − u` for each `u` the first reads. For a monotone integrand the
 * pair's errors cancel. Average over pairs (an even number of draws).
 *
 * @example
 * ```ts
 * import * as Random from "@thomasfosterau/effect-ext/Random"
 * import * as MonteCarlo from "@thomasfosterau/effect-statistics/MonteCarlo"
 *
 * const stream = MonteCarlo.antithetic((k) => Random.philox(1, { stream: k }))
 * stream(0).nextDouble() + stream(1).nextDouble() // 1
 * ```
 *
 * @category variance reduction
 * @since 0.3.0
 */
export const antithetic =
  (stream: (draw: number) => Source) =>
  (draw: number): Source => {
    const source = stream(Math.floor(draw / 2));
    return draw % 2 === 0 ? source : { nextDouble: () => 1 - source.nextDouble() };
  };

/**
 * Stratified streams: draw `i`'s first uniform is confined to stratum
 * `i mod strata` of [0, 1), so each block of `strata` draws covers the first
 * dimension evenly; later uniforms are untouched.
 *
 * @example
 * ```ts
 * import * as Random from "@thomasfosterau/effect-ext/Random"
 * import * as MonteCarlo from "@thomasfosterau/effect-statistics/MonteCarlo"
 *
 * const stream = MonteCarlo.stratified((i) => Random.philox(1, { stream: i }), 4)
 * stream(2).nextDouble() // in [0.5, 0.75)
 * ```
 *
 * @category variance reduction
 * @since 0.3.0
 */
export const stratified =
  (stream: (draw: number) => Source, strata: number) =>
  (draw: number): Source => {
    const source = stream(draw);
    const state = { first: true };
    return {
      nextDouble: () => {
        const drawn = source.nextDouble();
        if (!state.first) return drawn;
        state.first = false;
        return ((draw % strata) + drawn) / strata;
      },
    };
  };

/**
 * An estimate of a mean and its standard error.
 *
 * @category models
 * @since 0.3.0
 */
export interface Estimate {
  readonly estimate: number;
  readonly standardError: number;
}

/**
 * The control-variate estimate of E[Y]: `ȳ − b(c̄ − E[C])` with the
 * variance-minimising `b = cov(Y, C) / var(C)` estimated from the draws,
 * where `C` is correlated with `Y` and its mean is known.
 *
 * @example
 * ```ts
 * import * as MonteCarlo from "@thomasfosterau/effect-statistics/MonteCarlo"
 *
 * const u = [0.1, 0.4, 0.35, 0.8, 0.95, 0.6]
 * // E[eᵁ] with U as the control, whose mean is 1/2.
 * MonteCarlo.controlVariate(u.map(Math.exp), u, 0.5).estimate // ≈ e − 1
 * ```
 *
 * @category variance reduction
 * @since 0.3.0
 */
export const controlVariate = (
  values: ArrayLike<number>,
  controls: ArrayLike<number>,
  controlMean: number,
): Estimate => {
  const count = values.length;
  const firstAccumulated = Summary.accumulate(values);
  const secondAccumulated = Summary.accumulate(controls);
  const covariance = Array.reduce(
    Array.range(0, count - 1),
    0,
    (total, row) =>
      total +
      ((values[row] ?? 0) - firstAccumulated.mean) *
        ((controls[row] ?? 0) - secondAccumulated.mean),
  );
  const quotient = covariance / secondAccumulated.m2;
  const adjusted = Array.reduce(Array.range(0, count - 1), 0, (total, row) => {
    const difference =
      (values[row] ?? 0) -
      firstAccumulated.mean -
      quotient * ((controls[row] ?? 0) - secondAccumulated.mean);
    return total + difference * difference;
  });
  return {
    estimate: firstAccumulated.mean - quotient * (secondAccumulated.mean - controlMean),
    standardError: Math.sqrt(adjusted / (count - 2) / count),
  };
};

/**
 * An importance-sampling estimate, with the effective sample size of its
 * weights.
 *
 * @category models
 * @since 0.3.0
 */
export interface ImportanceEstimate extends Estimate {
  readonly effectiveSampleSize: number;
}

/**
 * The importance-sampling estimate of E_p[f] from draws of a proposal q:
 * `values` are f at the draws and `logWeights` are log p/q there. Self-normalised
 * by default (p and q need only be known up to constants); otherwise
 * the plain average of weighted values. The effective sample size
 * (Σw)²/Σw² shows when a few draws dominate.
 *
 * @example
 * ```ts
 * import * as MonteCarlo from "@thomasfosterau/effect-statistics/MonteCarlo"
 *
 * MonteCarlo.importance([1.2, 0.4, 2.0], [-0.1, 0.3, -0.6]).effectiveSampleSize
 * ```
 *
 * @category variance reduction
 * @since 0.3.0
 */
export const importance = (
  values: ArrayLike<number>,
  logWeights: ArrayLike<number>,
  options: { readonly selfNormalised?: boolean } = {},
): ImportanceEstimate => {
  const count = values.length;
  const indices = Array.range(0, count - 1);
  const shift =
    options.selfNormalised === false
      ? 0
      : Array.reduce(indices, Number.NEGATIVE_INFINITY, (result, index) =>
          Math.max(result, logWeights[index] ?? 0),
        );
  const weights = Float64Array.from(logWeights, (index) => Math.exp(index - shift));
  const total = Array.reduce(globalThis.Array.from(weights), 0, (result, value) => result + value);
  const squares = Array.reduce(
    globalThis.Array.from(weights),
    0,
    (result, value) => result + value * value,
  );
  const effectiveSampleSize = (total * total) / squares;
  if (options.selfNormalised === false) {
    const terms = Float64Array.from(weights, (wi, row) => wi * (values[row] ?? 0));
    const accumulated = Summary.accumulate(terms);
    return {
      estimate: accumulated.mean,
      standardError: Math.sqrt(accumulated.m2 / (count - 1) / count),
      effectiveSampleSize,
    };
  }
  const estimate =
    Array.reduce(
      indices,
      0,
      (result, index) => result + (weights[index] ?? 0) * (values[index] ?? 0),
    ) / total;
  const variance = Array.reduce(
    indices,
    0,
    (result, index) =>
      result + ((weights[index] ?? 0) / total) ** 2 * ((values[index] ?? 0) - estimate) ** 2,
  );
  return { estimate, standardError: Math.sqrt(variance), effectiveSampleSize };
};
