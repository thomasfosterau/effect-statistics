/**
 * Draws from a simulation or a posterior: chains × draws × named parameters
 * in one `Float64Array`, with the summaries forecasts report (intervals, the
 * probability of an event, the distribution of a count) and the convergence
 * diagnostics of the `posterior` R package (rank-normalised split R-hat, bulk
 * and tail effective sample sizes, Monte Carlo standard errors).
 *
 * @example
 * ```ts
 * import * as Draws from "@thomasfosterau/effect-statistics/Draws"
 *
 * const d = Draws.fromRows(["seats"], [[74], [77], [79], [76], [81]])
 * Draws.probability(d, (row) => (row[0] ?? 0) >= 76) // 0.8
 * ```
 *
 * @since 0.2.0
 */
import * as Array from "effect/Array";
import * as Predicate from "effect/Predicate";
import * as Schema from "effect/Schema";
import * as Kernel from "./internal/draws.ts";
import * as Summary from "./internal/summary.ts";

/**
 * Draws of named parameters from one or more chains. `data` holds one row of
 * `parameters.length` values per draw, chain after chain.
 *
 * @category models
 * @since 0.2.0
 */
export interface Draws {
  readonly chains: number;
  /** Draws per chain. */
  readonly draws: number;
  /** The parameters' names, one per column. */
  readonly parameters: ReadonlyArray<string>;
  /** `chains × draws × parameters`, row-major. */
  readonly data: Float64Array;
}

/**
 * The shapes disagree, or a parameter is unknown: a defect in the caller.
 *
 * @example
 * ```ts
 * import * as Draws from "@thomasfosterau/effect-statistics/Draws"
 *
 * Draws.make(1, 2, ["a"], new Float64Array(3)) // throws a DrawsError
 * ```
 *
 * @category errors
 * @since 0.2.0
 */
export class DrawsError extends Schema.TaggedError<DrawsError, { readonly brand: unique symbol }>()(
  "DrawsError",
  {
    /** What was wrong. */
    reason: Schema.String,
  },
) {
  /** The reason. */
  override get message(): string {
    return this.reason;
  }
}

const require = (condition: boolean, reason: string): void => {
  if (!condition) throw new DrawsError({ reason });
};

/**
 * Wraps `data` (or zeros) as draws. Throws a `DrawsError` when its length is
 * not `chains × draws × parameters.length`.
 *
 * @example
 * ```ts
 * import * as Draws from "@thomasfosterau/effect-statistics/Draws"
 *
 * const d = Draws.make(4, 1000, ["mu", "sigma"])
 * d.data.length // 8000
 * ```
 *
 * @category constructors
 * @since 0.2.0
 */
export const make = (
  chains: number,
  draws: number,
  parameters: ReadonlyArray<string>,
  data?: Float64Array,
): Draws => {
  const size = chains * draws * parameters.length;
  require(Number.isInteger(chains) &&
    chains >= 1 &&
    Number.isInteger(draws) &&
    draws >= 0, "chains must be a positive integer and draws a non-negative one");
  require(data === undefined || data.length === size, `needs ${size} values, got ${data?.length}`);
  return { chains, draws, parameters, data: data ?? new Float64Array(size) };
};

/**
 * One chain of draws from rows of parameter values.
 *
 * @example
 * ```ts
 * import * as Draws from "@thomasfosterau/effect-statistics/Draws"
 *
 * Draws.fromRows(["a", "b"], [[1, 2], [3, 4]]).draws // 2
 * ```
 *
 * @category constructors
 * @since 0.2.0
 */
export const fromRows = (
  parameters: ReadonlyArray<string>,
  rows: ReadonlyArray<ArrayLike<number>>,
): Draws => {
  const k = parameters.length;
  require(Array.every(rows, (r) => r.length === k), `every row needs ${k} values`);
  const data = new Float64Array(rows.length * k);
  Array.forEach(rows, (r, i) => data.set(globalThis.Array.from(r), i * k));
  return make(1, rows.length, parameters, data);
};

/**
 * Draws from chains given as columns: `chains[c][p]` holds parameter `p`'s
 * draws in chain `c`.
 *
 * @example
 * ```ts
 * import * as Draws from "@thomasfosterau/effect-statistics/Draws"
 *
 * const d = Draws.fromChains(["mu"], [[[0.1, 0.2, 0.3]], [[0.2, 0.1, 0.4]]])
 * d.chains // 2
 * ```
 *
 * @category constructors
 * @since 0.2.0
 */
export const fromChains = (
  parameters: ReadonlyArray<string>,
  chains: ReadonlyArray<ReadonlyArray<ArrayLike<number>>>,
): Draws => {
  const k = parameters.length;
  const n = chains[0]?.[0]?.length ?? 0;
  require(Array.every(
    chains,
    (c) => c.length === k && Array.every(c, (col) => col.length === n),
  ), `every chain needs ${k} columns of ${n} draws`);
  const d = make(chains.length, n, parameters);
  Array.forEach(chains, (c, ci) =>
    Array.forEach(c, (col, p) =>
      Array.forEach(Array.range(0, n - 1), (i) => {
        d.data[(ci * n + i) * k + p] = col[i] ?? 0;
      }),
    ),
  );
  return d;
};

/**
 * Joins draws of the same parameters: as more draws of the same chains
 * (`"draws"`, the default, for one chain run in pieces) or as more chains.
 *
 * @example
 * ```ts
 * import * as Draws from "@thomasfosterau/effect-statistics/Draws"
 *
 * const a = Draws.fromRows(["x"], [[1], [2]])
 * const b = Draws.fromRows(["x"], [[3]])
 * Draws.concat([a, b]).draws // 3
 * ```
 *
 * @category constructors
 * @since 0.2.0
 */
export const concat = (parts: ReadonlyArray<Draws>, along: "draws" | "chains" = "draws"): Draws => {
  const first = parts[0];
  require(first !== undefined, "needs at least one part");
  const parameters = first?.parameters ?? [];
  const k = parameters.length;
  require(Array.every(
    parts,
    (d) => d.parameters.join("\u0000") === parameters.join("\u0000"),
  ), "every part needs the same parameters");
  if (along === "chains") {
    const n = first?.draws ?? 0;
    require(Array.every(parts, (d) => d.draws === n), "every part needs the same number of draws");
    const data = new Float64Array(parts.reduce((s, d) => s + d.data.length, 0));
    parts.reduce((at, d) => {
      data.set(d.data, at);
      return at + d.data.length;
    }, 0);
    return make(
      parts.reduce((s, d) => s + d.chains, 0),
      n,
      parameters,
      data,
    );
  }
  const chains = first?.chains ?? 1;
  require(Array.every(parts, (d) => d.chains === chains), "every part needs the same chains");
  const draws = parts.reduce((s, d) => s + d.draws, 0);
  const out = make(chains, draws, parameters);
  Array.forEach(Array.range(0, chains - 1), (c) =>
    parts.reduce((at, d) => {
      out.data.set(d.data.subarray(c * d.draws * k, (c + 1) * d.draws * k), (c * draws + at) * k);
      return at + d.draws;
    }, 0),
  );
  return out;
};

const indexOf = (d: Draws, parameter: string | number): number => {
  const i = Predicate.isNumber(parameter) ? parameter : d.parameters.indexOf(parameter);
  require(i >= 0 && i < d.parameters.length, `no parameter ${parameter}`);
  return i;
};

/**
 * One parameter's draws, chain by chain.
 *
 * @example
 * ```ts
 * import * as Draws from "@thomasfosterau/effect-statistics/Draws"
 *
 * Draws.chainsOf(Draws.fromRows(["x"], [[1], [2]]), "x") // [Float64Array [1, 2]]
 * ```
 *
 * @category accessors
 * @since 0.2.0
 */
export const chainsOf = (d: Draws, parameter: string | number): Array<Float64Array> => {
  const p = indexOf(d, parameter);
  const k = d.parameters.length;
  return Array.makeBy(d.chains, (c) =>
    Float64Array.from({ length: d.draws }, (_, i) => d.data[(c * d.draws + i) * k + p] ?? 0),
  );
};

/**
 * One parameter's draws from every chain, pooled.
 *
 * @example
 * ```ts
 * import * as Draws from "@thomasfosterau/effect-statistics/Draws"
 *
 * Draws.values(Draws.fromRows(["x", "y"], [[1, 5], [2, 6]]), "y") // Float64Array [5, 6]
 * ```
 *
 * @category accessors
 * @since 0.2.0
 */
export const values = (d: Draws, parameter: string | number): Float64Array => {
  const p = indexOf(d, parameter);
  const k = d.parameters.length;
  return Float64Array.from({ length: d.chains * d.draws }, (_, i) => d.data[i * k + p] ?? 0);
};

/**
 * Applies `f` to each draw's row of parameters, giving draws of a derived
 * quantity (a seat total, a two-party share).
 *
 * @example
 * ```ts
 * import * as Draws from "@thomasfosterau/effect-statistics/Draws"
 *
 * const d = Draws.fromRows(["a", "b"], [[0.4, 0.5], [0.6, 0.3]])
 * Draws.values(Draws.derive(d, "share", (r) => (r[0] ?? 0) / ((r[0] ?? 0) + (r[1] ?? 0))), "share")
 * ```
 *
 * @category transforms
 * @since 0.2.0
 */
export const derive = (d: Draws, name: string, f: (row: Float64Array) => number): Draws => {
  const k = d.parameters.length;
  const total = d.chains * d.draws;
  return make(
    d.chains,
    d.draws,
    [name],
    Float64Array.from({ length: total }, (_, i) => f(d.data.subarray(i * k, (i + 1) * k))),
  );
};

/**
 * The share of draws in which `event` holds: the forecast probability.
 *
 * @example
 * ```ts
 * import * as Draws from "@thomasfosterau/effect-statistics/Draws"
 *
 * Draws.probability(Draws.fromRows(["x"], [[1], [-1], [2], [3]]), (r) => (r[0] ?? 0) > 0) // 0.75
 * ```
 *
 * @category summaries
 * @since 0.2.0
 */
export const probability = (d: Draws, event: (row: Float64Array) => boolean): number => {
  const k = d.parameters.length;
  const total = d.chains * d.draws;
  const hits = Array.reduce(Array.range(0, total - 1), 0, (s, i) =>
    event(d.data.subarray(i * k, (i + 1) * k)) ? s + 1 : s,
  );
  return total === 0 ? Number.NaN : hits / total;
};

/**
 * The distribution of an integer count across draws (such as seats won):
 * `result[k]` is the share of draws with count `k`.
 *
 * @example
 * ```ts
 * import * as Draws from "@thomasfosterau/effect-statistics/Draws"
 *
 * const d = Draws.fromRows(["seats"], [[2], [3], [3], [5]])
 * Draws.countDistribution(d, (r) => r[0] ?? 0) // Float64Array [0, 0, 0.25, 0.5, 0, 0.25]
 * ```
 *
 * @category summaries
 * @since 0.2.0
 */
export const countDistribution = (d: Draws, count: (row: Float64Array) => number): Float64Array => {
  const k = d.parameters.length;
  const total = d.chains * d.draws;
  const counts = Array.makeBy(Math.max(total, 1), (i) =>
    i < total ? count(d.data.subarray(i * k, (i + 1) * k)) : 0,
  );
  require(Array.every(
    counts,
    (c) => Number.isInteger(c) && c >= 0,
  ), "counts must be non-negative integers");
  const out = new Float64Array(Math.max(...counts) + 1);
  Array.forEach(counts.slice(0, total), (c) => {
    out[c] = (out[c] ?? 0) + 1 / total;
  });
  return out;
};

/**
 * An interval: equal-tailed (`"central"`, the default) or the shortest
 * holding the mass (`"hdi"`).
 *
 * @category models
 * @since 0.2.0
 */
export type IntervalKind = "central" | "hdi";

/**
 * A `level` interval (default 0.9) for one parameter, over every chain.
 *
 * @example
 * ```ts
 * import * as Draws from "@thomasfosterau/effect-statistics/Draws"
 *
 * const d = Draws.fromRows(["x"], globalThis.Array.from({ length: 101 }, (_, i) => [i]))
 * Draws.interval(d, "x", 0.9) // [5, 95]
 * ```
 *
 * @category summaries
 * @since 0.2.0
 */
export const interval = (
  d: Draws,
  parameter: string | number,
  level = 0.9,
  kind: IntervalKind = "central",
): readonly [number, number] => {
  require(level > 0 && level < 1, "level must be in (0, 1)");
  const sorted = Summary.sortedCopy(values(d, parameter));
  return kind === "hdi"
    ? Kernel.hdi(sorted, level)
    : [
        Summary.quantileSorted(sorted, (1 - level) / 2, 7),
        Summary.quantileSorted(sorted, (1 + level) / 2, 7),
      ];
};

/**
 * The rank-normalised split R-hat: the larger of the bulk and tail (folded)
 * values. Near 1 when the chains agree; above 1.01 suggests running longer.
 * `NaN` for constant or non-finite draws, or fewer than 3 per chain.
 *
 * @example
 * ```ts
 * import * as Draws from "@thomasfosterau/effect-statistics/Draws"
 *
 * const d = Draws.fromChains(["x"], [[[1, 2, 3, 4, 5, 6]], [[11, 12, 13, 14, 15, 16]]])
 * Draws.rhat(d, "x") > 1.1 // true: the chains disagree
 * ```
 *
 * @category diagnostics
 * @since 0.2.0
 */
export const rhat = (d: Draws, parameter: string | number): number => {
  const chains = Kernel.split(chainsOf(d, parameter));
  return Math.max(
    Kernel.rhatBasic(Kernel.rankNormalise(chains)),
    Kernel.rhatBasic(Kernel.rankNormalise(Kernel.fold(chains))),
  );
};

/**
 * The bulk effective sample size: of the rank-normalised split chains, for
 * the reliability of means and medians.
 *
 * @example
 * ```ts
 * import * as Draws from "@thomasfosterau/effect-statistics/Draws"
 *
 * const d = Draws.fromRows(["x"], globalThis.Array.from({ length: 100 }, (_, i) => [Math.sin(i * 7.1)]))
 * Draws.essBulk(d, "x")
 * ```
 *
 * @category diagnostics
 * @since 0.2.0
 */
export const essBulk = (d: Draws, parameter: string | number): number =>
  Kernel.essBasic(Kernel.rankNormalise(Kernel.split(chainsOf(d, parameter))));

/**
 * The tail effective sample size: the smaller of those of the 5% and 95%
 * quantile indicators, for the reliability of 90% intervals.
 *
 * @example
 * ```ts
 * import * as Draws from "@thomasfosterau/effect-statistics/Draws"
 *
 * const d = Draws.fromRows(["x"], globalThis.Array.from({ length: 100 }, (_, i) => [Math.sin(i * 7.1)]))
 * Draws.essTail(d, "x")
 * ```
 *
 * @category diagnostics
 * @since 0.2.0
 */
export const essTail = (d: Draws, parameter: string | number): number => {
  const chains = chainsOf(d, parameter);
  return Math.min(
    Kernel.essBasic(Kernel.split(Kernel.indicator(chains, Kernel.pooledQuantile(chains, 0.05)))),
    Kernel.essBasic(Kernel.split(Kernel.indicator(chains, Kernel.pooledQuantile(chains, 0.95)))),
  );
};

/**
 * The Monte Carlo standard error of the mean: the standard deviation over
 * the square root of the split chains' effective sample size. For
 * independent draws, about `sd / √n`.
 *
 * @example
 * ```ts
 * import * as Draws from "@thomasfosterau/effect-statistics/Draws"
 *
 * const d = Draws.fromRows(["x"], globalThis.Array.from({ length: 100 }, (_, i) => [Math.sin(i * 7.1)]))
 * Draws.mcseMean(d, "x") // ≈ 0.07
 * ```
 *
 * @category diagnostics
 * @since 0.2.0
 */
export const mcseMean = (d: Draws, parameter: string | number): number => {
  const chains = chainsOf(d, parameter);
  const all = values(d, parameter);
  const m = Summary.accumulate(all);
  return Math.sqrt(m.m2 / (all.length - 1)) / Math.sqrt(Kernel.essBasic(Kernel.split(chains)));
};

/**
 * One parameter's summary.
 *
 * @category models
 * @since 0.2.0
 */
export const ParameterSummary = Schema.Struct({
  parameter: Schema.String,
  // NaN where a diagnostic is undefined (constant or non-finite draws).
  // @effect-diagnostics-next-line schemaNumber:off
  mean: Schema.Number,
  // @effect-diagnostics-next-line schemaNumber:off
  standardDeviation: Schema.Number,
  // @effect-diagnostics-next-line schemaNumber:off
  q5: Schema.Number,
  // @effect-diagnostics-next-line schemaNumber:off
  median: Schema.Number,
  // @effect-diagnostics-next-line schemaNumber:off
  q95: Schema.Number,
  // @effect-diagnostics-next-line schemaNumber:off
  rhat: Schema.Number,
  // @effect-diagnostics-next-line schemaNumber:off
  essBulk: Schema.Number,
  // @effect-diagnostics-next-line schemaNumber:off
  essTail: Schema.Number,
  // @effect-diagnostics-next-line schemaNumber:off
  mcseMean: Schema.Number,
});

/**
 * @category models
 * @since 0.2.0
 */
export type ParameterSummary = typeof ParameterSummary.Type;

/**
 * Every parameter's mean, standard deviation, 5%, 50% and 95% quantiles and
 * diagnostics, as `posterior::summarise_draws` gives them.
 *
 * @example
 * ```ts
 * import * as Draws from "@thomasfosterau/effect-statistics/Draws"
 *
 * const d = Draws.fromRows(["x"], globalThis.Array.from({ length: 100 }, (_, i) => [Math.sin(i * 7.1)]))
 * Draws.summarise(d)[0]?.median
 * ```
 *
 * @category summaries
 * @since 0.2.0
 */
export const summarise = (d: Draws): Array<ParameterSummary> =>
  Array.map(d.parameters, (parameter) => {
    const all = values(d, parameter);
    const m = Summary.accumulate(all);
    const sorted = Summary.sortedCopy(all);
    return {
      parameter,
      mean: m.mean,
      standardDeviation: Math.sqrt(m.m2 / (all.length - 1)),
      q5: Summary.quantileSorted(sorted, 0.05, 7),
      median: Summary.quantileSorted(sorted, 0.5, 7),
      q95: Summary.quantileSorted(sorted, 0.95, 7),
      rhat: rhat(d, parameter),
      essBulk: essBulk(d, parameter),
      essTail: essTail(d, parameter),
      mcseMean: mcseMean(d, parameter),
    };
  });
