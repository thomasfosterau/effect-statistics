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
import * as Codes from "./internal/codes.ts";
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
  const length = parameters.length;
  require(Array.every(rows, (row) => row.length === length), `every row needs ${length} values`);
  const data = new Float64Array(rows.length * length);
  Array.forEach(rows, (row, index) => data.set(globalThis.Array.from(row), index * length));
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
  const length = parameters.length;
  const count = chains[0]?.[0]?.length ?? 0;
  require(Array.every(
    chains,
    (chain) => chain.length === length && Array.every(chain, (col) => col.length === count),
  ), `every chain needs ${length} columns of ${count} draws`);
  const draws = make(chains.length, count, parameters);
  Array.forEach(chains, (chain, ci) =>
    Array.forEach(chain, (col, index) =>
      Array.forEach(Array.range(0, count - 1), (row) => {
        draws.data[(ci * count + row) * length + index] = col[row] ?? 0;
      }),
    ),
  );
  return draws;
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
  const length = parameters.length;
  require(Array.every(
    parts,
    (part) => part.parameters.join("\u0000") === parameters.join("\u0000"),
  ), "every part needs the same parameters");
  if (along === "chains") {
    const firstDraws = first?.draws ?? 0;
    require(Array.every(
      parts,
      (part) => part.draws === firstDraws,
    ), "every part needs the same number of draws");
    const data = new Float64Array(parts.reduce((total, part) => total + part.data.length, 0));
    parts.reduce((at, part) => {
      data.set(part.data, at);
      return at + part.data.length;
    }, 0);
    return make(
      parts.reduce((total, part) => total + part.chains, 0),
      firstDraws,
      parameters,
      data,
    );
  }
  const chains = first?.chains ?? 1;
  require(Array.every(parts, (part) => part.chains === chains), "every part needs the same chains");
  const draws = parts.reduce((total, part) => total + part.draws, 0);
  const out = make(chains, draws, parameters);
  Array.forEach(Array.range(0, chains - 1), (code) =>
    parts.reduce((at, part) => {
      out.data.set(
        part.data.subarray(code * part.draws * length, (code + 1) * part.draws * length),
        (code * draws + at) * length,
      );
      return at + part.draws;
    }, 0),
  );
  return out;
};

const indexOf = (draws: Draws, parameter: string | number): number => {
  const found = Predicate.isNumber(parameter) ? parameter : draws.parameters.indexOf(parameter);
  require(found >= 0 && found < draws.parameters.length, `no parameter ${parameter}`);
  return found;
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
export const chainsOf = (draws: Draws, parameter: string | number): Array<Float64Array> => {
  const found = indexOf(draws, parameter);
  const length = draws.parameters.length;
  return Array.makeBy(draws.chains, (index) =>
    Float64Array.from(
      { length: draws.draws },
      (_, row) => draws.data[(index * draws.draws + row) * length + found] ?? 0,
    ),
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
export const values = (draws: Draws, parameter: string | number): Float64Array => {
  const found = indexOf(draws, parameter);
  const length = draws.parameters.length;
  return Float64Array.from(
    { length: draws.chains * draws.draws },
    (_, row) => draws.data[row * length + found] ?? 0,
  );
};

/**
 * Applies `transform` to each draw's row of parameters, giving draws of a derived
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
export const derive = (
  draws: Draws,
  name: string,
  transform: (row: Float64Array) => number,
): Draws => {
  const length = draws.parameters.length;
  const total = draws.chains * draws.draws;
  return make(
    draws.chains,
    draws.draws,
    [name],
    Float64Array.from({ length: total }, (_, row) =>
      transform(draws.data.subarray(row * length, (row + 1) * length)),
    ),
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
export const probability = (draws: Draws, event: (row: Float64Array) => boolean): number => {
  const length = draws.parameters.length;
  const total = draws.chains * draws.draws;
  const hits = Array.reduce(Array.range(0, total - 1), 0, (result, row) =>
    event(draws.data.subarray(row * length, (row + 1) * length)) ? result + 1 : result,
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
export const countDistribution = (
  draws: Draws,
  count: (row: Float64Array) => number,
): Float64Array => {
  const length = draws.parameters.length;
  const total = draws.chains * draws.draws;
  const counts = Array.makeBy(Math.max(total, 1), (row) =>
    row < total ? count(draws.data.subarray(row * length, (row + 1) * length)) : 0,
  );
  require(Array.every(
    counts,
    (code) => Number.isInteger(code) && code >= 0,
  ), "counts must be non-negative integers");
  const out = new Float64Array(Codes.countOf(counts));
  Array.forEach(counts.slice(0, total), (code) => {
    out[code] = (out[code] ?? 0) + 1 / total;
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
 * A `level` interval (default 0.9) for one parameter, over every chain. A
 * `NaN` draw makes both ends `NaN`.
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
  draws: Draws,
  parameter: string | number,
  level = 0.9,
  kind: IntervalKind = "central",
): readonly [number, number] => {
  require(level > 0 && level < 1, "level must be in (0, 1)");
  const sorted = Summary.sortedCopy(values(draws, parameter));
  return kind === "hdi"
    ? Kernel.hdi(sorted, level)
    : [
        Summary.quantileSorted(sorted, (1 - level) / 2, 7),
        Summary.quantileSorted(sorted, (1 + level) / 2, 7),
      ];
};

/** `diagnostic` of one parameter's chains, or `NaN` when any draw is not finite. */
const ofFinite = (
  draws: Draws,
  parameter: string | number,
  diagnostic: (chains: Kernel.Chains) => number,
): number => {
  const chains = chainsOf(draws, parameter);
  return Kernel.allFinite(chains) ? diagnostic(chains) : Number.NaN;
};

/** R-hat from the split chains and their rank normalisation. */
const rhatOf = (halves: Kernel.Chains, normalised: Kernel.Chains): number =>
  Math.max(
    Kernel.rhatBasic(normalised),
    Kernel.rhatBasic(Kernel.rankNormalise(Kernel.fold(halves))),
  );

/** The tail effective sample size from the chains and all their draws, sorted. */
const essTailOf = (chains: Kernel.Chains, sorted: Float64Array): number => {
  const essBelow = (level: number) =>
    Kernel.essBasic(Kernel.split(Kernel.indicator(chains, Kernel.pooledQuantile(sorted, level))));
  return Math.min(essBelow(0.05), essBelow(0.95));
};

/** The diagnostics that rank the draws, which must be finite, normalising them once. */
const rankedDiagnostics = (chains: Kernel.Chains, halves: Kernel.Chains, sorted: Float64Array) => {
  const normalised = Kernel.rankNormalise(halves);
  return {
    rhat: rhatOf(halves, normalised),
    essBulk: Kernel.essBasic(normalised),
    essTail: essTailOf(chains, sorted),
  };
};

/** The standard error of the mean from the sum of squares of `count` draws, and the split chains. */
const mcseMeanOf = (m2: number, count: number, halves: Kernel.Chains): number =>
  Math.sqrt(m2 / (count - 1)) / Math.sqrt(Kernel.essBasic(halves));

/**
 * The rank-normalised split R-hat: the larger of the bulk and tail (folded)
 * values. Near 1 when the chains agree; above 1.01 suggests running longer.
 * `NaN` for constant or non-finite draws, or fewer than 3 per half chain.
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
export const rhat = (draws: Draws, parameter: string | number): number =>
  ofFinite(draws, parameter, (chains) => {
    const halves = Kernel.split(chains);
    return rhatOf(halves, Kernel.rankNormalise(halves));
  });

/**
 * The bulk effective sample size: of the rank-normalised split chains, for
 * the reliability of means and medians. `NaN` for constant or non-finite
 * draws, or fewer than 3 per half chain.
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
export const essBulk = (draws: Draws, parameter: string | number): number =>
  ofFinite(draws, parameter, (chains) =>
    Kernel.essBasic(Kernel.rankNormalise(Kernel.split(chains))),
  );

/**
 * The tail effective sample size: the smaller of those of the 5% and 95%
 * quantile indicators, for the reliability of 90% intervals. `NaN` for
 * constant or non-finite draws, or fewer than 3 per half chain.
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
export const essTail = (draws: Draws, parameter: string | number): number =>
  ofFinite(draws, parameter, (chains) =>
    essTailOf(chains, Summary.sortedCopy(values(draws, parameter))),
  );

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
export const mcseMean = (draws: Draws, parameter: string | number): number => {
  const all = values(draws, parameter);
  const halves = Kernel.split(chainsOf(draws, parameter));
  return mcseMeanOf(Summary.accumulate(all).m2, all.length, halves);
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
 * diagnostics, as `posterior::summarise_draws` gives them. A `NaN` draw makes
 * every number `NaN`; an infinite one leaves only the mean and the quantiles.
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
export const summarise = (draws: Draws): Array<ParameterSummary> =>
  Array.map(draws.parameters, (parameter) => {
    const all = values(draws, parameter);
    const accumulated = Summary.accumulate(all);
    const sorted = Summary.sortedCopy(all);
    const chains = chainsOf(draws, parameter);
    const halves = Kernel.split(chains);
    const ranked = Kernel.allFinite(chains)
      ? rankedDiagnostics(chains, halves, sorted)
      : { rhat: Number.NaN, essBulk: Number.NaN, essTail: Number.NaN };
    return {
      parameter,
      mean: accumulated.mean,
      standardDeviation: Math.sqrt(accumulated.m2 / (all.length - 1)),
      q5: Summary.quantileSorted(sorted, 0.05, 7),
      median: Summary.quantileSorted(sorted, 0.5, 7),
      q95: Summary.quantileSorted(sorted, 0.95, 7),
      ...ranked,
      mcseMean: mcseMeanOf(accumulated.m2, all.length, halves),
    };
  });
