/**
 * Multilevel regression and post-stratification, configured as data: name
 * the outcome, the fixed and random effects by column, the fitting method,
 * and the population frame's count and area columns, and `run` fits the
 * model, predicts every cell for every posterior draw, and weights the cells
 * up to areas. Changing the method or the effects is a new `Config`, not new
 * code; every method yields `Draws`, so the rest of the pipeline is shared.
 * `runMultinomial` does the same for an outcome with several categories, such
 * as vote shares across parties.
 *
 * @example
 * ```ts
 * import { Effect, Random, Result } from "effect"
 * import * as Distribution from "@thomasfosterau/effect-statistics/Distribution"
 * import * as Mrp from "@thomasfosterau/effect-statistics/Mrp"
 *
 * const config: Mrp.Config = {
 *   outcome: { column: "vote" },
 *   fixed: ["female"],
 *   random: ["state"],
 *   method: { _tag: "laplace", draws: 500 },
 *   cells: { count: "n", area: "state" },
 * }
 * // One entry per respondent, and one per population cell.
 * const sample = {
 *   vote: [1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0, 1],
 *   female: [1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0],
 *   state: [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2],
 * }
 * const census = { female: [1, 0, 1, 0, 1, 0], state: [0, 0, 1, 1, 2, 2], n: [52, 48, 30, 31, 9, 10] }
 * // Drawing from Effect's Random service, so `Random.withSeed` reproduces the run.
 * const program = Effect.map(Effect.service(Random.Random), (random) =>
 *   Mrp.run(config, sample, census, () => Distribution.fromRandom(random)),
 * )
 * const result = Effect.runSync(program.pipe(Random.withSeed("census")))
 * Result.map(result, (r) => r.estimates) // one row per state
 * ```
 *
 * @since 0.2.0
 */
import * as Array from "effect/Array";
import * as Match from "effect/Match";
import * as Option from "effect/Option";
import * as Result from "effect/Result";
import * as Schema from "effect/Schema";
import type { Source } from "./Distribution.ts";
import * as Draws from "./Draws.ts";
import * as Codes from "./internal/codes.ts";
import * as InterceptLogit from "./internal/interceptLogit.ts";
import * as Kernel from "./internal/mrp.ts";
import * as Special from "./internal/special.ts";
import * as Linalg from "./Linalg.ts";
import * as Mcmc from "./Mcmc.ts";
import * as Multilevel from "./Multilevel.ts";
import type { NotConvergedError } from "./Optimise.ts";
import * as Survey from "./Survey.ts";
import * as Variational from "./Variational.ts";

const priors = {
  /** The fixed effects' prior standard deviation. Default 2.5. */
  priorSd: Schema.optional(Schema.Finite),
  /** The rate of the random effects' scale prior. Default 1. */
  sigmaRate: Schema.optional(Schema.Finite),
};

const GibbsMethod = Schema.TaggedStruct("mcmc", {
  chains: Schema.Int,
  warmup: Schema.Int,
  /** Draws per chain. */
  draws: Schema.Int,
  ...priors,
});

/**
 * How to fit the multilevel model.
 *
 * - `laplace`: a Gaussian approximation to the posterior at its mode. Fast.
 * - `mcmc`: full Bayes by Pólya-Gamma Gibbs sampling. No tuning.
 * - `nuts`: full Bayes by the No-U-Turn sampler.
 * - `advi`, `pathfinder`: normal approximations to the same posterior.
 *
 * All but `laplace` put the priors `β ~ N(0, priorSd²)` and
 * `σ ~ Exponential(sigmaRate)` on the model.
 *
 * Post-stratified to 12 states from 1500 respondents, `nuts` comes within 0.05
 * posterior standard deviations of rstanarm's means, as `mcmc` does. Mean-field
 * `advi` comes within 0.11, with standard deviations up to 23% too wide;
 * full-rank `advi` within 0.38, with standard deviations within 4%;
 * `pathfinder` within 0.43, with standard deviations up to 38% too wide. All
 * three estimate the random effects' own scales poorly, so use them to
 * explore, and `mcmc` or `nuts` for results.
 *
 * `nuts` can diverge where the data say little about a scale: check
 * `Draws.summarise(run.parameterDraws)`, and raise `targetAcceptance`.
 *
 * @category config
 * @since 0.2.0
 */
export const Method = Schema.Union([
  Schema.TaggedStruct("laplace", {
    /** Approximate posterior draws to take. */
    draws: Schema.Int,
  }),
  GibbsMethod,
  Schema.TaggedStruct("nuts", {
    chains: Schema.Int,
    warmup: Schema.Int,
    /** Draws per chain. */
    draws: Schema.Int,
    /** The average acceptance probability to tune the step size for. Default 0.8. */
    targetAcceptance: Schema.optional(Schema.Finite),
    ...priors,
  }),
  Schema.TaggedStruct("advi", {
    /** Draws to take from the approximation. */
    draws: Schema.Int,
    /** Independent coordinates (`meanField`, the default), or correlated ones. */
    family: Schema.optional(Schema.Literals(["meanField", "fullRank"])),
    /** Gradient steps. Default 5000. */
    iterations: Schema.optional(Schema.Int),
    ...priors,
  }),
  Schema.TaggedStruct("pathfinder", {
    /** Draws to take from the approximation. */
    draws: Schema.Int,
    ...priors,
  }),
]);

/**
 * @category config
 * @since 0.2.0
 */
export type Method = typeof Method.Type;

/**
 * Population targets to rake the sample to, by column, for the weighted
 * direct estimates reported beside the model's.
 *
 * @category config
 * @since 0.2.0
 */
export const Raking = Schema.Array(
  Schema.Struct({
    /** An integer-coded column of the sample. */
    column: Schema.String,
    /** The population total of each code. */
    targets: Schema.Array(Schema.Finite),
  }),
);

/**
 * @category config
 * @since 0.2.0
 */
export type Raking = typeof Raking.Type;

const effects = {
  /** Numeric columns with fixed effects, after an intercept. Present in both the sample and the cells. */
  fixed: Schema.Array(Schema.String),
  /** Integer-coded columns (codes from 0) with random intercepts. Present in both. A negative code has no intercept. */
  random: Schema.Array(Schema.String),
};

const Cells = Schema.Struct({
  /** The cells' population counts. */
  count: Schema.String,
  /** The integer-coded area column to estimate for (codes from 0). */
  area: Schema.String,
  /** The interval's level. Default 0.9. */
  level: Schema.optional(Schema.Finite),
});

/**
 * An MRP pipeline, as data.
 *
 * @category config
 * @since 0.2.0
 */
export const Config = Schema.Struct({
  outcome: Schema.Struct({
    /** The sample's outcome: 0/1, or successes out of `trials`. */
    column: Schema.String,
    family: Schema.optional(Schema.Literal("binomial")),
    trials: Schema.optional(Schema.String),
  }),
  ...effects,
  method: Method,
  raking: Schema.optional(Raking),
  cells: Cells,
});

/**
 * @category config
 * @since 0.2.0
 */
export type Config = typeof Config.Type;

/**
 * An MRP pipeline for an outcome with several categories, as data: the
 * `Config` of `runMultinomial`.
 *
 * @category config
 * @since 0.3.0
 */
export const MultinomialConfig = Schema.Struct({
  outcome: Schema.Struct({
    /**
     * The sample's outcome: a category from 0. Category 0 is the model's
     * reference, so make it a common one (see `Mcmc.multinomialLogit`).
     */
    column: Schema.String,
    /** How many categories. Default one more than the largest in the sample. */
    categories: Schema.optional(Schema.Int),
    /** A column of how many respondents each row stands for, as whole numbers. Default 1 each. */
    weights: Schema.optional(Schema.String),
  }),
  ...effects,
  /** Pólya-Gamma Gibbs sampling, with `Method`'s priors on each category after the first. */
  method: GibbsMethod,
  raking: Schema.optional(Raking),
  cells: Cells,
});

/**
 * @category config
 * @since 0.3.0
 */
export type MultinomialConfig = typeof MultinomialConfig.Type;

/**
 * Columns of numbers by name: a sample, or a population frame's cells.
 *
 * @category models
 * @since 0.2.0
 */
export type Columns = Readonly<Record<string, ArrayLike<number>>>;

/**
 * One area's estimate.
 *
 * @category results
 * @since 0.2.0
 */
export const AreaEstimate = Schema.Struct({
  area: Schema.Int,
  /** The posterior mean of the area's population share. */
  mean: Schema.Finite,
  standardDeviation: Schema.Finite,
  /** The central interval at the configured level. */
  lower: Schema.Finite,
  upper: Schema.Finite,
  /** The raked sample's weighted share, when raking targets were given and the area was sampled. */
  direct: Schema.optional(Schema.Finite),
});

/**
 * @category results
 * @since 0.2.0
 */
export type AreaEstimate = typeof AreaEstimate.Type;

/**
 * A run's estimates, as data: serialise one fitted offline and serve it.
 *
 * @category results
 * @since 0.2.0
 */
export const Estimates = Schema.Struct({
  method: Schema.Literals(["laplace", "mcmc", "nuts", "advi", "pathfinder"]),
  estimates: Schema.Array(AreaEstimate),
  /** The population-wide estimate. */
  overall: AreaEstimate,
});

/**
 * @category results
 * @since 0.2.0
 */
export type Estimates = typeof Estimates.Type;

/**
 * A run's `Estimates`, plus the draws behind them.
 *
 * @category results
 * @since 0.2.0
 */
export interface Run extends Estimates {
  /** Draws of each area's share, `area[a]`. */
  readonly areaDraws: Draws.Draws;
  /** Draws of the model's parameters. */
  readonly parameterDraws: Draws.Draws;
}

/**
 * One category's estimated share of an area's population.
 *
 * @category results
 * @since 0.3.0
 */
export const ShareEstimate = Schema.Struct({
  category: Schema.Int,
  /** The posterior mean of the category's share. */
  mean: Schema.Finite,
  standardDeviation: Schema.Finite,
  /** The central interval at the configured level. */
  lower: Schema.Finite,
  upper: Schema.Finite,
  /** The raked sample's weighted share, when raking targets were given and the area was sampled. */
  direct: Schema.optional(Schema.Finite),
});

/**
 * @category results
 * @since 0.3.0
 */
export type ShareEstimate = typeof ShareEstimate.Type;

/**
 * One area's estimates, one for each category in order. Their means sum to 1.
 *
 * @category results
 * @since 0.3.0
 */
export const AreaShares = Schema.Struct({
  area: Schema.Int,
  shares: Schema.Array(ShareEstimate),
});

/**
 * @category results
 * @since 0.3.0
 */
export type AreaShares = typeof AreaShares.Type;

/**
 * The estimates of `runMultinomial`, as data.
 *
 * @category results
 * @since 0.3.0
 */
export const MultinomialEstimates = Schema.Struct({
  method: Schema.Literal("mcmc"),
  estimates: Schema.Array(AreaShares),
  /** The population-wide estimates, with an `area` of -1. */
  overall: AreaShares,
});

/**
 * @category results
 * @since 0.3.0
 */
export type MultinomialEstimates = typeof MultinomialEstimates.Type;

/**
 * A multinomial run's estimates, plus the draws behind them.
 *
 * @category results
 * @since 0.3.0
 */
export interface MultinomialRun extends MultinomialEstimates {
  /**
   * Draws of each area's shares, `area[a,k]` for category `k`. They sum to 1
   * in each draw, so `Draws.probability` gives the chance a category leads.
   */
  readonly areaDraws: Draws.Draws;
  /** Draws of the model's parameters, named as `Mcmc.multinomialLogit` does. */
  readonly parameterDraws: Draws.Draws;
}

/**
 * A column the configuration names is missing, the columns disagree in
 * length, or a column of codes holds something else: a defect in the caller.
 *
 * @example
 * ```ts
 * import * as Mrp from "@thomasfosterau/effect-statistics/Mrp"
 *
 * new Mrp.ConfigError({ reason: "no column age in the cells" }).message
 * ```
 *
 * @category errors
 * @since 0.2.0
 */
export class ConfigError extends Schema.TaggedError<
  ConfigError,
  { readonly brand: unique symbol }
>()("ConfigError", {
  reason: Schema.String,
}) {
  override get message(): string {
    return this.reason;
  }
}

const columnOf = (columns: Columns, name: string, where: string): ArrayLike<number> => {
  const column = columns[name];
  if (column === undefined) throw new ConfigError({ reason: `no column ${name} in the ${where}` });
  return column;
};

const lengthOf = (columns: Columns, names: ReadonlyArray<string>, where: string): number => {
  const lengths = Array.map(names, (name) => columnOf(columns, name, where).length);
  const length = lengths[0] ?? 0;
  if (!Array.every(lengths, (level) => level === length)) {
    throw new ConfigError({ reason: `the ${where}' columns differ in length` });
  }
  return length;
};

const designOf = (columns: Columns, fixed: ReadonlyArray<string>, count: number, where: string) =>
  Linalg.fromRows(
    Array.makeBy(Math.max(count, 1), (row) => [
      1,
      ...Array.map(fixed, (field) => columnOf(columns, field, where)[row] ?? 0),
    ]).slice(0, count),
  );

/** A column of categories or areas. */
const codesOf = (
  columns: Columns,
  name: string,
  where: string,
  count = Infinity,
): ArrayLike<number> => {
  const column = columnOf(columns, name, where);
  if (!Codes.within(column, 0, count)) {
    const range = count === Infinity ? "from 0" : `from 0 to ${count - 1}`;
    throw new ConfigError({ reason: `${name} must hold integers ${range} in the ${where}` });
  }
  return column;
};

/** How many levels a random column has across the sample and the cells. */
const levelsOf = (sample: Columns, cells: Columns, name: string): number =>
  Math.max(
    ...Array.map([[sample, "sample"] as const, [cells, "cells"] as const], ([columns, where]) => {
      const column = columnOf(columns, name, where);
      if (!Codes.areLevels(column, Infinity))
        throw new ConfigError({ reason: `${name} must hold integer codes in the ${where}` });
      return Codes.countOf(column);
    }),
  );

const trialsOf = (config: Config, sample: Columns, count: number): ArrayLike<number> =>
  config.outcome.trials === undefined
    ? new Float64Array(count).fill(1)
    : columnOf(sample, config.outcome.trials, "sample");

type Priors = Pick<Extract<Method, { readonly _tag: "nuts" }>, "priorSd" | "sigmaRate">;

/** Fits the model through its log density and gradient, and names the draws as `Mcmc.logistic` does. */
const gradientDraws = (
  design: Linalg.Matrix,
  successes: ArrayLike<number>,
  trials: ArrayLike<number>,
  random: ReadonlyArray<Required<Mcmc.RandomIntercept>>,
  priorsOf: Priors,
  fit: (
    logDensity: Mcmc.GradientLogDensity,
    start: Float64Array,
    parameters: ReadonlyArray<string>,
  ) => Draws.Draws,
): Draws.Draws => {
  const [, factors] = Array.mapAccum(
    random,
    design.cols + random.length,
    (start, { count, levels }) => [start + count, { index: levels, levels: count, start }],
  );
  const model = InterceptLogit.collapse({
    predictors: design.data,
    n: design.rows,
    p: design.cols,
    successes,
    trials,
    factors,
    priorSd: priorsOf.priorSd ?? 2.5,
    rate: priorsOf.sigmaRate ?? 1,
  });
  const parameters = [
    ...Array.makeBy(design.cols, (column) => `beta[${column}]`),
    ...Array.map(random, ({ name }) => `sigma[${name}]`),
    ...Array.flatMap(random, ({ count, name }) =>
      count > 0 ? Array.makeBy(count, (level) => `${name}[${level}]`) : [],
    ),
  ];
  const draws = fit(InterceptLogit.logDensity(model), InterceptLogit.start(model), parameters);
  InterceptLogit.constrain(model, draws.data, parameters.length);
  return draws;
};

const fitDraws = (
  config: Config,
  sample: Columns,
  design: Linalg.Matrix,
  counts: ReadonlyArray<number>,
  stream: (chain: number) => Source,
): Result.Result<Draws.Draws, NotConvergedError | Linalg.SingularMatrixError> => {
  const columnOfResult = columnOf(sample, config.outcome.column, "sample");
  const trials = trialsOf(config, sample, columnOfResult.length);
  const random = Array.map(config.random, (name, index) => ({
    name,
    levels: columnOf(sample, name, "sample"),
    count: counts[index] ?? 0,
  }));
  type Fitted = Result.Result<Draws.Draws, NotConvergedError | Linalg.SingularMatrixError>;
  return Match.valueTags(config.method, {
    laplace: (method): Fitted =>
      Result.map(
        Multilevel.fit(design, columnOfResult, random, { family: "binomial", trials }),
        (fit) => fit.draws(stream(0), method.draws),
      ),
    mcmc: (method): Fitted =>
      Result.succeed(
        Mcmc.logistic(design, columnOfResult, {
          stream,
          random,
          chains: method.chains,
          warmup: method.warmup,
          draws: method.draws,
          trials,
          priorSd: method.priorSd ?? 2.5,
          sigmaRate: method.sigmaRate ?? 1,
        }).draws,
      ),
    nuts: (method): Fitted =>
      Result.succeed(
        gradientDraws(
          design,
          columnOfResult,
          trials,
          random,
          method,
          (logDensity, start, parameters) =>
            Mcmc.nuts(logDensity, start, {
              parameters,
              stream,
              chains: method.chains,
              warmup: method.warmup,
              draws: method.draws,
              targetAcceptance: method.targetAcceptance ?? 0.8,
            }).draws,
        ),
      ),
    advi: (method): Fitted =>
      Result.succeed(
        gradientDraws(
          design,
          columnOfResult,
          trials,
          random,
          method,
          (logDensity, start, parameters) =>
            Variational.advi(logDensity, start, {
              parameters,
              source: stream(0),
              draws: method.draws,
              family: method.family ?? "meanField",
              iterations: method.iterations ?? 5000,
            }).draws,
        ),
      ),
    pathfinder: (method): Fitted =>
      Result.succeed(
        gradientDraws(
          design,
          columnOfResult,
          trials,
          random,
          method,
          (logDensity, start, parameters) =>
            Variational.pathfinder(logDensity, start, {
              parameters,
              source: stream(0),
              draws: method.draws,
            }).draws,
        ),
      ),
  });
};

/** Each cell's predicted share in every draw, as draws with one parameter per cell. */
const cellDraws = (
  config: Config,
  cells: Columns,
  draws: Draws.Draws,
  cellCount: number,
): Draws.Draws => {
  const sum = config.fixed.length + 1;
  const index = (name: string) => draws.parameters.indexOf(name);
  const beta = Array.makeBy(sum, (innerIndex) => index(`beta[${innerIndex}]`));
  const design = designOf(cells, config.fixed, cellCount, "cells");
  const codes = Array.map(config.random, (name) => columnOf(cells, name, "cells"));
  const effectIndex = Array.map(config.random, (name, count) =>
    Array.makeBy(cellCount, (code) => index(`${name}[${codes[count]?.[code] ?? -1}]`)),
  );
  const width = draws.parameters.length;
  const total = draws.chains * draws.draws;
  const out = Draws.make(
    draws.chains,
    draws.draws,
    Array.makeBy(cellCount, (code) => `cell[${code}]`),
  );
  Array.forEach(Array.range(0, total - 1), (dimensions) => {
    if (dimensions >= total) return;
    const row = draws.data.subarray(dimensions * width, (dimensions + 1) * width);
    Array.forEach(Array.range(0, cellCount - 1), (code) => {
      if (code >= cellCount) return;
      const fixed = Array.reduce(
        beta,
        0,
        (result, bound, column) =>
          result + (row[bound] ?? 0) * (design.data[code * sum + column] ?? 0),
      );
      const random = Array.reduce(effectIndex, 0, (result, idx) => {
        const at = idx[code] ?? -1;
        return at >= 0 ? result + (row[at] ?? 0) : result;
      });
      out.data[dimensions * cellCount + code] = Special.expit(fixed + random);
    });
  });
  return out;
};

const summarise = (draws: Draws.Draws, parameter: string, level: number) => {
  const values = Draws.values(draws, parameter);
  const count = values.length;
  const mean =
    Array.reduce(globalThis.Array.from(values), 0, (total, value) => total + value) / count;
  const variance =
    Array.reduce(globalThis.Array.from(values), 0, (total, value) => total + (value - mean) ** 2) /
    Math.max(1, count - 1);
  const [lower, upper] = Draws.interval(draws, parameter, level);
  return { mean, standardDeviation: Math.sqrt(variance), lower, upper };
};

const directEstimates = (
  config: Config,
  sample: Columns,
  areas: number,
): ReadonlyArray<Option.Option<number>> => {
  const raking = config.raking;
  if (raking === undefined) return [];
  const columnOfResult = columnOf(sample, config.outcome.column, "sample");
  const count = columnOfResult.length;
  const weights = Survey.rake(
    new Float64Array(count).fill(1),
    Array.map(raking, (result) => ({
      categories: columnOf(sample, result.column, "sample"),
      targets: result.targets,
    })),
  );
  if (Result.isFailure(weights)) return [];
  const area = columnOf(sample, config.cells.area, "sample");
  const trials = trialsOf(config, sample, count);
  return Array.makeBy(areas, (index) => {
    const rows = Array.filter(Array.range(0, count - 1), (row) => area[row] === index);
    const weight = Array.reduce(
      rows,
      0,
      (total, row) => total + (weights.success[row] ?? 0) * (trials[row] ?? 1),
    );
    const yw = Array.reduce(
      rows,
      0,
      (total, row) => total + (weights.success[row] ?? 0) * (columnOfResult[row] ?? 0),
    );
    return weight > 0 ? Option.some(yw / weight) : Option.none();
  });
};

/**
 * Runs an MRP pipeline: fits the configured model to `sample`, draws from
 * its posterior, predicts each of `cells` in each draw, and post-stratifies
 * by the area column. `stream` keys each chain's randomness (the
 * methods without chains use chain 0), as in `Mcmc`; to draw from Effect's `Random` service,
 * give every chain the same `Distribution.fromRandom`.
 *
 * Fails as the fitting method does; throws a `ConfigError` when a named
 * column is missing or its codes aren't integers.
 *
 * @example
 * ```ts
 * import * as Random from "@thomasfosterau/effect-ext/Random"
 * import * as Mrp from "@thomasfosterau/effect-statistics/Mrp"
 *
 * const sample = { y: [1, 0, 1, 1, 0, 1], area: [0, 0, 1, 1, 2, 2] }
 * const cells = { area: [0, 1, 2], n: [100, 250, 50] }
 * Mrp.run(
 *   {
 *     outcome: { column: "y" },
 *     fixed: [],
 *     random: ["area"],
 *     method: { _tag: "laplace", draws: 500 },
 *     cells: { count: "n", area: "area" },
 *   },
 *   sample,
 *   cells,
 *   (chain) => Random.philox(1, { stream: chain }),
 * )
 * ```
 *
 * @category running
 * @since 0.2.0
 */
export const run = (
  config: Config,
  sample: Columns,
  cells: Columns,
  stream: (chain: number) => Source,
): Result.Result<Run, NotConvergedError | Linalg.SingularMatrixError> => {
  const count = lengthOf(
    sample,
    [config.outcome.column, ...config.fixed, ...config.random],
    "sample",
  );
  const cellCount = lengthOf(
    cells,
    [config.cells.count, config.cells.area, ...config.fixed, ...config.random],
    "cells",
  );
  const counts = Array.map(config.random, (name) => levelsOf(sample, cells, name));
  const areaColumn = codesOf(cells, config.cells.area, "cells");
  const design = designOf(sample, config.fixed, count, "sample");
  const level = config.cells.level ?? 0.9;
  return Result.map(fitDraws(config, sample, design, counts, stream), (parameterDraws) => {
    const predictions = cellDraws(config, cells, parameterDraws, cellCount);
    const areas = Codes.countOf(areaColumn);
    const cellCounts = columnOf(cells, config.cells.count, "cells");
    const areaDraws = Survey.poststratifyDraws(predictions, cellCounts, {
      index: areaColumn,
      count: areas,
      names: Array.makeBy(areas, (index) => `area[${index}]`),
    });
    const overallDraws = Survey.poststratifyDraws(predictions, cellCounts);
    const direct = directEstimates(config, sample, areas);
    return {
      method: config.method._tag,
      estimates: Array.makeBy(areas, (index) => {
        const estimate = { area: index, ...summarise(areaDraws, `area[${index}]`, level) };
        return Option.match(Option.flatten(Array.get(direct, index)), {
          onNone: () => estimate,
          onSome: (dimensions) => ({ ...estimate, direct: dimensions }),
        });
      }),
      overall: { area: -1, ...summarise(overallDraws, "population", level) },
      areaDraws,
      parameterDraws,
    };
  });
};

/** Each row's weight after raking, or `None` when raking doesn't converge. */
const rakedWeights = (
  raking: Raking,
  sample: Columns,
  weights: ArrayLike<number>,
): Option.Option<Float64Array> =>
  Result.getSuccess(
    Survey.rake(
      weights,
      Array.map(raking, ({ column, targets }) => ({
        categories: columnOf(sample, column, "sample"),
        targets,
      })),
    ),
  );

/** The weighted share of each category in each area, `areas × categories`: `NaN` for an unsampled area. */
const directShares = (
  outcomes: ArrayLike<number>,
  area: ArrayLike<number>,
  weights: Float64Array,
  areas: number,
  categories: number,
): Float64Array => {
  const shares = new Float64Array(areas * categories);
  const totals = new Float64Array(areas);
  Array.forEach(globalThis.Array.from(weights), (weight, row) => {
    const index = area[row] ?? -1;
    if (index < 0 || index >= areas) return;
    const at = index * categories + (outcomes[row] ?? 0);
    shares[at] = (shares[at] ?? 0) + weight;
    totals[index] = (totals[index] ?? 0) + weight;
  });
  return shares.map((share, at) => share / (totals[Math.floor(at / categories)] ?? 0));
};

/** The cells as the post-stratification kernel reads them. */
const frameOf = (
  config: MultinomialConfig,
  cells: Columns,
  cellCount: number,
  categories: number,
  counts: ReadonlyArray<number>,
  area: ArrayLike<number>,
): Kernel.Frame => {
  const [levels, starts] = Array.mapAccum(counts, 0, (start, count) => [start + count, start]);
  const factors = Array.map(config.random, (name) => columnOf(cells, name, "cells"));
  const design = designOf(cells, config.fixed, cellCount, "cells");
  return {
    cells: cellCount,
    categories,
    x: design.data,
    p: config.fixed.length + 1,
    intercepts: Int32Array.from({ length: cellCount * factors.length }, (_, at) => {
      const factor = at % factors.length;
      const level = factors[factor]?.[Math.floor(at / factors.length)] ?? 0;
      return (starts[factor] ?? 0) + level;
    }),
    factors: factors.length,
    levels,
    counts: Float64Array.from(columnOf(cells, config.cells.count, "cells")),
    area: Int32Array.from(area),
    areas: Codes.countOf(area),
  };
};

const rowOf = ({ data, parameters }: Draws.Draws, row: number): Float64Array =>
  data.subarray(row * parameters.length, (row + 1) * parameters.length);

/** Draws of each area's shares, and of the whole population's. */
const shareDraws = (frame: Kernel.Frame, draws: Draws.Draws) => {
  const { areas: areaCount, categories } = frame;
  const named = (names: ReadonlyArray<string>) => Draws.make(draws.chains, draws.draws, names);
  const areas = named(
    Array.makeBy(
      areaCount * categories,
      (at) => `area[${Math.floor(at / categories)},${at % categories}]`,
    ),
  );
  const overall = named(Array.makeBy(categories, (category) => `population[${category}]`));
  Array.forEach(
    Array.makeBy(draws.chains * draws.draws, (row) => row),
    (row) => Kernel.poststratify(frame, rowOf(draws, row), rowOf(areas, row), rowOf(overall, row)),
  );
  return { areas, overall };
};

/**
 * Runs an MRP pipeline for an outcome with several categories, such as vote
 * shares across parties: fits a multinomial logit with random intercepts to
 * `sample`, predicts every category's share of each of `cells` in each draw,
 * and post-stratifies by the area column. `stream` keys each chain's
 * randomness, as in `run`.
 *
 * Sampling can't fail, so today the `Result` is always a success: it leaves
 * room for fitting methods that can. Throws a `ConfigError` when a named
 * column is missing or its codes aren't integers, and a `DrawsError` when the
 * weights aren't whole numbers.
 *
 * @example
 * ```ts
 * import { Result } from "effect"
 * import * as Random from "@thomasfosterau/effect-ext/Random"
 * import * as Draws from "@thomasfosterau/effect-statistics/Draws"
 * import * as Mrp from "@thomasfosterau/effect-statistics/Mrp"
 *
 * // Votes for three parties in two regions, counted: 45, 35 and 20, then 30, 30 and 40.
 * const sample = {
 *   party: [0, 1, 2, 0, 1, 2],
 *   region: [0, 0, 0, 1, 1, 1],
 *   votes: [45, 35, 20, 30, 30, 40],
 * }
 * const run = Mrp.runMultinomial(
 *   {
 *     outcome: { column: "party", weights: "votes" },
 *     fixed: [],
 *     random: ["region"],
 *     method: { _tag: "mcmc", chains: 4, warmup: 500, draws: 1000 },
 *     cells: { count: "n", area: "region" },
 *   },
 *   sample,
 *   { region: [0, 1], n: [1_000, 3_000] },
 *   (chain) => Random.philox(1, { stream: chain }),
 * )
 * // The chance that party 2 leads in region 1, from draws of area[0,0], area[0,1], …, area[1,2].
 * Result.map(run, ({ areaDraws }) =>
 *   Draws.probability(areaDraws, ([, , , a = 0, b = 0, c = 0]) => c > Math.max(a, b)),
 * )
 * ```
 *
 * @category running
 * @since 0.3.0
 */
export const runMultinomial = (
  config: MultinomialConfig,
  sample: Columns,
  cells: Columns,
  stream: (chain: number) => Source,
): Result.Result<MultinomialRun, NotConvergedError | Linalg.SingularMatrixError> => {
  const { cells: cellColumns, fixed, method, outcome, raking, random } = config;
  const count = lengthOf(
    sample,
    [
      outcome.column,
      ...fixed,
      ...random,
      ...(outcome.weights === undefined ? [] : [outcome.weights]),
      ...(raking === undefined ? [] : [cellColumns.area, ...Array.map(raking, (by) => by.column)]),
    ],
    "sample",
  );
  const cellCount = lengthOf(
    cells,
    [cellColumns.count, cellColumns.area, ...fixed, ...random],
    "cells",
  );
  const outcomes = codesOf(sample, outcome.column, "sample", outcome.categories);
  const categories = outcome.categories ?? Math.max(2, Codes.countOf(outcomes));
  const weights =
    outcome.weights === undefined
      ? new Float64Array(count).fill(1)
      : columnOf(sample, outcome.weights, "sample");
  const counts = Array.map(random, (name) =>
    Math.max(
      Codes.countOf(codesOf(sample, name, "sample")),
      Codes.countOf(codesOf(cells, name, "cells")),
    ),
  );
  const areaColumn = codesOf(cells, cellColumns.area, "cells");
  const frame = frameOf(config, cells, cellCount, categories, counts, areaColumn);
  const parameterDraws = Mcmc.multinomialLogit(designOf(sample, fixed, count, "sample"), outcomes, {
    stream,
    categories,
    weights,
    random: Array.map(random, (name, index) => ({
      name,
      levels: columnOf(sample, name, "sample"),
      count: counts[index] ?? 0,
    })),
    chains: method.chains,
    warmup: method.warmup,
    draws: method.draws,
    priorSd: method.priorSd ?? 2.5,
    sigmaRate: method.sigmaRate ?? 1,
  }).draws;
  const { areas: areaDraws, overall } = shareDraws(frame, parameterDraws);
  const raked = Option.flatMap(Option.fromUndefinedOr(raking), (margins) =>
    rakedWeights(margins, sample, weights),
  );
  const direct = Option.map(raked, (respondents) =>
    directShares(
      outcomes,
      columnOf(sample, cellColumns.area, "sample"),
      respondents,
      frame.areas,
      categories,
    ),
  );
  const level = cellColumns.level ?? 0.9;
  const shareOf = (draws: Draws.Draws, parameter: string, category: number): ShareEstimate => ({
    category,
    ...summarise(draws, parameter, level),
  });
  return Result.succeed({
    method: method._tag,
    estimates: Array.makeBy(frame.areas, (area) => ({
      area,
      shares: Array.makeBy(categories, (category) => {
        const estimate = shareOf(areaDraws, `area[${area},${category}]`, category);
        return Option.match(
          Option.filter(
            Option.map(direct, (shares) => shares[area * categories + category] ?? Number.NaN),
            Number.isFinite,
          ),
          { onNone: () => estimate, onSome: (share) => ({ ...estimate, direct: share }) },
        );
      }),
    })),
    overall: {
      area: -1,
      shares: Array.makeBy(categories, (category) =>
        shareOf(overall, `population[${category}]`, category),
      ),
    },
    areaDraws,
    parameterDraws,
  });
};
