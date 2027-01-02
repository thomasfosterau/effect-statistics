/**
 * Multilevel regression and post-stratification, configured as data: name
 * the outcome, the fixed and random effects by column, the fitting method,
 * and the population frame's count and area columns, and `run` fits the
 * model, predicts every cell for every posterior draw, and weights the cells
 * up to areas. Changing the method or the effects is a new `Config`, not new
 * code; every method yields `Draws`, so the rest of the pipeline is shared.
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
  Schema.TaggedStruct("mcmc", {
    chains: Schema.Int,
    warmup: Schema.Int,
    /** Draws per chain. */
    draws: Schema.Int,
    ...priors,
  }),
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
  /** Numeric columns with fixed effects, after an intercept. Present in both the sample and the cells. */
  fixed: Schema.Array(Schema.String),
  /** Integer-coded columns (codes from 0) with random intercepts. Present in both. A negative code has no intercept. */
  random: Schema.Array(Schema.String),
  method: Method,
  raking: Schema.optional(Raking),
  cells: Schema.Struct({
    /** The cells' population counts. */
    count: Schema.String,
    /** The integer-coded area column to estimate for (codes from 0). */
    area: Schema.String,
    /** The interval's level. Default 0.9. */
    level: Schema.optional(Schema.Finite),
  }),
});

/**
 * @category config
 * @since 0.2.0
 */
export type Config = typeof Config.Type;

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

const summarise = (draws: Draws.Draws, parameter: string, area: number, level: number) => {
  const values = Draws.values(draws, parameter);
  const count = values.length;
  const mean =
    Array.reduce(globalThis.Array.from(values), 0, (total, value) => total + value) / count;
  const variance =
    Array.reduce(globalThis.Array.from(values), 0, (total, value) => total + (value - mean) ** 2) /
    Math.max(1, count - 1);
  const [lower, upper] = Draws.interval(draws, parameter, level);
  return { area, mean, standardDeviation: Math.sqrt(variance), lower, upper };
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
  const trials = trialsOf(config, sample, count);
  // A row starts at the number of respondents it stands for, so the raked weights meet the targets.
  const weights = Survey.rake(
    trials,
    Array.map(raking, (result) => ({
      categories: columnOf(sample, result.column, "sample"),
      targets: result.targets,
    })),
  );
  if (Result.isFailure(weights)) return [];
  const area = columnOf(sample, config.cells.area, "sample");
  return Array.makeBy(areas, (index) => {
    const rows = Array.filter(
      Array.range(0, count - 1),
      (row) => area[row] === index && (trials[row] ?? 0) > 0,
    );
    const weight = Array.reduce(rows, 0, (total, row) => total + (weights.success[row] ?? 0));
    const yw = Array.reduce(
      rows,
      0,
      (total, row) =>
        total +
        ((weights.success[row] ?? 0) * (columnOfResult[row] ?? 0)) / (trials[row] ?? Number.NaN),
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
  const areaColumn = columnOf(cells, config.cells.area, "cells");
  if (!Codes.within(areaColumn, 0, Infinity))
    throw new ConfigError({
      reason: `${config.cells.area} must hold integers from 0 in the cells`,
    });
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
        const estimate = summarise(areaDraws, `area[${index}]`, index, level);
        return Option.match(Option.flatten(Array.get(direct, index)), {
          onNone: () => estimate,
          onSome: (dimensions) => ({ ...estimate, direct: dimensions }),
        });
      }),
      overall: summarise(overallDraws, "population", -1, level),
      areaDraws,
      parameterDraws,
    };
  });
};
