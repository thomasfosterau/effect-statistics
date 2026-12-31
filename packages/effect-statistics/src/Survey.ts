/**
 * Survey weights: raking to margins, calibration to auxiliary totals
 * (linear, bounded linear and raking ratio), post-stratification, Kish's
 * effective sample size, and post-stratifying model predictions over a
 * population's cells. Weights agree with R's `survey` package.
 *
 * @example
 * ```ts
 * import { Result } from "effect"
 * import * as Survey from "@thomasfosterau/effect-statistics/Survey"
 *
 * // Four respondents, raked to a 50/50 sex split and a 30/70 age split.
 * const weights = Survey.rake([1, 1, 1, 1], [
 *   { categories: [0, 0, 0, 1], targets: [50, 50] },
 *   { categories: [0, 1, 1, 1], targets: [30, 70] },
 * ])
 * Result.getOrThrow(weights)
 * ```
 *
 * @since 0.2.0
 */
import * as Array from "effect/Array";
import * as Option from "effect/Option";
import * as Result from "effect/Result";
import * as Schema from "effect/Schema";
import * as Draws from "./Draws.ts";
import * as Linalg from "./Linalg.ts";
import { NotConvergedError } from "./Optimise.ts";

/**
 * The inputs disagree in length, or a category is out of range: a defect in
 * the caller.
 *
 * @example
 * ```ts
 * import * as Survey from "@thomasfosterau/effect-statistics/Survey"
 *
 * Survey.postStratify([1, 1], [0, 3], [10, 10]) // throws a SurveyError
 * ```
 *
 * @category errors
 * @since 0.2.0
 */
export class SurveyError extends Schema.TaggedError<
  SurveyError,
  { readonly brand: unique symbol }
>()("SurveyError", {
  /** What was wrong. */
  reason: Schema.String,
}) {
  /** The reason. */
  override get message(): string {
    return this.reason;
  }
}

/**
 * The targets can't be met: a category with a positive target has no
 * respondents (or none with positive weight).
 *
 * @example
 * ```ts
 * import { Result } from "effect"
 * import * as Survey from "@thomasfosterau/effect-statistics/Survey"
 *
 * Result.isFailure(Survey.rake([1, 1], [{ categories: [0, 0], targets: [5, 5] }])) // true
 * ```
 *
 * @category errors
 * @since 0.2.0
 */
export class EmptyCategoryError extends Schema.TaggedError<
  EmptyCategoryError,
  { readonly brand: unique symbol }
>()("EmptyCategoryError", {
  /** Which margin (0 for post-stratification). */
  margin: Schema.Int,
  /** Which category. */
  category: Schema.Int,
}) {
  /** Where. */
  override get message(): string {
    return `category ${this.category} of margin ${this.margin} has a target but no respondents`;
  }
}

const require = (condition: boolean, reason: string): void => {
  if (!condition) throw new SurveyError({ reason });
};

/**
 * One margin to rake to: each respondent's category, and the population
 * total of each category.
 *
 * @category models
 * @since 0.2.0
 */
export interface Margin {
  /** Each respondent's category, an integer from 0. */
  readonly categories: ArrayLike<number>;
  /** The population total of each category. */
  readonly targets: ArrayLike<number>;
}

/**
 * When to stop iterating.
 *
 * @category models
 * @since 0.2.0
 */
export interface Options {
  /** The largest relative miss on any target that counts as met. Default `1e-10`. */
  readonly tolerance?: number;
  /** Default 1000. */
  readonly maxIterations?: number;
}

const checkCategories = (
  categories: ArrayLike<number>,
  total: number,
  count: number,
  what: string,
) => {
  require(categories.length === total, `${what} needs ${total} entries, got ${categories.length}`);
  require(Array.every(
    globalThis.Array.from(categories),
    (code) => Number.isInteger(code) && code >= 0 && code < count,
  ), `${what}'s categories must be integers in [0, ${count})`);
};

const categoryTotals = (
  weights: Float64Array,
  categories: ArrayLike<number>,
  count: number,
): Float64Array => {
  const totals = new Float64Array(count);
  Array.forEach(globalThis.Array.from(weights), (weight, index) => {
    const category = categories[index] ?? 0;
    totals[category] = (totals[category] ?? 0) + weight;
  });
  return totals;
};

const emptyCategory = (totals: Float64Array, targets: ArrayLike<number>): Option.Option<number> =>
  Array.findFirstIndex(
    globalThis.Array.from(totals),
    (point, index) => !(point > 0) && (targets[index] ?? 0) > 0,
  );

/**
 * Post-stratifies `weights`: scales each stratum's weights to its
 * population total, as R's `survey::postStratify`.
 *
 * @example
 * ```ts
 * import * as Survey from "@thomasfosterau/effect-statistics/Survey"
 *
 * Survey.postStratify([1, 1, 2], [0, 1, 1], [10, 30]) // Float64Array [10, 10, 20]
 * ```
 *
 * @category weighting
 * @since 0.2.0
 */
export const postStratify = (
  weights: ArrayLike<number>,
  strata: ArrayLike<number>,
  totals: ArrayLike<number>,
): Float64Array => {
  const values = Float64Array.from(weights);
  checkCategories(strata, values.length, totals.length, "strata");
  const sums = categoryTotals(values, strata, totals.length);
  return Float64Array.from(values, (wi, row) => {
    const strataEntry = strata[row] ?? 0;
    return (wi * (totals[strataEntry] ?? 0)) / (sums[strataEntry] ?? 1);
  });
};

/**
 * Rakes `weights` to each margin's totals in turn (iterative proportional
 * fitting) until every margin is met, as R's `survey::rake`.
 *
 * Fails with an `EmptyCategoryError` when a category with a positive target
 * has no respondents, or a `NotConvergedError` when the margins can't all be
 * met (they disagree on the population total, say).
 *
 * @example
 * ```ts
 * import { Result } from "effect"
 * import * as Survey from "@thomasfosterau/effect-statistics/Survey"
 *
 * const w = Result.getOrThrow(
 *   Survey.rake([1, 1, 1], [
 *     { categories: [0, 1, 1], targets: [40, 60] },
 *     { categories: [0, 0, 1], targets: [50, 50] },
 *   ]),
 * )
 * ```
 *
 * @category weighting
 * @since 0.2.0
 */
export const rake = (
  weights: ArrayLike<number>,
  margins: ReadonlyArray<Margin>,
  options: Options = {},
): Result.Result<Float64Array, EmptyCategoryError | NotConvergedError> => {
  const count = weights.length;
  Array.forEach(margins, (margin, index) =>
    checkCategories(margin.categories, count, margin.targets.length, `margin ${index}`),
  );
  const tolerance = options.tolerance ?? 1e-10;
  const maxIterations = options.maxIterations ?? 1000;
  const values = Float64Array.from(weights);
  const empty = Array.findFirst(
    Array.map(margins, (match, margin) =>
      Option.map(
        emptyCategory(
          categoryTotals(values, match.categories, match.targets.length),
          match.targets,
        ),
        (category) => ({
          margin,
          category,
        }),
      ),
    ),
    Option.isSome,
  );
  if (Option.isSome(empty) && Option.isSome(empty.value)) {
    return Result.fail(new EmptyCategoryError(empty.value.value));
  }
  const miss = () =>
    Math.max(
      0,
      ...Array.flatMap(margins, (margin) =>
        globalThis.Array.from(
          categoryTotals(values, margin.categories, margin.targets.length),
          (index, code) =>
            Math.abs(index - (margin.targets[code] ?? 0)) /
            Math.max(1, Math.abs(margin.targets[code] ?? 0)),
        ),
      ),
    );
  const sweep = (iteration: number): Result.Result<Float64Array, NotConvergedError> => {
    Array.forEach(margins, (margin) => {
      const totals = categoryTotals(values, margin.categories, margin.targets.length);
      Array.forEach(Array.range(0, count - 1), (row) => {
        const category = margin.categories[row] ?? 0;
        const total = totals[category] ?? 0;
        values[row] =
          total > 0 ? ((values[row] ?? 0) * (margin.targets[category] ?? 0)) / total : 0;
      });
    });
    const achieved = miss();
    if (achieved <= tolerance) return Result.succeed(values);
    if (iteration >= maxIterations) {
      return Result.fail(
        new NotConvergedError({
          method: "Survey.rake",
          reason: "maxIterations",
          iterations: iteration,
          value: achieved,
        }),
      );
    }
    return sweep(iteration + 1);
  };
  return sweep(1);
};

/**
 * The calibration distance: `"linear"` (the generalised regression
 * estimator, whose weights can go negative unless bounded) or `"raking"`
 * (multiplicative, so weights stay positive).
 *
 * @category models
 * @since 0.2.0
 */
export type Calibration = "linear" | "raking";

/**
 * Calibration options.
 *
 * @category models
 * @since 0.2.0
 */
export interface CalibrateOptions extends Options {
  /** Default `"linear"`. */
  readonly method?: Calibration;
  /** Bounds on each weight's ratio to its starting weight, such as `[0.5, 2]` (linear only). */
  readonly bounds?: readonly [number, number];
}

const calfun = (method: Calibration, bounds: readonly [number, number]) =>
  method === "raking"
    ? { g: (uniform: number) => Math.expm1(uniform), dg: (uniform: number) => Math.exp(uniform) }
    : {
        g: (uniform: number) => Math.min(Math.max(uniform, bounds[0] - 1), bounds[1] - 1),
        dg: (uniform: number) => (uniform < bounds[1] - 1 && uniform > bounds[0] - 1 ? 1 : 0),
      };

/**
 * Calibrates `weights` so the weighted totals of the auxiliary columns of
 * `design` equal `totals` (include a column of ones to fix the population
 * size). Each weight becomes `wᵢ·F(xᵢᵀλ)` for the calibration's `F`, found by
 * Newton's method as R's `survey::calibrate` does.
 *
 * Fails with a `NotConvergedError` when the totals can't be met (outside the
 * bounds, say), or a `Linalg.SingularMatrixError` when the auxiliary columns
 * are collinear.
 *
 * @example
 * ```ts
 * import { Result } from "effect"
 * import * as Linalg from "@thomasfosterau/effect-statistics/Linalg"
 * import * as Survey from "@thomasfosterau/effect-statistics/Survey"
 *
 * // Match a population of 100 with a total income of 5,000.
 * const x = Linalg.fromRows([[1, 30], [1, 50], [1, 80]])
 * Result.getOrThrow(Survey.calibrate([10, 10, 10], x, [100, 5000]))
 * ```
 *
 * @category weighting
 * @since 0.2.0
 */
export const calibrate = (
  weights: ArrayLike<number>,
  design: Linalg.Matrix,
  totals: ArrayLike<number>,
  options: CalibrateOptions = {},
): Result.Result<Float64Array, NotConvergedError | Linalg.SingularMatrixError> => {
  const { cols, rows } = design;
  require(weights.length === rows, `weights needs ${rows} entries, got ${weights.length}`);
  require(totals.length === cols, `totals needs ${cols} entries, got ${totals.length}`);
  const tolerance = options.tolerance ?? 1e-10;
  const maxIterations = options.maxIterations ?? 1000;
  const calfunResult = calfun(options.method ?? "linear", options.bounds ?? [-Infinity, Infinity]);
  const values = Float64Array.from(weights);
  const callback = (row: number, right: number) => design.data[row * cols + right] ?? 0;
  const indices = Array.range(0, rows - 1);
  const columns = Array.range(0, cols - 1);
  const sampleTotals = Array.map(columns, (column) =>
    Array.reduce(
      indices,
      0,
      (total, index) => total + (values[index] ?? 0) * callback(index, column),
    ),
  );
  const misfit = (gradient: Float64Array) =>
    Array.map(
      columns,
      (column) =>
        (totals[column] ?? 0) -
        (sampleTotals[column] ?? 0) -
        Array.reduce(
          indices,
          0,
          (total, index) =>
            total + (values[index] ?? 0) * (gradient[index] ?? 0) * callback(index, column),
        ),
    );
  const evaluate = (lambda: ReadonlyArray<number>) => {
    const upper = Float64Array.from(indices, (row) =>
      Array.reduce(
        columns,
        0,
        (total, column) => total + callback(row, column) * (lambda[column] ?? 0),
      ),
    );
    return {
      g: Float64Array.from(upper, calfunResult.g),
      dg: Float64Array.from(upper, calfunResult.dg),
    };
  };
  const achieved = (size: ReadonlyArray<number>) =>
    Math.max(
      ...Array.map(size, (value, index) => Math.abs(value) / (1 + Math.abs(totals[index] ?? 0))),
    );
  const step = (
    lambda: ReadonlyArray<number>,
    iteration: number,
  ): Result.Result<Float64Array, NotConvergedError | Linalg.SingularMatrixError> => {
    const { dg, g: gradient } = evaluate(lambda);
    const linalg = Linalg.make(
      cols,
      cols,
      Float64Array.from({ length: cols * cols }, (_, at) =>
        Array.reduce(
          indices,
          0,
          (total, index) =>
            total +
            (values[index] ?? 0) *
              (dg[index] ?? 0) *
              callback(index, Math.floor(at / cols)) *
              callback(index, at % cols),
        ),
      ),
    );
    const solved = Linalg.solve(linalg, misfit(gradient));
    if (Result.isFailure(solved))
      return Result.fail(new Linalg.SingularMatrixError({ operation: "Survey.calibrate" }));
    const next = Array.map(lambda, (level, index) => level + (solved.success[index] ?? 0));
    const after = evaluate(next);
    const left = achieved(misfit(after.g));
    if (left < tolerance)
      return Result.succeed(Float64Array.from(values, (wi, row) => wi * (1 + (after.g[row] ?? 0))));
    if (iteration >= maxIterations) {
      return Result.fail(
        new NotConvergedError({
          method: "Survey.calibrate",
          reason: "maxIterations",
          iterations: iteration,
          value: left,
        }),
      );
    }
    return step(next, iteration + 1);
  };
  return step(
    Array.makeBy(cols, () => 0),
    1,
  );
};

/**
 * Kish's effective sample size, `(Σw)² / Σw²`: how many equally weighted
 * respondents the weighted sample is worth.
 *
 * @example
 * ```ts
 * import * as Survey from "@thomasfosterau/effect-statistics/Survey"
 *
 * Survey.effectiveSampleSize([1, 1, 2, 4]) // 64 / 22 ≈ 2.91
 * ```
 *
 * @category diagnostics
 * @since 0.2.0
 */
export const effectiveSampleSize = (weights: ArrayLike<number>): number => {
  const ws = globalThis.Array.from(weights);
  const total = Array.reduce(ws, 0, (result, weight) => result + weight);
  return (total * total) / Array.reduce(ws, 0, (result, weight) => result + weight * weight);
};

/**
 * The design effect of weighting, `n / effectiveSampleSize` (Kish's
 * `1 + CV²`): how much the weights inflate a mean's variance.
 *
 * @example
 * ```ts
 * import * as Survey from "@thomasfosterau/effect-statistics/Survey"
 *
 * Survey.designEffect([1, 1, 2, 4]) // 4 / 2.91 ≈ 1.375
 * ```
 *
 * @category diagnostics
 * @since 0.2.0
 */
export const designEffect = (weights: ArrayLike<number>): number =>
  weights.length / effectiveSampleSize(weights);

/**
 * Post-stratifies cell estimates: the count-weighted mean of `values` over
 * the cells of each group (say, each electorate), `Σ Nc·θc / Σ Nc`. Without
 * groups, one estimate for the whole population.
 *
 * @example
 * ```ts
 * import * as Survey from "@thomasfosterau/effect-statistics/Survey"
 *
 * // Four cells in two areas.
 * Survey.poststratify([0.4, 0.6, 0.5, 0.7], [100, 300, 200, 200], { index: [0, 0, 1, 1], count: 2 })
 * // Float64Array [0.55, 0.6]
 * ```
 *
 * @category post-stratification
 * @since 0.2.0
 */
export const poststratify = (
  values: ArrayLike<number>,
  counts: ArrayLike<number>,
  groups?: { readonly index: ArrayLike<number>; readonly count: number },
): Float64Array => {
  const cells = values.length;
  require(counts.length === cells, `counts needs ${cells} entries, got ${counts.length}`);
  const index = groups?.index ?? new Int32Array(cells);
  const count = groups?.count ?? 1;
  checkCategories(index, cells, count, "groups");
  const numerator = new Float64Array(count);
  const denominator = new Float64Array(count);
  Array.forEach(Array.range(0, cells - 1), (code) => {
    if (code >= cells) return;
    const indexEntry = index[code] ?? 0;
    numerator[indexEntry] =
      (numerator[indexEntry] ?? 0) + (counts[code] ?? 0) * (values[code] ?? 0);
    denominator[indexEntry] = (denominator[indexEntry] ?? 0) + (counts[code] ?? 0);
  });
  return Float64Array.from(numerator, (scale, group) => scale / (denominator[group] ?? Number.NaN));
};

/**
 * Post-stratifies each draw of cell estimates, giving draws of the group
 * estimates (named `names`, or `group[g]`), with their intervals and
 * probabilities in `Draws`. `draws` holds one parameter per cell.
 *
 * @example
 * ```ts
 * import * as Draws from "@thomasfosterau/effect-statistics/Draws"
 * import * as Survey from "@thomasfosterau/effect-statistics/Survey"
 *
 * const cells = Draws.fromRows(["c0", "c1"], [[0.4, 0.6], [0.5, 0.7]])
 * Draws.values(Survey.poststratifyDraws(cells, [1, 3]), 0) // Float64Array [0.55, 0.65]
 * ```
 *
 * @category post-stratification
 * @since 0.2.0
 */
export const poststratifyDraws = (
  draws: Draws.Draws,
  counts: ArrayLike<number>,
  groups?: {
    readonly index: ArrayLike<number>;
    readonly count: number;
    readonly names?: ReadonlyArray<string>;
  },
): Draws.Draws => {
  const cells = draws.parameters.length;
  require(counts.length === cells, `counts needs ${cells} entries, got ${counts.length}`);
  const count = groups?.count ?? 1;
  const names =
    groups?.names ??
    (count === 1 ? ["population"] : Array.makeBy(count, (index) => `group[${index}]`));
  const total = draws.chains * draws.draws;
  const out = Draws.make(draws.chains, draws.draws, names);
  Array.forEach(Array.range(0, total - 1), (dimensions) => {
    if (dimensions >= total) return;
    out.data.set(
      poststratify(
        draws.data.subarray(dimensions * cells, (dimensions + 1) * cells),
        counts,
        groups,
      ),
      dimensions * count,
    );
  });
  return out;
};
