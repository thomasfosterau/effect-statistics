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

const checkCategories = (categories: ArrayLike<number>, n: number, count: number, what: string) => {
  require(categories.length === n, `${what} needs ${n} entries, got ${categories.length}`);
  require(Array.every(
    globalThis.Array.from(categories),
    (c) => Number.isInteger(c) && c >= 0 && c < count,
  ), `${what}'s categories must be integers in [0, ${count})`);
};

const categoryTotals = (
  weights: Float64Array,
  categories: ArrayLike<number>,
  count: number,
): Float64Array => {
  const totals = new Float64Array(count);
  Array.forEach(globalThis.Array.from(weights), (w, i) => {
    const c = categories[i] ?? 0;
    totals[c] = (totals[c] ?? 0) + w;
  });
  return totals;
};

const emptyCategory = (totals: Float64Array, targets: ArrayLike<number>): Option.Option<number> =>
  Array.findFirstIndex(globalThis.Array.from(totals), (t, c) => !(t > 0) && (targets[c] ?? 0) > 0);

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
  const w = Float64Array.from(weights);
  checkCategories(strata, w.length, totals.length, "strata");
  const sums = categoryTotals(w, strata, totals.length);
  return Float64Array.from(w, (wi, i) => {
    const s = strata[i] ?? 0;
    return (wi * (totals[s] ?? 0)) / (sums[s] ?? 1);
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
  const n = weights.length;
  Array.forEach(margins, (m, k) =>
    checkCategories(m.categories, n, m.targets.length, `margin ${k}`),
  );
  const tolerance = options.tolerance ?? 1e-10;
  const maxIterations = options.maxIterations ?? 1000;
  const w = Float64Array.from(weights);
  const empty = Array.findFirst(
    Array.map(margins, (m, margin) =>
      Option.map(
        emptyCategory(categoryTotals(w, m.categories, m.targets.length), m.targets),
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
      ...Array.flatMap(margins, (m) =>
        globalThis.Array.from(
          categoryTotals(w, m.categories, m.targets.length),
          (t, c) => Math.abs(t - (m.targets[c] ?? 0)) / Math.max(1, Math.abs(m.targets[c] ?? 0)),
        ),
      ),
    );
  const sweep = (iteration: number): Result.Result<Float64Array, NotConvergedError> => {
    Array.forEach(margins, (m) => {
      const totals = categoryTotals(w, m.categories, m.targets.length);
      Array.forEach(Array.range(0, n - 1), (i) => {
        const c = m.categories[i] ?? 0;
        const t = totals[c] ?? 0;
        w[i] = t > 0 ? ((w[i] ?? 0) * (m.targets[c] ?? 0)) / t : 0;
      });
    });
    const achieved = miss();
    if (achieved <= tolerance) return Result.succeed(w);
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
    ? { g: (u: number) => Math.expm1(u), dg: (u: number) => Math.exp(u) }
    : {
        g: (u: number) => Math.min(Math.max(u, bounds[0] - 1), bounds[1] - 1),
        dg: (u: number) => (u < bounds[1] - 1 && u > bounds[0] - 1 ? 1 : 0),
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
  const { cols: k, rows: n } = design;
  require(weights.length === n, `weights needs ${n} entries, got ${weights.length}`);
  require(totals.length === k, `totals needs ${k} entries, got ${totals.length}`);
  const tolerance = options.tolerance ?? 1e-10;
  const maxIterations = options.maxIterations ?? 1000;
  const f = calfun(options.method ?? "linear", options.bounds ?? [-Infinity, Infinity]);
  const w = Float64Array.from(weights);
  const x = (i: number, j: number) => design.data[i * k + j] ?? 0;
  const indices = Array.range(0, n - 1);
  const columns = Array.range(0, k - 1);
  const sampleTotals = Array.map(columns, (j) =>
    Array.reduce(indices, 0, (s, i) => s + (w[i] ?? 0) * x(i, j)),
  );
  const misfit = (g: Float64Array) =>
    Array.map(
      columns,
      (j) =>
        (totals[j] ?? 0) -
        (sampleTotals[j] ?? 0) -
        Array.reduce(indices, 0, (s, i) => s + (w[i] ?? 0) * (g[i] ?? 0) * x(i, j)),
    );
  const evaluate = (lambda: ReadonlyArray<number>) => {
    const u = Float64Array.from(indices, (i) =>
      Array.reduce(columns, 0, (s, j) => s + x(i, j) * (lambda[j] ?? 0)),
    );
    return { g: Float64Array.from(u, f.g), dg: Float64Array.from(u, f.dg) };
  };
  const achieved = (m: ReadonlyArray<number>) =>
    Math.max(...Array.map(m, (v, j) => Math.abs(v) / (1 + Math.abs(totals[j] ?? 0))));
  const step = (
    lambda: ReadonlyArray<number>,
    iteration: number,
  ): Result.Result<Float64Array, NotConvergedError | Linalg.SingularMatrixError> => {
    const { dg, g } = evaluate(lambda);
    const t = Linalg.make(
      k,
      k,
      Float64Array.from({ length: k * k }, (_, at) =>
        Array.reduce(
          indices,
          0,
          (s, i) => s + (w[i] ?? 0) * (dg[i] ?? 0) * x(i, Math.floor(at / k)) * x(i, at % k),
        ),
      ),
    );
    const solved = Linalg.solve(t, misfit(g));
    if (Result.isFailure(solved))
      return Result.fail(new Linalg.SingularMatrixError({ operation: "Survey.calibrate" }));
    const next = Array.map(lambda, (l, j) => l + (solved.success[j] ?? 0));
    const after = evaluate(next);
    const left = achieved(misfit(after.g));
    if (left < tolerance)
      return Result.succeed(Float64Array.from(w, (wi, i) => wi * (1 + (after.g[i] ?? 0))));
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
    Array.makeBy(k, () => 0),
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
  const total = Array.reduce(ws, 0, (s, w) => s + w);
  return (total * total) / Array.reduce(ws, 0, (s, w) => s + w * w);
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
  Array.forEach(Array.range(0, cells - 1), (c) => {
    if (c >= cells) return;
    const g = index[c] ?? 0;
    numerator[g] = (numerator[g] ?? 0) + (counts[c] ?? 0) * (values[c] ?? 0);
    denominator[g] = (denominator[g] ?? 0) + (counts[c] ?? 0);
  });
  return Float64Array.from(numerator, (s, g) => s / (denominator[g] ?? Number.NaN));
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
    groups?.names ?? (count === 1 ? ["population"] : Array.makeBy(count, (g) => `group[${g}]`));
  const total = draws.chains * draws.draws;
  const out = Draws.make(draws.chains, draws.draws, names);
  Array.forEach(Array.range(0, total - 1), (d) => {
    if (d >= total) return;
    out.data.set(
      poststratify(draws.data.subarray(d * cells, (d + 1) * cells), counts, groups),
      d * count,
    );
  });
  return out;
};
