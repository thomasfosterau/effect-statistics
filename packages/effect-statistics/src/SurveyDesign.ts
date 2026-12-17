/**
 * Design-based estimation, as R's `survey`: a design records how the sample
 * was drawn (strata, clusters, weights, finite population corrections), and
 * every estimate's standard error comes from it, by Taylor linearisation
 * or by replicate weights (jackknife, balanced repeated replication,
 * bootstrap). Means, totals, ratios, quantiles and survey-weighted GLMs.
 *
 * @example
 * ```ts
 * import * as SurveyDesign from "@thomasfosterau/effect-statistics/SurveyDesign"
 *
 * // A poll stratified by region, with weights.
 * const design = SurveyDesign.make({
 *   weights: [120, 120, 120, 80, 80, 80],
 *   strata: ["north", "north", "north", "south", "south", "south"],
 * })
 * SurveyDesign.mean(design, [[1, 0, 1, 1, 1, 0]]).standardError
 * ```
 *
 * @since 0.3.0
 */
import * as Array from "effect/Array";
import * as Match from "effect/Match";
import * as Order from "effect/Order";
import * as Result from "effect/Result";
import * as Distribution from "./Distribution.ts";
import * as Glm from "./Glm.ts";
import * as Kernel from "./internal/survey.ts";
import * as Linalg from "./Linalg.ts";
import type * as Optimise from "./Optimise.ts";

/**
 * How the sample was drawn. Rows without `strata` share one stratum; rows
 * without `clusters` are each their own primary sampling unit (PSU).
 * Cluster labels are read within strata, as R's `nest = TRUE`.
 *
 * @category models
 * @since 0.3.0
 */
export interface Options {
  /** Sampling weights: the inverse of each row's inclusion probability. */
  readonly weights: ArrayLike<number>;
  readonly strata?: ReadonlyArray<string | number>;
  /** The first-stage cluster each row belongs to. Variance is estimated from these PSUs alone (the ultimate-cluster approximation). */
  readonly clusters?: ReadonlyArray<string | number>;
  /**
   * The population size of each row's stratum, counted in PSUs when
   * clustered: the finite population correction `1 − nₕ/Nₕ`. Without it,
   * PSUs count as drawn with replacement.
   */
  readonly populationSize?: ArrayLike<number>;
  /** A stratum with one PSU: `"fail"` (the default, throws) or `"remove"` (it adds no variance). */
  readonly lonelyPsu?: "fail" | "remove";
}

/**
 * A design for Taylor-linearisation variance.
 *
 * @category models
 * @since 0.3.0
 */
export interface Linearised {
  readonly _tag: "Linearised";
  readonly weights: Float64Array;
  readonly layout: Kernel.Layout;
  /** PSUs less strata: the degrees of freedom of the variance estimate. */
  readonly degreesOfFreedom: number;
}

/**
 * A design for replicate-weight variance: `scale · Σᵣ rscaleᵣ (θᵣ − θ̄)²`.
 *
 * @category models
 * @since 0.3.0
 */
export interface Replicate {
  readonly _tag: "Replicate";
  readonly weights: Float64Array;
  /** `count × n`, one row per replicate. */
  readonly replicates: Float64Array;
  readonly count: number;
  readonly scale: number;
  readonly rscales: Float64Array;
  /** Replicates less one. */
  readonly degreesOfFreedom: number;
}

/**
 * @category models
 * @since 0.3.0
 */
export type Design = Linearised | Replicate;

/**
 * An estimate and its design-based covariance.
 *
 * @category models
 * @since 0.3.0
 */
export interface Estimate {
  readonly estimate: Float64Array;
  readonly covariance: Linalg.Matrix;
  readonly standardError: Float64Array;
}

/**
 * A design from its weights, strata, clusters and population sizes.
 * Throws a `RangeError` when the columns' lengths differ, a weight is
 * negative, or (by default) a stratum has a single PSU.
 *
 * @example
 * ```ts
 * import * as SurveyDesign from "@thomasfosterau/effect-statistics/SurveyDesign"
 *
 * // Two schools from each of two districts, out of 10 districts.
 * SurveyDesign.make({ weights: [5, 5, 5, 5], clusters: [1, 1, 2, 2], populationSize: [10, 10, 10, 10] })
 *   .degreesOfFreedom // 1
 * ```
 *
 * @category constructors
 * @since 0.3.0
 */
export const make = (options: Options): Linearised => {
  const weights = Float64Array.from(options.weights);
  const n = weights.length;
  const columns = [options.strata, options.clusters, options.populationSize];
  if (columns.some((c) => c !== undefined && c.length !== n))
    throw new RangeError("SurveyDesign.make: every column must have one entry per row");
  if (!weights.every((w) => w >= 0 && Number.isFinite(w)))
    throw new RangeError("SurveyDesign.make: weights must be finite and non-negative");
  const stratumRow = Kernel.indices(
    globalThis.Array.from({ length: n }, (_, i) => String(options.strata?.[i] ?? "")),
  );
  const psu = Kernel.indices(
    globalThis.Array.from(
      { length: n },
      (_, i) =>
        `${stratumRow[i]}\u0000${options.clusters === undefined ? i : String(options.clusters[i])}`,
    ),
  );
  const psus = Math.max(...psu, -1) + 1;
  const strata = Math.max(...stratumRow, -1) + 1;
  const psuStratum = new Int32Array(psus);
  psu.forEach((j, i) => {
    psuStratum[j] = stratumRow[i] ?? 0;
  });
  const sampled = new Int32Array(strata);
  psuStratum.forEach((h) => {
    sampled[h] = (sampled[h] ?? 0) + 1;
  });
  const population = new Float64Array(strata);
  stratumRow.forEach((h, i) => {
    population[h] = options.populationSize?.[i] ?? 0;
  });
  if ((options.lonelyPsu ?? "fail") === "fail" && sampled.some((m) => m < 2))
    throw new RangeError(
      'SurveyDesign.make: a stratum has a single PSU; pass lonelyPsu: "remove" to allow it',
    );
  return {
    _tag: "Linearised",
    weights,
    layout: {
      n,
      psu,
      psuStratum,
      psus,
      strata,
      sampled,
      fraction: sampled.reduce<Float64Array>((f, m, h) => {
        const big = population[h] ?? 0;
        f[h] = big > 0 ? m / big : 0;
        return f;
      }, new Float64Array(strata)),
    },
    degreesOfFreedom: psus - strata,
  };
};

const fromKernel = (weights: Float64Array, r: Kernel.Replicates): Replicate => ({
  _tag: "Replicate",
  weights,
  replicates: r.weights,
  count: r.count,
  scale: r.scale,
  rscales: r.rscales,
  degreesOfFreedom: r.count - 1,
});

/**
 * How to build replicate weights:
 *
 * - `"jk1"`: delete one PSU at a time, for an unstratified design.
 * - `"jkn"`: delete one PSU at a time within each stratum.
 * - `"brr"`: balanced repeated replication, for exactly two PSUs per stratum.
 * - `"bootstrap"`: the Rao–Wu rescaled bootstrap, `replicates` times, drawing from `source`.
 *
 * The jackknives carry the finite population correction; BRR and the bootstrap don't.
 *
 * @category models
 * @since 0.3.0
 */
export type ReplicateOptions =
  | { readonly type: "jk1" | "jkn" | "brr" }
  | {
      readonly type: "bootstrap";
      readonly replicates: number;
      readonly source: Distribution.Source;
    };

/**
 * A replicate-weight design from a linearisation design, as R's
 * `as.svrepdesign`. Throws a `RangeError` when the design doesn't suit the
 * method.
 *
 * @example
 * ```ts
 * import * as SurveyDesign from "@thomasfosterau/effect-statistics/SurveyDesign"
 *
 * const design = SurveyDesign.make({ weights: [4, 4, 4, 4, 4, 4], clusters: [1, 1, 2, 2, 3, 3] })
 * SurveyDesign.replicate(design, { type: "jk1" }).count // 3
 * ```
 *
 * @category constructors
 * @since 0.3.0
 */
export const replicate = (design: Linearised, options: ReplicateOptions): Replicate => {
  const { layout, weights } = design;
  return Match.value(options).pipe(
    Match.discriminatorsExhaustive("type")({
      jk1: () => {
        if (layout.strata !== 1)
          throw new RangeError("SurveyDesign.replicate: jk1 needs an unstratified design");
        return fromKernel(weights, Kernel.jackknife(layout, weights, true));
      },
      jkn: () => fromKernel(weights, Kernel.jackknife(layout, weights, false)),
      brr: () => {
        if (!layout.sampled.every((m) => m === 2))
          throw new RangeError(
            "SurveyDesign.replicate: brr needs exactly two PSUs in every stratum",
          );
        return fromKernel(weights, Kernel.brr(layout, weights));
      },
      bootstrap: ({ replicates, source }) => {
        if (!(Number.isInteger(replicates) && replicates >= 2))
          throw new RangeError(
            "SurveyDesign.replicate: the bootstrap needs at least two replicates",
          );
        return fromKernel(
          weights,
          Kernel.bootstrap(layout, weights, replicates, () => source.nextDouble()),
        );
      },
    }),
  );
};

/**
 * A replicate design from weights someone else made, such as those a
 * statistics agency publishes. `rscales` defaults to all ones.
 *
 * @example
 * ```ts
 * import * as SurveyDesign from "@thomasfosterau/effect-statistics/SurveyDesign"
 *
 * const design = SurveyDesign.fromReplicateWeights([2, 2, 2], [[0, 3, 3], [3, 0, 3], [3, 3, 0]], { scale: 2 / 3 })
 * SurveyDesign.total(design, [[1, 2, 3]]).estimate // [12]
 * ```
 *
 * @category constructors
 * @since 0.3.0
 */
export const fromReplicateWeights = (
  weights: ArrayLike<number>,
  replicates: ReadonlyArray<ArrayLike<number>>,
  options: { readonly scale: number; readonly rscales?: ArrayLike<number> },
): Replicate => {
  const n = weights.length;
  if (replicates.some((r) => r.length !== n))
    throw new RangeError(
      "SurveyDesign.fromReplicateWeights: each replicate needs one weight per row",
    );
  const rscales = Float64Array.from(options.rscales ?? new Float64Array(replicates.length).fill(1));
  if (rscales.length !== replicates.length)
    throw new RangeError("SurveyDesign.fromReplicateWeights: give one rscale per replicate");
  return {
    _tag: "Replicate",
    weights: Float64Array.from(weights),
    replicates: Float64Array.from(replicates.flatMap((r) => globalThis.Array.from(r))),
    count: replicates.length,
    scale: options.scale,
    rscales,
    degreesOfFreedom: replicates.length - 1,
  };
};

/** An estimator: its value under any weights, and its influence values for linearisation. */
interface Statistic {
  readonly k: number;
  readonly estimate: (w: Float64Array) => Float64Array;
  /** `n × k`, row-major. */
  readonly influence: (w: Float64Array, theta: Float64Array) => Float64Array;
}

const replicateWeights = (d: Replicate, r: number) =>
  d.replicates.subarray(r * d.weights.length, (r + 1) * d.weights.length);

const evaluate = (design: Design, statistic: Statistic): Estimate => {
  const { k } = statistic;
  const theta = statistic.estimate(design.weights);
  const covariance = Match.valueTags(design, {
    Linearised: (d) => Kernel.linearised(d.layout, statistic.influence(d.weights, theta), k),
    Replicate: (d) =>
      Kernel.replicated(
        Float64Array.from(
          globalThis.Array.from({ length: d.count }, (_, r) =>
            globalThis.Array.from(statistic.estimate(replicateWeights(d, r))),
          ).flat(),
        ),
        k,
        d.scale,
        d.rscales,
      ),
  });
  return {
    estimate: theta,
    covariance: Linalg.make(k, k, covariance),
    standardError: Float64Array.from({ length: k }, (_, a) =>
      Math.sqrt(covariance[a * k + a] ?? Number.NaN),
    ),
  };
};

const sum = (w: ArrayLike<number>, f: (i: number) => number) =>
  globalThis.Array.from({ length: w.length }, (_, i) => (w[i] ?? 0) * f(i)).reduce(
    (a, b) => a + b,
    0,
  );

const checkColumns = (
  design: Design,
  columns: ReadonlyArray<ArrayLike<number>>,
  operation: string,
) => {
  if (columns.some((c) => c.length !== design.weights.length))
    throw new RangeError(`SurveyDesign.${operation}: each variable needs one value per row`);
};

/**
 * Influence values `wᵢ · f(i, a)`, laid out `n × k`.
 */
const influenceOf = (w: Float64Array, k: number, f: (i: number, a: number) => number) =>
  Float64Array.from({ length: w.length * k }, (_, e) => {
    const i = Math.floor(e / k);
    return (w[i] ?? 0) * f(i, e % k);
  });

/**
 * Population totals `Σ wᵢ yᵢ`, one per variable, as R's `svytotal`.
 *
 * @example
 * ```ts
 * import * as SurveyDesign from "@thomasfosterau/effect-statistics/SurveyDesign"
 *
 * const design = SurveyDesign.make({ weights: [10, 10, 20, 20], strata: [1, 1, 2, 2] })
 * SurveyDesign.total(design, [[1, 0, 1, 1]]).estimate // [50]
 * ```
 *
 * @category estimates
 * @since 0.3.0
 */
export const total = (design: Design, variables: ReadonlyArray<ArrayLike<number>>): Estimate => {
  checkColumns(design, variables, "total");
  const k = variables.length;
  return evaluate(design, {
    k,
    estimate: (w) => Float64Array.from(variables, (y) => sum(w, (i) => y[i] ?? 0)),
    influence: (w) => influenceOf(w, k, (i, a) => variables[a]?.[i] ?? 0),
  });
};

/**
 * Population means `Σ wᵢ yᵢ / Σ wᵢ`, one per variable, as R's `svymean`.
 *
 * @example
 * ```ts
 * import * as SurveyDesign from "@thomasfosterau/effect-statistics/SurveyDesign"
 *
 * const design = SurveyDesign.make({ weights: [10, 10, 20, 20], strata: [1, 1, 2, 2] })
 * SurveyDesign.mean(design, [[1, 0, 1, 1]]).estimate // [0.833…]
 * ```
 *
 * @category estimates
 * @since 0.3.0
 */
export const mean = (design: Design, variables: ReadonlyArray<ArrayLike<number>>): Estimate => {
  checkColumns(design, variables, "mean");
  const k = variables.length;
  const estimate = (w: Float64Array) => {
    const total = sum(w, () => 1);
    return Float64Array.from(variables, (y) => sum(w, (i) => y[i] ?? 0) / total);
  };
  return evaluate(design, {
    k,
    estimate,
    influence: (w, theta) => {
      const total = sum(w, () => 1);
      return influenceOf(w, k, (i, a) => ((variables[a]?.[i] ?? 0) - (theta[a] ?? 0)) / total);
    },
  });
};

/**
 * The ratio of two population totals, `Σ wᵢ yᵢ / Σ wᵢ xᵢ`, as R's `svyratio`.
 *
 * @example
 * ```ts
 * import * as SurveyDesign from "@thomasfosterau/effect-statistics/SurveyDesign"
 *
 * // Students tested per enrolled student.
 * const design = SurveyDesign.make({ weights: [3, 3, 3, 3] })
 * SurveyDesign.ratio(design, [90, 180, 45, 300], [100, 200, 50, 320]).estimate // [0.9…]
 * ```
 *
 * @category estimates
 * @since 0.3.0
 */
export const ratio = (
  design: Design,
  numerator: ArrayLike<number>,
  denominator: ArrayLike<number>,
): Estimate => {
  checkColumns(design, [numerator, denominator], "ratio");
  return evaluate(design, {
    k: 1,
    estimate: (w) =>
      Float64Array.of(sum(w, (i) => numerator[i] ?? 0) / sum(w, (i) => denominator[i] ?? 0)),
    influence: (w, theta) => {
      const x = sum(w, (i) => denominator[i] ?? 0);
      return influenceOf(
        w,
        1,
        (i) => ((numerator[i] ?? 0) - (theta[0] ?? 0) * (denominator[i] ?? 0)) / x,
      );
    },
  });
};

/**
 * Quantiles with Woodruff confidence intervals.
 *
 * @category models
 * @since 0.3.0
 */
export interface Quantiles {
  readonly estimate: Float64Array;
  readonly lower: Float64Array;
  readonly upper: Float64Array;
  /** The interval's width over twice its critical value, as R reports it. */
  readonly standardError: Float64Array;
}

/** The smallest `x` whose weighted CDF reaches `p` (R's `qrule = "math"`). */
const weightedQuantile =
  (order: ReadonlyArray<number>, x: ArrayLike<number>, w: ArrayLike<number>, total: number) =>
  (p: number) => {
    const target = p * total;
    const found = order.reduce<{ readonly cumulative: number; readonly value: number }>(
      (acc, i) => {
        if (acc.cumulative >= target && Number.isFinite(acc.value)) return acc;
        return { cumulative: acc.cumulative + (w[i] ?? 0), value: x[i] ?? Number.NaN };
      },
      { cumulative: 0, value: Number.NaN },
    );
    return found.value;
  };

/**
 * Quantiles of a variable's population distribution, with Woodruff
 * intervals (an interval for the estimated CDF at the quantile, mapped
 * back through the quantile function; `NaN` where it leaves `[0, 1]`), as R's `svyquantile` with its defaults. The
 * critical value is Student's t on the design's degrees of freedom.
 *
 * @example
 * ```ts
 * import * as SurveyDesign from "@thomasfosterau/effect-statistics/SurveyDesign"
 *
 * const design = SurveyDesign.make({ weights: [1, 2, 1, 2, 1, 2, 1, 2], strata: [1, 1, 1, 1, 2, 2, 2, 2] })
 * SurveyDesign.quantile(design, [3, 1, 4, 1, 5, 9, 2, 6], [0.5]).estimate
 * ```
 *
 * @category estimates
 * @since 0.3.0
 */
export const quantile = (
  design: Design,
  variable: ArrayLike<number>,
  probabilities: ReadonlyArray<number>,
  options: { readonly level?: number } = {},
): Quantiles => {
  checkColumns(design, [variable], "quantile");
  const order = Array.sort(
    globalThis.Array.from({ length: variable.length }, (_, i) => i),
    Order.mapInput(Order.Number, (i: number) => variable[i] ?? 0),
  );
  const w = design.weights;
  const q = weightedQuantile(
    order,
    variable,
    w,
    sum(w, () => 1),
  );
  const level = options.level ?? 0.95;
  const critical = Distribution.studentT(Math.max(1, design.degreesOfFreedom)).quantile(
    1 - (1 - level) / 2,
  );
  const rows = probabilities.map((p) => {
    const point = q(p);
    const below = Float64Array.from(variable, (v) => (v <= point ? 1 : 0));
    const cdf = mean(design, [below]);
    const centre = cdf.estimate[0] ?? Number.NaN;
    const se = cdf.standardError[0] ?? Number.NaN;
    const within = (u: number) => (u >= 0 && u <= 1 ? q(u) : Number.NaN);
    const lower = within(centre - critical * se);
    const upper = within(centre + critical * se);
    return { point, lower, upper, se: (upper - lower) / (2 * critical) };
  });
  return {
    estimate: Float64Array.from(rows, (r) => r.point),
    lower: Float64Array.from(rows, (r) => r.lower),
    upper: Float64Array.from(rows, (r) => r.upper),
    standardError: Float64Array.from(rows, (r) => r.se),
  };
};

/**
 * A survey-weighted GLM's coefficients with design-based standard errors.
 *
 * @category models
 * @since 0.3.0
 */
export interface GlmFit extends Estimate {
  /** The weighted fit at the full-sample weights. */
  readonly fit: Glm.Fit;
}

/**
 * Fits a GLM by the design's weights and estimates the coefficients'
 * covariance from the design, as R's `svyglm`: the sandwich of the score
 * totals by linearisation, or a refit per replicate. Binomial models are
 * fitted as quasi-binomial (non-integer weighted counts are fine).
 *
 * @example
 * ```ts
 * import { Result } from "effect"
 * import * as Linalg from "@thomasfosterau/effect-statistics/Linalg"
 * import * as SurveyDesign from "@thomasfosterau/effect-statistics/SurveyDesign"
 *
 * const design = SurveyDesign.make({ weights: [2, 2, 3, 3, 4, 4], strata: [1, 1, 2, 2, 3, 3] })
 * const x = Linalg.fromRows([[1, 1], [1, 2], [1, 3], [1, 4], [1, 5], [1, 6]])
 * Result.map(SurveyDesign.glm(design, x, [1.2, 1.9, 3.2, 3.8, 5.1, 6.3]), (f) => f.standardError)
 * ```
 *
 * @category models
 * @since 0.3.0
 */
export const glm = (
  design: Design,
  x: Linalg.Matrix,
  y: ArrayLike<number>,
  options: Pick<Glm.Options, "family" | "link" | "offset"> = {},
): Result.Result<
  GlmFit,
  Linalg.SingularMatrixError | Glm.SeparationError | Optimise.NotConvergedError
> => {
  checkColumns(design, [y], "glm");
  const fitWith = (w: ArrayLike<number>) => Glm.fit(x, y, { ...options, weights: w });
  const p = x.cols;
  return Result.map(fitWith(design.weights), (fit) => {
    const coefficients = Float64Array.from(fit.coefficients);
    const statistic: Statistic = {
      k: p,
      estimate: (w) =>
        w === design.weights
          ? coefficients
          : Result.match(fitWith(w), {
              onSuccess: (f) => Float64Array.from(f.coefficients),
              onFailure: () => new Float64Array(p).fill(Number.NaN),
            }),
      influence: () => {
        // Each row's score, x·(working residual)·(working weight), through (XᵀWX)⁻¹.
        const unscaled = fit.covariance.map((row) => row.map((v) => v / fit.dispersion));
        return Float64Array.from({ length: x.rows * p }, (_, e) => {
          const i = Math.floor(e / p);
          const b = e % p;
          const score = (fit.workingResiduals[i] ?? 0) * (fit.workingWeights[i] ?? 0);
          return unscaled.reduce((s, row, a) => s + Linalg.get(x, i, a) * score * (row[b] ?? 0), 0);
        });
      },
    };
    return { ...evaluate(design, statistic), fit };
  });
};
