/**
 * Model comparison and checking, as ArviZ and the `loo` R package do it:
 * Pareto-smoothed importance-sampling leave-one-out cross-validation
 * (PSIS-LOO) and WAIC from pointwise log likelihoods, K-fold and
 * leave-one-group-out cross-validation over any fit, differences between
 * models, and posterior predictive p-values.
 *
 * @example
 * ```ts
 * import * as Draws from "@thomasfosterau/effect-statistics/Draws"
 * import * as Validation from "@thomasfosterau/effect-statistics/Validation"
 *
 * // One column per observation: the log likelihood under each posterior draw.
 * const logLik = Draws.fromRows(["y1", "y2"], [[-1.2, -0.9], [-1.1, -1.4], [-1.3, -1.0], [-0.8, -1.2], [-1.0, -1.1]])
 * Validation.waic(logLik).elpd
 * ```
 *
 * @since 0.3.0
 */
import * as Array from "effect/Array";
import * as Predicate from "effect/Predicate";
import * as Draws from "./Draws.ts";
import * as Kernel from "./internal/psis.ts";
import * as Special from "./internal/special.ts";

/**
 * An expected log pointwise predictive density: its total, standard error
 * and per-observation values, the effective number of parameters, and the
 * information criterion −2·elpd.
 *
 * @category models
 * @since 0.3.0
 */
export interface Elpd {
  readonly elpd: number;
  readonly standardError: number;
  readonly pointwise: Float64Array;
  /** The effective number of parameters, and its per-observation values. */
  readonly parameters: number;
  readonly parametersPointwise: Float64Array;
  /** −2 · elpd: LOOIC or WAIC. */
  readonly informationCriterion: number;
}

/**
 * PSIS-LOO's estimate, with each observation's Pareto k and the threshold
 * above which its estimate is unreliable.
 *
 * @category models
 * @since 0.3.0
 */
export interface Loo extends Elpd {
  readonly paretoK: Float64Array;
  /** min(1 − 1/log₁₀ S, 0.7) for S draws. */
  readonly paretoKThreshold: number;
}

const columns = (logLik: Draws.Draws): Array<Float64Array> =>
  Array.map(logLik.parameters, (_, index) => Draws.values(logLik, index));

const total = (xs: ArrayLike<number>) =>
  Array.reduce(globalThis.Array.from(xs), 0, (result, value) => result + value);

const standardError = (xs: Float64Array): number => {
  const count = xs.length;
  const mean = total(xs) / count;
  return Math.sqrt(
    (count *
      Array.reduce(globalThis.Array.from(xs), 0, (result, value) => result + (value - mean) ** 2)) /
      (count - 1),
  );
};

const elpd = (pointwise: Float64Array, parametersPointwise: Float64Array): Elpd => ({
  elpd: total(pointwise),
  standardError: standardError(pointwise),
  pointwise,
  parameters: total(parametersPointwise),
  parametersPointwise,
  informationCriterion: -2 * total(pointwise),
});

const logPredictive = (column: Float64Array): number =>
  Special.logSumExp(column) - Math.log(column.length);

/**
 * Options for `loo`.
 *
 * @category models
 * @since 0.3.0
 */
export interface LooOptions {
  /**
   * The relative efficiency of each observation's draws (ESS / S), or one
   * value for all, which sets the length of the smoothed tail. Default 1,
   * right for independent draws; for MCMC, `loo`'s `relative_eff` gives it.
   */
  readonly relativeEfficiency?: number | ArrayLike<number>;
}

/**
 * Pareto-smoothed importance-sampling leave-one-out cross-validation from
 * pointwise log likelihoods: one column per observation, one row per
 * posterior draw (chains pooled), as `loo::loo`. An observation whose
 * Pareto k exceeds `paretoKThreshold` needs refitting without it, or K-fold.
 *
 * @example
 * ```ts
 * import * as Draws from "@thomasfosterau/effect-statistics/Draws"
 * import * as Validation from "@thomasfosterau/effect-statistics/Validation"
 *
 * const rows = globalThis.Array.from({ length: 100 }, (_, s) => {
 *   const mu = 0.1 * Math.sin(s)
 *   return [0.2, -0.4, 1.1].map((y) => -0.5 * (y - mu) ** 2 - 0.9189385332046728)
 * })
 * Validation.loo(Draws.fromRows(["a", "b", "c"], rows)).elpd // ≈ −3.5
 * ```
 *
 * @category cross-validation
 * @since 0.3.0
 */
export const loo = (logLik: Draws.Draws, options: LooOptions = {}): Loo => {
  const cols = columns(logLik);
  const efficiency = (column: number) => {
    const relativeEfficiency = options.relativeEfficiency ?? 1;
    return Predicate.isNumber(relativeEfficiency)
      ? relativeEfficiency
      : (relativeEfficiency[column] ?? 1);
  };
  const fits = Array.map(cols, (column, index) => {
    const smoothed = Kernel.psis(
      column.map((amount) => -amount),
      efficiency(index),
    );
    const value = Kernel.logSumExpSum(smoothed.logWeights, column);
    return { value, p: logPredictive(column) - value, k: smoothed.k };
  });
  const product = logLik.chains * logLik.draws;
  return {
    ...elpd(
      Float64Array.from(fits, (field) => field.value),
      Float64Array.from(fits, (field) => field.p),
    ),
    paretoK: Float64Array.from(fits, (field) => field.k),
    paretoKThreshold: Math.min(1 - 1 / Math.log10(product), 0.7),
  };
};

/**
 * Normalised log importance weights and the Pareto k of their tail.
 *
 * @category models
 * @since 0.3.0
 */
export interface Psis {
  readonly logWeights: Float64Array;
  readonly paretoK: number;
}

/**
 * Pareto-smoothed importance weights for log importance ratios, normalised
 * (log scale), with the tail's Pareto k, as `loo::psis`.
 *
 * @example
 * ```ts
 * import * as Validation from "@thomasfosterau/effect-statistics/Validation"
 *
 * const ratios = globalThis.Array.from({ length: 200 }, (_, i) => Math.log1p(i / 50))
 * Validation.psis(ratios).paretoK
 * ```
 *
 * @category importance sampling
 * @since 0.3.0
 */
export const psis = (logRatios: ArrayLike<number>, relativeEfficiency = 1): Psis => {
  const smoothed = Kernel.psis(logRatios, relativeEfficiency);
  return { logWeights: smoothed.logWeights, paretoK: smoothed.k };
};

/**
 * The widely applicable information criterion from pointwise log
 * likelihoods (one column per observation), as `loo::waic`: the effective
 * number of parameters is each observation's posterior variance of its log
 * likelihood.
 *
 * @example
 * ```ts
 * import * as Draws from "@thomasfosterau/effect-statistics/Draws"
 * import * as Validation from "@thomasfosterau/effect-statistics/Validation"
 *
 * const logLik = Draws.fromRows(["y1", "y2"], [[-1.2, -0.9], [-1.1, -1.4], [-1.3, -1.0]])
 * Validation.waic(logLik).informationCriterion
 * ```
 *
 * @category information criteria
 * @since 0.3.0
 */
export const waic = (logLik: Draws.Draws): Elpd => {
  const fits = Array.map(columns(logLik), (column) => {
    const count = column.length;
    const mean = total(column) / count;
    const variance =
      Array.reduce(
        globalThis.Array.from(column),
        0,
        (result, value) => result + (value - mean) ** 2,
      ) /
      (count - 1);
    return { value: logPredictive(column) - variance, p: variance };
  });
  return elpd(
    Float64Array.from(fits, (field) => field.value),
    Float64Array.from(fits, (field) => field.p),
  );
};

/**
 * A difference in elpd and its standard error.
 *
 * @category models
 * @since 0.3.0
 */
export interface Difference {
  readonly difference: number;
  readonly standardError: number;
}

/**
 * The difference in elpd between two models fitted to the same
 * observations (`a − b`) and its standard error from the pointwise
 * differences, as `loo::loo_compare`.
 *
 * @example
 * ```ts
 * import * as Draws from "@thomasfosterau/effect-statistics/Draws"
 * import * as Validation from "@thomasfosterau/effect-statistics/Validation"
 *
 * const a = Validation.waic(Draws.fromRows(["y1", "y2"], [[-1.0, -0.9], [-1.1, -1.0]]))
 * const b = Validation.waic(Draws.fromRows(["y1", "y2"], [[-1.4, -1.3], [-1.6, -1.2]]))
 * Validation.difference(a, b).difference // > 0: a predicts better
 * ```
 *
 * @category comparison
 * @since 0.3.0
 */
export const difference = (left: Elpd, right: Elpd): Difference => {
  const diagonal = Float64Array.from(
    left.pointwise,
    (index, row) => index - (right.pointwise[row] ?? 0),
  );
  return { difference: total(diagonal), standardError: standardError(diagonal) };
};

/**
 * Fold labels 0 … k − 1 assigned in turn, for `crossValidate`. Shuffle the
 * observations first if their order carries structure.
 *
 * @example
 * ```ts
 * import * as Validation from "@thomasfosterau/effect-statistics/Validation"
 *
 * Validation.systematicFolds(5, 2) // [0, 1, 0, 1, 0]
 * ```
 *
 * @category cross-validation
 * @since 0.3.0
 */
export const systematicFolds = (firstCount: number, secondCount: number): Int32Array =>
  Int32Array.from({ length: firstCount }, (_, row) => row % secondCount);

/**
 * A cross-validated elpd, its standard error and per-observation values.
 *
 * @category models
 * @since 0.3.0
 */
export interface CrossValidation {
  readonly elpd: number;
  readonly standardError: number;
  readonly pointwise: Float64Array;
}

/**
 * Cross-validation over any fit: for each distinct label in `folds`, `fit`
 * trains on the other observations and returns the log predictive density
 * of each held-out one, in the order given. With group labels this is
 * leave-one-group-out; with `systematicFolds`, K-fold.
 *
 * @example
 * ```ts
 * import * as Validation from "@thomasfosterau/effect-statistics/Validation"
 *
 * const y = [1.2, 0.8, 1.9, 1.4, 0.6, 1.1]
 * // A normal with unit variance and the training mean.
 * Validation.crossValidate(Validation.systematicFolds(y.length, 3), (train, test) => {
 *   const mean = globalThis.Array.from(train, (i) => y[i] ?? 0).reduce((s, v) => s + v, 0) / train.length
 *   return globalThis.Array.from(test, (i) => -0.5 * ((y[i] ?? 0) - mean) ** 2 - 0.9189385332046728)
 * }).elpd
 * ```
 *
 * @category cross-validation
 * @since 0.3.0
 */
export const crossValidate = (
  folds: ArrayLike<number>,
  fit: (train: Int32Array, test: Int32Array) => ArrayLike<number>,
): CrossValidation => {
  const labels = globalThis.Array.from(folds);
  const indices = Array.makeBy(labels.length, (row) => row);
  const pointwise = new Float64Array(labels.length);
  Array.forEach(Array.dedupe(labels), (label) => {
    const test = Int32Array.from(Array.filter(indices, (index) => labels[index] === label));
    const train = Int32Array.from(Array.filter(indices, (index) => labels[index] !== label));
    const values = fit(train, test);
    test.forEach((row, index) => {
      pointwise[row] = values[index] ?? Number.NaN;
    });
  });
  return { elpd: total(pointwise), standardError: standardError(pointwise), pointwise };
};

/**
 * The posterior predictive p-value of a test statistic: the share of
 * replicated data sets whose statistic is at least the observed one. Values
 * near 0 or 1 flag a feature of the data the model misses. `NaN` if the observed
 * statistic or any replicate is.
 *
 * @example
 * ```ts
 * import * as Validation from "@thomasfosterau/effect-statistics/Validation"
 *
 * Validation.posteriorPredictiveP(4.2, [3.1, 4.5, 2.9, 3.8, 4.4]) // 0.4
 * ```
 *
 * @category checking
 * @since 0.3.0
 */
export const posteriorPredictiveP = (observed: number, replicated: ArrayLike<number>): number =>
  Array.reduce(globalThis.Array.from(replicated), 0, (result, value) =>
    Number.isNaN(value) || Number.isNaN(observed)
      ? Number.NaN
      : value >= observed
        ? result + 1
        : result,
  ) / replicated.length;
