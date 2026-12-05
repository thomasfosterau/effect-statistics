/**
 * Generalised linear models: ordinary and weighted least squares, logistic,
 * probit and Poisson regression by iteratively reweighted least squares, and
 * multinomial logit by Newton's method. Fits agree with R's `glm` and
 * `sandwich`. Design matrices are built in code; there are no formulas yet.
 *
 * @example
 * ```ts
 * import { Result } from "effect"
 * import * as Glm from "@thomasfosterau/effect-statistics/Glm"
 * import * as Linalg from "@thomasfosterau/effect-statistics/Linalg"
 *
 * // Successes out of 10 trials at three doses.
 * const x = Linalg.fromRows([[1, 0], [1, 1], [1, 2]])
 * const fit = Glm.fit(x, [2, 5, 8], { family: "binomial", trials: [10, 10, 10] })
 * Result.getOrThrow(fit).coefficients // ≈ [-1.35, 1.37]
 * ```
 *
 * @since 0.2.0
 */
import * as Arr from "effect/Array";
import * as Result from "effect/Result";
import * as Schema from "effect/Schema";
import * as Kernel from "./internal/glm.ts";
import * as LinalgKernel from "./internal/linalg.ts";
import * as Optimise from "./internal/optimise.ts";
import * as Special from "./internal/special.ts";
import * as Linalg from "./Linalg.ts";
import { NotConvergedError } from "./Optimise.ts";

/**
 * The response distribution.
 *
 * @category models
 * @since 0.2.0
 */
export const Family = Schema.Literals(["gaussian", "binomial", "poisson"]);

/**
 * @category models
 * @since 0.2.0
 */
export type Family = typeof Family.Type;

/**
 * The link from the mean to the linear predictor.
 *
 * @category models
 * @since 0.2.0
 */
export const Link = Schema.Literals(["identity", "log", "logit", "probit", "cloglog"]);

/**
 * @category models
 * @since 0.2.0
 */
export type Link = typeof Link.Type;

/**
 * A fit's estimates and diagnostics, as data: encode it to save or send a
 * model.
 *
 * @category models
 * @since 0.2.0
 */
export const Summary = Schema.Struct({
  family: Family,
  link: Link,
  /** The estimated coefficients, one per design column. */
  coefficients: Schema.Array(Schema.Finite),
  /** Their standard errors, scaled by the dispersion. */
  standardErrors: Schema.Array(Schema.Finite),
  /** Their covariance, scaled by the dispersion, as rows. */
  covariance: Schema.Array(Schema.Array(Schema.Finite)),
  /** The residual deviance. */
  deviance: Schema.Finite,
  /** The deviance of the intercept-only model (or of the offset alone, without an intercept). */
  nullDeviance: Schema.Finite,
  /** The estimated dispersion for the Gaussian family (Pearson's χ² over its degrees of freedom), else 1. */
  dispersion: Schema.Finite,
  /** The residual degrees of freedom. */
  residualDf: Schema.Int,
  /** The null model's degrees of freedom. */
  nullDf: Schema.Int,
  /** The maximised log-likelihood, as R's `logLik` reports it. */
  logLikelihood: Schema.Finite,
  /** Akaike's information criterion. */
  aic: Schema.Finite,
  /** IRLS iterations to convergence. */
  iterations: Schema.Int,
});

/**
 * @category models
 * @since 0.2.0
 */
export type Summary = typeof Summary.Type;

/**
 * A fitted model: its `Summary`, plus the per-observation quantities that
 * diagnostics and robust standard errors need.
 *
 * @category models
 * @since 0.2.0
 */
export interface Fit extends Summary {
  /** The fitted means `μ`, on the response scale (proportions for the binomial). */
  readonly fitted: Float64Array;
  /** The linear predictor `η = X·β + offset`. */
  readonly linearPredictor: Float64Array;
  /** The IRLS working weights at the solution. */
  readonly workingWeights: Float64Array;
  /** The working residuals `(y − μ)·dη/dμ`. */
  readonly workingResiduals: Float64Array;
}

/**
 * How to fit.
 *
 * @category models
 * @since 0.2.0
 */
export interface Options {
  /** Default `"gaussian"`. */
  readonly family?: Family;
  /** Default the family's canonical link: identity, logit or log. */
  readonly link?: Link;
  /** Prior weights, one per observation (zero drops an observation). */
  readonly weights?: ArrayLike<number>;
  /** A known term added to the linear predictor, such as a log exposure. */
  readonly offset?: ArrayLike<number>;
  /** Binomial only: the number of trials behind each count of successes in `y`. */
  readonly trials?: ArrayLike<number>;
  /** The relative change in deviance that counts as converged. Default `1e-10`. */
  readonly tolerance?: number;
  /** Default `100`. */
  readonly maxIterations?: number;
}

/**
 * The response is perfectly predicted for some observations, so the
 * likelihood has no maximum: the coefficients run off to infinity. For the
 * binomial this is (quasi-)complete separation; for the Poisson, a set of zero
 * counts the predictors single out. Remove or merge the predictors that
 * separate, or fit with a prior (`Multilevel`).
 *
 * @example
 * ```ts
 * import { Result } from "effect"
 * import * as Glm from "@thomasfosterau/effect-statistics/Glm"
 * import * as Linalg from "@thomasfosterau/effect-statistics/Linalg"
 *
 * const x = Linalg.fromRows([[1, 1], [1, 2], [1, 3], [1, 4]])
 * Result.isFailure(Glm.fit(x, [0, 0, 1, 1], { family: "binomial" })) // true
 * ```
 *
 * @category errors
 * @since 0.2.0
 */
export class SeparationError extends Schema.TaggedError<
  SeparationError,
  { readonly brand: unique symbol }
>()("SeparationError", {
  /** The observations fitted at the boundary (indices into the data). */
  observations: Schema.Array(Schema.Int),
}) {
  /** How many observations. */
  override get message(): string {
    return `the response is perfectly predicted for ${this.observations.length} observations, so the estimates diverge`;
  }
}

const canonical = { gaussian: "identity", binomial: "logit", poisson: "log" } as const;

const require = (condition: boolean, message: string): void => {
  if (!condition) throw new Linalg.DimensionError({ operation: "Glm", reason: message });
};

const column = (
  n: number,
  fallback: number,
  name: string,
  values?: ArrayLike<number>,
): Float64Array => {
  if (values === undefined) return new Float64Array(n).fill(fallback);
  require(values.length === n, `${name} needs ${n} entries, got ${values.length}`);
  return Float64Array.from(values);
};

const problemOf = (
  design: Linalg.Matrix,
  y: ArrayLike<number>,
  options: Options,
): Kernel.Problem => {
  const n = design.rows;
  require(y.length === n, `y needs ${n} entries, got ${y.length}`);
  const family = options.family ?? "gaussian";
  const weights = column(n, 1, "weights", options.weights);
  const trials = column(n, 1, "trials", options.trials);
  require(options.trials === undefined || family === "binomial", "trials are for the binomial");
  return {
    x: design.data,
    n,
    p: design.cols,
    y:
      family === "binomial"
        ? Float64Array.from(y, (v, i) => v / (trials[i] ?? 1))
        : Float64Array.from(y),
    weights: Float64Array.from(weights, (w, i) => w * (trials[i] ?? 1)),
    offset: column(n, 0, "offset", options.offset),
    family: Kernel.families[family],
    link: Kernel.links[options.link ?? canonical[family]],
  };
};

const hasIntercept = (design: Linalg.Matrix): boolean =>
  Arr.some(Arr.range(0, design.cols - 1), (j) =>
    Arr.every(Arr.range(0, design.rows - 1), (i) => design.data[i * design.cols + j] === 1),
  );

const nullDeviance = (
  problem: Kernel.Problem,
  intercept: boolean,
  tolerance: number,
  maxIterations: number,
): number => {
  const ones = { ...problem, x: new Float64Array(problem.n).fill(1), p: 1 };
  const mu = Float64Array.from(problem.offset, problem.link.inverse);
  const state = intercept ? Kernel.irls(ones, tolerance, maxIterations) : undefined;
  const means = state?.mu ?? mu;
  return Arr.reduce(
    Arr.range(0, problem.n - 1),
    0,
    (d, i) =>
      d + problem.family.deviance(problem.y[i] ?? 0, means[i] ?? 0, problem.weights[i] ?? 0),
  );
};

/** `ln P(k successes of n)` at probability `p`, exact at `p` of 0 or 1. */
const binomialLogMass = (k: number, n: number, p: number): number =>
  Special.logChoose(n, k) +
  (k === 0 ? 0 : k * Math.log(p)) +
  (n - k === 0 ? 0 : (n - k) * Math.log1p(-p));

/** R's log-likelihood for each family, at the fitted means. */
const logLikelihood = (
  family: Family,
  problem: Kernel.Problem,
  mu: Float64Array,
  deviance: number,
  priorWeights: Float64Array,
  trials: Float64Array,
): number => {
  const { n, weights, y } = problem;
  const indices = Arr.range(0, n - 1);
  if (family === "gaussian") {
    const logWeights = Arr.reduce(indices, 0, (s, i) => s + Math.log(weights[i] ?? 1));
    return -0.5 * (n * (Math.log((2 * Math.PI * deviance) / n) + 1) - logWeights);
  }
  if (family === "poisson") {
    return Arr.reduce(indices, 0, (s, i) => {
      const yi = y[i] ?? 0;
      const m = mu[i] ?? 0;
      return s + (weights[i] ?? 0) * (yi * Math.log(m) - m - Special.logGamma(yi + 1));
    });
  }
  // As R does, binary responses with prior weights count the weights as trials.
  const binary = Arr.every(indices, (i) => trials[i] === 1);
  return Arr.reduce(indices, 0, (s, i) => {
    const m = binary ? (priorWeights[i] ?? 0) : (trials[i] ?? 0);
    if (!(m > 0)) return s;
    const scale = binary ? 1 : (priorWeights[i] ?? 0);
    return s + scale * binomialLogMass(Math.round(m * (y[i] ?? 0)), Math.round(m), mu[i] ?? 0);
  });
};

const boundaryObservations = (
  family: Family,
  problem: Kernel.Problem,
  eta: Float64Array,
): Array<number> =>
  Arr.filter(Arr.range(0, problem.n - 1), (i) => {
    const e = eta[i] ?? 0;
    const yi = problem.y[i] ?? 0;
    return family === "binomial"
      ? (e > 15 && yi === 1) || (e < -15 && yi === 0)
      : family === "poisson" && e < -15 && yi === 0;
  });

const rows = (data: Float64Array, p: number): Array<Array<number>> =>
  Arr.makeBy(p, (i) => Array.from(data.subarray(i * p, (i + 1) * p)));

/**
 * Fits a generalised linear model to `y` by iteratively reweighted least
 * squares, as R's `glm` does.
 *
 * - `"gaussian"` with the identity link is ordinary (or, with `weights`,
 *   weighted) least squares.
 * - `"binomial"` takes `y` as 0/1 outcomes, or as counts of successes out of
 *   `trials`; links logit (default), probit or cloglog.
 * - `"poisson"` takes counts, with a log link and an `offset` for exposure.
 *
 * Fails with a `SeparationError` when the estimates diverge, a
 * `Linalg.SingularMatrixError` when the design is rank-deficient, or a
 * `NotConvergedError`. Throws a `Linalg.DimensionError` when lengths disagree.
 *
 * @example
 * ```ts
 * import { Result } from "effect"
 * import * as Glm from "@thomasfosterau/effect-statistics/Glm"
 * import * as Linalg from "@thomasfosterau/effect-statistics/Linalg"
 *
 * const x = Linalg.fromRows([[1, 1], [1, 2], [1, 3], [1, 4]])
 * const ols = Result.getOrThrow(Glm.fit(x, [2.1, 3.9, 6.2, 7.8]))
 * ols.coefficients // ≈ [0.15, 1.94]
 * ```
 *
 * @category fitting
 * @since 0.2.0
 */
export const fit = (
  design: Linalg.Matrix,
  y: ArrayLike<number>,
  options: Options = {},
): Result.Result<Fit, SeparationError | Linalg.SingularMatrixError | NotConvergedError> => {
  const family = options.family ?? "gaussian";
  const link = options.link ?? canonical[family];
  const problem = problemOf(design, y, options);
  const tolerance = options.tolerance ?? 1e-10;
  const maxIterations = options.maxIterations ?? 100;
  const state = Kernel.irls(problem, tolerance, maxIterations);
  if (state.rankDeficient)
    return Result.fail(new Linalg.SingularMatrixError({ operation: "Glm.fit" }));
  // At a boundary, keep iterating: separated estimates keep growing, finite ones stay put.
  const boundary = boundaryObservations(family, problem, state.eta);
  if (Arr.isReadonlyArrayNonEmpty(boundary)) {
    const further = Kernel.irls(problem, 0, 10, state);
    if (Kernel.maxAbsEta(further.eta) > Kernel.maxAbsEta(state.eta) + 1) {
      return Result.fail(
        new SeparationError({ observations: boundaryObservations(family, problem, further.eta) }),
      );
    }
  }
  if (!state.converged) {
    return Result.fail(
      new NotConvergedError({
        method: "Glm.fit",
        reason: "maxIterations",
        iterations: state.iterations,
        value: state.deviance,
      }),
    );
  }
  const { n, p } = problem;
  const { sqrtW, sx } = Kernel.whitened(problem, state.eta, state.mu);
  const { r } = LinalgKernel.qr(sx, n, p);
  if (Kernel.rankDeficient(r, n, p)) {
    return Result.fail(new Linalg.SingularMatrixError({ operation: "Glm.fit" }));
  }
  const unscaled = Kernel.unscaledCovariance(r, p);
  const workingWeights = Float64Array.from(sqrtW, (s) => s * s);
  const workingResiduals = Float64Array.from(
    state.mu,
    (m, i) => ((problem.y[i] ?? 0) - m) / problem.link.derivative(state.eta[i] ?? 0),
  );
  const observed = Arr.filter(Arr.range(0, n - 1), (i) => (problem.weights[i] ?? 0) > 0).length;
  const residualDf = observed - p;
  const pearson = Arr.reduce(
    Arr.range(0, n - 1),
    0,
    (s, i) => s + (workingWeights[i] ?? 0) * (workingResiduals[i] ?? 0) ** 2,
  );
  const dispersion = problem.family.estimatesDispersion ? pearson / residualDf : 1;
  const covariance = unscaled.map((v) => v * dispersion);
  const priorWeights = column(n, 1, "weights", options.weights);
  const trials = column(n, 1, "trials", options.trials);
  const ll = logLikelihood(family, problem, state.mu, state.deviance, priorWeights, trials);
  const parameters = p + (problem.family.estimatesDispersion ? 1 : 0);
  return Result.succeed({
    family,
    link,
    coefficients: Array.from(state.coefficients),
    standardErrors: Arr.makeBy(p, (i) => Math.sqrt(covariance[i * p + i] ?? 0)),
    covariance: rows(covariance, p),
    deviance: state.deviance,
    nullDeviance: nullDeviance(problem, hasIntercept(design), tolerance, maxIterations),
    dispersion,
    residualDf,
    nullDf: observed - (hasIntercept(design) ? 1 : 0),
    logLikelihood: ll,
    aic: -2 * ll + 2 * parameters,
    iterations: state.iterations,
    fitted: state.mu,
    linearPredictor: state.eta,
    workingWeights,
    workingResiduals,
  });
};

/**
 * Which heteroskedasticity-consistent estimator: White's `"HC0"`, `"HC1"`
 * (scaled by `n / (n − p)`), or `"HC3"` (each residual inflated by its
 * leverage, close to the jackknife; the default of R's `vcovHC`).
 *
 * @category models
 * @since 0.2.0
 */
export type RobustType = "HC0" | "HC1" | "HC3";

/**
 * The sandwich (robust) covariance of a fit's coefficients, as R's
 * `sandwich::vcovHC` computes it: valid when the variance function is wrong,
 * such as overdispersed counts or heteroskedastic errors. Pass the same design
 * the model was fitted with.
 *
 * @example
 * ```ts
 * import { Result } from "effect"
 * import * as Glm from "@thomasfosterau/effect-statistics/Glm"
 * import * as Linalg from "@thomasfosterau/effect-statistics/Linalg"
 *
 * const x = Linalg.fromRows([[1, 1], [1, 2], [1, 3], [1, 4], [1, 5]])
 * const fit = Result.getOrThrow(Glm.fit(x, [1, 3, 2, 7, 4]))
 * Glm.robustStandardErrors(fit, x, "HC3")
 * ```
 *
 * @category inference
 * @since 0.2.0
 */
export const robustCovariance = (
  model: Fit,
  design: Linalg.Matrix,
  type: RobustType = "HC0",
): Linalg.Matrix => {
  const { cols: p, rows: n } = design;
  require(model.fitted.length === n, "the design must be the one the model was fitted with");
  const sx = Float64Array.from(
    design.data,
    (v, k) => v * Math.sqrt(model.workingWeights[Math.floor(k / p)] ?? 0),
  );
  const u = new Float64Array(p * p);
  Arr.forEach(model.covariance, (row, i) =>
    Arr.forEach(row, (v, j) => {
      u[i * p + j] = v / model.dispersion;
    }),
  );
  const scores = Float64Array.from(
    model.workingResiduals,
    (r, i) => (r * (model.workingWeights[i] ?? 0)) ** 2,
  );
  const observed = Arr.filter(Array.from(model.workingWeights), (w) => w > 0).length;
  const leverage = type === "HC3" ? Kernel.leverages(sx, n, p, u) : new Float64Array(n);
  const omega =
    type === "HC3"
      ? Float64Array.from(scores, (s, i) => s / (1 - (leverage[i] ?? 0)) ** 2)
      : type === "HC1"
        ? Float64Array.from(scores, (s) => (s * observed) / (observed - p))
        : scores;
  return Linalg.make(p, p, Kernel.sandwich(design.data, n, p, u, omega));
};

/**
 * The square roots of `robustCovariance`'s diagonal.
 *
 * @example
 * ```ts
 * import { Result } from "effect"
 * import * as Glm from "@thomasfosterau/effect-statistics/Glm"
 * import * as Linalg from "@thomasfosterau/effect-statistics/Linalg"
 *
 * const x = Linalg.fromRows([[1, 0], [1, 0], [1, 1], [1, 1]])
 * const fit = Result.getOrThrow(Glm.fit(x, [1, 2, 4, 9], { family: "poisson" }))
 * Glm.robustStandardErrors(fit, x)
 * ```
 *
 * @category inference
 * @since 0.2.0
 */
export const robustStandardErrors = (
  model: Fit,
  design: Linalg.Matrix,
  type: RobustType = "HC0",
): Array<number> => {
  const v = robustCovariance(model, design, type);
  return Arr.makeBy(v.cols, (i) => Math.sqrt(Linalg.get(v, i, i)));
};

/**
 * The mean response for new rows of the design: `g⁻¹(X·β + offset)`.
 *
 * @example
 * ```ts
 * import { Result } from "effect"
 * import * as Glm from "@thomasfosterau/effect-statistics/Glm"
 * import * as Linalg from "@thomasfosterau/effect-statistics/Linalg"
 *
 * const x = Linalg.fromRows([[1, 0], [1, 1], [1, 2]])
 * const fit = Result.getOrThrow(Glm.fit(x, [1, 3, 5]))
 * Glm.predict(fit, Linalg.fromRows([[1, 3]])) // ≈ [7]
 * ```
 *
 * @category prediction
 * @since 0.2.0
 */
export const predict = (
  model: Summary,
  design: Linalg.Matrix,
  offset?: ArrayLike<number>,
): Float64Array => {
  require(design.cols === model.coefficients.length, "the design has the wrong number of columns");
  const eta = Linalg.multiplyVector(design, model.coefficients);
  const link = Kernel.links[model.link];
  return Float64Array.from(eta, (e, i) => link.inverse(e + (offset?.[i] ?? 0)));
};

/**
 * A multinomial logit fit: one row of coefficients for each category after
 * the first, which is the reference.
 *
 * @category models
 * @since 0.2.0
 */
export const MultinomialSummary = Schema.Struct({
  /** `(K − 1)` rows of `p` coefficients: the log odds of each category against category 0. */
  coefficients: Schema.Array(Schema.Array(Schema.Finite)),
  /** Their standard errors, in the same shape. */
  standardErrors: Schema.Array(Schema.Array(Schema.Finite)),
  /** The covariance of the coefficients, flattened category by category. */
  covariance: Schema.Array(Schema.Array(Schema.Finite)),
  /** The maximised log-likelihood. */
  logLikelihood: Schema.Finite,
  /** `−2·logLikelihood`, as R's `multinom` reports it. */
  deviance: Schema.Finite,
  /** Akaike's information criterion. */
  aic: Schema.Finite,
  /** Newton iterations to convergence. */
  iterations: Schema.Int,
});

/**
 * @category models
 * @since 0.2.0
 */
export type MultinomialSummary = typeof MultinomialSummary.Type;

/**
 * Multinomial logit options.
 *
 * @category models
 * @since 0.2.0
 */
export interface MultinomialOptions {
  /** How many categories. Default one more than the largest in `y`. */
  readonly categories?: number;
  /** Frequency weights, one per observation. */
  readonly weights?: ArrayLike<number>;
  /** Default `200`. */
  readonly maxIterations?: number;
}

/** The negative log-likelihood of the multinomial logit, its gradient and Hessian. */
const multinomialObjective =
  (
    x: Float64Array,
    n: number,
    p: number,
    k: number,
    y: Int32Array,
    weights: Float64Array,
  ): Optimise.SecondOrder =>
  (beta, g, h) => {
    const m = k - 1;
    const probabilities = new Float64Array(k);
    g.fill(0);
    h.fill(0);
    return Arr.reduce(Arr.range(0, n - 1), 0, (nll, i) => {
      const row = x.subarray(i * p, (i + 1) * p);
      const etas = Arr.makeBy(k, (c) =>
        c === 0
          ? 0
          : Arr.reduce(
              Arr.range(0, p - 1),
              0,
              (s, j) => s + (row[j] ?? 0) * (beta[(c - 1) * p + j] ?? 0),
            ),
      );
      const total = Special.logSumExp(etas);
      Arr.forEach(etas, (e, c) => {
        probabilities[c] = Math.exp(e - total);
      });
      const w = weights[i] ?? 0;
      const yi = y[i] ?? 0;
      Arr.forEach(Arr.range(0, m - 1), (a) => {
        const pa = probabilities[a + 1] ?? 0;
        const residual = pa - (yi === a + 1 ? 1 : 0);
        Arr.forEach(Arr.range(0, p - 1), (j) => {
          g[a * p + j] = (g[a * p + j] ?? 0) + w * residual * (row[j] ?? 0);
        });
        Arr.forEach(Arr.range(0, m - 1), (b) => {
          const pb = probabilities[b + 1] ?? 0;
          const curvature = w * pa * ((a === b ? 1 : 0) - pb);
          Arr.forEach(Arr.range(0, p - 1), (j) =>
            Arr.forEach(Arr.range(0, p - 1), (l) => {
              const at = (a * p + j) * (m * p) + b * p + l;
              h[at] = (h[at] ?? 0) + curvature * (row[j] ?? 0) * (row[l] ?? 0);
            }),
          );
        });
      });
      return nll - w * (etas[yi] ?? 0) + w * total;
    });
  };

/**
 * Fits a multinomial logit model to categorical outcomes `y` (integers from
 * 0) by Newton's method, with category 0 as the reference. Fails with a
 * `NotConvergedError` when the likelihood has no maximum, as under
 * separation.
 *
 * @example
 * ```ts
 * import { Result } from "effect"
 * import * as Glm from "@thomasfosterau/effect-statistics/Glm"
 * import * as Linalg from "@thomasfosterau/effect-statistics/Linalg"
 *
 * const x = Linalg.fromRows([[1, 0], [1, 0], [1, 0], [1, 1], [1, 1], [1, 1]])
 * const fit = Glm.multinomialLogit(x, [0, 1, 2, 1, 2, 2])
 * Result.getOrThrow(fit).coefficients.length // 2
 * ```
 *
 * @category fitting
 * @since 0.2.0
 */
export const multinomialLogit = (
  design: Linalg.Matrix,
  y: ArrayLike<number>,
  options: MultinomialOptions = {},
): Result.Result<MultinomialSummary, NotConvergedError> => {
  const { cols: p, rows: n } = design;
  require(y.length === n, `y needs ${n} entries, got ${y.length}`);
  const outcomes = Int32Array.from(y);
  const k = options.categories ?? Math.max(...outcomes) + 1;
  require(Arr.every(
    Array.from(outcomes),
    (c) => Number.isInteger(c) && c >= 0 && c < k,
  ), `outcomes must be integers in [0, ${k})`);
  const weights = column(n, 1, "weights", options.weights);
  const m = (k - 1) * p;
  const outcome = Optimise.newton(
    multinomialObjective(design.data, n, p, k, outcomes, weights),
    new Float64Array(m),
    { gradientTolerance: 1e-9, valueTolerance: 1e-15, maxIterations: options.maxIterations ?? 200 },
  );
  if (outcome.stop !== "converged") {
    return Result.fail(
      new NotConvergedError({
        method: "Glm.multinomialLogit",
        reason: outcome.stop,
        iterations: outcome.iterations,
        value: outcome.value,
      }),
    );
  }
  const inverse = Linalg.inverse(Linalg.make(m, m, outcome.hessian));
  const covariance = Result.isSuccess(inverse)
    ? inverse.success.data
    : new Float64Array(m * m).fill(Number.NaN);
  const shape = (values: Float64Array) =>
    Arr.makeBy(k - 1, (c) => Array.from(values.subarray(c * p, (c + 1) * p)));
  return Result.succeed({
    coefficients: shape(outcome.x),
    standardErrors: shape(
      Float64Array.from({ length: m }, (_, i) => Math.sqrt(covariance[i * m + i] ?? 0)),
    ),
    covariance: rows(covariance, m),
    logLikelihood: -outcome.value,
    deviance: 2 * outcome.value,
    aic: 2 * outcome.value + 2 * m,
    iterations: outcome.iterations,
  });
};
