/**
 * Multilevel (mixed-effects) models as lme4 fits them: linear models by
 * (RE)ML (`lmer`), and binomial and Poisson responses by the Laplace
 * approximation or adaptive quadrature (`glmer`), with random intercepts and
 * slopes for any number of crossed or nested grouping factors.
 * Approximate posterior draws from the fit share `Draws` with MCMC, so a
 * post-stratification step need not care how a model was fitted.
 *
 * @example
 * ```ts
 * import { Result } from "effect"
 * import * as Linalg from "@thomasfosterau/effect-statistics/Linalg"
 * import * as Multilevel from "@thomasfosterau/effect-statistics/Multilevel"
 *
 * // Successes out of 10 in six groups, with a random intercept per group.
 * const x = Linalg.fromRows([[1], [1], [1], [1], [1], [1]])
 * const fit = Multilevel.fit(x, [2, 3, 5, 6, 8, 7], [{ name: "group", levels: [0, 0, 1, 1, 2, 2] }], {
 *   family: "binomial",
 *   trials: [10, 10, 10, 10, 10, 10],
 * })
 * Result.getOrThrow(fit).random[0]?.standardDeviations // ≈ [0.8]
 * ```
 *
 * @since 0.2.0
 */
import * as Array from "effect/Array";
import * as Option from "effect/Option";
import * as Result from "effect/Result";
import * as Schema from "effect/Schema";
import type { Source } from "./Distribution.ts";
import * as Draws from "./Draws.ts";
import * as Codes from "./internal/codes.ts";
import * as Glm from "./internal/glm.ts";
import * as Lmm from "./internal/lmm.ts";
import * as LinalgKernel from "./internal/linalg.ts";
import * as Kernel from "./internal/multilevel.ts";
import * as Optimise from "./internal/optimise.ts";
import * as Integrate from "./Integrate.ts";
import * as Linalg from "./Linalg.ts";
import { NotConvergedError } from "./Optimise.ts";

/**
 * A grouping factor and the terms that vary by its levels.
 *
 * @category models
 * @since 0.2.0
 */
export interface RandomEffect {
  /** The factor's name, used in summaries and draws. */
  readonly name: string;
  /** Each observation's level, an integer from 0. */
  readonly levels: ArrayLike<number>;
  /** How many levels. Default one more than the largest in `levels`. */
  readonly count?: number;
  /**
   * The terms that vary by level, as an `n × r` matrix (a column of ones for
   * a random intercept, plus a covariate's column for a random slope).
   * Default: a random intercept alone.
   */
  readonly design?: Linalg.Matrix;
  /** The terms' names. Default `["(Intercept)"]`, or `term1`, `term2`, …. */
  readonly terms?: ReadonlyArray<string>;
}

/**
 * How to fit.
 *
 * @category models
 * @since 0.2.0
 */
export interface Options {
  readonly family: "binomial" | "poisson";
  /** Default the canonical link: logit or log. */
  readonly link?: "logit" | "probit" | "cloglog" | "log";
  /** Binomial only: trials behind each count of successes. */
  readonly trials?: ArrayLike<number>;
  /** Prior weights. */
  readonly weights?: ArrayLike<number>;
  /** A known term in the linear predictor. */
  readonly offset?: ArrayLike<number>;
  /** The most outer iterations. Default 500. */
  readonly maxIterations?: number;
  /**
   * Adaptive Gauss–Hermite points per level (lme4's `nAGQ`). Default 1, the
   * Laplace approximation; more need a single grouping factor with a
   * random intercept alone.
   */
  readonly quadraturePoints?: number;
}

const Rows = Schema.Array(Schema.Array(Schema.Finite));

/**
 * One grouping factor's estimated covariance and conditional modes.
 *
 * @category models
 * @since 0.2.0
 */
export const RandomSummary = Schema.Struct({
  name: Schema.String,
  terms: Schema.Array(Schema.String),
  /** The standard deviation of each term across levels. */
  standardDeviations: Schema.Array(Schema.Finite),
  /** The correlations between terms, as rows (the identity for one term). */
  correlations: Rows,
  /** The conditional modes `b̂` (lme4's `ranef`): one row of terms per level. */
  modes: Rows,
});

/**
 * @category models
 * @since 0.2.0
 */
export type RandomSummary = typeof RandomSummary.Type;

/**
 * A fitted mixed model, as data.
 *
 * @category models
 * @since 0.2.0
 */
export const Summary = Schema.Struct({
  family: Schema.Literals(["binomial", "poisson"]),
  link: Schema.Literals(["logit", "probit", "cloglog", "log"]),
  /** The fixed effects. */
  coefficients: Schema.Array(Schema.Finite),
  /** Their standard errors, from the Hessian of the Laplace deviance (as lme4's `vcov`). */
  standardErrors: Schema.Array(Schema.Finite),
  covariance: Rows,
  random: Schema.Array(RandomSummary),
  /** lme4's `θ`: the relative covariance factors' entries, factor by factor. */
  theta: Schema.Array(Schema.Finite),
  /**
   * The maximised log-likelihood, by the Laplace approximation or adaptive
   * quadrature. With quadrature, lme4 reports it less the saturated model's.
   */
  logLikelihood: Schema.Finite,
  aic: Schema.Finite,
  /** Outer iterations to convergence. */
  iterations: Schema.Int,
});

/**
 * @category models
 * @since 0.2.0
 */
export type Summary = typeof Summary.Type;

/**
 * A fitted model: its `Summary`, plus what drawing from the approximate
 * posterior needs.
 *
 * @category models
 * @since 0.2.0
 */
export interface Fit extends Summary {
  /** The fitted means at the conditional modes. */
  readonly fitted: Float64Array;
  /** Draws of `(β, b)` from the Gaussian approximation at the mode, `θ` fixed. */
  readonly draws: (source: Source, count: number) => Draws.Draws;
}

const require = (condition: boolean, reason: string): void => {
  if (!condition) throw new Linalg.DimensionError({ operation: "Multilevel", reason });
};

const column = (count: number, fallback: number, values?: ArrayLike<number>): Float64Array => {
  require(values === undefined || values.length === count, `needs ${count} entries per column`);
  return values === undefined ? new Float64Array(count).fill(fallback) : Float64Array.from(values);
};

interface Factors {
  readonly list: ReadonlyArray<Kernel.Factor>;
  readonly q: number;
  readonly thetaLength: number;
}

const buildFactors = (count: number, random: ReadonlyArray<RandomEffect>): Factors => {
  require(Array.isReadonlyArrayNonEmpty(random), "needs at least one grouping factor");
  const built = random.reduce<{
    readonly list: ReadonlyArray<Kernel.Factor>;
    readonly start: number;
    readonly thetaStart: number;
  }>(
    (acc, effect) => {
      require(effect.levels.length === count, `${effect.name} needs ${count} levels`);
      const levels = effect.count ?? Math.max(1, Codes.countOf(effect.levels));
      require(Codes.within(
        effect.levels,
        levels,
      ), `${effect.name}'s levels must be integers in [0, ${levels})`);
      const cols = effect.design?.cols ?? 1;
      require(effect.design === undefined ||
        effect.design.rows === count, `${effect.name}'s design needs ${count} rows`);
      const factor: Kernel.Factor = {
        index: Int32Array.from(effect.levels),
        levels,
        r: cols,
        z: effect.design?.data ?? new Float64Array(count).fill(1),
        start: acc.start,
        thetaStart: acc.thetaStart,
      };
      return {
        list: [...acc.list, factor],
        start: acc.start + levels * cols,
        thetaStart: acc.thetaStart + (cols * (cols + 1)) / 2,
      };
    },
    { list: [], start: 0, thetaStart: 0 },
  );
  return { list: built.list, q: built.start, thetaLength: built.thetaStart };
};

const buildModel = (
  design: Linalg.Matrix,
  responses: ArrayLike<number>,
  random: ReadonlyArray<RandomEffect>,
  options: Options,
): Kernel.Model => {
  const rows = design.rows;
  require(responses.length === rows, `y needs ${rows} entries, got ${responses.length}`);
  const trials = column(rows, 1, options.trials);
  const priorWeights = column(rows, 1, options.weights);
  const link = options.link ?? (options.family === "binomial" ? "logit" : "log");
  const problem: Glm.Problem = {
    x: design.data,
    n: rows,
    p: design.cols,
    y:
      options.family === "binomial"
        ? Float64Array.from(responses, (index, row) => index / (trials[row] ?? 1))
        : Float64Array.from(responses),
    weights: Float64Array.from(priorWeights, (index, row) => index * (trials[row] ?? 1)),
    offset: column(rows, 0, options.offset),
    family: Glm.families[options.family],
    link: Glm.links[link],
  };
  const factors = buildFactors(rows, random);
  return {
    problem,
    family: options.family,
    priorWeights,
    trials,
    factors: factors.list,
    q: factors.q,
    thetaLength: factors.thetaLength,
  };
};

/** Second differences of `f` at `x`, with steps of `1e-3` scaled to each coordinate. */
const hessian = (transform: (x: Float64Array) => number, design: Float64Array): Float64Array => {
  const count = design.length;
  const values = Float64Array.from(design, (index) => 1e-3 * Math.max(1, Math.abs(index)));
  const at = (shifts: ReadonlyArray<readonly [number, number]>) => {
    const point = Float64Array.from(design);
    Array.forEach(shifts, ([index, scale]) => {
      point[index] = (point[index] ?? 0) + scale * (values[index] ?? 0);
    });
    return transform(point);
  };
  const f0 = transform(design);
  const out = new Float64Array(count * count);
  Array.forEach(Array.range(0, count - 1), (row) => {
    const hi = values[row] ?? 0;
    out[row * count + row] = (at([[row, 1]]) - 2 * f0 + at([[row, -1]])) / (hi * hi);
    Array.forEach(Array.range(0, row - 1), (innerIndex) => {
      if (innerIndex >= row) return;
      const quotient =
        (at([
          [row, 1],
          [innerIndex, 1],
        ]) -
          at([
            [row, 1],
            [innerIndex, -1],
          ]) -
          at([
            [row, -1],
            [innerIndex, 1],
          ]) +
          at([
            [row, -1],
            [innerIndex, -1],
          ])) /
        (4 * hi * (values[innerIndex] ?? 0));
      out[row * count + innerIndex] = quotient;
      out[innerIndex * count + row] = quotient;
    });
  });
  return out;
};

/** A standard normal Gauss–Hermite rule for adaptive quadrature, or `None` for the Laplace approximation. */
const quadrature = (model: Kernel.Model, points: number): Option.Option<Integrate.Rule> => {
  require(Number.isInteger(points) && points >= 1, "quadraturePoints must be a positive integer");
  if (points === 1) return Option.none();
  require(model.factors.length === 1 &&
    model.factors[0]?.r ===
      1, "adaptive quadrature needs a single grouping factor with a random intercept alone");
  const rule = Integrate.gaussHermite(points);
  return Option.some({
    nodes: rule.nodes.map((node) => Math.SQRT2 * node),
    weights: rule.weights.map((weight) => weight / Math.sqrt(Math.PI)),
  });
};

/** `θ` with lme4's non-negative diagonal: `Λ`'s columns are fixed only up to sign. */
const canonicalTheta = (factors: ReadonlyArray<Kernel.Factor>, raw: Float64Array): Float64Array => {
  const theta = Float64Array.from(raw);
  Array.forEach(factors, (factor) => {
    const lambdaResult = Kernel.lambda(theta, factor);
    Array.forEach(Array.range(0, factor.r - 1), (innerIndex) => {
      if ((lambdaResult[innerIndex * factor.r + innerIndex] ?? 0) >= 0) return;
      const first = factor.thetaStart + innerIndex * factor.r - (innerIndex * (innerIndex - 1)) / 2;
      Array.forEach(Array.range(first, first + factor.r - innerIndex - 1), (count) => {
        theta[count] = -(theta[count] ?? 0);
      });
    });
  });
  return theta;
};

/** Starting fixed effects: the GLM ignoring the grouping. */
const startingBeta = (model: Kernel.Model): Float64Array =>
  Glm.irls(model.problem, 1e-8, 50).coefficients;

const randomSummaries = (
  factors: ReadonlyArray<Kernel.Factor>,
  random: ReadonlyArray<RandomEffect>,
  theta: Float64Array,
  rightHandSide: Float64Array,
  scale = 1,
): Array<RandomSummary> =>
  Array.map(factors, (factor, index) => {
    const lambdaResult = Kernel.lambda(theta, factor);
    const ratio = factor.r;
    const cov = LinalgKernel.matmul(
      lambdaResult,
      LinalgKernel.transpose(lambdaResult, ratio, ratio, new Float64Array(ratio * ratio)),
      ratio,
      ratio,
      ratio,
      new Float64Array(ratio * ratio),
    );
    const sd = Array.makeBy(ratio, (row) => scale * Math.sqrt(cov[row * ratio + row] ?? 0));
    const effect = random[index];
    return {
      name: effect?.name ?? `factor${index}`,
      terms:
        effect?.terms ??
        (ratio === 1 ? ["(Intercept)"] : Array.makeBy(ratio, (row) => `term${row + 1}`)),
      standardDeviations: sd,
      correlations: Array.makeBy(ratio, (row) =>
        Array.makeBy(ratio, (innerIndex) =>
          row === innerIndex
            ? 1
            : (sd[row] ?? 0) * (sd[innerIndex] ?? 0) > 0
              ? (scale * scale * (cov[row * ratio + innerIndex] ?? 0)) /
                ((sd[row] ?? 1) * (sd[innerIndex] ?? 1))
              : 0,
        ),
      ),
      modes: Array.makeBy(factor.levels, (level) =>
        globalThis.Array.from(
          rightHandSide.subarray(factor.start + level * ratio, factor.start + (level + 1) * ratio),
        ),
      ),
    };
  });

/** Standard normal draws by Box–Muller. */
const normals = (source: Source, count: number): Float64Array => {
  const out = new Float64Array(count);
  Array.forEach(Array.range(0, Math.ceil(count / 2) - 1), (position) => {
    if (2 * position >= count) return;
    const radius = Math.sqrt(-2 * Math.log(1 - source.nextDouble()));
    const angle = 2 * Math.PI * source.nextDouble();
    out[2 * position] = radius * Math.cos(angle);
    if (2 * position + 1 < count) out[2 * position + 1] = radius * Math.sin(angle);
  });
  return out;
};

/**
 * Fits a generalised linear mixed model by the Laplace approximation,
 * maximising over the fixed effects and the random effects' covariance
 * together (lme4's `glmer` with `nAGQ = 1`). Random effects of different
 * factors are independent; the terms of one factor are correlated.
 *
 * Fails with a `NotConvergedError` when the optimisation stops short, or a
 * `Linalg.SingularMatrixError` when the fixed-effects design is
 * rank-deficient. Throws a `Linalg.DimensionError` when lengths disagree
 * or a level isn't an integer from 0 below the count.
 *
 * @example
 * ```ts
 * import { Result } from "effect"
 * import * as Linalg from "@thomasfosterau/effect-statistics/Linalg"
 * import * as Multilevel from "@thomasfosterau/effect-statistics/Multilevel"
 *
 * const x = Linalg.fromRows([[1], [1], [1], [1], [1], [1], [1], [1]])
 * const fit = Multilevel.fit(x, [0, 1, 1, 1, 0, 0, 1, 0], [{ name: "area", levels: [0, 0, 1, 1, 2, 2, 3, 3] }], {
 *   family: "binomial",
 * })
 * Result.isSuccess(fit) // true
 * ```
 *
 * @category fitting
 * @since 0.2.0
 */
export const fit = (
  design: Linalg.Matrix,
  responses: ArrayLike<number>,
  random: ReadonlyArray<RandomEffect>,
  options: Options,
): Result.Result<Fit, NotConvergedError | Linalg.SingularMatrixError> => {
  const model = buildModel(design, responses, random, options);
  const { p: value } = model.problem;
  if (
    Glm.rankDeficient(LinalgKernel.qrUpper(design.data, design.rows, value), design.rows, value)
  ) {
    return Result.fail(new Linalg.SingularMatrixError({ operation: "Multilevel.fit" }));
  }
  const nt = model.thetaLength;
  const rule = quadrature(model, options.quadraturePoints ?? 1);
  let warm: Float64Array = new Float64Array(model.q);
  const deviance = (phi: Float64Array): number => {
    const theta = phi.subarray(0, nt);
    const beta = phi.subarray(nt);
    const mode = Kernel.conditionalMode(model, theta, beta, warm, 1e-14);
    if (Number.isFinite(mode.deviance)) warm = mode.u;
    return Option.match(rule, {
      onNone: () => mode.deviance,
      onSome: ({ nodes, weights }) =>
        Kernel.adaptiveDeviance(model, theta, beta, mode, nodes, weights),
    });
  };
  const start = new Float64Array(nt + value);
  start.set(Kernel.initialTheta(model.factors, nt));
  start.set(startingBeta(model), nt);
  const outcome = Optimise.lbfgs(
    (phi, gradient) => {
      Optimise.centralDifference(deviance, phi, 1e-4, gradient);
      return deviance(phi);
    },
    start,
    { gradientTolerance: 1e-5, valueTolerance: 1e-13, maxIterations: options.maxIterations ?? 500 },
    10,
  );
  const gradientSmall = LinalgKernel.maxAbs(outcome.gradient) < 1e-3;
  if (!(outcome.stop === "converged" || (outcome.stop === "lineSearch" && gradientSmall))) {
    return Result.fail(
      new NotConvergedError({
        method: "Multilevel.fit",
        reason: outcome.stop,
        iterations: outcome.iterations,
        value: outcome.value,
      }),
    );
  }
  const phi = outcome.x;
  const theta = canonicalTheta(model.factors, phi.subarray(0, nt));
  const beta = Float64Array.from(phi.subarray(nt));
  const mode = Kernel.conditionalMode(model, theta, beta, warm, 1e-14);
  const at = Float64Array.from([...theta, ...beta]);
  const hessianResult = hessian(deviance, at);
  const sum = nt + value;
  const precision = Kernel.jointPrecision(model, theta, mode);
  const fromHessian = Linalg.inverse(
    Linalg.make(
      sum,
      sum,
      Float64Array.from(hessianResult, (index) => index / 2),
    ),
  );
  const conditional = () => {
    const inverse = Linalg.inverse(Linalg.make(value + model.q, value + model.q, precision));
    return Array.makeBy(value, (row) =>
      Array.makeBy(value, (innerIndex) =>
        Result.isSuccess(inverse) ? Linalg.get(inverse.success, row, innerIndex) : Number.NaN,
      ),
    );
  };
  const hessianCovariance = Result.isSuccess(fromHessian)
    ? Option.some(
        Array.makeBy(value, (row) =>
          Array.makeBy(value, (innerIndex) =>
            Linalg.get(fromHessian.success, nt + row, nt + innerIndex),
          ),
        ),
      )
    : Option.none();
  const covariance = Option.getOrElse(
    Option.filter(hessianCovariance, (coefficients) =>
      Array.every(Array.range(0, value - 1), (row) => (coefficients[row]?.[row] ?? -1) > 0),
    ),
    conditional,
  );
  const effectsResult = Kernel.effects(model, theta, mode.u);
  const parameters = [
    ...Array.makeBy(value, (innerIndex) => `beta[${innerIndex}]`),
    ...model.factors.flatMap((factor, index) => {
      const effect = random[index];
      const terms =
        effect?.terms ?? (factor.r === 1 ? [] : Array.makeBy(factor.r, (row) => `term${row + 1}`));
      return Array.makeBy(factor.levels * factor.r, (row) => {
        const level = Math.floor(row / factor.r);
        const term = terms[row % factor.r];
        return `${effect?.name ?? `factor${index}`}[${level}]${term === undefined ? "" : `.${term}`}`;
      });
    }),
  ];
  const size = value + model.q;
  const draws = (source: Source, count: number): Draws.Draws => {
    const factor = LinalgKernel.cholesky(precision, size);
    const out = Draws.make(1, count, parameters);
    if (Option.isNone(factor)) return out;
    const centre = Float64Array.from([...beta, ...mode.u]);
    Array.forEach(Array.range(0, count - 1), (dimensions) => {
      if (dimensions >= count) return;
      const backSubstituteTransposedResult = LinalgKernel.backSubstituteTransposed(
        factor.value,
        size,
        normals(source, size),
      );
      const sample = Float64Array.from(
        centre,
        (index, position) => index + (backSubstituteTransposedResult[position] ?? 0),
      );
      const row = out.data.subarray(dimensions * size, (dimensions + 1) * size);
      row.set(sample.subarray(0, value));
      row.set(Kernel.effects(model, theta, sample.subarray(value)), value);
    });
    return out;
  };
  const logLikelihood = -deviance(at) / 2;
  return Result.succeed({
    family: options.family,
    link: options.link ?? (options.family === "binomial" ? "logit" : "log"),
    coefficients: globalThis.Array.from(beta),
    standardErrors: Array.makeBy(value, (row) => Math.sqrt(covariance[row]?.[row] ?? Number.NaN)),
    covariance,
    random: randomSummaries(model.factors, random, theta, effectsResult),
    theta: globalThis.Array.from(theta),
    logLikelihood,
    aic: -2 * logLikelihood + 2 * (value + nt),
    iterations: outcome.iterations,
    fitted: mode.mu,
    draws,
  });
};

/**
 * How to fit a linear mixed model.
 *
 * @category models
 * @since 0.3.0
 */
export interface LinearOptions {
  /** Restricted maximum likelihood, lme4's default. Default `true`. */
  readonly reml?: boolean;
  /** A known term in the mean. */
  readonly offset?: ArrayLike<number>;
  /** The most iterations over `θ`. Default 500. */
  readonly maxIterations?: number;
}

/**
 * A fitted linear mixed model, as data.
 *
 * @category models
 * @since 0.3.0
 */
export const LinearSummary = Schema.Struct({
  /** The fixed effects. */
  coefficients: Schema.Array(Schema.Finite),
  standardErrors: Schema.Array(Schema.Finite),
  covariance: Rows,
  /** The residual standard deviation. */
  sigma: Schema.Finite,
  random: Schema.Array(RandomSummary),
  /** lme4's `θ`: the relative covariance factors' entries, over `σ`. */
  theta: Schema.Array(Schema.Finite),
  /** Whether the criterion is REML. */
  isReml: Schema.Boolean,
  /** The maximised (restricted) log-likelihood. */
  logLikelihood: Schema.Finite,
  /** `−2` times it (lme4's `REMLcrit` or `deviance`). */
  deviance: Schema.Finite,
  aic: Schema.Finite,
  iterations: Schema.Int,
});

/**
 * @category models
 * @since 0.3.0
 */
export type LinearSummary = typeof LinearSummary.Type;

/**
 * A fitted linear mixed model: its `LinearSummary` and fitted values.
 *
 * @category models
 * @since 0.3.0
 */
export interface LinearFit extends LinearSummary {
  /** `Xβ + Zb`, with the offset. */
  readonly fitted: Float64Array;
}

const singular = () =>
  Result.fail(new Linalg.SingularMatrixError({ operation: "Multilevel.fitLinear" }));

/**
 * Fits a linear mixed model with Gaussian errors, as lme4's `lmer`:
 * penalised least squares profiles out `β` and `σ`, and L-BFGS searches the
 * relative covariance factors `θ` on the (RE)ML deviance. Random effects of
 * different factors are independent, crossed or nested; the terms of one
 * factor are correlated.
 *
 * Fails with a `NotConvergedError` when the search stops short, or a
 * `Linalg.SingularMatrixError` when the fixed-effects design is
 * rank-deficient. Throws a `Linalg.DimensionError` when lengths disagree
 * or a level isn't an integer from 0 below the count.
 *
 * @example
 * ```ts
 * import { Result } from "effect"
 * import * as Linalg from "@thomasfosterau/effect-statistics/Linalg"
 * import * as Multilevel from "@thomasfosterau/effect-statistics/Multilevel"
 *
 * const x = Linalg.fromRows([[1], [1], [1], [1], [1], [1]])
 * const fit = Multilevel.fitLinear(x, [9.8, 10.4, 12.1, 11.7, 8.2, 8.9], [{ name: "batch", levels: [0, 0, 1, 1, 2, 2] }])
 * Result.getOrThrow(fit).sigma // ≈ 0.41
 * ```
 *
 * @category fitting
 * @since 0.3.0
 */
export const fitLinear = (
  design: Linalg.Matrix,
  responses: ArrayLike<number>,
  random: ReadonlyArray<RandomEffect>,
  options: LinearOptions = {},
): Result.Result<LinearFit, NotConvergedError | Linalg.SingularMatrixError> => {
  const { rows, cols } = design;
  require(responses.length === rows, `y needs ${rows} entries, got ${responses.length}`);
  const reml = options.reml ?? true;
  const factors = buildFactors(rows, random);
  const offset = column(rows, 0, options.offset);
  const data = Lmm.prepare(
    design.data,
    rows,
    cols,
    Float64Array.from(responses, (index, row) => index - (offset[row] ?? 0)),
    factors.list,
    factors.q,
  );
  if (Glm.rankDeficient(LinalgKernel.qrUpper(design.data, rows, cols), rows, cols))
    return singular();
  const deviance = (theta: Float64Array): number =>
    Option.match(Lmm.solve(data, theta, reml), {
      onNone: () => Number.POSITIVE_INFINITY,
      onSome: (solution) => solution.deviance,
    });
  const outcome = Optimise.lbfgs(
    (theta, gradient) => {
      Optimise.centralDifference(deviance, theta, 1e-5, gradient);
      return deviance(theta);
    },
    Kernel.initialTheta(factors.list, factors.thetaLength),
    { gradientTolerance: 1e-7, valueTolerance: 1e-14, maxIterations: options.maxIterations ?? 500 },
    10,
  );
  const gradientSmall = LinalgKernel.maxAbs(outcome.gradient) < 1e-4;
  if (!(outcome.stop === "converged" || (outcome.stop === "lineSearch" && gradientSmall))) {
    return Result.fail(
      new NotConvergedError({
        method: "Multilevel.fitLinear",
        reason: outcome.stop,
        iterations: outcome.iterations,
        value: outcome.value,
      }),
    );
  }
  const theta = canonicalTheta(factors.list, outcome.x);
  return Option.match(Lmm.solve(data, theta, reml), {
    onNone: singular,
    onSome: (solution) => {
      const sigma2 = solution.pwrss / (reml ? rows - cols : rows);
      const sigma = Math.sqrt(sigma2);
      const covariance = Array.makeBy(cols, (row) =>
        Array.makeBy(
          cols,
          (innerIndex) =>
            sigma2 * (solution.unscaledCovariance[row * cols + innerIndex] ?? Number.NaN),
        ),
      );
      const fitted = new Float64Array(rows);
      Lmm.penalisedResiduals(data, theta, solution.beta, solution.u, fitted);
      const effectsResult = Kernel.effects(
        { factors: factors.list, q: factors.q },
        theta,
        solution.u,
      );
      const logLikelihood = -solution.deviance / 2;
      return Result.succeed({
        coefficients: globalThis.Array.from(solution.beta),
        standardErrors: Array.makeBy(cols, (row) =>
          Math.sqrt(covariance[row]?.[row] ?? Number.NaN),
        ),
        covariance,
        sigma,
        random: randomSummaries(factors.list, random, theta, effectsResult, sigma),
        theta: globalThis.Array.from(theta),
        isReml: reml,
        logLikelihood,
        deviance: solution.deviance,
        aic: solution.deviance + 2 * (cols + factors.thetaLength + 1),
        iterations: outcome.iterations,
        fitted: Float64Array.from(fitted, (index, row) => index + (offset[row] ?? 0)),
      });
    },
  });
};

/**
 * The mean response for new observations: fixed effects plus each factor's
 * conditional mode at the observation's level (zero for a level past those the
 * fit saw). Throws a `Linalg.DimensionError` when a level isn't an integer
 * from 0.
 *
 * @example
 * ```ts
 * import { Result } from "effect"
 * import * as Linalg from "@thomasfosterau/effect-statistics/Linalg"
 * import * as Multilevel from "@thomasfosterau/effect-statistics/Multilevel"
 *
 * const x = Linalg.fromRows([[1], [1], [1], [1], [1], [1]])
 * const fit = Result.getOrThrow(
 *   Multilevel.fit(x, [2, 3, 5, 6, 8, 7], [{ name: "group", levels: [0, 0, 1, 1, 2, 2] }], {
 *     family: "binomial",
 *     trials: [10, 10, 10, 10, 10, 10],
 *   }),
 * )
 * Multilevel.predict(fit, Linalg.fromRows([[1]]), [{ levels: [2] }]) // ≈ [0.72]
 * ```
 *
 * @category prediction
 * @since 0.2.0
 */
export const predict = (
  model: Summary,
  design: Linalg.Matrix,
  levels: ReadonlyArray<{ readonly levels: ArrayLike<number>; readonly design?: Linalg.Matrix }>,
  offset?: ArrayLike<number>,
): Float64Array => {
  require(design.cols === model.coefficients.length, "the design has the wrong number of columns");
  require(levels.length === model.random.length, "needs levels for every grouping factor");
  Array.forEach(model.random, ({ name }, index) =>
    require(Codes.within(
      levels[index]?.levels ?? [],
      Infinity,
    ), `${name}'s levels must be integers from 0`),
  );
  const link = Glm.links[model.link];
  const eta = Linalg.multiplyVector(design, model.coefficients);
  return Float64Array.from(eta, (index, row) => {
    const random = Array.reduce(model.random, 0, (total, factor, count) => {
      const spec = levels[count];
      const level = spec?.levels[row] ?? -1;
      const modes = factor.modes[level];
      if (modes === undefined) return total;
      const length = modes.length;
      return Array.reduce(
        modes,
        total,
        (result, bk, amount) =>
          result +
          bk *
            (spec?.design === undefined
              ? length === 1
                ? 1
                : 0
              : Linalg.get(spec.design, row, amount)),
      );
    });
    return link.inverse(index + random + (offset?.[row] ?? 0));
  });
};
