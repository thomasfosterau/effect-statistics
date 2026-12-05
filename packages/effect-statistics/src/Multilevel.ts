/**
 * Multilevel (mixed-effects) generalised linear models by the Laplace
 * approximation, as lme4's `glmer` fits them: binomial and Poisson responses
 * with random intercepts and slopes for any number of grouping factors.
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
import * as Arr from "effect/Array";
import * as Option from "effect/Option";
import * as Result from "effect/Result";
import * as Schema from "effect/Schema";
import type { Source } from "./Distribution.ts";
import * as Draws from "./Draws.ts";
import * as Glm from "./internal/glm.ts";
import * as LinalgKernel from "./internal/linalg.ts";
import * as Kernel from "./internal/multilevel.ts";
import * as Optimise from "./internal/optimise.ts";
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
  /** Each observation's level, an integer from 0. A negative level contributes no effect. */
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
  /** The Laplace approximation to the maximised log-likelihood. */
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

const column = (n: number, fallback: number, values?: ArrayLike<number>): Float64Array => {
  require(values === undefined || values.length === n, `needs ${n} entries per column`);
  return values === undefined ? new Float64Array(n).fill(fallback) : Float64Array.from(values);
};

const buildModel = (
  design: Linalg.Matrix,
  y: ArrayLike<number>,
  random: ReadonlyArray<RandomEffect>,
  options: Options,
): Kernel.Model => {
  const n = design.rows;
  require(y.length === n, `y needs ${n} entries, got ${y.length}`);
  require(Arr.isReadonlyArrayNonEmpty(random), "needs at least one grouping factor");
  const trials = column(n, 1, options.trials);
  const priorWeights = column(n, 1, options.weights);
  const link = options.link ?? (options.family === "binomial" ? "logit" : "log");
  const problem: Glm.Problem = {
    x: design.data,
    n,
    p: design.cols,
    y:
      options.family === "binomial"
        ? Float64Array.from(y, (v, i) => v / (trials[i] ?? 1))
        : Float64Array.from(y),
    weights: Float64Array.from(priorWeights, (w, i) => w * (trials[i] ?? 1)),
    offset: column(n, 0, options.offset),
    family: Glm.families[options.family],
    link: Glm.links[link],
  };
  const factors = random.reduce<{
    readonly list: ReadonlyArray<Kernel.Factor>;
    readonly start: number;
    readonly thetaStart: number;
  }>(
    (acc, effect) => {
      require(effect.levels.length === n, `${effect.name} needs ${n} levels`);
      const index = Int32Array.from(effect.levels);
      const levels = effect.count ?? Math.max(0, ...index) + 1;
      require(Arr.every(
        Array.from(index),
        (l) => Number.isInteger(l) && l < levels,
      ), `${effect.name}'s levels must be integers below ${levels}`);
      const r = effect.design?.cols ?? 1;
      require(effect.design === undefined ||
        effect.design.rows === n, `${effect.name}'s design needs ${n} rows`);
      const factor: Kernel.Factor = {
        index,
        levels,
        r,
        z: effect.design?.data ?? new Float64Array(n).fill(1),
        start: acc.start,
        thetaStart: acc.thetaStart,
      };
      return {
        list: [...acc.list, factor],
        start: acc.start + levels * r,
        thetaStart: acc.thetaStart + (r * (r + 1)) / 2,
      };
    },
    { list: [], start: 0, thetaStart: 0 },
  );
  return {
    problem,
    family: options.family,
    priorWeights,
    trials,
    factors: factors.list,
    q: factors.start,
    thetaLength: factors.thetaStart,
  };
};

/** Second differences of `f` at `x`, with steps of `1e-3` scaled to each coordinate. */
const hessian = (f: (x: Float64Array) => number, x: Float64Array): Float64Array => {
  const n = x.length;
  const h = Float64Array.from(x, (v) => 1e-3 * Math.max(1, Math.abs(v)));
  const at = (shifts: ReadonlyArray<readonly [number, number]>) => {
    const point = Float64Array.from(x);
    Arr.forEach(shifts, ([i, s]) => {
      point[i] = (point[i] ?? 0) + s * (h[i] ?? 0);
    });
    return f(point);
  };
  const f0 = f(x);
  const out = new Float64Array(n * n);
  Arr.forEach(Arr.range(0, n - 1), (i) => {
    const hi = h[i] ?? 0;
    out[i * n + i] = (at([[i, 1]]) - 2 * f0 + at([[i, -1]])) / (hi * hi);
    Arr.forEach(Arr.range(0, i - 1), (j) => {
      if (j >= i) return;
      const v =
        (at([
          [i, 1],
          [j, 1],
        ]) -
          at([
            [i, 1],
            [j, -1],
          ]) -
          at([
            [i, -1],
            [j, 1],
          ]) +
          at([
            [i, -1],
            [j, -1],
          ])) /
        (4 * hi * (h[j] ?? 0));
      out[i * n + j] = v;
      out[j * n + i] = v;
    });
  });
  return out;
};

/** Starting fixed effects: the GLM ignoring the grouping. */
const startingBeta = (model: Kernel.Model): Float64Array =>
  Glm.irls(model.problem, 1e-8, 50).coefficients;

const randomSummaries = (
  model: Kernel.Model,
  random: ReadonlyArray<RandomEffect>,
  theta: Float64Array,
  b: Float64Array,
): Array<RandomSummary> =>
  Arr.map(model.factors, (f, k) => {
    const l = Kernel.lambda(theta, f);
    const r = f.r;
    const cov = LinalgKernel.matmul(
      l,
      LinalgKernel.transpose(l, r, r, new Float64Array(r * r)),
      r,
      r,
      r,
      new Float64Array(r * r),
    );
    const sd = Arr.makeBy(r, (i) => Math.sqrt(cov[i * r + i] ?? 0));
    const effect = random[k];
    return {
      name: effect?.name ?? `factor${k}`,
      terms: effect?.terms ?? (r === 1 ? ["(Intercept)"] : Arr.makeBy(r, (i) => `term${i + 1}`)),
      standardDeviations: sd,
      correlations: Arr.makeBy(r, (i) =>
        Arr.makeBy(r, (j) =>
          i === j
            ? 1
            : (sd[i] ?? 0) * (sd[j] ?? 0) > 0
              ? (cov[i * r + j] ?? 0) / ((sd[i] ?? 1) * (sd[j] ?? 1))
              : 0,
        ),
      ),
      modes: Arr.makeBy(f.levels, (level) =>
        Array.from(b.subarray(f.start + level * r, f.start + (level + 1) * r)),
      ),
    };
  });

/** Standard normal draws by Box–Muller. */
const normals = (source: Source, count: number): Float64Array => {
  const out = new Float64Array(count);
  Arr.forEach(Arr.range(0, Math.ceil(count / 2) - 1), (k) => {
    if (2 * k >= count) return;
    const radius = Math.sqrt(-2 * Math.log(1 - source.nextDouble()));
    const angle = 2 * Math.PI * source.nextDouble();
    out[2 * k] = radius * Math.cos(angle);
    if (2 * k + 1 < count) out[2 * k + 1] = radius * Math.sin(angle);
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
 * rank-deficient. Throws a `Linalg.DimensionError` when lengths disagree.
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
  y: ArrayLike<number>,
  random: ReadonlyArray<RandomEffect>,
  options: Options,
): Result.Result<Fit, NotConvergedError | Linalg.SingularMatrixError> => {
  const model = buildModel(design, y, random, options);
  const { p } = model.problem;
  const { qr } = { qr: LinalgKernel.qr(design.data, design.rows, p) };
  if (Glm.rankDeficient(qr.r, design.rows, p)) {
    return Result.fail(new Linalg.SingularMatrixError({ operation: "Multilevel.fit" }));
  }
  const nt = model.thetaLength;
  let warm: Float64Array = new Float64Array(model.q);
  const deviance = (phi: Float64Array): number => {
    const mode = Kernel.conditionalMode(model, phi.subarray(0, nt), phi.subarray(nt), warm, 1e-14);
    if (Number.isFinite(mode.deviance)) warm = mode.u;
    return mode.deviance;
  };
  const start = new Float64Array(nt + p);
  start.set(Kernel.initialTheta(model.factors, nt));
  start.set(startingBeta(model), nt);
  const outcome = Optimise.lbfgs(
    (phi, g) => {
      Optimise.centralDifference(deviance, phi, 1e-4, g);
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
  const theta = Float64Array.from(phi.subarray(0, nt));
  // Λ's columns are fixed only up to sign; report lme4's non-negative diagonal.
  Arr.forEach(model.factors, (f) => {
    const l = Kernel.lambda(theta, f);
    Arr.forEach(Arr.range(0, f.r - 1), (j) => {
      if ((l[j * f.r + j] ?? 0) >= 0) return;
      const first = f.thetaStart + j * f.r - (j * (j - 1)) / 2;
      Arr.forEach(Arr.range(first, first + f.r - j - 1), (k) => {
        theta[k] = -(theta[k] ?? 0);
      });
    });
  });
  const beta = Float64Array.from(phi.subarray(nt));
  const mode = Kernel.conditionalMode(model, theta, beta, warm, 1e-14);
  const at = Float64Array.from([...theta, ...beta]);
  const h = hessian(deviance, at);
  const m = nt + p;
  const precision = Kernel.jointPrecision(model, theta, mode);
  const fromHessian = Linalg.inverse(
    Linalg.make(
      m,
      m,
      Float64Array.from(h, (v) => v / 2),
    ),
  );
  const conditional = () => {
    const inverse = Linalg.inverse(Linalg.make(p + model.q, p + model.q, precision));
    return Arr.makeBy(p, (i) =>
      Arr.makeBy(p, (j) =>
        Result.isSuccess(inverse) ? Linalg.get(inverse.success, i, j) : Number.NaN,
      ),
    );
  };
  const hessianCovariance = Result.isSuccess(fromHessian)
    ? Option.some(
        Arr.makeBy(p, (i) => Arr.makeBy(p, (j) => Linalg.get(fromHessian.success, nt + i, nt + j))),
      )
    : Option.none();
  const covariance = Option.match(
    Option.filter(hessianCovariance, (c) =>
      Arr.every(Arr.range(0, p - 1), (i) => (c[i]?.[i] ?? -1) > 0),
    ),
    {
      onNone: conditional,
      onSome: (c) => c,
    },
  );
  const b = Kernel.effects(model, theta, mode.u);
  const parameters = [
    ...Arr.makeBy(p, (j) => `beta[${j}]`),
    ...model.factors.flatMap((f, k) => {
      const effect = random[k];
      const terms = effect?.terms ?? (f.r === 1 ? [] : Arr.makeBy(f.r, (i) => `term${i + 1}`));
      return Arr.makeBy(f.levels * f.r, (i) => {
        const level = Math.floor(i / f.r);
        const term = terms[i % f.r];
        return `${effect?.name ?? `factor${k}`}[${level}]${term === undefined ? "" : `.${term}`}`;
      });
    }),
  ];
  const size = p + model.q;
  const draws = (source: Source, count: number): Draws.Draws => {
    const factor = LinalgKernel.cholesky(precision, size);
    const out = Draws.make(1, count, parameters);
    if (Option.isNone(factor)) return out;
    const centre = Float64Array.from([...beta, ...mode.u]);
    Arr.forEach(Arr.range(0, count - 1), (d) => {
      if (d >= count) return;
      const z = LinalgKernel.backSubstituteTransposed(factor.value, size, normals(source, size));
      const sample = Float64Array.from(centre, (c, i) => c + (z[i] ?? 0));
      const row = out.data.subarray(d * size, (d + 1) * size);
      row.set(sample.subarray(0, p));
      row.set(Kernel.effects(model, theta, sample.subarray(p)), p);
    });
    return out;
  };
  const logLikelihood = -mode.deviance / 2;
  return Result.succeed({
    family: options.family,
    link: options.link ?? (options.family === "binomial" ? "logit" : "log"),
    coefficients: Array.from(beta),
    standardErrors: Arr.makeBy(p, (i) => Math.sqrt(covariance[i]?.[i] ?? Number.NaN)),
    covariance,
    random: randomSummaries(model, random, theta, b),
    theta: Array.from(theta),
    logLikelihood,
    aic: -2 * logLikelihood + 2 * (p + nt),
    iterations: outcome.iterations,
    fitted: mode.mu,
    draws,
  });
};

/**
 * The mean response for new observations: fixed effects plus each factor's
 * conditional mode at the observation's level (zero for a level the fit did
 * not see, or a negative one).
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
  const link = Glm.links[model.link];
  const eta = Linalg.multiplyVector(design, model.coefficients);
  return Float64Array.from(eta, (e, i) => {
    const random = Arr.reduce(model.random, 0, (s, factor, k) => {
      const spec = levels[k];
      const level = spec?.levels[i] ?? -1;
      const modes = factor.modes[level];
      if (modes === undefined) return s;
      const r = modes.length;
      return Arr.reduce(
        modes,
        s,
        (t, bk, a) =>
          t + bk * (spec?.design === undefined ? (r === 1 ? 1 : 0) : Linalg.get(spec.design, i, a)),
      );
    });
    return link.inverse(e + random + (offset?.[i] ?? 0));
  });
};
