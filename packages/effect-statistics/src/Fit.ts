/**
 * Fitting distributions to data: maximum likelihood (in closed form where
 * there is one, by Newton's method or Nelder–Mead otherwise) and the method of
 * moments. Each fit returns the distribution, its parameters by name and the
 * log-likelihood, as SciPy's `fit` (with the location fixed at zero where
 * SciPy needs it) and R's `fitdistr` do.
 *
 * @since 0.3.0
 */
import * as Array from "effect/Array";
import * as Order from "effect/Order";
import * as Record from "effect/Record";
import * as Result from "effect/Result";
import * as Schema from "effect/Schema";
import * as Distribution from "./Distribution.ts";
import * as Special from "./internal/special.ts";
import * as Optimise from "./Optimise.ts";

/**
 * A fitted distribution.
 *
 * @category models
 * @since 0.3.0
 */
export interface Fitted {
  readonly distribution: Distribution.Univariate;
  /** The parameters by their constructor's names. */
  readonly parameters: Readonly<Record<string, number>>;
  readonly logLikelihood: number;
}

/**
 * The data can't be fitted by the family: too few values, values outside its
 * support, or (for the method of moments) moments it can't have.
 *
 * @example
 * ```ts
 * import { Result } from "effect"
 * import * as Fit from "@thomasfosterau/effect-statistics/Fit"
 *
 * Result.isFailure(Fit.exponential([1, -2, 3])) // true
 * ```
 *
 * @category errors
 * @since 0.3.0
 */
export class FitError extends Schema.TaggedError<FitError, { readonly brand: unique symbol }>()(
  "FitError",
  {
    family: Schema.String,
    reason: Schema.String,
  },
) {
  override get message(): string {
    return `${this.family}: ${this.reason}`;
  }
}

type Fitting = Result.Result<Fitted, FitError | Optimise.NotConvergedError>;

const values = (xs: ArrayLike<number>) => globalThis.Array.from(xs);
const mean = (xs: ReadonlyArray<number>) => Array.reduce(xs, 0, (s, x) => s + x) / xs.length;
const centralMoment = (xs: ReadonlyArray<number>, m: number, k: number) =>
  Array.reduce(xs, 0, (s, x) => s + (x - m) ** k) / xs.length;

const fitted = (
  distribution: Distribution.Univariate,
  parameters: Readonly<Record<string, number>>,
  xs: ReadonlyArray<number>,
): Fitted => ({
  distribution,
  parameters,
  logLikelihood: Array.reduce(xs, 0, (s, x) => s + distribution.logDensity(x)),
});

/** The data, after checking there are at least `least` values, each satisfying `ok`. */
const checked = (
  family: string,
  data: ArrayLike<number>,
  least: number,
  ok: (x: number) => boolean,
  support: string,
): Result.Result<Array<number>, FitError> => {
  const xs = values(data);
  if (xs.length < least) {
    return Result.fail(new FitError({ family, reason: `needs at least ${least} values` }));
  }
  if (!Array.every(xs, ok)) {
    return Result.fail(new FitError({ family, reason: `every value must be ${support}` }));
  }
  return Result.succeed(xs);
};

const isFinite = (x: number) => Number.isFinite(x);
const isPositive = (x: number) => Number.isFinite(x) && x > 0;
const isCount = (x: number) => Number.isSafeInteger(x) && x >= 0;

/**
 * The normal's maximum-likelihood fit: the mean and the standard deviation
 * dividing by `n`.
 *
 * @example
 * ```ts
 * import * as Fit from "@thomasfosterau/effect-statistics/Fit"
 *
 * Fit.normal([4.1, 5.3, 4.8, 6.0, 5.2]) // Success: { parameters: { mean: 5.08, sd: ≈ 0.62 }, … }
 * ```
 *
 * @category maximum likelihood
 * @since 0.3.0
 */
export const normal = (data: ArrayLike<number>): Fitting =>
  Result.map(checked("Normal", data, 2, isFinite, "finite"), (xs) => {
    const m = mean(xs);
    const sd = Math.sqrt(centralMoment(xs, m, 2));
    return fitted(Distribution.normal(m, sd), { mean: m, sd }, xs);
  });

/**
 * The lognormal's maximum-likelihood fit: the normal's fit to the logs.
 *
 * @example
 * ```ts
 * import * as Fit from "@thomasfosterau/effect-statistics/Fit"
 *
 * Fit.lognormal([1.2, 0.8, 2.5, 1.7, 0.9])
 * ```
 *
 * @category maximum likelihood
 * @since 0.3.0
 */
export const lognormal = (data: ArrayLike<number>): Fitting =>
  Result.map(checked("Lognormal", data, 2, isPositive, "positive"), (xs) => {
    const logs = Array.map(xs, Math.log);
    const mu = mean(logs);
    const sigma = Math.sqrt(centralMoment(logs, mu, 2));
    return fitted(Distribution.lognormal(mu, sigma), { mu, sigma }, xs);
  });

/**
 * The exponential's maximum-likelihood fit: one over the mean.
 *
 * @example
 * ```ts
 * import * as Fit from "@thomasfosterau/effect-statistics/Fit"
 *
 * Fit.exponential([0.4, 1.1, 0.2, 2.3])
 * ```
 *
 * @category maximum likelihood
 * @since 0.3.0
 */
export const exponential = (data: ArrayLike<number>): Fitting =>
  Result.map(
    checked("Exponential", data, 1, (x) => Number.isFinite(x) && x >= 0, "non-negative"),
    (xs) => {
      const rate = 1 / mean(xs);
      return fitted(Distribution.exponential(rate), { rate }, xs);
    },
  );

/**
 * The uniform's maximum-likelihood fit: the smallest and largest values.
 *
 * @example
 * ```ts
 * import * as Fit from "@thomasfosterau/effect-statistics/Fit"
 *
 * Fit.uniform([0.3, 2.9, 1.4]) // Success: { parameters: { lower: 0.3, upper: 2.9 }, … }
 * ```
 *
 * @category maximum likelihood
 * @since 0.3.0
 */
export const uniform = (data: ArrayLike<number>): Fitting =>
  Result.flatMap(checked("Uniform", data, 2, isFinite, "finite"), (xs) => {
    const lower = Math.min(...xs);
    const upper = Math.max(...xs);
    return lower < upper
      ? Result.succeed(fitted(Distribution.uniform(lower, upper), { lower, upper }, xs))
      : Result.fail(new FitError({ family: "Uniform", reason: "every value is the same" }));
  });

/**
 * The Pareto's maximum-likelihood fit: the smallest value as the scale and
 * `n / Σ log(x / scale)` as the shape.
 *
 * @example
 * ```ts
 * import * as Fit from "@thomasfosterau/effect-statistics/Fit"
 *
 * Fit.pareto([1.2, 1.5, 3.1, 1.3, 2.2])
 * ```
 *
 * @category maximum likelihood
 * @since 0.3.0
 */
export const pareto = (data: ArrayLike<number>): Fitting =>
  Result.flatMap(checked("Pareto", data, 2, isPositive, "positive"), (xs) => {
    const scale = Math.min(...xs);
    const spread = Array.reduce(xs, 0, (s, x) => s + Math.log(x / scale));
    return spread > 0
      ? Result.succeed(
          fitted(
            Distribution.pareto(xs.length / spread, scale),
            { shape: xs.length / spread, scale },
            xs,
          ),
        )
      : Result.fail(new FitError({ family: "Pareto", reason: "every value is the same" }));
  });

/**
 * The Poisson's maximum-likelihood fit: the mean.
 *
 * @example
 * ```ts
 * import * as Fit from "@thomasfosterau/effect-statistics/Fit"
 *
 * Fit.poisson([3, 5, 2, 4, 6])
 * ```
 *
 * @category maximum likelihood
 * @since 0.3.0
 */
export const poisson = (data: ArrayLike<number>): Fitting =>
  Result.map(checked("Poisson", data, 1, isCount, "a count"), (xs) => {
    const lambda = mean(xs);
    return fitted(Distribution.poisson(lambda), { lambda }, xs);
  });

/**
 * The binomial's maximum-likelihood fit for known `trials`: the mean over
 * `trials`.
 *
 * @example
 * ```ts
 * import * as Fit from "@thomasfosterau/effect-statistics/Fit"
 *
 * Fit.binomial([3, 5, 2, 4], 10)
 * ```
 *
 * @category maximum likelihood
 * @since 0.3.0
 */
export const binomial = (data: ArrayLike<number>, trials: number): Fitting =>
  Result.map(
    checked("Binomial", data, 1, (x) => isCount(x) && x <= trials, `a count up to ${trials}`),
    (xs) => {
      const p = mean(xs) / trials;
      return fitted(Distribution.binomial(trials, p), { n: trials, p }, xs);
    },
  );

/**
 * Newton's method on log-parameters, for a negative log-likelihood per
 * observation given with its gradient and Hessian in the natural parameters.
 */
const logNewton = (
  start: ReadonlyArray<number>,
  f: (theta: ReadonlyArray<number>) => {
    readonly value: number;
    readonly gradient: ReadonlyArray<number>;
    readonly hessian: ReadonlyArray<ReadonlyArray<number>>;
  },
) =>
  Result.map(
    Optimise.newton(
      (u, gradient, hessian) => {
        const theta = Array.map(globalThis.Array.from(u), Math.exp);
        const { gradient: g, hessian: h, value } = f(theta);
        const k = theta.length;
        Array.forEach(theta, (ti, i) => {
          gradient[i] = ti * (g[i] ?? 0);
          Array.forEach(theta, (tj, j) => {
            const diagonal = i === j ? ti * (g[i] ?? 0) : 0;
            hessian[i * k + j] = ti * tj * (h[i]?.[j] ?? 0) + diagonal;
          });
        });
        return value;
      },
      Array.map(start, Math.log),
      { gradientTolerance: 1e-12, maxIterations: 200 },
    ),
    (m) => Array.map(globalThis.Array.from(m.x), Math.exp),
  );

/**
 * The gamma's maximum-likelihood fit (location zero): Newton's method on the
 * shape, from Minka's starting point, with the scale `mean / shape`.
 *
 * @example
 * ```ts
 * import * as Fit from "@thomasfosterau/effect-statistics/Fit"
 *
 * Fit.gamma([2.1, 3.4, 1.8, 5.2, 2.9, 4.0])
 * ```
 *
 * @category maximum likelihood
 * @since 0.3.0
 */
export const gamma = (data: ArrayLike<number>): Fitting =>
  Result.flatMap(checked("Gamma", data, 2, isPositive, "positive"), (xs): Fitting => {
    const m = mean(xs);
    const logMean = Math.log(m);
    const meanLog = mean(Array.map(xs, Math.log));
    const s = logMean - meanLog;
    if (!(s > 0)) {
      return Result.fail(new FitError({ family: "Gamma", reason: "every value is the same" }));
    }
    const start = (3 - s + Math.sqrt((s - 3) ** 2 + 24 * s)) / (12 * s);
    return Result.map(
      logNewton([start], ([k = 1]) => ({
        value: -(k * Math.log(k) - k * logMean - Special.logGamma(k) + (k - 1) * meanLog - k),
        gradient: [-(Math.log(k) - logMean - Special.digamma(k) + meanLog)],
        hessian: [[-(1 / k - Special.trigamma(k))]],
      })),
      ([shape = 1]) =>
        fitted(Distribution.gamma(shape, m / shape), { shape, scale: m / shape }, xs),
    );
  });

/**
 * The beta's maximum-likelihood fit: Newton's method from the method of
 * moments' estimates.
 *
 * @example
 * ```ts
 * import * as Fit from "@thomasfosterau/effect-statistics/Fit"
 *
 * Fit.beta([0.21, 0.35, 0.18, 0.42, 0.27, 0.31])
 * ```
 *
 * @category maximum likelihood
 * @since 0.3.0
 */
export const beta = (data: ArrayLike<number>): Fitting =>
  Result.flatMap(betaMoments(data), (start) => {
    const xs = values(data);
    const l1 = mean(Array.map(xs, Math.log));
    const l2 = mean(Array.map(xs, (x) => Math.log1p(-x)));
    return Result.map(
      logNewton([start.parameters["a"] ?? 1, start.parameters["b"] ?? 1], ([a = 1, b = 1]) => {
        const both = Special.trigamma(a + b);
        return {
          value: -((a - 1) * l1 + (b - 1) * l2 - Special.logBeta(a, b)),
          gradient: [
            -l1 + Special.digamma(a) - Special.digamma(a + b),
            -l2 + Special.digamma(b) - Special.digamma(a + b),
          ],
          hessian: [
            [Special.trigamma(a) - both, -both],
            [-both, Special.trigamma(b) - both],
          ],
        };
      }),
      ([a = 1, b = 1]) => fitted(Distribution.beta(a, b), { a, b }, xs),
    );
  });

/**
 * Maximum likelihood for any family: `build` makes the distribution from an
 * unconstrained parameter vector (take logs of positive parameters), and
 * Nelder–Mead maximises the log-likelihood, so `build` needn't be smooth.
 * The fitted `parameters` are the vector's entries, named `"0"`, `"1"`, ….
 *
 * @example
 * ```ts
 * import * as Distribution from "@thomasfosterau/effect-statistics/Distribution"
 * import * as Fit from "@thomasfosterau/effect-statistics/Fit"
 *
 * Fit.maximumLikelihood(
 *   [2.1, 3.4, 1.8, 5.2, 2.9],
 *   ([logShape = 0, logScale = 0]) => Distribution.gamma(Math.exp(logShape), Math.exp(logScale)),
 *   [0, 0],
 * )
 * ```
 *
 * @category maximum likelihood
 * @since 0.3.0
 */
export const maximumLikelihood = (
  data: ArrayLike<number>,
  build: (parameters: Float64Array) => Distribution.Univariate,
  start: ArrayLike<number>,
): Result.Result<Fitted, Optimise.NotConvergedError> => {
  const xs = values(data);
  const negative = (theta: Float64Array) => {
    const ll = Array.reduce(xs, 0, (s, x) => s + build(theta).logDensity(x));
    return Number.isFinite(ll) ? -ll / xs.length : Number.POSITIVE_INFINITY;
  };
  return Result.map(
    Optimise.nelderMead(negative, start, { tolerance: 1e-12, maxIterations: 4000 }),
    (m) =>
      fitted(
        build(m.x),
        Record.fromEntries(globalThis.Array.from(m.x, (v, i) => [String(i), v] as const)),
        xs,
      ),
  );
};

const median = (xs: ReadonlyArray<number>) => {
  const sorted = Array.sort(xs, Order.Number);
  const n = sorted.length;
  return ((sorted[Math.floor((n - 1) / 2)] ?? 0) + (sorted[Math.ceil((n - 1) / 2)] ?? 0)) / 2;
};

/**
 * Student-t's maximum-likelihood fit of degrees of freedom, location and
 * scale, by Nelder–Mead from the median and the scaled median absolute deviation.
 *
 * @example
 * ```ts
 * import * as Fit from "@thomasfosterau/effect-statistics/Fit"
 *
 * Fit.studentT([0.3, -1.2, 0.8, 4.1, -0.5, 0.2, 1.1, -0.9])
 * ```
 *
 * @category maximum likelihood
 * @since 0.3.0
 */
export const studentT = (data: ArrayLike<number>): Fitting =>
  Result.flatMap(checked("StudentT", data, 3, isFinite, "finite"), (xs) => {
    const location = median(xs);
    const mad = 1.4826 * median(Array.map(xs, (x) => Math.abs(x - location)));
    return Result.map(
      maximumLikelihood(
        xs,
        ([logDf = 0, loc = 0, logScale = 0]) =>
          Distribution.studentT(Math.exp(logDf), loc, Math.exp(logScale)),
        [Math.log(5), location, Math.log(mad > 0 ? mad : 1)],
      ),
      (f) => {
        const df = Math.exp(f.parameters["0"] ?? 0);
        const scale = Math.exp(f.parameters["2"] ?? 0);
        return { ...f, parameters: { df, location: f.parameters["1"] ?? 0, scale } };
      },
    );
  });

/**
 * The negative binomial's maximum-likelihood fit (SciPy's parameterisation:
 * failures before the `r`th success with success probability `p`): the mean
 * is fitted exactly, and `r` maximises the profile likelihood by Brent's
 * method. Fails when the data are not over-dispersed, where the fit tends to
 * a Poisson.
 *
 * @example
 * ```ts
 * import * as Fit from "@thomasfosterau/effect-statistics/Fit"
 *
 * Fit.negativeBinomial([0, 4, 1, 9, 3, 0, 12, 2])
 * ```
 *
 * @category maximum likelihood
 * @since 0.3.0
 */
export const negativeBinomial = (data: ArrayLike<number>): Fitting =>
  Result.flatMap(checked("NegativeBinomial", data, 2, isCount, "a count"), (xs): Fitting => {
    const m = mean(xs);
    if (!(centralMoment(xs, m, 2) > m)) {
      return Result.fail(
        new FitError({ family: "NegativeBinomial", reason: "the data are not over-dispersed" }),
      );
    }
    const profile = (logR: number) => {
      const r = Math.exp(logR);
      const p = r / (r + m);
      return -Array.reduce(
        xs,
        0,
        (s, x) =>
          s + Special.logGamma(x + r) - Special.logGamma(r) + r * Math.log(p) + x * Math.log1p(-p),
      );
    };
    return Result.map(Optimise.brentMinimum(profile, -15, 15, { tolerance: 1e-12 }), (min) => {
      const r = Math.exp(min.x);
      const p = r / (r + m);
      return fitted(Distribution.negativeBinomial(r, p), { r, p }, xs);
    });
  });

/**
 * The gamma by the method of moments: shape `mean² / variance`, scale
 * `variance / mean`.
 *
 * @example
 * ```ts
 * import * as Fit from "@thomasfosterau/effect-statistics/Fit"
 *
 * Fit.gammaMoments([2.1, 3.4, 1.8, 5.2, 2.9, 4.0])
 * ```
 *
 * @category method of moments
 * @since 0.3.0
 */
export const gammaMoments = (data: ArrayLike<number>): Fitting =>
  Result.flatMap(checked("Gamma", data, 2, isPositive, "positive"), (xs) => {
    const m = mean(xs);
    const v = centralMoment(xs, m, 2);
    return v > 0
      ? Result.succeed(
          fitted(Distribution.gamma((m * m) / v, v / m), { shape: (m * m) / v, scale: v / m }, xs),
        )
      : Result.fail(new FitError({ family: "Gamma", reason: "every value is the same" }));
  });

/**
 * The beta by the method of moments, which needs a variance below
 * `mean · (1 − mean)`.
 *
 * @example
 * ```ts
 * import * as Fit from "@thomasfosterau/effect-statistics/Fit"
 *
 * Fit.betaMoments([0.21, 0.35, 0.18, 0.42, 0.27, 0.31])
 * ```
 *
 * @category method of moments
 * @since 0.3.0
 */
export const betaMoments = (data: ArrayLike<number>): Fitting =>
  Result.flatMap(
    checked("Beta", data, 2, (x) => x > 0 && x < 1, "strictly between 0 and 1"),
    (xs) => {
      const m = mean(xs);
      const v = centralMoment(xs, m, 2);
      const common = (m * (1 - m)) / v - 1;
      if (!(v > 0 && common > 0)) {
        return Result.fail(
          new FitError({ family: "Beta", reason: "the variance is too large for a beta" }),
        );
      }
      const a = m * common;
      const b = (1 - m) * common;
      return Result.succeed(fitted(Distribution.beta(a, b), { a, b }, xs));
    },
  );
