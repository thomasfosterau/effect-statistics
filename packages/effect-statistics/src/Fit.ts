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
import * as Record from "effect/Record";
import * as Result from "effect/Result";
import * as Schema from "effect/Schema";
import * as Distribution from "./Distribution.ts";
import * as Special from "./internal/special.ts";
import * as Summary from "./internal/summary.ts";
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
const mean = (xs: ReadonlyArray<number>) =>
  Array.reduce(xs, 0, (total, value) => total + value) / xs.length;
const centralMoment = (xs: ReadonlyArray<number>, size: number, count: number) =>
  Array.reduce(xs, 0, (total, value) => total + (value - size) ** count) / xs.length;

const fitted = (
  distribution: Distribution.Univariate,
  parameters: Readonly<Record<string, number>>,
  xs: ReadonlyArray<number>,
): Fitted => ({
  distribution,
  parameters,
  logLikelihood: Array.reduce(xs, 0, (total, value) => total + distribution.logDensity(value)),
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

const isConstant = (xs: ReadonlyArray<number>) => Array.every(xs, (value) => value === xs[0]);

const isFinite = (value: number) => Number.isFinite(value);
const isPositive = (value: number) => Number.isFinite(value) && value > 0;
const isCount = (value: number) => Number.isSafeInteger(value) && value >= 0;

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
    const meanValue = mean(xs);
    const sd = Math.sqrt(centralMoment(xs, meanValue, 2));
    return fitted(Distribution.normal(meanValue, sd), { mean: meanValue, sd }, xs);
  });

/**
 * The lognormal's maximum-likelihood fit: the normal's fit to the logs. Fails
 * when every value is the same.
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
  Result.flatMap(checked("Lognormal", data, 2, isPositive, "positive"), (xs) => {
    const logs = Array.map(xs, Math.log);
    if (isConstant(logs)) {
      return Result.fail(new FitError({ family: "Lognormal", reason: "every value is the same" }));
    }
    const mu = mean(logs);
    const sigma = Math.sqrt(centralMoment(logs, mu, 2));
    return Result.succeed(fitted(Distribution.lognormal(mu, sigma), { mu, sigma }, xs));
  });

/**
 * The exponential's maximum-likelihood fit: one over the mean. Fails when the
 * mean is 0, or too close to it for a finite rate.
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
  Result.flatMap(
    checked(
      "Exponential",
      data,
      1,
      (value) => Number.isFinite(value) && value >= 0,
      "non-negative",
    ),
    (xs) => {
      const rate = 1 / Summary.mean(Summary.toFloat64(xs));
      return Number.isFinite(rate)
        ? Result.succeed(fitted(Distribution.exponential(rate), { rate }, xs))
        : Result.fail(
            new FitError({ family: "Exponential", reason: "the mean is too close to 0" }),
          );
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
    const [lower, upper] = Summary.extent(xs);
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
    const [scale] = Summary.extent(xs);
    const spread = Array.reduce(xs, 0, (total, value) => total + Math.log(value / scale));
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
    checked(
      "Binomial",
      data,
      1,
      (value) => isCount(value) && value <= trials,
      `a count up to ${trials}`,
    ),
    (xs) => {
      const quotient = mean(xs) / trials;
      return fitted(Distribution.binomial(trials, quotient), { n: trials, p: quotient }, xs);
    },
  );

/**
 * Newton's method on log-parameters, for a negative log-likelihood per
 * observation given with its gradient and Hessian in the natural parameters.
 */
const logNewton = (
  start: ReadonlyArray<number>,
  transform: (theta: ReadonlyArray<number>) => {
    readonly value: number;
    readonly gradient: ReadonlyArray<number>;
    readonly hessian: ReadonlyArray<ReadonlyArray<number>>;
  },
) =>
  Result.map(
    Optimise.newton(
      (upper, gradient, hessian) => {
        const theta = Array.map(globalThis.Array.from(upper), Math.exp);
        const { gradient: group, hessian: step, value } = transform(theta);
        const length = theta.length;
        Array.forEach(theta, (ti, index) => {
          gradient[index] = ti * (group[index] ?? 0);
          Array.forEach(theta, (tj, column) => {
            const diagonal = index === column ? ti * (group[index] ?? 0) : 0;
            hessian[index * length + column] = ti * tj * (step[index]?.[column] ?? 0) + diagonal;
          });
        });
        return value;
      },
      Array.map(start, Math.log),
      { gradientTolerance: 1e-12, maxIterations: 200 },
    ),
    (newtonMinimum) => Array.map(globalThis.Array.from(newtonMinimum.x), Math.exp),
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
    const meanValue = mean(xs);
    const logMean = Math.log(meanValue);
    const meanLog = mean(Array.map(xs, Math.log));
    const difference = logMean - meanLog;
    if (!(difference > 0)) {
      return Result.fail(new FitError({ family: "Gamma", reason: "every value is the same" }));
    }
    const start =
      (3 - difference + Math.sqrt((difference - 3) ** 2 + 24 * difference)) / (12 * difference);
    return Result.map(
      logNewton([start], ([key = 1]) => ({
        value: -(
          key * Math.log(key) -
          key * logMean -
          Special.logGamma(key) +
          (key - 1) * meanLog -
          key
        ),
        gradient: [-(Math.log(key) - logMean - Special.digamma(key) + meanLog)],
        hessian: [[-(1 / key - Special.trigamma(key))]],
      })),
      ([shape = 1]) =>
        fitted(
          Distribution.gamma(shape, meanValue / shape),
          { shape, scale: meanValue / shape },
          xs,
        ),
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
    const l2 = mean(Array.map(xs, (value) => Math.log1p(-value)));
    return Result.map(
      logNewton(
        [start.parameters["a"] ?? 1, start.parameters["b"] ?? 1],
        ([first = 1, second = 1]) => {
          const both = Special.trigamma(first + second);
          return {
            value: -((first - 1) * l1 + (second - 1) * l2 - Special.logBeta(first, second)),
            gradient: [
              -l1 + Special.digamma(first) - Special.digamma(first + second),
              -l2 + Special.digamma(second) - Special.digamma(first + second),
            ],
            hessian: [
              [Special.trigamma(first) - both, -both],
              [-both, Special.trigamma(second) - both],
            ],
          };
        },
      ),
      ([first = 1, second = 1]) =>
        fitted(Distribution.beta(first, second), { a: first, b: second }, xs),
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
    const ll = Array.reduce(xs, 0, (total, value) => total + build(theta).logDensity(value));
    return Number.isFinite(ll) ? -ll / xs.length : Number.POSITIVE_INFINITY;
  };
  return Result.map(
    Optimise.nelderMead(negative, start, { tolerance: 1e-12, maxIterations: 4000 }),
    (minimum) =>
      fitted(
        build(minimum.x),
        Record.fromEntries(
          globalThis.Array.from(minimum.x, (index, row) => [String(row), index] as const),
        ),
        xs,
      ),
  );
};

const median = (xs: ReadonlyArray<number>) => {
  const sorted = Summary.sortedNaNFirst(xs);
  const count = sorted.length;
  return (
    ((sorted[Math.floor((count - 1) / 2)] ?? 0) + (sorted[Math.ceil((count - 1) / 2)] ?? 0)) / 2
  );
};

/**
 * The largest degrees of freedom a Student-t fit gives: its CDF is then within
 * 1e-8 of the normal's. Far above this the likelihood is flat.
 */
const MAX_DF = 1e8;

const positive = (value: number, largest: number) =>
  Math.min(largest, Math.max(Number.MIN_VALUE, value));

/** A search point's parameters, kept in range where `exp` overflows or reaches 0. */
const studentTAt = ([logDf = 0, location = 0, logScale = 0]: Iterable<number>) => ({
  df: positive(Math.exp(logDf), MAX_DF),
  location,
  scale: positive(Math.exp(logScale), Number.MAX_VALUE),
});

/** A power of two that brings very large or small data near 1; 1 for any other data. */
const unitOf = (xs: ReadonlyArray<number>): number => {
  const exponent = Math.floor(
    Math.log2(Array.reduce(xs, 0, (largest, value) => Math.max(largest, Math.abs(value)))),
  );
  return Math.abs(exponent) > 500 ? 2 ** Math.max(-1022, Math.min(1023, exponent)) : 1;
};

/**
 * Student-t's maximum-likelihood fit of degrees of freedom, location and
 * scale, by Nelder–Mead from the median and the scaled median absolute deviation.
 *
 * Without heavier tails than a normal's, the likelihood keeps rising with the
 * degrees of freedom. The fit is then close to the normal's, with `df` at its
 * limit of 1e8. Fails when every value is the same.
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
  Result.flatMap(checked("StudentT", data, 3, isFinite, "finite"), (xs): Fitting => {
    if (isConstant(xs)) {
      return Result.fail(new FitError({ family: "StudentT", reason: "every value is the same" }));
    }
    const unit = unitOf(xs);
    const scaled = Array.map(xs, (value) => value / unit);
    const center = median(scaled);
    const mad = 1.4826 * median(Array.map(scaled, (value) => Math.abs(value - center)));
    return Result.map(
      maximumLikelihood(
        scaled,
        (theta) => {
          const { df, location, scale } = studentTAt(theta);
          return Distribution.studentT(df, location, scale);
        },
        [Math.log(5), center, Math.log(mad > 0 ? mad : 1)],
      ),
      ({ parameters: found }) => {
        const { df, location, scale } = studentTAt([
          found["0"] ?? 0,
          found["1"] ?? 0,
          found["2"] ?? 0,
        ]);
        const parameters = {
          df,
          location: Math.max(-Number.MAX_VALUE, Math.min(Number.MAX_VALUE, location * unit)),
          scale: positive(scale * unit, Number.MAX_VALUE),
        };
        return fitted(
          Distribution.studentT(df, parameters.location, parameters.scale),
          parameters,
          xs,
        );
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
    const meanValue = mean(xs);
    if (!(centralMoment(xs, meanValue, 2) > meanValue)) {
      return Result.fail(
        new FitError({ family: "NegativeBinomial", reason: "the data are not over-dispersed" }),
      );
    }
    const profile = (logR: number) => {
      const ratio = Math.exp(logR);
      const quotient = ratio / (ratio + meanValue);
      return -Array.reduce(
        xs,
        0,
        (total, value) =>
          total +
          Special.logGamma(value + ratio) -
          Special.logGamma(ratio) +
          ratio * Math.log(quotient) +
          value * Math.log1p(-quotient),
      );
    };
    return Result.map(Optimise.brentMinimum(profile, -15, 15, { tolerance: 1e-12 }), (min) => {
      const ratio = Math.exp(min.x);
      const quotient = ratio / (ratio + meanValue);
      return fitted(Distribution.negativeBinomial(ratio, quotient), { r: ratio, p: quotient }, xs);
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
    const meanValue = mean(xs);
    const centralMomentValue = centralMoment(xs, meanValue, 2);
    return centralMomentValue > 0
      ? Result.succeed(
          fitted(
            Distribution.gamma(
              (meanValue * meanValue) / centralMomentValue,
              centralMomentValue / meanValue,
            ),
            {
              shape: (meanValue * meanValue) / centralMomentValue,
              scale: centralMomentValue / meanValue,
            },
            xs,
          ),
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
    checked("Beta", data, 2, (value) => value > 0 && value < 1, "strictly between 0 and 1"),
    (xs) => {
      const meanValue = mean(xs);
      const centralMomentValue = centralMoment(xs, meanValue, 2);
      const common = (meanValue * (1 - meanValue)) / centralMomentValue - 1;
      if (!(centralMomentValue > 0 && common > 0)) {
        return Result.fail(
          new FitError({ family: "Beta", reason: "the variance is too large for a beta" }),
        );
      }
      const firstProduct = meanValue * common;
      const secondProduct = (1 - meanValue) * common;
      return Result.succeed(
        fitted(
          Distribution.beta(firstProduct, secondProduct),
          { a: firstProduct, b: secondProduct },
          xs,
        ),
      );
    },
  );
