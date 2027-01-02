/**
 * Survival analysis for right-censored times, as R's `survival` package
 * computes it: Kaplan–Meier and Nelson–Aalen estimates (`survfit`), the
 * log-rank and Peto–Peto tests (`survdiff`), Cox proportional hazards
 * (`coxph`), and parametric accelerated failure time models (`survreg`).
 *
 * @example
 * ```ts
 * import * as Survival from "@thomasfosterau/effect-statistics/Survival"
 *
 * // Years in office; 0 marks a term still running.
 * const years = [1.2, 3.4, 0.8, 5.1, 2.2, 4.0, 6.3]
 * const ended = [1, 1, 1, 0, 1, 0, 1]
 * Survival.kaplanMeier(years, ended).survival // the share still in office after each time
 * ```
 *
 * @since 0.3.0
 */
import * as Array from "effect/Array";
import * as Option from "effect/Option";
import * as Result from "effect/Result";
import * as Codes from "./internal/codes.ts";
import * as LinalgKernel from "./internal/linalg.ts";
import * as Optimise from "./internal/optimise.ts";
import * as Special from "./internal/special.ts";
import * as Kernel from "./internal/survival.ts";
import * as Linalg from "./Linalg.ts";
import { NotConvergedError } from "./Optimise.ts";

const require = (condition: boolean, operation: string, reason: string): void => {
  if (!condition) throw new Linalg.DimensionError({ operation: `Survival.${operation}`, reason });
};

const checkTimes = (
  operation: string,
  time: ArrayLike<number>,
  event: ArrayLike<number>,
  count: number,
) => {
  require(time.length === count &&
    event.length === count, operation, `needs ${count} times and event indicators`);
  require(Array.every(
    globalThis.Array.from(time),
    (point) => Number.isFinite(point) && point >= 0,
  ), operation, "times must be finite and non-negative");
};

/**
 * How to form confidence intervals for the survival curve, as `survfit`'s
 * `conf.type`.
 *
 * @category estimators
 * @since 0.3.0
 */
export type ConfidenceType = "log" | "log-log" | "plain";

/**
 * Options for `kaplanMeier`.
 *
 * @category estimators
 * @since 0.3.0
 */
export interface KaplanMeierOptions {
  /** Default 0.95. */
  readonly level?: number;
  /** Default `"log"`, as `survfit`. */
  readonly confidence?: ConfidenceType;
}

/**
 * A survival curve, one entry per distinct time.
 *
 * @category estimators
 * @since 0.3.0
 */
export interface KaplanMeier {
  readonly time: Float64Array;
  readonly atRisk: Float64Array;
  readonly events: Float64Array;
  readonly censored: Float64Array;
  /** The Kaplan–Meier estimate just after each time. */
  readonly survival: Float64Array;
  /** Greenwood's standard error of `−log S`, as `survfit`'s `std.err`. */
  readonly standardError: Float64Array;
  /** `NaN` where the interval is undefined, as R's `NA`. */
  readonly lower: Float64Array;
  readonly upper: Float64Array;
  /** The Nelson–Aalen cumulative hazard. */
  readonly cumulativeHazard: Float64Array;
  readonly cumulativeHazardStandardError: Float64Array;
  /** The median survival time, if the curve falls to one half. */
  readonly median: Option.Option<number>;
}

const interval = (
  type: ConfidenceType,
  scale: number,
  se: number,
  score: number,
): readonly [number, number] => {
  if (!Number.isFinite(se)) return [Number.NaN, Number.NaN];
  if (type === "plain")
    return [Math.max(0, scale - score * se * scale), Math.min(1, scale + score * se * scale)];
  if (type === "log")
    return [scale * Math.exp(-score * se), Math.min(1, scale * Math.exp(score * se))];
  if (scale === 0 || scale === 1) return [Number.NaN, Number.NaN];
  const centre = Math.log(-Math.log(scale));
  const half = (score * se) / Math.log(scale);
  return [Math.exp(-Math.exp(centre - half)), Math.exp(-Math.exp(centre + half))];
};

/** The first time the curve reaches one half, or the midpoint to the next time where it sits at exactly one half. */
const medianOf = (
  time: Float64Array,
  survival: Float64Array,
  events: Float64Array,
): Option.Option<number> =>
  Option.map(
    Array.findFirstIndex(globalThis.Array.from(survival), (scale) => scale <= 0.5 + 1e-12),
    (count) => {
      const timeEntry = time[count] ?? Number.NaN;
      if (Math.abs((survival[count] ?? 0) - 0.5) > 1e-12) return timeEntry;
      return Option.match(
        Array.findFirstIndex(
          globalThis.Array.from(events),
          (exponent, index) => index > count && exponent > 0,
        ),
        {
          onNone: () => timeEntry,
          onSome: (column) => (timeEntry + (time[column] ?? timeEntry)) / 2,
        },
      );
    },
  );

/**
 * The Kaplan–Meier survival curve with Greenwood standard errors and
 * pointwise confidence intervals, and the Nelson–Aalen cumulative hazard,
 * as R's `survfit(Surv(time, event) ~ 1)`. An event is any positive
 * indicator. Throws a `DimensionError` for mismatched lengths or a time
 * that is negative or not finite.
 *
 * @example
 * ```ts
 * import * as Survival from "@thomasfosterau/effect-statistics/Survival"
 *
 * const km = Survival.kaplanMeier([1, 2, 2, 3, 4], [1, 1, 0, 1, 0])
 * km.survival // [0.8, 0.6, 0.3, 0.3]
 * ```
 *
 * @category estimators
 * @since 0.3.0
 */
export const kaplanMeier = (
  time: ArrayLike<number>,
  event: ArrayLike<number>,
  options: KaplanMeierOptions = {},
): KaplanMeier => {
  checkTimes("kaplanMeier", time, event, time.length);
  const table = Kernel.table(
    time,
    event,
    Array.makeBy(time.length, (row) => row),
  );
  const score = Special.normalQuantile(1 - (1 - (options.level ?? 0.95)) / 2);
  const type = options.confidence ?? "log";
  const steps = Array.map(globalThis.Array.from(table.time), (_, index) => {
    const atRiskEntry = table.atRisk[index] ?? 0;
    const dimensions = table.events[index] ?? 0;
    return {
      survival: 1 - dimensions / atRiskEntry,
      greenwood: dimensions / (atRiskEntry * (atRiskEntry - dimensions)),
      hazard: dimensions / atRiskEntry,
      variance: dimensions / (atRiskEntry * atRiskEntry),
    };
  });
  const scan = <A>(
    transform: (s: (typeof steps)[number]) => A,
    combine: (a: A, b: A) => A,
    initial: A,
  ) =>
    Array.drop(
      Array.scan(steps, initial, (acc, step) => combine(acc, transform(step))),
      1,
    );
  const survival = Float64Array.from(
    scan(
      (accumulated) => accumulated.survival,
      (total, second) => total * second,
      1,
    ),
  );
  const standardError = Float64Array.from(
    scan(
      (accumulated) => accumulated.greenwood,
      (total, second) => total + second,
      0,
    ),
    Math.sqrt,
  );
  const bounds = Array.map(globalThis.Array.from(survival), (scale, index) =>
    interval(type, scale, standardError[index] ?? 0, score),
  );
  return {
    ...table,
    survival,
    standardError,
    lower: Float64Array.from(bounds, ([level]) => level),
    upper: Float64Array.from(bounds, ([, uniform]) => uniform),
    cumulativeHazard: Float64Array.from(
      scan(
        (accumulated) => accumulated.hazard,
        (total, second) => total + second,
        0,
      ),
    ),
    cumulativeHazardStandardError: Float64Array.from(
      scan(
        (accumulated) => accumulated.variance,
        (total, second) => total + second,
        0,
      ),
      Math.sqrt,
    ),
    median: medianOf(table.time, survival, table.events),
  };
};

/**
 * A test that groups share one survival curve.
 *
 * @category tests
 * @since 0.3.0
 */
export interface LogRank {
  /** Each group's (weighted) events. */
  readonly observed: Float64Array;
  /** Each group's expected events under the null. */
  readonly expected: Float64Array;
  /** The covariance of `observed − expected`, `g × g`. */
  readonly variance: Linalg.Matrix;
  readonly statistic: number;
  readonly degreesOfFreedom: number;
  readonly pValue: number;
}

/**
 * The log-rank test, or with `rho` the Harrington–Fleming G-rho family
 * weighting each time by the pooled Kaplan–Meier `S(t−)^rho` (`rho = 1` is
 * the Peto–Peto test), as R's `survdiff`. Groups are integers from 0. Fails
 * with a `SingularMatrixError` when the groups' variance is singular, such
 * as a group with no one at risk at any event time.
 *
 * @example
 * ```ts
 * import { Result } from "effect"
 * import * as Survival from "@thomasfosterau/effect-statistics/Survival"
 *
 * const test = Survival.logRank([2, 3, 5, 7, 4, 9, 11, 12], [1, 1, 1, 1, 1, 1, 0, 1], [0, 0, 0, 0, 1, 1, 1, 1])
 * Result.getOrThrow(test).pValue // ≈ 0.051
 * ```
 *
 * @category tests
 * @since 0.3.0
 */
export const logRank = (
  time: ArrayLike<number>,
  event: ArrayLike<number>,
  group: ArrayLike<number>,
  options: { readonly rho?: number } = {},
): Result.Result<LogRank, Linalg.SingularMatrixError> => {
  const count = time.length;
  checkTimes("logRank", time, event, count);
  require(group.length === count, "logRank", `needs ${count} groups`);
  require(Array.every(
    globalThis.Array.from(group),
    (value) => Number.isInteger(value) && value >= 0,
  ), "logRank", "groups must be integers from 0");
  const sum =
    Array.reduce(globalThis.Array.from(group), 0, (most, position) => Math.max(most, position)) + 1;
  require(sum >= 2, "logRank", "needs at least two groups");
  const rho = options.rho ?? 0;
  const sorted = Kernel.byTime(
    time,
    Array.makeBy(count, (row) => row),
  );
  const observed = new Float64Array(sum);
  const expected = new Float64Array(sum);
  const variance = new Float64Array(sum * sum);
  const atRisk = new Float64Array(sum);
  Array.forEach(sorted, (row) => {
    const groupEntry = group[row] ?? 0;
    atRisk[groupEntry] = (atRisk[groupEntry] ?? 0) + 1;
  });
  const pooled = Kernel.table(time, event, sorted);
  const state = { at: 0, survival: 1 };
  Array.forEach(globalThis.Array.from(pooled.time), (_, index) => {
    const total = pooled.atRisk[index] ?? 0;
    const dimensions = pooled.events[index] ?? 0;
    const weight = state.survival ** rho;
    const deaths = new Float64Array(sum);
    const leaving = new Float64Array(sum);
    const start = state.at;
    const stop = count - (pooled.atRisk[index + 1] ?? 0);
    Array.forEach(Array.range(start, stop - 1), (scale) => {
      const sortedEntry = sorted[scale] ?? 0;
      const gi = group[sortedEntry] ?? 0;
      leaving[gi] = (leaving[gi] ?? 0) + 1;
      if ((event[sortedEntry] ?? 0) > 0) deaths[gi] = (deaths[gi] ?? 0) + 1;
    });
    if (dimensions > 0) {
      const spread = total > 1 ? (dimensions * (total - dimensions)) / (total - 1) : 0;
      Array.forEach(Array.range(0, sum - 1), (amount) => {
        const share = (atRisk[amount] ?? 0) / total;
        observed[amount] = (observed[amount] ?? 0) + weight * (deaths[amount] ?? 0);
        expected[amount] = (expected[amount] ?? 0) + weight * dimensions * share;
        Array.forEach(Array.range(0, sum - 1), (bound) => {
          const other = (atRisk[bound] ?? 0) / total;
          variance[amount * sum + bound] =
            (variance[amount * sum + bound] ?? 0) +
            weight * weight * spread * share * ((amount === bound ? 1 : 0) - other);
        });
      });
    }
    Array.forEach(Array.range(0, sum - 1), (amount) => {
      atRisk[amount] = (atRisk[amount] ?? 0) - (leaving[amount] ?? 0);
    });
    state.survival *= 1 - dimensions / total;
    state.at = stop;
  });
  const size = sum - 1;
  const difference = Float64Array.from(
    { length: size },
    (_, index) => (observed[index] ?? 0) - (expected[index] ?? 0),
  );
  const reduced = Linalg.make(
    size,
    size,
    Float64Array.from(
      { length: size * size },
      (_, at) => variance[Math.floor(at / size) * sum + (at % size)] ?? 0,
    ),
  );
  return Result.map(Linalg.solve(reduced, difference), (solution) => {
    const statistic = Array.reduce(
      globalThis.Array.from(solution),
      0,
      (total, value, index) => total + value * (difference[index] ?? 0),
    );
    return {
      observed,
      expected,
      variance: Linalg.make(sum, sum, variance),
      statistic,
      degreesOfFreedom: size,
      pValue: Special.gammaQ(size / 2, statistic / 2),
    };
  });
};

/**
 * Options for `cox`.
 *
 * @category regression
 * @since 0.3.0
 */
export interface CoxOptions {
  /** How to handle tied event times. Default `"efron"`, as `coxph`. */
  readonly ties?: Kernel.Ties;
  /** Each observation's stratum, an integer from 0: strata share coefficients but not baseline hazards. */
  readonly strata?: ArrayLike<number>;
  /** The most Newton steps. Default 50. */
  readonly maxIterations?: number;
}

/**
 * One stratum's baseline cumulative hazard at covariates of zero.
 *
 * @category regression
 * @since 0.3.0
 */
export interface Baseline {
  readonly time: Float64Array;
  readonly cumulativeHazard: Float64Array;
}

/**
 * A fitted Cox model.
 *
 * @category regression
 * @since 0.3.0
 */
export interface Cox {
  readonly coefficients: Float64Array;
  readonly standardErrors: Float64Array;
  readonly covariance: Linalg.Matrix;
  /** The partial log-likelihood at zero and at the fit, as `coxph`'s `loglik`. */
  readonly logLikelihood: readonly [number, number];
  readonly likelihoodRatio: number;
  readonly wald: number;
  /** The score (log-rank) test at zero. */
  readonly score: number;
  /** The likelihood ratio test's p-value on `p` degrees of freedom. */
  readonly pValue: number;
  /** One per stratum, as R's `basehaz(fit, centered = FALSE)`. */
  readonly baseline: ReadonlyArray<Baseline>;
  readonly iterations: number;
}

const quadratic = (
  matrix: Linalg.Matrix,
  vector: Float64Array,
): Result.Result<number, Linalg.SingularMatrixError> =>
  Result.map(Linalg.solve(matrix, vector), (singular) =>
    Array.reduce(
      globalThis.Array.from(singular),
      0,
      (total, value, index) => total + value * (vector[index] ?? 0),
    ),
  );

/**
 * Cox proportional hazards by Newton–Raphson on the partial likelihood,
 * with Efron or Breslow ties and optional strata, as R's `coxph`. The design
 * has no intercept column. Fails with a `NotConvergedError` when Newton
 * stops short (as when a covariate separates the events), or a
 * `SingularMatrixError` when the information is singular.
 *
 * @example
 * ```ts
 * import { Result } from "effect"
 * import * as Linalg from "@thomasfosterau/effect-statistics/Linalg"
 * import * as Survival from "@thomasfosterau/effect-statistics/Survival"
 *
 * const x = Linalg.fromRows([[0], [0], [0], [0], [1], [1], [1], [1]])
 * const fit = Survival.cox(x, [2, 3, 5, 7, 4, 9, 11, 12], [1, 1, 1, 1, 1, 1, 0, 1])
 * Result.getOrThrow(fit).coefficients // ≈ [-1.92]: the second group fails later
 * ```
 *
 * @category regression
 * @since 0.3.0
 */
export const cox = (
  design: Linalg.Matrix,
  time: ArrayLike<number>,
  event: ArrayLike<number>,
  options: CoxOptions = {},
): Result.Result<Cox, NotConvergedError | Linalg.SingularMatrixError> => {
  const { rows, cols } = design;
  checkTimes("cox", time, event, rows);
  const strata = options.strata ?? new Float64Array(rows);
  require(strata.length === rows, "cox", `needs ${rows} strata`);
  require(Codes.within(strata, 0, Infinity), "cox", "strata must be integers from 0");
  const count = Math.max(1, Codes.countOf(strata));
  const means = Float64Array.from(
    { length: cols },
    (_, index) =>
      Array.reduce(
        Array.range(0, rows - 1),
        0,
        (total, row) => total + Linalg.get(design, row, index),
      ) / rows,
  );
  const data: Kernel.CoxData = {
    x: Float64Array.from(design.data, (index, at) => index - (means[at % cols] ?? 0)),
    n: rows,
    p: cols,
    time,
    event,
    strata: Array.makeBy(count, (index) =>
      Array.reverse(
        Kernel.byTime(
          time,
          Array.filter(
            Array.makeBy(rows, (row) => row),
            (row) => strata[row] === index,
          ),
        ),
      ),
    ),
    ties: options.ties ?? "efron",
  };
  const information = (step: Kernel.CoxStep) => Linalg.make(cols, cols, step.information);
  const initial = Kernel.coxStep(data, new Float64Array(cols));
  const newton = (
    beta: Float64Array,
    current: Kernel.CoxStep,
    iteration: number,
  ): Result.Result<
    { beta: Float64Array; step: Kernel.CoxStep; iterations: number },
    NotConvergedError | Linalg.SingularMatrixError
  > =>
    Result.flatMap(Linalg.solve(information(current), current.score), (direction) => {
      const tried = Array.reduce(
        Array.range(0, 30),
        Option.none<{ beta: Float64Array; step: Kernel.CoxStep }>(),
        (found, halvings) =>
          Option.orElse(found, () => {
            const next = Float64Array.from(
              beta,
              (index, first) => index + (direction[first] ?? 0) / 2 ** halvings,
            );
            const step = Kernel.coxStep(data, next);
            return step.logLikelihood >=
              current.logLikelihood - 1e-12 * Math.abs(current.logLikelihood)
              ? Option.some({ beta: next, step })
              : Option.none();
          }),
      );
      return Option.match(tried, {
        onNone: () => Result.succeed({ beta, step: current, iterations: iteration }),
        onSome: (moved) => {
          const change = Math.abs(moved.step.logLikelihood - current.logLikelihood);
          if (change <= 1e-13 * Math.abs(moved.step.logLikelihood) + 1e-15)
            return Result.succeed({ ...moved, iterations: iteration + 1 });
          if (iteration + 1 >= (options.maxIterations ?? 50))
            return Result.fail(
              new NotConvergedError({
                method: "Survival.cox",
                reason: "maxIterations",
                iterations: iteration + 1,
                value: -moved.step.logLikelihood,
              }),
            );
          return newton(moved.beta, moved.step, iteration + 1);
        },
      });
    });
  return Result.flatMap(newton(new Float64Array(cols), initial, 0), ({ beta, step, iterations }) =>
    Result.flatMap(Linalg.inverse(information(step)), (covariance) =>
      Result.flatMap(quadratic(information(initial), initial.score), (score) => {
        const likelihoodRatio = 2 * (step.logLikelihood - initial.logLikelihood);
        const eta = Linalg.multiplyVector(design, beta);
        return Result.map(quadratic(covariance, beta), (wald) => ({
          coefficients: beta,
          standardErrors: Float64Array.from({ length: cols }, (_, index) =>
            Math.sqrt(Linalg.get(covariance, index, index)),
          ),
          covariance,
          logLikelihood: [initial.logLikelihood, step.logLikelihood] as const,
          likelihoodRatio,
          wald,
          score,
          pValue: Special.gammaQ(cols / 2, likelihoodRatio / 2),
          baseline: Array.map(data.strata, (stratum) => {
            const hazard = Kernel.baselineHazard(data, stratum, eta);
            return { time: hazard.time, cumulativeHazard: hazard.hazard };
          }),
          iterations,
        }));
      }),
    ),
  );
};

/**
 * The error distribution of `log T` in an accelerated failure time model,
 * named as `survreg` names the distribution of `T`.
 *
 * @category regression
 * @since 0.3.0
 */
export type ParametricDistribution = "weibull" | "exponential" | "lognormal" | "loglogistic";

/**
 * A fitted accelerated failure time model.
 *
 * @category regression
 * @since 0.3.0
 */
export interface Parametric {
  readonly distribution: ParametricDistribution;
  /** Effects on `log T`. */
  readonly coefficients: Float64Array;
  /** The scale `σ` of `log T` (1 for the exponential). */
  readonly scale: number;
  /** Standard errors of the coefficients, then of `log σ` unless the scale is fixed. */
  readonly standardErrors: Float64Array;
  readonly covariance: Linalg.Matrix;
  /** On the scale of `T`, as `survreg`'s. */
  readonly logLikelihood: number;
  readonly iterations: number;
}

const errors = {
  weibull: "extreme",
  exponential: "extreme",
  lognormal: "gaussian",
  loglogistic: "logistic",
} as const;

/**
 * A parametric survival model, `log T = Xβ + σε`, by maximum likelihood,
 * as R's `survreg`. Put an intercept column in the design. Times must be
 * positive. Fails with a `NotConvergedError` when the search stops short,
 * or a `SingularMatrixError` when the information is singular.
 *
 * @example
 * ```ts
 * import { Result } from "effect"
 * import * as Linalg from "@thomasfosterau/effect-statistics/Linalg"
 * import * as Survival from "@thomasfosterau/effect-statistics/Survival"
 *
 * const x = Linalg.fromRows([[1], [1], [1], [1], [1], [1]])
 * const fit = Survival.parametric(x, [2, 3, 5, 7, 4, 9], [1, 1, 1, 0, 1, 1], { distribution: "weibull" })
 * Result.getOrThrow(fit).scale // the Weibull shape is 1 / scale
 * ```
 *
 * @category regression
 * @since 0.3.0
 */
export const parametric = (
  design: Linalg.Matrix,
  time: ArrayLike<number>,
  event: ArrayLike<number>,
  options: { readonly distribution?: ParametricDistribution; readonly maxIterations?: number } = {},
): Result.Result<Parametric, NotConvergedError | Linalg.SingularMatrixError> => {
  const { rows, cols } = design;
  checkTimes("parametric", time, event, rows);
  require(Array.every(
    globalThis.Array.from(time),
    (point) => point > 0,
  ), "parametric", "times must be positive");
  const distribution = options.distribution ?? "weibull";
  const fixedScale = distribution === "exponential" ? Option.some(1) : Option.none<number>();
  const data: Kernel.AftData = {
    x: design.data,
    n: rows,
    p: cols,
    logTime: Float64Array.from(time, Math.log),
    event,
    dist: errors[distribution],
  };
  const sum = Option.isNone(fixedScale) ? cols + 1 : cols;
  const negative = (theta: Float64Array, gradient: Float64Array): number => {
    const value = -Kernel.aftLogLikelihood(data, theta, fixedScale, gradient);
    Array.forEach(Array.range(0, sum - 1), (amount) => {
      gradient[amount] = -(gradient[amount] ?? 0);
    });
    return value;
  };
  const ols = Linalg.leastSquares(design, data.logTime);
  const start = new Float64Array(sum);
  if (Result.isSuccess(ols)) start.set(ols.success.solution.subarray(0, cols));
  const outcome = Optimise.lbfgs(
    negative,
    start,
    {
      gradientTolerance: 1e-9,
      valueTolerance: 1e-15,
      maxIterations: options.maxIterations ?? 1000,
    },
    10,
  );
  if (!(
    outcome.stop === "converged" ||
    (outcome.stop === "lineSearch" && LinalgKernel.maxAbs(outcome.gradient) < 1e-5)
  )) {
    return Result.fail(
      new NotConvergedError({
        method: "Survival.parametric",
        reason: outcome.stop,
        iterations: outcome.iterations,
        value: outcome.value,
      }),
    );
  }
  const theta = outcome.x;
  // The observed information by central differences of the analytic gradient.
  const hessian = new Float64Array(sum * sum);
  const plus = new Float64Array(sum);
  const minus = new Float64Array(sum);
  Array.forEach(Array.range(0, sum - 1), (amount) => {
    const product = 1e-5 * Math.max(1, Math.abs(theta[amount] ?? 0));
    const up = Float64Array.from(theta);
    const down = Float64Array.from(theta);
    up[amount] = (up[amount] ?? 0) + product;
    down[amount] = (down[amount] ?? 0) - product;
    negative(up, plus);
    negative(down, minus);
    Array.forEach(Array.range(0, sum - 1), (bound) => {
      hessian[amount * sum + bound] = ((plus[bound] ?? 0) - (minus[bound] ?? 0)) / (2 * product);
    });
  });
  const symmetric = Float64Array.from(
    hessian,
    (index, at) => (index + (hessian[(at % sum) * sum + Math.floor(at / sum)] ?? 0)) / 2,
  );
  return Result.map(Linalg.inverse(Linalg.make(sum, sum, symmetric)), (covariance) => ({
    distribution,
    coefficients: Float64Array.from(theta.subarray(0, cols)),
    scale: Option.getOrElse(fixedScale, () => Math.exp(theta[cols] ?? 0)),
    standardErrors: Float64Array.from({ length: sum }, (_, index) =>
      Math.sqrt(Linalg.get(covariance, index, index)),
    ),
    covariance,
    logLikelihood: -outcome.value,
    iterations: outcome.iterations,
  }));
};
