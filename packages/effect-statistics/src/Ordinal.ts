/**
 * Ordinal regression: the proportional-odds model and its probit and
 * complementary log-log relatives, as MASS's `polr` fits them. Ordered
 * categories, such as a five-point approval scale, share coefficients across
 * cut-points: `P(Y ≤ k) = F(ζ_k − xβ)`.
 *
 * @example
 * ```ts
 * import { Result } from "effect"
 * import * as Linalg from "@thomasfosterau/effect-statistics/Linalg"
 * import * as Ordinal from "@thomasfosterau/effect-statistics/Ordinal"
 *
 * // Approval (0 = disapprove, 1 = neutral, 2 = approve) against age in decades.
 * const age = Linalg.fromRows([[2], [3], [3], [4], [5], [5], [6], [7], [7], [8]])
 * const fit = Ordinal.fit(age, [0, 0, 1, 0, 1, 2, 1, 2, 2, 2])
 * Result.getOrThrow(fit).coefficients // older, more approving
 * ```
 *
 * @since 0.3.0
 */
import * as Array from "effect/Array";
import * as Result from "effect/Result";
import * as LinalgKernel from "./internal/linalg.ts";
import * as Optimise from "./internal/optimise.ts";
import * as Kernel from "./internal/ordinal.ts";
import * as Special from "./internal/special.ts";
import * as Linalg from "./Linalg.ts";
import { NotConvergedError } from "./Optimise.ts";

const require = (condition: boolean, reason: string): void => {
  if (!condition) throw new Linalg.DimensionError({ operation: "Ordinal.fit", reason });
};

/**
 * How to fit.
 *
 * @category fitting
 * @since 0.3.0
 */
export interface Options {
  /** The cumulative link: `"logit"` (proportional odds, the default), `"probit"` or `"cloglog"`. */
  readonly link?: "logit" | "probit" | "cloglog";
  /** Frequency weights, one per row. */
  readonly weights?: ArrayLike<number>;
  /** The number of categories. Default one more than the largest in `y`. */
  readonly categories?: number;
  /** The most optimiser iterations. Default 1000. */
  readonly maxIterations?: number;
}

/**
 * A fitted ordinal model.
 *
 * @category fitting
 * @since 0.3.0
 */
export interface Fit {
  /** `β`, one per design column. A positive coefficient moves weight to higher categories. */
  readonly coefficients: Float64Array;
  /** The cut-points `ζ`, increasing: `categories − 1` of them. */
  readonly thresholds: Float64Array;
  /** Of `β`, then of `ζ`, as `polr`'s `vcov` orders them. */
  readonly standardErrors: Float64Array;
  readonly covariance: Linalg.Matrix;
  readonly logLikelihood: number;
  readonly deviance: number;
  readonly aic: number;
  /** Each row's probability of each category (`n × categories`). */
  readonly probabilities: Linalg.Matrix;
  readonly iterations: number;
}

/**
 * Fits a cumulative link model by maximum likelihood, as MASS's `polr`. The
 * design has no intercept column: the thresholds take its place. Categories
 * are integers from 0. Fails with a `NotConvergedError` when the search stops
 * short, or a `SingularMatrixError` when the information is singular (as
 * when a category is empty).
 *
 * @example
 * ```ts
 * import { Result } from "effect"
 * import * as Linalg from "@thomasfosterau/effect-statistics/Linalg"
 * import * as Ordinal from "@thomasfosterau/effect-statistics/Ordinal"
 *
 * const x = Linalg.fromRows([[0], [0], [0], [1], [1], [1]])
 * const fit = Ordinal.fit(x, [0, 1, 1, 1, 2, 2])
 * Result.getOrThrow(fit).thresholds.length // 2
 * ```
 *
 * @category fitting
 * @since 0.3.0
 */
export const fit = (
  design: Linalg.Matrix,
  y: ArrayLike<number>,
  options: Options = {},
): Result.Result<Fit, NotConvergedError | Linalg.SingularMatrixError> => {
  const { rows: n, cols: p } = design;
  require(y.length === n, `y needs ${n} entries, got ${y.length}`);
  require(Array.every(
    globalThis.Array.from(y),
    (v) => Number.isInteger(v) && v >= 0,
  ), "categories must be integers from 0");
  const k = options.categories ?? Math.max(...globalThis.Array.from(y)) + 1;
  require(k >= 2, "needs at least two categories");
  const weights = Float64Array.from({ length: n }, (_, i) => options.weights?.[i] ?? 1);
  require(options.weights === undefined ||
    options.weights.length === n, `weights need ${n} entries`);
  const data: Kernel.Data = {
    x: design.data,
    n,
    p,
    y: Int32Array.from(y),
    k,
    weights,
    link: Kernel.links[options.link ?? "logit"],
  };
  const m = p + k - 1;
  // Optimise over ζ₁ and the logs of the gaps, so the thresholds stay ordered.
  const toTheta = (t: Float64Array) => {
    const theta = Float64Array.from(t);
    Array.forEach(Array.range(p + 1, m - 1), (j) => {
      if (j < m) theta[j] = (theta[j - 1] ?? 0) + Math.exp(t[j] ?? 0);
    });
    return theta;
  };
  const gradient = new Float64Array(m);
  const objective = (t: Float64Array, g: Float64Array): number => {
    const theta = toTheta(t);
    const value = -Kernel.logLikelihood(data, theta, gradient);
    Array.forEach(Array.range(0, m - 1), (j) => {
      const tail = Array.reduce(Array.range(Math.max(j, p), m - 1), 0, (s, a) =>
        a >= j ? s + (gradient[a] ?? 0) : s,
      );
      g[j] = j < p ? -(gradient[j] ?? 0) : j === p ? -tail : -tail * Math.exp(t[j] ?? 0);
    });
    return value;
  };
  const total = Array.reduce(globalThis.Array.from(weights), 0, (s, w) => s + w);
  const cumulative = Array.makeBy(
    k - 1,
    (c) =>
      Array.reduce(Array.range(0, n - 1), 0, (s, i) =>
        (y[i] ?? 0) <= c ? s + (weights[i] ?? 0) : s,
      ) / total,
  );
  const inverse = (q: number) =>
    Special.normalQuantile(Math.min(Math.max(q, 1e-6), 1 - 1e-6)) *
    (options.link === "probit" ? 1 : 1.7);
  const start = new Float64Array(m);
  Array.forEach(cumulative, (q, c) => {
    const z = inverse(q);
    start[p + c] = c === 0 ? z : Math.log(Math.max(z - inverse(cumulative[c - 1] ?? 0), 1e-3));
  });
  const outcome = Optimise.lbfgs(
    objective,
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
        method: "Ordinal.fit",
        reason: outcome.stop,
        iterations: outcome.iterations,
        value: outcome.value,
      }),
    );
  }
  const theta = toTheta(outcome.x);
  // The observed information by central differences of the analytic gradient in (β, ζ).
  const plus = new Float64Array(m);
  const minus = new Float64Array(m);
  const hessian = new Float64Array(m * m);
  Array.forEach(Array.range(0, m - 1), (a) => {
    const h = 1e-5 * Math.max(1, Math.abs(theta[a] ?? 0));
    const up = Float64Array.from(theta);
    const down = Float64Array.from(theta);
    up[a] = (up[a] ?? 0) + h;
    down[a] = (down[a] ?? 0) - h;
    Kernel.logLikelihood(data, up, plus);
    Kernel.logLikelihood(data, down, minus);
    Array.forEach(Array.range(0, m - 1), (b) => {
      hessian[a * m + b] = -((plus[b] ?? 0) - (minus[b] ?? 0)) / (2 * h);
    });
  });
  const symmetric = Float64Array.from(
    hessian,
    (v, at) => (v + (hessian[(at % m) * m + Math.floor(at / m)] ?? 0)) / 2,
  );
  return Result.map(Linalg.inverse(Linalg.make(m, m, symmetric)), (covariance) => {
    const logLikelihood = Kernel.logLikelihood(data, theta, plus);
    const eta = Linalg.multiplyVector(design, theta.subarray(0, p));
    const cdf = (c: number, e: number) =>
      c < 0 ? 0 : c >= k - 1 ? 1 : data.link.cdf((theta[p + c] ?? 0) - e);
    return {
      coefficients: Float64Array.from(theta.subarray(0, p)),
      thresholds: Float64Array.from(theta.subarray(p)),
      standardErrors: Float64Array.from({ length: m }, (_, a) =>
        Math.sqrt(Linalg.get(covariance, a, a)),
      ),
      covariance,
      logLikelihood,
      deviance: -2 * logLikelihood,
      aic: -2 * logLikelihood + 2 * m,
      probabilities: Linalg.make(
        n,
        k,
        Float64Array.from({ length: n * k }, (_, at) => {
          const c = at % k;
          const e = eta[Math.floor(at / k)] ?? 0;
          return cdf(c, e) - cdf(c - 1, e);
        }),
      ),
      iterations: outcome.iterations,
    };
  });
};
