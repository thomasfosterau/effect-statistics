/**
 * Minimisation: Brent's method on an interval, Nelder–Mead without
 * derivatives, L-BFGS with gradients and damped Newton with Hessians. A search
 * that stops short of its tolerance is a typed failure, never a silent best
 * guess. Maximise by minimising the negative.
 *
 * @example
 * ```ts
 * import { Result } from "effect"
 * import * as Optimise from "@thomasfosterau/effect-statistics/Optimise"
 *
 * // Rosenbrock's valley, from the usual start.
 * const rosenbrock: Optimise.Objective = (x, g) => {
 *   const [a = 0, b = 0] = x
 *   g[0] = -2 * (1 - a) - 400 * a * (b - a * a)
 *   g[1] = 200 * (b - a * a)
 *   return (1 - a) ** 2 + 100 * (b - a * a) ** 2
 * }
 * Result.getOrThrow(Optimise.lbfgs(rosenbrock, [-1.2, 1])).x // ≈ [1, 1]
 * ```
 *
 * @since 0.2.0
 */
import * as Result from "effect/Result";
import * as Schema from "effect/Schema";
import * as Kernel from "./internal/optimise.ts";
import * as Linalg from "./Linalg.ts";

/**
 * An objective for the gradient methods: returns `f(x)` and writes `∇f(x)`
 * into `gradient`, so a hot loop allocates nothing.
 *
 * @category models
 * @since 0.2.0
 */
export type Objective = (x: Float64Array, gradient: Float64Array) => number;

/**
 * An objective for Newton's method: also writes the Hessian, row-major, into
 * `hessian`.
 *
 * @category models
 * @since 0.2.0
 */
export type SecondOrderObjective = (
  x: Float64Array,
  gradient: Float64Array,
  hessian: Float64Array,
) => number;

/**
 * A scalar minimum.
 *
 * @category models
 * @since 0.2.0
 */
export interface ScalarMinimum {
  /** Where the minimum is. */
  readonly x: number;
  /** The function's value there. */
  readonly value: number;
  /** How many steps the search took. */
  readonly iterations: number;
}

/**
 * A minimum in several dimensions.
 *
 * @category models
 * @since 0.2.0
 */
export interface Minimum {
  /** Where the minimum is. */
  readonly x: Float64Array;
  /** The objective's value there. */
  readonly value: number;
  /** How many steps the search took. */
  readonly iterations: number;
  /** How many times it evaluated the objective. */
  readonly evaluations: number;
}

/**
 * A minimum found with gradients.
 *
 * @category models
 * @since 0.2.0
 */
export interface GradientMinimum extends Minimum {
  /** The gradient at `x`. */
  readonly gradient: Float64Array;
}

/**
 * A minimum found by Newton's method.
 *
 * @category models
 * @since 0.2.0
 */
export interface NewtonMinimum extends GradientMinimum {
  /** The Hessian at `x`: for a negative log-likelihood, the observed information. */
  readonly hessian: Linalg.Matrix;
}

/**
 * How closely and for how long to search.
 *
 * @category models
 * @since 0.2.0
 */
export interface Options {
  /**
   * For `brentMinimum`, the relative tolerance on `x` (default `1.5e-8`, about
   * the best attainable); for `nelderMead`, on both the simplex's spread and its
   * values (default `1e-8`).
   */
  readonly tolerance?: number;
  /** The most steps to take. Default `500`, or `200 × dimension` for `nelderMead`. */
  readonly maxIterations?: number;
}

/**
 * Stopping rules for the gradient methods.
 *
 * @category models
 * @since 0.2.0
 */
export interface GradientOptions {
  /** Stop when every gradient entry is within this. Default `1e-8`. */
  readonly gradientTolerance?: number;
  /** Stop when a step improves the value by less than this, relative. Default `1e-14`. */
  readonly valueTolerance?: number;
  /** The most steps to take. Default `500`. */
  readonly maxIterations?: number;
}

/**
 * The search stopped before meeting its tolerance: it ran out of iterations,
 * the line search found no acceptable step, or the objective was not finite.
 *
 * @example
 * ```ts
 * import { Result } from "effect"
 * import * as Optimise from "@thomasfosterau/effect-statistics/Optimise"
 *
 * Result.isFailure(Optimise.nelderMead(([x = 0]) => x * x, [5], { maxIterations: 3 })) // true
 * ```
 *
 * @category errors
 * @since 0.2.0
 */
export class NotConvergedError extends Schema.TaggedError<
  NotConvergedError,
  { readonly brand: unique symbol }
>()("NotConvergedError", {
  /** The method, such as `"lbfgs"`. */
  method: Schema.String,
  /** Why it stopped. */
  reason: Schema.Literals(["maxIterations", "lineSearch", "notFinite"]),
  /** The steps taken. */
  iterations: Schema.Finite,
  /** The objective's last value: not finite when it diverged. */
  // @effect-diagnostics-next-line schemaNumber:off
  value: Schema.Number,
}) {
  /** What stopped and why. */
  override get message(): string {
    return `${this.method} stopped (${this.reason}) after ${this.iterations} iterations at value ${this.value}`;
  }
}

const settings = (options: GradientOptions): Kernel.GradientSettings => ({
  gradientTolerance: options.gradientTolerance ?? 1e-8,
  valueTolerance: options.valueTolerance ?? 1e-14,
  maxIterations: options.maxIterations ?? 500,
});

interface Stopped {
  readonly iterations: number;
  readonly value: number;
  readonly stop: Kernel.Stop;
}

const settle = <A extends Stopped, B>(
  method: string,
  outcome: A,
  success: (outcome: A) => B,
): Result.Result<B, NotConvergedError> =>
  outcome.stop === "converged"
    ? Result.succeed(success(outcome))
    : Result.fail(
        new NotConvergedError({
          method,
          reason: outcome.stop,
          iterations: outcome.iterations,
          value: outcome.value,
        }),
      );

/**
 * The minimum of `transform` on `[lower, upper]` by Brent's method: golden-section
 * search sped up by parabolic interpolation. Finds a local minimum; `transform` need
 * not be differentiable.
 *
 * @example
 * ```ts
 * import { Result } from "effect"
 * import * as Optimise from "@thomasfosterau/effect-statistics/Optimise"
 *
 * Result.getOrThrow(Optimise.brentMinimum(Math.cos, 3, 4)).x // ≈ π
 * ```
 *
 * @category scalar
 * @since 0.2.0
 */
export const brentMinimum = (
  transform: (x: number) => number,
  lower: number,
  upper: number,
  options: Options = {},
): Result.Result<ScalarMinimum, NotConvergedError> =>
  settle(
    "brentMinimum",
    Kernel.brentMinimum(
      transform,
      Math.min(lower, upper),
      Math.max(lower, upper),
      options.tolerance ?? 1.4901161193847656e-8,
      options.maxIterations ?? 500,
    ),
    ({ iterations, value, x: amount }) => ({ x: amount, value, iterations }),
  );

/**
 * A minimum of `f` from `start` by the Nelder–Mead simplex method, which
 * needs no derivatives. Suits a handful of parameters and a rough objective;
 * prefer `lbfgs` when a gradient is available.
 *
 * @example
 * ```ts
 * import { Result } from "effect"
 * import * as Optimise from "@thomasfosterau/effect-statistics/Optimise"
 *
 * const m = Optimise.nelderMead(([x = 0, y = 0]) => (x - 1) ** 2 + (y + 2) ** 2, [0, 0])
 * Result.getOrThrow(m).x // ≈ [1, -2]
 * ```
 *
 * @category multivariate
 * @since 0.2.0
 */
export const nelderMead = (
  transform: (x: Float64Array) => number,
  start: ArrayLike<number>,
  options: Options = {},
): Result.Result<Minimum, NotConvergedError> =>
  settle(
    "nelderMead",
    Kernel.nelderMead(
      transform,
      Float64Array.from(start),
      options.tolerance ?? 1e-8,
      options.maxIterations ?? 200 * Math.max(1, start.length),
    ),
    ({ evaluations, iterations, value, x: design }) => ({
      x: design,
      value,
      iterations,
      evaluations,
    }),
  );

/**
 * A minimum by L-BFGS: quasi-Newton steps from the last `memory` gradient
 * differences (default 10), each found by a strong Wolfe line search. The
 * method for smooth objectives with many parameters.
 *
 * @example
 * ```ts
 * import { Result } from "effect"
 * import * as Optimise from "@thomasfosterau/effect-statistics/Optimise"
 *
 * const bowl: Optimise.Objective = (x, g) => {
 *   g[0] = 2 * (x[0] ?? 0)
 *   g[1] = 20 * (x[1] ?? 0)
 *   return (x[0] ?? 0) ** 2 + 10 * (x[1] ?? 0) ** 2
 * }
 * Result.getOrThrow(Optimise.lbfgs(bowl, [3, 4])).value // ≈ 0
 * ```
 *
 * @category multivariate
 * @since 0.2.0
 */
export const lbfgs = (
  objective: Objective,
  start: ArrayLike<number>,
  options: GradientOptions & { readonly memory?: number } = {},
): Result.Result<GradientMinimum, NotConvergedError> =>
  settle(
    "lbfgs",
    Kernel.lbfgs(objective, Float64Array.from(start), settings(options), options.memory ?? 10),
    ({ evaluations, gradient, iterations, value, x: design }) => ({
      x: design,
      value,
      gradient,
      iterations,
      evaluations,
    }),
  );

/**
 * A minimum by Newton's method, shifting the Hessian towards the identity
 * wherever it is not positive definite and backtracking until the step
 * decreases the objective. Quadratic convergence near the minimum, for
 * problems small enough to form the Hessian; the result carries the Hessian,
 * whose inverse is the covariance of a maximum-likelihood estimate.
 *
 * @example
 * ```ts
 * import { Result } from "effect"
 * import * as Optimise from "@thomasfosterau/effect-statistics/Optimise"
 *
 * // The Poisson rate behind counts 2, 3 and 7, on the log scale.
 * const nll: Optimise.SecondOrderObjective = (x, g, h) => {
 *   const rate = Math.exp(x[0] ?? 0)
 *   g[0] = 3 * rate - 12
 *   h[0] = 3 * rate
 *   return 3 * rate - 12 * (x[0] ?? 0)
 * }
 * Math.exp(Result.getOrThrow(Optimise.newton(nll, [0])).x[0] ?? 0) // ≈ 4
 * ```
 *
 * @category multivariate
 * @since 0.2.0
 */
export const newton = (
  objective: SecondOrderObjective,
  start: ArrayLike<number>,
  options: GradientOptions = {},
): Result.Result<NewtonMinimum, NotConvergedError> => {
  const count = start.length;
  const outcome = Kernel.newton(objective, Float64Array.from(start), settings(options));
  return Result.map(
    settle("newton", outcome, (value) => value),
    ({ evaluations, gradient, hessian, iterations, value, x: design }) => ({
      x: design,
      value,
      gradient,
      hessian: Linalg.make(count, count, hessian),
      iterations,
      evaluations,
    }),
  );
};

/**
 * The gradient of `f` at `x` by central differences, with steps scaled to
 * each coordinate. Useful to check a hand-written gradient, or as a stand-in
 * for a cheap objective.
 *
 * @example
 * ```ts
 * import * as Optimise from "@thomasfosterau/effect-statistics/Optimise"
 *
 * Optimise.numericalGradient(([x = 0, y = 0]) => x * x * y, [3, 2]) // ≈ [12, 9]
 * ```
 *
 * @category derivatives
 * @since 0.2.0
 */
export const numericalGradient = (
  transform: (x: Float64Array) => number,
  design: ArrayLike<number>,
): Float64Array => {
  return Kernel.centralDifference(
    transform,
    design,
    6.0554544523933395e-6,
    new Float64Array(design.length),
  );
};

/**
 * The Hessian of `f` at `x` by central differences of `numericalGradient`,
 * symmetrised.
 *
 * @example
 * ```ts
 * import * as Linalg from "@thomasfosterau/effect-statistics/Linalg"
 * import * as Optimise from "@thomasfosterau/effect-statistics/Optimise"
 *
 * Linalg.toRows(Optimise.numericalHessian(([x = 0, y = 0]) => x * x * y, [3, 2])) // ≈ [[4, 6], [6, 0]]
 * ```
 *
 * @category derivatives
 * @since 0.2.0
 */
export const numericalHessian = (
  transform: (x: Float64Array) => number,
  design: ArrayLike<number>,
): Linalg.Matrix => {
  const count = design.length;
  const point = Float64Array.from(design);
  const hessian = new Float64Array(count * count);
  Array.from(point, (xi, innerIndex) => {
    const step = 1.220703125e-4 * Math.max(1, Math.abs(xi));
    point[innerIndex] = xi + step;
    const up = numericalGradient(transform, point);
    point[innerIndex] = xi - step;
    const down = numericalGradient(transform, point);
    point[innerIndex] = xi;
    return Array.from(up, (index, row) => {
      const quotient = (index - (down[row] ?? 0)) / (2 * step) / 2;
      hessian[row * count + innerIndex] = (hessian[row * count + innerIndex] ?? 0) + quotient;
      hessian[innerIndex * count + row] = (hessian[innerIndex * count + row] ?? 0) + quotient;
      return quotient;
    });
  });
  return Linalg.make(count, count, hessian);
};
