/**
 * Root finding for scalar functions: bisection, Brent's method and
 * fixed-point iteration, each reporting how it converged. A bracket without
 * a sign change and a search that runs out of iterations are typed failures.
 *
 * @example
 * ```ts
 * import { Result } from "effect"
 * import * as Roots from "@thomasfosterau/effect-statistics/Roots"
 *
 * const root = Roots.brent((x) => x * x - 2, 0, 2)
 * Result.getOrThrow(root).root // 1.4142135623730951
 * ```
 *
 * @since 0.2.0
 */
import * as Result from "effect/Result";
import * as Schema from "effect/Schema";
import * as Search from "./internal/search.ts";
import * as Special from "./internal/special.ts";

/**
 * A root and how it was found.
 *
 * @category models
 * @since 0.2.0
 */
export interface Root {
  /** The root. */
  readonly root: number;
  /** The function's value there. */
  readonly value: number;
  /** How many steps the search took. */
  readonly iterations: number;
}

/**
 * How closely and for how long to search.
 *
 * @category models
 * @since 0.2.0
 */
export interface Options {
  /** The absolute tolerance on the root (relative above 1 for `fixedPoint`). Default `1e-12`. */
  readonly tolerance?: number;
  /** The most steps to take. Default `200`, or `1000` for `fixedPoint`. */
  readonly maxIterations?: number;
}

/**
 * The function has the same sign at both ends of the bracket, so the search
 * cannot start.
 *
 * @example
 * ```ts
 * import { Result } from "effect"
 * import * as Roots from "@thomasfosterau/effect-statistics/Roots"
 *
 * Result.isFailure(Roots.brent((x) => x * x + 1, -1, 1)) // true
 * ```
 *
 * @category errors
 * @since 0.2.0
 */
export class NotBracketedError extends Schema.TaggedError<
  NotBracketedError,
  { readonly brand: unique symbol }
>()("NotBracketedError", {
  /** The bracket's lower end. */
  lower: Schema.Finite,
  /** The bracket's upper end. */
  upper: Schema.Finite,
}) {
  /** Which bracket failed. */
  override get message(): string {
    return `the function does not change sign on [${this.lower}, ${this.upper}]`;
  }
}

/**
 * The search ran out of iterations before meeting its tolerance.
 *
 * @example
 * ```ts
 * import { Result } from "effect"
 * import * as Roots from "@thomasfosterau/effect-statistics/Roots"
 *
 * Result.isFailure(Roots.fixedPoint((x) => 2 * x + 1, 1, { maxIterations: 10 })) // true
 * ```
 *
 * @category errors
 * @since 0.2.0
 */
export class NoConvergenceError extends Schema.TaggedError<
  NoConvergenceError,
  { readonly brand: unique symbol }
>()("NoConvergenceError", {
  /** The method, such as `"brent"`. */
  method: Schema.String,
  /** The steps taken. */
  iterations: Schema.Finite,
  /** The last estimate: not finite when the iteration diverged. */
  // @effect-diagnostics-next-line schemaNumber:off
  last: Schema.Number,
}) {
  /** What stopped and where. */
  override get message(): string {
    return `${this.method} did not converge in ${this.iterations} iterations (last estimate ${this.last})`;
  }
}

const bracketed = (
  f: (x: number) => number,
  lower: number,
  upper: number,
): Result.Result<void, NotBracketedError> => {
  const fl = f(lower);
  const fu = f(upper);
  return fl === 0 || fu === 0 || Math.sign(fl) !== Math.sign(fu)
    ? Result.void
    : Result.fail(new NotBracketedError({ lower, upper }));
};

const report = (
  f: (x: number) => number,
  method: string,
  outcome: Search.Iterated,
): Result.Result<Root, NoConvergenceError> =>
  outcome.converged
    ? Result.succeed({ root: outcome.x, value: f(outcome.x), iterations: outcome.iterations })
    : Result.fail(
        new NoConvergenceError({ method, iterations: outcome.iterations, last: outcome.x }),
      );

const bracketedSearch = (
  method: string,
  f: (x: number) => number,
  lower: number,
  upper: number,
  search: () => Search.Iterated,
): Result.Result<Root, NotBracketedError | NoConvergenceError> =>
  Result.flatMap(bracketed(f, lower, upper), () => report(f, method, search()));

/**
 * A root of `f` in `[lower, upper]` by bisection: slow (one bit per step) but
 * certain once the ends differ in sign.
 *
 * @example
 * ```ts
 * import { Result } from "effect"
 * import * as Roots from "@thomasfosterau/effect-statistics/Roots"
 *
 * Result.getOrThrow(Roots.bisection(Math.cos, 0, 3)).root // π / 2
 * ```
 *
 * @category solvers
 * @since 0.2.0
 */
export const bisection = (
  f: (x: number) => number,
  lower: number,
  upper: number,
  options: Options = {},
): Result.Result<Root, NotBracketedError | NoConvergenceError> =>
  bracketedSearch("bisection", f, lower, upper, () =>
    Search.bisection(f, lower, upper, options.tolerance ?? 1e-12, options.maxIterations ?? 200),
  );

/**
 * A root of `f` in `[lower, upper]` by Brent's method: inverse quadratic
 * interpolation and secant steps, falling back to bisection, so it converges
 * superlinearly on smooth functions and never worse than bisection.
 *
 * @example
 * ```ts
 * import { Result } from "effect"
 * import * as Roots from "@thomasfosterau/effect-statistics/Roots"
 *
 * Result.getOrThrow(Roots.brent((x) => x ** 3 - 2 * x - 5, 2, 3)).root // 2.0945514815423265
 * ```
 *
 * @category solvers
 * @since 0.2.0
 */
export const brent = (
  f: (x: number) => number,
  lower: number,
  upper: number,
  options: Options = {},
): Result.Result<Root, NotBracketedError | NoConvergenceError> =>
  bracketedSearch("brent", f, lower, upper, () => {
    const outcome = Special.brent(
      f,
      lower,
      upper,
      options.tolerance ?? 1e-12,
      options.maxIterations ?? 200,
    );
    return { x: outcome.root, iterations: outcome.iterations, converged: outcome.converged };
  });

/**
 * A fixed point `x = g(x)` by iterating from `start`: converges when `g` is a
 * contraction near the fixed point.
 *
 * @example
 * ```ts
 * import { Result } from "effect"
 * import * as Roots from "@thomasfosterau/effect-statistics/Roots"
 *
 * Result.getOrThrow(Roots.fixedPoint(Math.cos, 1)).root // 0.7390851332…, the Dottie number
 * ```
 *
 * @category solvers
 * @since 0.2.0
 */
export const fixedPoint = (
  g: (x: number) => number,
  start: number,
  options: Options = {},
): Result.Result<Root, NoConvergenceError> =>
  report(
    (x) => g(x) - x,
    "fixedPoint",
    Search.fixedPoint(g, start, options.tolerance ?? 1e-12, options.maxIterations ?? 1000),
  );
