/**
 * Numerical integration: adaptive Gauss–Kronrod quadrature over finite or
 * infinite intervals, as SciPy's `quad`, and Gauss–Legendre and
 * Gauss–Hermite rules, as NumPy's `leggauss` and `hermgauss`.
 *
 * @example
 * ```ts
 * import * as Integrate from "@thomasfosterau/effect-statistics/Integrate"
 * import * as Result from "effect/Result"
 *
 * Result.map(Integrate.quad((x) => Math.exp((-x * x) / 2), -Infinity, Infinity), (q) => q.value)
 * // Success(2.5066…) = √(2π)
 * ```
 *
 * @since 0.3.0
 */
import * as Array from "effect/Array";
import * as Result from "effect/Result";
import * as Kernel from "./internal/numerics.ts";
import { NotConvergedError } from "./Optimise.ts";

/**
 * A quadrature's estimate and its estimated absolute error.
 *
 * @category models
 * @since 0.3.0
 */
export interface Quadrature {
  readonly value: number;
  readonly error: number;
  /** The subintervals the adaptive rule used. */
  readonly intervals: number;
}

/**
 * Options for `quad`.
 *
 * @category models
 * @since 0.3.0
 */
export interface QuadOptions {
  /** Default 1.49e-8, as SciPy. */
  readonly absolute?: number;
  /** Default 1.49e-8, as SciPy. */
  readonly relative?: number;
  /** The most subintervals. Default 500. */
  readonly limit?: number;
}

const mapInfinite = (
  f: (x: number) => number,
  a: number,
  b: number,
): readonly [(t: number) => number, number, number] => {
  const lowerInfinite = a === Number.NEGATIVE_INFINITY;
  const upperInfinite = b === Number.POSITIVE_INFINITY;
  if (lowerInfinite && upperInfinite) {
    // x = t / (1 − t²) on (−1, 1).
    return [
      (t) => {
        const s = 1 - t * t;
        return s <= 0 ? 0 : (f(t / s) * (1 + t * t)) / (s * s);
      },
      -1,
      1,
    ];
  }
  // x = a + t / (1 − t) (or b − …) on [0, 1).
  if (upperInfinite || lowerInfinite) {
    const end = upperInfinite ? a : b;
    const direction = upperInfinite ? 1 : -1;
    return [
      (t) => {
        const s = 1 - t;
        return s <= 0 ? 0 : f(end + (direction * t) / s) / (s * s);
      },
      0,
      1,
    ];
  }
  return [f, a, b];
};

/**
 * The integral of `f` from `a` to `b` (either may be infinite) by adaptive
 * 15-point Gauss–Kronrod quadrature, bisecting the worst subinterval until
 * the estimated error is within tolerance. Infinite ranges are mapped onto
 * finite ones. Integrable singularities at the ends are handled by
 * bisection, since the rule never evaluates the end points. Fails with a
 * `NotConvergedError` when it runs out of subintervals.
 *
 * @example
 * ```ts
 * import * as Integrate from "@thomasfosterau/effect-statistics/Integrate"
 *
 * Integrate.quad((x) => Math.sin(x) * Math.log(x), 0, Math.PI) // Success({ value: ≈ 0.6412, … })
 * ```
 *
 * @category adaptive
 * @since 0.3.0
 */
export const quad = (
  f: (x: number) => number,
  a: number,
  b: number,
  options: QuadOptions = {},
): Result.Result<Quadrature, NotConvergedError> => {
  if (a === b) return Result.succeed({ value: 0, error: 0, intervals: 0 });
  if (a > b) return Result.map(quad(f, b, a, options), (q) => ({ ...q, value: -q.value }));
  const [g, lo, hi] = mapInfinite(f, a, b);
  const limit = options.limit ?? 500;
  const run = Kernel.adaptive(
    g,
    lo,
    hi,
    options.absolute ?? 1.49e-8,
    options.relative ?? 1.49e-8,
    limit,
  );
  return run.converged && Number.isFinite(run.value)
    ? Result.succeed({ value: run.value, error: run.error, intervals: run.intervals })
    : Result.fail(
        new NotConvergedError({
          method: "Integrate.quad",
          reason: Number.isFinite(run.value) ? "maxIterations" : "notFinite",
          iterations: run.intervals,
          value: run.value,
        }),
      );
};

/**
 * A quadrature rule: nodes and weights.
 *
 * @category models
 * @since 0.3.0
 */
export interface Rule {
  readonly nodes: Float64Array;
  readonly weights: Float64Array;
}

/**
 * The n-point Gauss–Legendre rule on [−1, 1], exact for polynomials of
 * degree 2n − 1, as NumPy's `leggauss`.
 *
 * @example
 * ```ts
 * import * as Integrate from "@thomasfosterau/effect-statistics/Integrate"
 *
 * Integrate.gaussLegendre(2).nodes // [−1/√3, 1/√3]
 * ```
 *
 * @category rules
 * @since 0.3.0
 */
export const gaussLegendre = (n: number): Rule => {
  const [nodes, weights] = Kernel.legendre(n);
  return { nodes, weights };
};

/**
 * The n-point Gauss–Hermite rule for ∫ f(x) e^(−x²) dx, as NumPy's
 * `hermgauss`.
 *
 * @example
 * ```ts
 * import * as Integrate from "@thomasfosterau/effect-statistics/Integrate"
 *
 * Integrate.gaussHermite(1).weights // [√π]
 * ```
 *
 * @category rules
 * @since 0.3.0
 */
export const gaussHermite = (n: number): Rule => {
  const [nodes, weights] = Kernel.hermite(n);
  return { nodes, weights };
};

/**
 * ∫ f from `a` to `b` with the n-point Gauss–Legendre rule: exact for
 * polynomials of degree below 2n, and fast for smooth integrands.
 *
 * @example
 * ```ts
 * import * as Integrate from "@thomasfosterau/effect-statistics/Integrate"
 *
 * Integrate.legendre((x) => x ** 3, 0, 2, 2) // 4
 * ```
 *
 * @category rules
 * @since 0.3.0
 */
export const legendre = (f: (x: number) => number, a: number, b: number, n = 20): number => {
  const rule = gaussLegendre(n);
  const half = (b - a) / 2;
  const centre = (a + b) / 2;
  return (
    half *
    Array.reduce(
      globalThis.Array.from(rule.nodes),
      0,
      (s, x, i) => s + (rule.weights[i] ?? 0) * f(centre + half * x),
    )
  );
};

/**
 * E[f(X)] for X ~ Normal(`mean`, `sd`) with the n-point Gauss–Hermite rule:
 * the integral a random-effects likelihood or a probit needs.
 *
 * @example
 * ```ts
 * import * as Integrate from "@thomasfosterau/effect-statistics/Integrate"
 *
 * Integrate.normalExpectation((x) => x * x, 1, 2) // 5 = 1² + 2²
 * ```
 *
 * @category rules
 * @since 0.3.0
 */
export const normalExpectation = (f: (x: number) => number, mean = 0, sd = 1, n = 20): number => {
  const rule = gaussHermite(n);
  return (
    Array.reduce(
      globalThis.Array.from(rule.nodes),
      0,
      (s, x, i) => s + (rule.weights[i] ?? 0) * f(mean + Math.SQRT2 * sd * x),
    ) / Math.sqrt(Math.PI)
  );
};
