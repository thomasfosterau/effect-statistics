/**
 * Interpolation through points: linear, monotone cubic (PCHIP), natural
 * cubic splines, and cubic smoothing splines, matching NumPy's `interp` and
 * SciPy's `PchipInterpolator`, `CubicSpline(bc_type="natural")` and
 * `make_smoothing_spline`.
 *
 * @example
 * ```ts
 * import * as Interpolate from "@thomasfosterau/effect-statistics/Interpolate"
 *
 * const curve = Interpolate.pchip([0, 1, 2, 3], [0, 0.2, 0.9, 1])
 * curve.at(1.5) // between 0.2 and 0.9, and never overshoots
 * ```
 *
 * @since 0.3.0
 */
import * as Array from "effect/Array";
import * as Schema from "effect/Schema";
import * as Kernel from "./internal/numerics.ts";

/**
 * Thrown for knots that are not strictly increasing, or values that do not
 * match them: a defect in the caller.
 *
 * @example
 * ```ts
 * import * as Interpolate from "@thomasfosterau/effect-statistics/Interpolate"
 *
 * try {
 *   Interpolate.linear([0, 0], [1, 2])
 * } catch (error) {
 *   error instanceof Interpolate.KnotError // true
 * }
 * ```
 *
 * @category errors
 * @since 0.3.0
 */
export class KnotError extends Schema.TaggedError<KnotError, { readonly brand: unique symbol }>()(
  "KnotError",
  { reason: Schema.String },
) {
  override get message(): string {
    return `Interpolate: ${this.reason}`;
  }
}

/**
 * A function through the points, and its first derivative.
 *
 * @category models
 * @since 0.3.0
 */
export interface Interpolant {
  readonly at: (x: number) => number;
  readonly derivative: (x: number) => number;
}

const check = (xs: ArrayLike<number>, ys: ArrayLike<number>, minimum: number): void => {
  if (xs.length !== ys.length) {
    throw new KnotError({ reason: `${xs.length} knots but ${ys.length} values` });
  }
  if (xs.length < minimum) throw new KnotError({ reason: `needs at least ${minimum} knots` });
  const knots = globalThis.Array.from(xs);
  if (!Array.every(Array.drop(knots, 1), (x, i) => x > (knots[i] ?? x))) {
    throw new KnotError({ reason: "knots must be strictly increasing" });
  }
};

/**
 * Piecewise-linear interpolation, constant beyond the ends, as NumPy's
 * `interp`.
 *
 * @example
 * ```ts
 * import * as Interpolate from "@thomasfosterau/effect-statistics/Interpolate"
 *
 * Interpolate.linear([0, 10], [0, 100]).at(2.5) // 25
 * ```
 *
 * @category interpolants
 * @since 0.3.0
 */
export const linear = (xs: ArrayLike<number>, ys: ArrayLike<number>): Interpolant => {
  check(xs, ys, 2);
  const x = Float64Array.from(xs);
  const y = Float64Array.from(ys);
  const n = x.length;
  const slope = (i: number) => ((y[i + 1] ?? 0) - (y[i] ?? 0)) / ((x[i + 1] ?? 0) - (x[i] ?? 0));
  return {
    at: (t) => {
      if (t <= (x[0] ?? 0)) return y[0] ?? 0;
      if (t >= (x[n - 1] ?? 0)) return y[n - 1] ?? 0;
      const i = Kernel.interval(x, t);
      return (y[i] ?? 0) + slope(i) * (t - (x[i] ?? 0));
    },
    derivative: (t) => (t < (x[0] ?? 0) || t > (x[n - 1] ?? 0) ? 0 : slope(Kernel.interval(x, t))),
  };
};

/** The knot interval for `t`: its index, width, and `t`'s offset from its left end. */
const locate = (x: Float64Array, t: number) => {
  const i = Kernel.interval(x, t);
  const left = x[i] ?? 0;
  return { i, h: (x[i + 1] ?? 0) - left, offset: t - left };
};

const hermite = (x: Float64Array, y: Float64Array, d: Float64Array): Interpolant => {
  const piece = (t: number) => {
    const { h, i, offset } = locate(x, t);
    return { i, h, s: offset / h };
  };
  return {
    at: (t) => {
      const { h, i, s } = piece(t);
      const s2 = s * s;
      const s3 = s2 * s;
      return (
        (2 * s3 - 3 * s2 + 1) * (y[i] ?? 0) +
        (s3 - 2 * s2 + s) * h * (d[i] ?? 0) +
        (-2 * s3 + 3 * s2) * (y[i + 1] ?? 0) +
        (s3 - s2) * h * (d[i + 1] ?? 0)
      );
    },
    derivative: (t) => {
      const { h, i, s } = piece(t);
      const s2 = s * s;
      return (
        ((6 * s2 - 6 * s) * (y[i] ?? 0)) / h +
        (3 * s2 - 4 * s + 1) * (d[i] ?? 0) +
        ((-6 * s2 + 6 * s) * (y[i + 1] ?? 0)) / h +
        (3 * s2 - 2 * s) * (d[i + 1] ?? 0)
      );
    },
  };
};

/**
 * The monotone piecewise-cubic Hermite interpolant (PCHIP, Fritsch–Butland
 * slopes), as SciPy's `PchipInterpolator`: it keeps monotone data monotone
 * and never overshoots. It extrapolates with the end pieces.
 *
 * @example
 * ```ts
 * import * as Interpolate from "@thomasfosterau/effect-statistics/Interpolate"
 *
 * Interpolate.pchip([0, 1, 2], [0, 1, 1]).at(1.5) // 1: flat where the data are
 * ```
 *
 * @category interpolants
 * @since 0.3.0
 */
export const pchip = (xs: ArrayLike<number>, ys: ArrayLike<number>): Interpolant => {
  check(xs, ys, 2);
  return hermite(Float64Array.from(xs), Float64Array.from(ys), Kernel.pchipSlopes(xs, ys));
};

const cubic = (x: Float64Array, y: Float64Array, m: Float64Array): Interpolant => {
  const piece = (t: number) => {
    const { h, i, offset } = locate(x, t);
    return { i, h, a: h - offset, b: offset };
  };
  return {
    at: (t) => {
      const { a, b, h, i } = piece(t);
      const mi = m[i] ?? 0;
      const mj = m[i + 1] ?? 0;
      return (
        (mi * a ** 3 + mj * b ** 3) / (6 * h) +
        ((y[i] ?? 0) / h - (mi * h) / 6) * a +
        ((y[i + 1] ?? 0) / h - (mj * h) / 6) * b
      );
    },
    derivative: (t) => {
      const { a, b, h, i } = piece(t);
      const mi = m[i] ?? 0;
      const mj = m[i + 1] ?? 0;
      return (
        (-mi * a * a + mj * b * b) / (2 * h) +
        ((y[i + 1] ?? 0) - (y[i] ?? 0)) / h -
        ((mj - mi) * h) / 6
      );
    },
  };
};

/**
 * The natural cubic spline through the points (zero second derivative at
 * the ends), as SciPy's `CubicSpline(x, y, bc_type="natural")`. It
 * extrapolates with the end pieces.
 *
 * @example
 * ```ts
 * import * as Interpolate from "@thomasfosterau/effect-statistics/Interpolate"
 *
 * Interpolate.naturalCubic([0, 1, 2, 3], [0, 1, 0, 1]).at(1.5) // 0.5
 * ```
 *
 * @category interpolants
 * @since 0.3.0
 */
export const naturalCubic = (xs: ArrayLike<number>, ys: ArrayLike<number>): Interpolant => {
  check(xs, ys, 2);
  return cubic(
    Float64Array.from(xs),
    Float64Array.from(ys),
    Kernel.naturalSecondDerivatives(xs, ys),
  );
};

/**
 * The cubic smoothing spline minimising Σ wᵢ(yᵢ − g(xᵢ))² + λ∫g″², as
 * SciPy's `make_smoothing_spline(x, y, w, lam)`: a natural cubic spline
 * through smoothed values, found in linear time by Reinsch's algorithm.
 * λ = 0 interpolates; λ → ∞ tends to the least-squares line.
 *
 * @example
 * ```ts
 * import * as Interpolate from "@thomasfosterau/effect-statistics/Interpolate"
 *
 * const noisy = [0.1, 1.3, 1.8, 3.2, 3.9, 5.1]
 * Interpolate.smoothingSpline([0, 1, 2, 3, 4, 5], noisy, { lambda: 1 }).at(2.5)
 * ```
 *
 * @category interpolants
 * @since 0.3.0
 */
export const smoothingSpline = (
  xs: ArrayLike<number>,
  ys: ArrayLike<number>,
  options: { readonly lambda: number; readonly weights?: ArrayLike<number> },
): Interpolant => {
  check(xs, ys, 2);
  const weights = options.weights ?? new Float64Array(xs.length).fill(1);
  const values = Kernel.smoothingValues(xs, ys, weights, options.lambda);
  return naturalCubic(xs, values);
};
