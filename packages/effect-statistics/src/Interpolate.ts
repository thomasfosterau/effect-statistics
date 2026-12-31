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
  if (!Array.every(Array.drop(knots, 1), (knot, index) => knot > (knots[index] ?? knot))) {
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
  const design = Float64Array.from(xs);
  const responses = Float64Array.from(ys);
  const count = design.length;
  const slope = (row: number) =>
    ((responses[row + 1] ?? 0) - (responses[row] ?? 0)) /
    ((design[row + 1] ?? 0) - (design[row] ?? 0));
  return {
    at: (point) => {
      if (point <= (design[0] ?? 0)) return responses[0] ?? 0;
      if (point >= (design[count - 1] ?? 0)) return responses[count - 1] ?? 0;
      const row = Kernel.interval(design, point);
      return (responses[row] ?? 0) + slope(row) * (point - (design[row] ?? 0));
    },
    derivative: (point) =>
      point < (design[0] ?? 0) || point > (design[count - 1] ?? 0)
        ? 0
        : slope(Kernel.interval(design, point)),
  };
};

/** The knot interval for `t`: its index, width, and `t`'s offset from its left end. */
const locate = (design: Float64Array, point: number) => {
  const row = Kernel.interval(design, point);
  const left = design[row] ?? 0;
  return { i: row, h: (design[row + 1] ?? 0) - left, offset: point - left };
};

const hermite = (
  design: Float64Array,
  responses: Float64Array,
  diagonal: Float64Array,
): Interpolant => {
  const piece = (point: number) => {
    const { h: step, i: row, offset } = locate(design, point);
    return { i: row, h: step, s: offset / step };
  };
  return {
    at: (point) => {
      const { h: step, i: row, s: scale } = piece(point);
      const s2 = scale * scale;
      const s3 = s2 * scale;
      return (
        (2 * s3 - 3 * s2 + 1) * (responses[row] ?? 0) +
        (s3 - 2 * s2 + scale) * step * (diagonal[row] ?? 0) +
        (-2 * s3 + 3 * s2) * (responses[row + 1] ?? 0) +
        (s3 - s2) * step * (diagonal[row + 1] ?? 0)
      );
    },
    derivative: (point) => {
      const { h: step, i: row, s: scale } = piece(point);
      const s2 = scale * scale;
      return (
        ((6 * s2 - 6 * scale) * (responses[row] ?? 0)) / step +
        (3 * s2 - 4 * scale + 1) * (diagonal[row] ?? 0) +
        ((-6 * s2 + 6 * scale) * (responses[row + 1] ?? 0)) / step +
        (3 * s2 - 2 * scale) * (diagonal[row + 1] ?? 0)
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

const cubic = (
  design: Float64Array,
  responses: Float64Array,
  matrix: Float64Array,
): Interpolant => {
  const piece = (point: number) => {
    const { h: step, i: row, offset } = locate(design, point);
    return { i: row, h: step, a: step - offset, b: offset };
  };
  return {
    at: (point) => {
      const { a: first, b: second, h: step, i: row } = piece(point);
      const mi = matrix[row] ?? 0;
      const mj = matrix[row + 1] ?? 0;
      return (
        (mi * first ** 3 + mj * second ** 3) / (6 * step) +
        ((responses[row] ?? 0) / step - (mi * step) / 6) * first +
        ((responses[row + 1] ?? 0) / step - (mj * step) / 6) * second
      );
    },
    derivative: (point) => {
      const { a: first, b: second, h: step, i: row } = piece(point);
      const mi = matrix[row] ?? 0;
      const mj = matrix[row + 1] ?? 0;
      return (
        (-mi * first * first + mj * second * second) / (2 * step) +
        ((responses[row + 1] ?? 0) - (responses[row] ?? 0)) / step -
        ((mj - mi) * step) / 6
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
