/**
 * Quasi-Monte Carlo: low-discrepancy point sets (Sobol, with optional Owen
 * scrambling, and Halton), Latin hypercube samples and discrepancy
 * measures, as SciPy's `stats.qmc`. A sequence is also a keyed stream for
 * `MonteCarlo.run`, so a simulation can swap pseudo-random draws for
 * quasi-random ones.
 *
 * @example
 * ```ts
 * import * as Qmc from "@thomasfosterau/effect-statistics/Qmc"
 *
 * const points = Qmc.sobol(2).points(0, 8) // 8 points in [0, 1)², row-major
 * Qmc.discrepancy(points, 2) // low: they fill the square evenly
 * ```
 *
 * @since 0.3.0
 */
import * as Array from "effect/Array";
import * as Schema from "effect/Schema";
import type { Source } from "./Distribution.ts";
import * as Kernel from "./internal/qmc.ts";

/**
 * A sequence asked for more dimensions than it has, or a stream read past
 * its point's coordinates: a defect in the caller.
 *
 * @example
 * ```ts
 * import * as Qmc from "@thomasfosterau/effect-statistics/Qmc"
 *
 * try {
 *   Qmc.sobol(5000)
 * } catch (error) {
 *   error instanceof Qmc.QmcError // true
 * }
 * ```
 *
 * @category errors
 * @since 0.3.0
 */
export class QmcError extends Schema.TaggedError<QmcError, { readonly brand: unique symbol }>()(
  "QmcError",
  { reason: Schema.String },
) {
  override get message(): string {
    return `Qmc: ${this.reason}`;
  }
}

/**
 * A deterministic sequence of points in the unit cube.
 *
 * @category models
 * @since 0.3.0
 */
export interface Sequence {
  readonly dimension: number;
  /** Points `from … from + count − 1`, row-major. */
  readonly points: (from: number, count: number) => Float64Array;
}

/**
 * The Sobol sequence in up to 1024 dimensions, with Joe and Kuo's direction
 * numbers and 30-bit points, as SciPy's `qmc.Sobol(scramble=False)`. With a
 * `scramble` source, a random linear matrix scramble and digital shift
 * (Owen-type): still a (t, m, s)-net, but unbiased, so independent
 * scramblings give error estimates. Use powers of two points for balance.
 *
 * @example
 * ```ts
 * import * as Qmc from "@thomasfosterau/effect-statistics/Qmc"
 *
 * Qmc.sobol(1).points(0, 4) // [0, 0.5, 0.75, 0.25]
 * ```
 *
 * @category sequences
 * @since 0.3.0
 */
export const sobol = (
  dimension: number,
  options: { readonly scramble?: Source } = {},
): Sequence => {
  if (!(Number.isInteger(dimension) && dimension >= 1 && dimension <= Kernel.SOBOL_DIMENSIONS)) {
    throw new QmcError({ reason: `Sobol needs 1 to ${Kernel.SOBOL_DIMENSIONS} dimensions` });
  }
  const v = Kernel.directions(dimension);
  const shift =
    options.scramble === undefined
      ? new Uint32Array(dimension)
      : Kernel.scramble(v, dimension, options.scramble);
  return {
    dimension,
    points: (from, count) =>
      Kernel.sobolPoints(v, shift, dimension, from, count, new Float64Array(count * dimension)),
  };
};

/**
 * The Halton sequence: the radical inverse of the point's index in the d-th
 * prime base for dimension d, as SciPy's `qmc.Halton(scramble=False)`. Best
 * in a few dimensions; high bases correlate.
 *
 * @example
 * ```ts
 * import * as Qmc from "@thomasfosterau/effect-statistics/Qmc"
 *
 * Qmc.halton(2).points(1, 1) // [0.5, 1/3]
 * ```
 *
 * @category sequences
 * @since 0.3.0
 */
export const halton = (dimension: number): Sequence => {
  const bases = Kernel.primes(dimension);
  return {
    dimension,
    points: (from, count) =>
      Float64Array.from({ length: count * dimension }, (_, k) =>
        Kernel.radicalInverse(from + Math.floor(k / dimension), bases[k % dimension] ?? 2),
      ),
  };
};

/**
 * A Latin hypercube sample of `n` points: each dimension's n equal strata
 * hold one point each, in a random order. Points sit uniformly within their
 * cells, or at the centres with `centered`, as SciPy's `qmc.LatinHypercube`.
 *
 * @example
 * ```ts
 * import * as Random from "@thomasfosterau/effect-ext/Random"
 * import * as Qmc from "@thomasfosterau/effect-statistics/Qmc"
 *
 * Qmc.latinHypercube(10, 3, Random.philox(1))
 * ```
 *
 * @category sequences
 * @since 0.3.0
 */
export const latinHypercube = (
  n: number,
  dimension: number,
  source: Source,
  options: { readonly centered?: boolean } = {},
): Float64Array => {
  const columns = Array.makeBy(dimension, () => {
    const order = Array.makeBy(n, (i) => i);
    Array.forEach(
      Array.makeBy(n - 1, (k) => n - 1 - k),
      (i) => {
        const j = Math.floor(source.nextDouble() * (i + 1));
        const t = order[i] ?? 0;
        order[i] = order[j] ?? 0;
        order[j] = t;
      },
    );
    return order;
  });
  return Float64Array.from({ length: n * dimension }, (_, k) => {
    const cell = columns[k % dimension]?.[Math.floor(k / dimension)] ?? 0;
    return (cell + (options.centered === true ? 0.5 : source.nextDouble())) / n;
  });
};

/**
 * Discrepancy measures, as SciPy's `qmc.discrepancy` (which reports the
 * L2 forms squared).
 *
 * @category models
 * @since 0.3.0
 */
export type Discrepancy = Kernel.Discrepancy;

/**
 * How far `points` (row-major, `dimension` columns) are from uniform: the
 * centred L2 discrepancy by default, or the wrap-around, mixture or L2-star
 * forms. Smaller is more uniform.
 *
 * @example
 * ```ts
 * import * as Qmc from "@thomasfosterau/effect-statistics/Qmc"
 *
 * Qmc.discrepancy(Qmc.sobol(2).points(0, 64), 2, "wrapAround")
 * ```
 *
 * @category measures
 * @since 0.3.0
 */
export const discrepancy = (
  points: Float64Array,
  dimension: number,
  method: Discrepancy = "centered",
): number => Kernel.discrepancy(points, points.length / dimension, dimension, method);

/**
 * A sequence as keyed streams for `MonteCarlo.run`: draw `i`'s source returns
 * point `i`'s coordinates in turn, and throws a `QmcError` if asked for more.
 *
 * @example
 * ```ts
 * import * as MonteCarlo from "@thomasfosterau/effect-statistics/MonteCarlo"
 * import * as Qmc from "@thomasfosterau/effect-statistics/Qmc"
 *
 * // π by quasi-Monte Carlo.
 * MonteCarlo.run({
 *   draws: 1024,
 *   parameters: ["inside"],
 *   stream: Qmc.stream(Qmc.sobol(2)),
 *   step: (source, out) => {
 *     out[0] = Math.hypot(source.nextDouble(), source.nextDouble()) < 1 ? 4 : 0
 *   },
 * })
 * ```
 *
 * @category streams
 * @since 0.3.0
 */
export const stream =
  (sequence: Sequence) =>
  (draw: number): Source => {
    const point = sequence.points(draw, 1);
    const state = { next: 0 };
    return {
      nextDouble: () => {
        if (state.next >= point.length) {
          throw new QmcError({ reason: `point ${draw} has only ${point.length} coordinates` });
        }
        const u = point[state.next] ?? 0;
        state.next += 1;
        return u;
      },
    };
  };
