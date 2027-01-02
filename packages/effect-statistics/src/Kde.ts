/**
 * Gaussian kernel density estimates in one and two dimensions, with R's
 * bandwidth selectors: Silverman's and Scott's rules of thumb and
 * Sheather and Jones's plug-in.
 *
 * @since 0.3.0
 */
import * as Array from "effect/Array";
import * as Result from "effect/Result";
import * as Schema from "effect/Schema";
import * as Kernel from "./internal/kde.ts";
import * as Roots from "./Roots.ts";
import * as Summary from "./Summary.ts";

/**
 * The sample is too small or too concentrated to choose a bandwidth.
 *
 * @example
 * ```ts
 * import { Result } from "effect"
 * import * as Kde from "@thomasfosterau/effect-statistics/Kde"
 *
 * Result.isFailure(Kde.sheatherJones([1, 1, 1])) // true
 * ```
 *
 * @category errors
 * @since 0.3.0
 */
export class BandwidthError extends Schema.TaggedError<
  BandwidthError,
  { readonly brand: unique symbol }
>()("BandwidthError", {
  reason: Schema.String,
}) {
  override get message(): string {
    return this.reason;
  }
}

const spread = (design: ArrayLike<number>): number => {
  const sd = Math.sqrt(Summary.variance(Summary.moments(design)));
  const iqr = Summary.interquartileRange(design) / 1.34;
  return Math.min(sd, iqr > 0 ? iqr : sd);
};

/**
 * Silverman's rule of thumb, `0.9 · min(sd, IQR / 1.34) · n^(−1/5)`, as R's
 * `bw.nrd0` (the default of R's `density`). Constant data has no spread, so the
 * first value's absolute size stands in for it, or 1 if that is 0.
 *
 * @example
 * ```ts
 * import * as Kde from "@thomasfosterau/effect-statistics/Kde"
 *
 * Kde.silverman([1.2, 2.3, 1.9, 3.4, 2.8, 2.1])
 * ```
 *
 * @category bandwidths
 * @since 0.3.0
 */
export const silverman = (design: ArrayLike<number>): number => {
  const scale = spread(design);
  // Compared with 0 rather than tested for truth, so that a NaN propagates.
  const width = scale === 0 ? Math.abs(design[0] ?? 0) || 1 : scale;
  return 0.9 * width * design.length ** -0.2;
};

/**
 * Scott's rule of thumb, `1.06 · min(sd, IQR / 1.34) · n^(−1/5)`, as R's
 * `bw.nrd`.
 *
 * @example
 * ```ts
 * import * as Kde from "@thomasfosterau/effect-statistics/Kde"
 *
 * Kde.scott([1.2, 2.3, 1.9, 3.4, 2.8, 2.1])
 * ```
 *
 * @category bandwidths
 * @since 0.3.0
 */
export const scott = (design: ArrayLike<number>): number =>
  1.06 * spread(design) * design.length ** -0.2;

/**
 * Sheather and Jones's bandwidth, as R's `bw.SJ` with its 1000 bins: by
 * default solving the equation (`"ste"`), or the direct plug-in (`"dpi"`).
 * R bins pairs from a sample of 500 or more; this counts every pair, so it
 * agrees with R below that size and costs O(n²).
 *
 * @example
 * ```ts
 * import * as Kde from "@thomasfosterau/effect-statistics/Kde"
 *
 * Kde.sheatherJones([1.2, 2.3, 1.9, 3.4, 2.8, 2.1, 5.0, 4.4, 3.9, 1.1])
 * ```
 *
 * @category bandwidths
 * @since 0.3.0
 */
export const sheatherJones = (
  design: ArrayLike<number>,
  method: "ste" | "dpi" = "ste",
): Result.Result<number, BandwidthError> => {
  const count = design.length;
  const sd = Math.sqrt(Summary.variance(Summary.moments(design)));
  if (count < 2 || !(sd > 0))
    return Result.fail(new BandwidthError({ reason: "needs two distinct values" }));
  const pairs = Kernel.pairCounts(design, 1000);
  const sdh = (h: number) => Kernel.phi(count, pairs, h, 4);
  const tdh = (h: number) => Kernel.phi(count, pairs, h, 6);
  const scale = Math.min(sd, Summary.interquartileRange(design) / 1.349);
  const firstProduct = 1.24 * scale * count ** (-1 / 7);
  const secondProduct = 1.23 * scale * count ** (-1 / 9);
  const c1 = 1 / (2 * Math.sqrt(Math.PI) * count);
  const td = -tdh(secondProduct);
  if (!(Number.isFinite(td) && td > 0)) {
    return Result.fail(new BandwidthError({ reason: "the sample is too sparse" }));
  }
  if (method === "dpi") return Result.succeed((c1 / sdh((2.394 / (count * td)) ** (1 / 7))) ** 0.2);
  const alpha2 = 1.357 * (sdh(firstProduct) / td) ** (1 / 7);
  const equation = (h: number) => (c1 / sdh(alpha2 * h ** (5 / 7))) ** 0.2 - h;
  const hmax = 1.144 * scale * count ** -0.2;
  // Widen the bracket as R does, alternately up and down.
  const [lower, upper] = Array.reduce(
    Array.range(1, 99),
    [0.1 * hmax, hmax] as const,
    ([lo, hi], row): readonly [number, number] =>
      equation(lo) * equation(hi) > 0
        ? row % 2 === 1
          ? [lo, hi * 1.2]
          : [lo / 1.2, hi]
        : [lo, hi],
  );
  return Result.mapError(
    Result.map(Roots.brent(equation, lower, upper, { tolerance: 1e-14 }), (root) => root.root),
    () => new BandwidthError({ reason: "no bandwidth solves the equation" }),
  );
};

/**
 * The Gaussian kernel density estimate of `data` with bandwidth `bandwidth`
 * (default Silverman's), at each of `points`.
 *
 * @example
 * ```ts
 * import * as Kde from "@thomasfosterau/effect-statistics/Kde"
 *
 * Kde.density([1.2, 2.3, 1.9, 3.4, 2.8, 2.1], [1, 2, 3])
 * ```
 *
 * @category estimates
 * @since 0.3.0
 */
export const density = (
  data: ArrayLike<number>,
  points: ArrayLike<number>,
  bandwidth: number = silverman(data),
): Float64Array => Kernel.density1(data, bandwidth, points);

/**
 * The bivariate Gaussian kernel density estimate of `(xs, ys)` at each of
 * `points` (pairs), with the sample covariance times `factor²` as the
 * kernel's covariance, as SciPy's `gaussian_kde`. The default `factor` is
 * Scott's, `n^(−1/6)`.
 *
 * @example
 * ```ts
 * import * as Kde from "@thomasfosterau/effect-statistics/Kde"
 *
 * Kde.density2([0.1, 1.2, -0.4, 0.8], [1.1, 2.0, 0.3, 1.5], [[0, 1], [1, 2]])
 * ```
 *
 * @category estimates
 * @since 0.3.0
 */
export const density2 = (
  xs: ArrayLike<number>,
  ys: ArrayLike<number>,
  points: ReadonlyArray<readonly [number, number]>,
  factor: number = xs.length ** (-1 / 6),
): Float64Array => {
  const f2 = factor * factor;
  const vx = Summary.variance(Summary.moments(xs));
  const vy = Summary.variance(Summary.moments(ys));
  const cxy = Summary.covariance(xs, ys);
  return Kernel.density2(
    xs,
    ys,
    vx * f2,
    cxy * f2,
    vy * f2,
    Float64Array.from(Array.flatten(Array.map(points, ([value, response]) => [value, response]))),
  );
};
