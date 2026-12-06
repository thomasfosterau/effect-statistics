/**
 * Time-series basics: differencing, sample autocorrelations as R's `acf`
 * and `pacf`, and simulated AR(1) or random-walk shocks correlated across
 * series through a multivariate normal.
 *
 * @example
 * ```ts
 * import * as TimeSeries from "@thomasfosterau/effect-statistics/TimeSeries"
 *
 * const y = [2.4, 2.4, 2.4, 2.2, 2.1, 1.5, 2.3, 2.3, 2.5, 2.0, 1.9, 1.7, 2.2, 1.8, 3.2, 3.2]
 * TimeSeries.acf(y, 3) // [1, ρ₁, ρ₂, ρ₃]
 * ```
 *
 * @since 0.3.0
 */
import * as Distribution from "./Distribution.ts";
import * as Linalg from "./Linalg.ts";

/**
 * Lagged differences `yₜ − yₜ₋ₗₐ₉`, applied `times` times, as R's `diff`.
 *
 * @example
 * ```ts
 * import * as TimeSeries from "@thomasfosterau/effect-statistics/TimeSeries"
 *
 * TimeSeries.difference([1, 4, 9, 16, 25], { times: 2 }) // [2, 2, 2]
 * ```
 *
 * @category transforms
 * @since 0.3.0
 */
export const difference = (
  y: ArrayLike<number>,
  options: { readonly lag?: number; readonly times?: number } = {},
): Float64Array => {
  const lag = options.lag ?? 1;
  const times = options.times ?? 1;
  if (!(Number.isInteger(lag) && lag >= 1 && Number.isInteger(times) && times >= 0))
    throw new RangeError(
      "TimeSeries.difference: lag must be a positive integer and times non-negative",
    );
  return Array.from({ length: times }).reduce<Float64Array>(
    (x) =>
      Float64Array.from(
        { length: Math.max(0, x.length - lag) },
        (_, t) => (x[t + lag] ?? 0) - (x[t] ?? 0),
      ),
    Float64Array.from(y),
  );
};

/**
 * Sample autocorrelations at lags `0 … maxLag`, with the usual biased
 * autocovariance (divisor `n`), as R's `acf`.
 *
 * @example
 * ```ts
 * import * as TimeSeries from "@thomasfosterau/effect-statistics/TimeSeries"
 *
 * TimeSeries.acf([1, 3, 2, 4, 3, 5], 2)
 * ```
 *
 * @category analysis
 * @since 0.3.0
 */
export const acf = (y: ArrayLike<number>, maxLag: number): Float64Array => {
  const n = y.length;
  const x = Float64Array.from(y);
  const mean = x.reduce((s, v) => s + v, 0) / n;
  const centred = x.map((v) => v - mean);
  const gamma = (lag: number) =>
    centred.subarray(lag).reduce((s, v, t) => s + v * (centred[t] ?? 0), 0) / n;
  const g0 = gamma(0);
  return Float64Array.from({ length: Math.min(maxLag, n - 1) + 1 }, (_, lag) => gamma(lag) / g0);
};

/**
 * Sample partial autocorrelations at lags `1 … maxLag`, by the
 * Durbin–Levinson recursion on `acf`, as R's `pacf`.
 *
 * @example
 * ```ts
 * import * as TimeSeries from "@thomasfosterau/effect-statistics/TimeSeries"
 *
 * TimeSeries.pacf([1, 3, 2, 4, 3, 5, 4, 6], 3)
 * ```
 *
 * @category analysis
 * @since 0.3.0
 */
export const pacf = (y: ArrayLike<number>, maxLag: number): Float64Array => {
  const rho = acf(y, maxLag);
  const lags = rho.length - 1;
  const out = new Float64Array(lags);
  Array.from({ length: lags }).reduce<Float64Array>((phi, _, i) => {
    const k = i + 1;
    const num = (rho[k] ?? 0) - phi.reduce((s, p, j) => s + p * (rho[k - j - 1] ?? 0), 0);
    const den = 1 - phi.reduce((s, p, j) => s + p * (rho[j + 1] ?? 0), 0);
    const a = num / den;
    out[i] = a;
    const next = new Float64Array(k);
    phi.forEach((p, j) => {
      next[j] = p - a * (phi[k - j - 2] ?? 0);
    });
    next[k - 1] = a;
    return next;
  }, new Float64Array(0));
  return out;
};

/**
 * Simulated shocks: `steps` rows of `xₜ = φ ⊙ xₜ₋₁ + εₜ`, with
 * `εₜ ~ N(0, covariance)` and `x₋₁ = initial` (default zero). A
 * `persistence` of `1` makes that series a random walk; `0` makes it white
 * noise. Draws come from `source`.
 *
 * @example
 * ```ts
 * import * as Linalg from "@thomasfosterau/effect-statistics/Linalg"
 * import * as TimeSeries from "@thomasfosterau/effect-statistics/TimeSeries"
 *
 * let seed = 7
 * const source = { nextDouble: () => ((seed = (seed * 16807) % 2147483647) / 2147483647) }
 * // Inflation (AR(1)) and productivity (a random walk), their shocks correlated.
 * const paths = TimeSeries.shocks({
 *   steps: 40,
 *   covariance: Linalg.fromRows([[0.04, 0.01], [0.01, 0.09]]),
 *   persistence: [0.8, 1],
 * }, source)
 * paths.rows // 40
 * ```
 *
 * @category simulation
 * @since 0.3.0
 */
export const shocks = (
  options: {
    readonly steps: number;
    readonly covariance: Linalg.Matrix;
    readonly persistence: ArrayLike<number>;
    readonly initial?: ArrayLike<number>;
  },
  source: Distribution.Source,
): Linalg.Matrix => {
  const k = options.covariance.rows;
  if (
    options.persistence.length !== k ||
    (options.initial !== undefined && options.initial.length !== k)
  )
    throw new RangeError("TimeSeries.shocks: persistence and initial need one entry per series");
  const noise = Distribution.multivariateNormal(new Float64Array(k), options.covariance);
  const out = new Float64Array(options.steps * k);
  const draw = new Float64Array(k);
  Array.from({ length: options.steps }).forEach((_, t) => {
    noise.sampleInto(source, draw);
    draw.forEach((e, i) => {
      const previous = t === 0 ? (options.initial?.[i] ?? 0) : (out[(t - 1) * k + i] ?? 0);
      out[t * k + i] = (options.persistence[i] ?? 0) * previous + e;
    });
  });
  return Linalg.make(options.steps, k, out);
};
