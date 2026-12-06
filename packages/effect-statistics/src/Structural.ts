/**
 * Basic structural time-series models, as R's `StructTS`: a local level, a
 * local linear trend, and the basic structural model (trend plus a dummy
 * seasonal), with their variances fitted by maximum likelihood on the
 * `StateSpace` filter.
 *
 * @example
 * ```ts
 * import { Result } from "effect"
 * import * as Structural from "@thomasfosterau/effect-statistics/Structural"
 *
 * const flow = [1120, 1160, 963, 1210, 1160, 1160, 813, 1230, 1370, 1140, 995, 935, 1110, 994, 1020, 960]
 * const fitted = Result.getOrThrow(Structural.fit(flow, { type: "level" }))
 * Structural.forecast(fitted, 3).mean
 * ```
 *
 * @since 0.3.0
 */
import * as Result from "effect/Result";
import * as Fitting from "./internal/fitting.ts";
import * as Linalg from "./Linalg.ts";
import * as Optimise from "./Optimise.ts";
import * as StateSpace from "./StateSpace.ts";

/**
 * Which model: `"level"` (random walk plus noise), `"trend"` (local linear
 * trend) or `"seasonal"` (the basic structural model, with `period`).
 *
 * @category models
 * @since 0.3.0
 */
export interface Options {
  readonly type: "level" | "trend" | "seasonal";
  /** The season's length, for `"seasonal"`. */
  readonly period?: number;
  /** Stopping rules for the likelihood search. */
  readonly optimiser?: Optimise.GradientOptions;
}

/**
 * The fitted variances; components the model lacks are `0`.
 *
 * @category models
 * @since 0.3.0
 */
export interface Variances {
  readonly level: number;
  readonly slope: number;
  readonly seasonal: number;
  /** The observation noise. */
  readonly epsilon: number;
}

/**
 * A fitted model: its variances, the state-space form they make, and the
 * filter's output.
 *
 * @category models
 * @since 0.3.0
 */
export interface Fit {
  readonly variances: Variances;
  readonly logLikelihood: number;
  readonly model: StateSpace.Model;
  readonly loading: Float64Array;
  readonly filtered: StateSpace.Filtered;
  readonly options: Options;
}

/**
 * Point forecasts and their standard errors, observation noise included.
 *
 * @category models
 * @since 0.3.0
 */
export interface Forecast {
  readonly mean: Float64Array;
  readonly standardError: Float64Array;
}

interface Shape {
  readonly m: number;
  readonly transition: Linalg.Matrix;
  readonly loading: Float64Array;
  /** Which state each fitted variance drives, then `-1` for the observation noise. */
  readonly drives: ReadonlyArray<number>;
}

const shape = (options: Options): Shape => {
  if (options.type === "level")
    return { m: 1, transition: Linalg.identity(1), loading: Float64Array.of(1), drives: [0, -1] };
  if (options.type === "trend")
    return {
      m: 2,
      transition: Linalg.fromRows([
        [1, 1],
        [0, 1],
      ]),
      loading: Float64Array.of(1, 0),
      drives: [0, 1, -1],
    };
  const s = options.period ?? 0;
  if (!(Number.isInteger(s) && s >= 2))
    throw new RangeError("Structural: a seasonal model needs an integer period of at least 2");
  const m = s + 1;
  const t = Float64Array.from({ length: m * m }, (_, e) => {
    const i = Math.floor(e / m);
    const j = e % m;
    if (i === 0) return j <= 1 ? 1 : 0;
    if (i === 1) return j === 1 ? 1 : 0;
    if (i === 2) return j >= 2 ? -1 : 0;
    return j === i - 1 ? 1 : 0;
  });
  return {
    m,
    transition: Linalg.make(m, m, t),
    loading: Float64Array.from({ length: m }, (_, i) => (i === 0 || i === 2 ? 1 : 0)),
    drives: [0, 1, 2, -1],
  };
};

const variances = (s: Shape, v: ArrayLike<number>): Variances => {
  const of = (state: number) => {
    const k = s.drives.indexOf(state);
    return k < 0 ? 0 : (v[k] ?? 0);
  };
  return { level: of(0), slope: of(1), seasonal: of(2), epsilon: of(-1) };
};

/**
 * The state-space form, starting as `StructTS` does: the state's mean is
 * the first observation (zero elsewhere), every entry of its covariance is
 * `10⁶ · var(y) / 100`, and one transition precedes the first observation.
 */
const build = (s: Shape, y: Float64Array, v: ArrayLike<number>) => {
  const present = y.filter(Number.isFinite);
  const centre = present.reduce((a, b) => a + b, 0) / present.length;
  const vx = present.reduce((a, b) => a + (b - centre) ** 2, 0) / (present.length - 1) / 100;
  const first = Number.isFinite(y[0]) ? (y[0] ?? 0) : centre;
  const q = Linalg.diagonal(
    Array.from({ length: s.m }, (_, i) =>
      s.drives.includes(i) ? (v[s.drives.indexOf(i)] ?? 0) : 0,
    ),
  );
  const a0 = Float64Array.from({ length: s.m }, (_, i) => (i === 0 ? first : 0));
  const p0 = Linalg.make(s.m, s.m, new Float64Array(s.m * s.m).fill(1e6 * vx));
  const tp = Linalg.multiply(s.transition, p0);
  const predicted = Linalg.multiply(tp, Linalg.transpose(s.transition));
  const model: StateSpace.Model = {
    transition: s.transition,
    stateCovariance: q,
    initialMean: Linalg.multiplyVector(s.transition, a0),
    initialCovariance: Linalg.make(
      s.m,
      s.m,
      predicted.data.map((x, e) => x + (q.data[e] ?? 0)),
    ),
  };
  const epsilon = variances(s, v).epsilon;
  const observations = Array.from(y, (value, step) => ({
    step,
    value,
    loading: s.loading,
    variance: epsilon,
  }));
  return { model, observations, vx };
};

/**
 * Fits the variances by maximum likelihood (each kept non-negative by
 * fitting its square root), as `StructTS`.
 *
 * @example
 * ```ts
 * import { Result } from "effect"
 * import * as Structural from "@thomasfosterau/effect-statistics/Structural"
 *
 * const y = Array.from({ length: 40 }, (_, t) => 10 + 0.5 * t + Math.sin(t) + (t % 4 === 0 ? 2 : 0))
 * Result.map(Structural.fit(y, { type: "seasonal", period: 4 }), (f) => f.variances)
 * ```
 *
 * @category fitting
 * @since 0.3.0
 */
export const fit = (
  y: ArrayLike<number>,
  options: Options,
): Result.Result<Fit, Optimise.NotConvergedError> => {
  const series = Float64Array.from(y);
  const s = shape(options);
  const n = series.length;
  const { vx } = build(s, series, []);
  const negative = (x: Float64Array) => {
    const { model, observations } = build(
      s,
      series,
      Array.from(x, (r) => r * r * vx),
    );
    const ll = StateSpace.filter(model, n, observations).logLikelihood;
    return Number.isFinite(ll) ? -ll / n : Number.POSITIVE_INFINITY;
  };
  return Result.map(
    Fitting.minimise(negative, new Float64Array(s.drives.length).fill(1), options.optimiser ?? {}),
    (x) => {
      const v = Array.from(x, (r) => r * r * vx);
      const { model, observations } = build(s, series, v);
      const filtered = StateSpace.filter(model, n, observations);
      return {
        variances: variances(s, v),
        logLikelihood: filtered.logLikelihood,
        model,
        loading: s.loading,
        filtered,
        options,
      };
    },
  );
};

/**
 * Forecasts `horizon` steps past the end of the series, as R's
 * `predict.StructTS`.
 *
 * @example
 * ```ts
 * import { Result } from "effect"
 * import * as Structural from "@thomasfosterau/effect-statistics/Structural"
 *
 * const y = [3.1, 3.4, 3.2, 3.9, 4.1, 4.0, 4.6, 4.8, 4.7, 5.3]
 * const fitted = Result.getOrThrow(Structural.fit(y, { type: "trend" }))
 * Structural.forecast(fitted, 3).standardError
 * ```
 *
 * @category forecasting
 * @since 0.3.0
 */
export const forecast = (fitted: Fit, horizon: number): Forecast => {
  const ahead = StateSpace.forecast(fitted.model, fitted.filtered, horizon);
  const m = ahead.dimension;
  const z = fitted.loading;
  const at = (h: number) => {
    const mean = z.reduce((s, zi, i) => s + zi * (ahead.mean[h * m + i] ?? 0), 0);
    const variance = z.reduce(
      (s, zi, i) =>
        s + zi * z.reduce((t, zj, j) => t + (ahead.covariance[h * m * m + i * m + j] ?? 0) * zj, 0),
      0,
    );
    return { mean, se: Math.sqrt(variance + fitted.variances.epsilon) };
  };
  const steps = Array.from({ length: horizon }, (_, h) => at(h));
  return {
    mean: Float64Array.from(steps, (s) => s.mean),
    standardError: Float64Array.from(steps, (s) => s.se),
  };
};
