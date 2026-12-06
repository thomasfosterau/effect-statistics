/**
 * Additive-error exponential smoothing recursions (Hyndman et al., 2008):
 * level, optionally damped trend, and additive seasonal states.
 *
 * @internal
 */

export interface Spec {
  readonly trend: boolean;
  readonly damped: boolean;
  readonly period: number;
}

export interface Parameters {
  readonly alpha: number;
  readonly beta: number;
  readonly gamma: number;
  readonly phi: number;
}

/** The states after the last observation: level, trend, and the last `period` seasonals, oldest first. */
export interface States {
  readonly level: number;
  readonly trend: number;
  readonly seasonal: Float64Array;
}

/**
 * Runs the recursions from the initial states, writing each one-step
 * error into `errors`; returns the final states. `seasonal` holds the
 * initial seasonals oldest first, the first used at the first step.
 */
export const filter = (
  spec: Spec,
  p: Parameters,
  initial: States,
  y: ArrayLike<number>,
  errors: Float64Array,
): States => {
  const m = spec.period;
  const ring = Float64Array.from(initial.seasonal);
  let level = initial.level;
  let trend = spec.trend ? initial.trend : 0;
  const phi = spec.damped ? p.phi : 1;
  for (let t = 0; t < y.length; t++) {
    const s = m > 0 ? ring[t % m]! : 0;
    const e = y[t]! - (level + phi * trend + s);
    errors[t] = e;
    level = level + phi * trend + p.alpha * e;
    trend = phi * trend + p.beta * e;
    if (m > 0) ring[t % m] = s + p.gamma * e;
  }
  const seasonal = new Float64Array(m);
  for (let i = 0; i < m; i++) seasonal[i] = ring[(y.length + i) % m]!;
  return { level, trend, seasonal };
};

export interface Ahead {
  readonly mean: Float64Array;
  readonly variance: Float64Array;
}

/** Point forecasts, and their variances in units of σ². */
export const forecast = (spec: Spec, p: Parameters, final: States, horizon: number): Ahead => {
  const m = spec.period;
  const phi = spec.damped ? p.phi : 1;
  const mean = new Float64Array(horizon);
  const variance = new Float64Array(horizon);
  let damping = 0;
  let power = 1;
  let accumulated = 1;
  for (let h = 1; h <= horizon; h++) {
    power *= phi;
    damping += power;
    const s = m > 0 ? final.seasonal[(h - 1) % m]! : 0;
    mean[h - 1] = final.level + (spec.trend ? damping * final.trend : 0) + s;
    variance[h - 1] = accumulated;
    // The weight on an error h steps back: α + β Σφⁱ + γ when h lands on the season.
    const c = p.alpha + (spec.trend ? p.beta * damping : 0) + (m > 0 && h % m === 0 ? p.gamma : 0);
    accumulated += c * c;
  }
  return { mean, variance };
};
