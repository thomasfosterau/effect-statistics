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
  parameters: Parameters,
  initial: States,
  responses: ArrayLike<number>,
  errors: Float64Array,
): States => {
  const period = spec.period;
  const ring = Float64Array.from(initial.seasonal);
  let level = initial.level;
  let trend = spec.trend ? initial.trend : 0;
  const phi = spec.damped ? parameters.phi : 1;
  for (let step = 0; step < responses.length; step++) {
    const ringEntry = period > 0 ? ring[step % period]! : 0;
    const difference = responses[step]! - (level + phi * trend + ringEntry);
    errors[step] = difference;
    level = level + phi * trend + parameters.alpha * difference;
    trend = phi * trend + parameters.beta * difference;
    if (period > 0) ring[step % period] = ringEntry + parameters.gamma * difference;
  }
  const seasonal = new Float64Array(period);
  for (let row = 0; row < period; row++) seasonal[row] = ring[(responses.length + row) % period]!;
  return { level, trend, seasonal };
};

export interface Ahead {
  readonly mean: Float64Array;
  readonly variance: Float64Array;
}

/** Point forecasts, and their variances in units of σ². */
export const forecast = (
  spec: Spec,
  parameters: Parameters,
  final: States,
  horizon: number,
): Ahead => {
  const period = spec.period;
  const phi = spec.damped ? parameters.phi : 1;
  const mean = new Float64Array(horizon);
  const variance = new Float64Array(horizon);
  let damping = 0;
  let power = 1;
  let accumulated = 1;
  for (let index = 1; index <= horizon; index++) {
    power *= phi;
    damping += power;
    const seasonalEntry = period > 0 ? final.seasonal[(index - 1) % period]! : 0;
    mean[index - 1] = final.level + (spec.trend ? damping * final.trend : 0) + seasonalEntry;
    variance[index - 1] = accumulated;
    // The weight on an error h steps back: α + β Σφⁱ + γ when h lands on the season.
    const sum =
      parameters.alpha +
      (spec.trend ? parameters.beta * damping : 0) +
      (period > 0 && index % period === 0 ? parameters.gamma : 0);
    accumulated += sum * sum;
  }
  return { mean, variance };
};
