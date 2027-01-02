/**
 * Scores for probabilistic forecasts, lower is better: the Brier and log
 * scores for events, the continuous ranked probability score (CRPS) for a
 * normal forecast or posterior draws, the interval score, and calibration
 * tables.
 *
 * @since 0.2.0
 */
import * as Array from "effect/Array";
import * as Special from "./internal/special.ts";
import * as Summary from "./internal/summary.ts";

const average = (xs: ReadonlyArray<number>): number =>
  Array.reduce(xs, 0, (total, value) => total + value) / xs.length;

const pairs = (probabilities: ArrayLike<number>, outcomes: ArrayLike<number>) =>
  Array.map(
    globalThis.Array.from(probabilities),
    (parameters, index) => [parameters, outcomes[index] ?? Number.NaN] as const,
  );

/**
 * The mean Brier score `(p − y)²` of event probabilities against 0/1 outcomes.
 *
 * @example
 * ```ts
 * import * as Scoring from "@thomasfosterau/effect-statistics/Scoring"
 *
 * Scoring.brier([0.9, 0.2, 0.6], [1, 0, 0]) // (0.01 + 0.04 + 0.36) / 3
 * ```
 *
 * @category events
 * @since 0.2.0
 */
export const brier = (probabilities: ArrayLike<number>, outcomes: ArrayLike<number>): number =>
  average(
    Array.map(
      pairs(probabilities, outcomes),
      ([parameters, response]) => (parameters - response) ** 2,
    ),
  );

/**
 * The mean log score `−log p(y)` of event probabilities against 0/1 outcomes,
 * in nats: infinite when an outcome was given probability zero.
 *
 * @example
 * ```ts
 * import * as Scoring from "@thomasfosterau/effect-statistics/Scoring"
 *
 * Scoring.logScore([0.9, 0.2], [1, 0]) // −(ln 0.9 + ln 0.8) / 2
 * ```
 *
 * @category events
 * @since 0.2.0
 */
export const logScore = (probabilities: ArrayLike<number>, outcomes: ArrayLike<number>): number =>
  average(
    Array.map(
      pairs(probabilities, outcomes),
      ([parameters, response]) => -Math.log(response === 1 ? parameters : 1 - parameters),
    ),
  );

/**
 * The CRPS of a normal forecast `N(mean, sd²)` at the outcome, in closed form
 * (Gneiting and Raftery, 2007).
 *
 * @example
 * ```ts
 * import * as Scoring from "@thomasfosterau/effect-statistics/Scoring"
 *
 * Scoring.crpsNormal(52, 2, 50.5) // in the outcome's units
 * ```
 *
 * @category continuous
 * @since 0.2.0
 */
export const crpsNormal = (mean: number, sd: number, outcome: number): number => {
  const quotient = (outcome - mean) / sd;
  const density = Math.exp(-0.5 * quotient * quotient) / Math.sqrt(2 * Math.PI);
  return (
    sd * (quotient * (2 * Special.normalCdf(quotient) - 1) + 2 * density - 1 / Math.sqrt(Math.PI))
  );
};

/**
 * The CRPS of the empirical distribution of `draws` at the outcome,
 * `E|X − y| − ½ E|X − X′|`, in O(n log n) by sorting.
 *
 * @example
 * ```ts
 * import * as Scoring from "@thomasfosterau/effect-statistics/Scoring"
 *
 * Scoring.crpsDraws([48.2, 51.0, 49.7, 52.3, 50.1], 50.5)
 * ```
 *
 * @category continuous
 * @since 0.2.0
 */
export const crpsDraws = (draws: ArrayLike<number>, outcome: number): number => {
  const sorted = globalThis.Array.from(Summary.sortedNaNFirst(draws));
  const count = sorted.length;
  const spread = Array.reduce(
    sorted,
    0,
    (total, value, index) => total + (2 * index + 1 - count) * value,
  );
  return (
    average(Array.map(sorted, (value) => Math.abs(value - outcome))) - spread / (count * count)
  );
};

/**
 * The interval score of a central `(1 − alpha)` interval: its width, plus
 * `2 / alpha` times how far the outcome falls outside it.
 *
 * @example
 * ```ts
 * import * as Scoring from "@thomasfosterau/effect-statistics/Scoring"
 *
 * Scoring.intervalScore(46, 54, 55, 0.1) // 8 + 20 · 1
 * ```
 *
 * @category continuous
 * @since 0.2.0
 */
export const intervalScore = (
  lower: number,
  upper: number,
  outcome: number,
  alpha: number,
): number =>
  upper - lower + (2 / alpha) * (Math.max(0, lower - outcome) + Math.max(0, outcome - upper));

/**
 * One bin of a calibration table: the forecasts in `[lower, upper)` (the
 * last bin includes 1), their mean, and how often the event happened.
 *
 * @category events
 * @since 0.2.0
 */
export interface CalibrationBin {
  readonly lower: number;
  readonly upper: number;
  readonly count: number;
  readonly meanForecast: number;
  readonly observedRate: number;
}

/**
 * A calibration (reliability) table over `bins` equal-width bins of the
 * forecast probability; empty bins have `NaN` means.
 *
 * @example
 * ```ts
 * import * as Scoring from "@thomasfosterau/effect-statistics/Scoring"
 *
 * Scoring.calibration([0.1, 0.15, 0.8, 0.9], [0, 0, 1, 0], 2)
 * // [{ lower: 0, upper: 0.5, count: 2, … observedRate: 0 }, { lower: 0.5, upper: 1, count: 2, … observedRate: 0.5 }]
 * ```
 *
 * @category events
 * @since 0.2.0
 */
export const calibration = (
  probabilities: ArrayLike<number>,
  outcomes: ArrayLike<number>,
  bins = 10,
): Array<CalibrationBin> => {
  const binOf = (parameters: number) =>
    Math.min(bins - 1, Math.max(0, Math.floor(parameters * bins)));
  const all = pairs(probabilities, outcomes);
  return Array.makeBy(bins, (index) => {
    const inBin = Array.filter(all, ([parameters]) => binOf(parameters) === index);
    return {
      lower: index / bins,
      upper: (index + 1) / bins,
      count: inBin.length,
      meanForecast: average(Array.map(inBin, ([parameters]) => parameters)),
      observedRate: average(Array.map(inBin, ([, response]) => response)),
    };
  });
};
