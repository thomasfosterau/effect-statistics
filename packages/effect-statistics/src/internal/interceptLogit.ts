/**
 * The logistic model with random intercepts as a log density with its
 * gradient, for the methods that follow one. Its coordinates are the
 * coefficients, each factor's `log σ`, then every level's `z`, whose
 * intercept is `σ·z`: scaling by `σ` removes the funnel that `σ` and the
 * intercepts form, which Hamiltonian trajectories and normal approximations
 * both fit badly.
 *
 * @internal
 */

import * as MutableHashMap from "effect/MutableHashMap";
import * as Option from "effect/Option";
import * as Special from "./special.ts";

/** A grouping factor: each row's level (negative for none), and where its levels start. */
interface Factor {
  readonly index: ArrayLike<number>;
  readonly start: number;
  readonly levels: number;
}

export interface Model {
  /** `n × p`, row-major. */
  readonly predictors: Float64Array;
  readonly n: number;
  readonly p: number;
  readonly successes: ArrayLike<number>;
  readonly trials: ArrayLike<number>;
  readonly factors: ReadonlyArray<Factor>;
  /** The coefficients' prior standard deviation. */
  readonly priorSd: number;
  /** The exponential prior's rate on each `σ`. */
  readonly rate: number;
}

/**
 * The same model with rows that share their predictors and levels added into
 * one binomial row: the likelihood is unchanged up to a constant, and a survey
 * usually has far fewer distinct rows than respondents.
 */
export const collapse = (model: Model): Model => {
  const { factors, p: coefficients, predictors } = model;
  const seen = MutableHashMap.empty<string, number>();
  const rows: Array<number> = [];
  const successes: Array<number> = [];
  const trials: Array<number> = [];
  for (let row = 0; row < model.n; row++) {
    const key = [
      ...predictors.subarray(row * coefficients, (row + 1) * coefficients),
      ...factors.map((factor) => factor.index[row]!),
    ].join();
    const known = MutableHashMap.get(seen, key);
    const at = Option.getOrElse(known, () => rows.length);
    if (Option.isNone(known)) {
      MutableHashMap.set(seen, key, at);
      rows.push(row);
      successes.push(0);
      trials.push(0);
    }
    successes[at]! += model.successes[row]!;
    trials[at]! += model.trials[row]!;
  }
  return {
    ...model,
    predictors: Float64Array.from(
      { length: rows.length * coefficients },
      (_, at) =>
        predictors[rows[Math.floor(at / coefficients)]! * coefficients + (at % coefficients)]!,
    ),
    n: rows.length,
    successes: Float64Array.from(successes),
    trials: Float64Array.from(trials),
    factors: factors.map((factor) => ({
      start: factor.start,
      levels: factor.levels,
      index: Int32Array.from(rows, (row) => factor.index[row]!),
    })),
  };
};

/**
 * Adds the priors to a gradient that holds the likelihood's: by each
 * coefficient, and by each level's intercept. Returns their log density.
 */
const addPriors = (
  model: Model,
  position: Float64Array,
  sigma: Float64Array,
  gradient: Float64Array,
): number => {
  const precision = 1 / (model.priorSd * model.priorSd);
  let lp = 0;
  for (let column = 0; column < model.p; column++) {
    const beta = position[column]!;
    lp -= 0.5 * precision * beta * beta;
    gradient[column]! -= precision * beta;
  }
  for (let at = 0; at < model.factors.length; at++) {
    const { levels, start: first } = model.factors[at]!;
    const scale = sigma[at]!;
    let slope = 0;
    for (let level = first; level < first + levels; level++) {
      const standard = position[level]!;
      const score = gradient[level]!;
      slope += standard * score;
      lp -= 0.5 * standard * standard;
      gradient[level] = scale * score - standard;
    }
    // The exponential prior on σ, and the Jacobian of σ = exp(log σ).
    lp += position[model.p + at]! - model.rate * scale;
    gradient[model.p + at] = scale * slope + 1 - model.rate * scale;
  }
  return lp;
};

/** One row's log odds. */
const logOdds = (model: Model, position: Float64Array, sigma: Float64Array, row: number) => {
  const { factors, p: coefficients, predictors } = model;
  let eta = 0;
  for (let column = 0; column < coefficients; column++)
    eta += predictors[row * coefficients + column]! * position[column]!;
  for (let at = 0; at < factors.length; at++) {
    const level = factors[at]!.index[row]!;
    if (level >= 0) eta += sigma[at]! * position[factors[at]!.start + level]!;
  }
  return eta;
};

/** The log density, up to a constant, and its gradient, at every coordinate. */
export const logDensity = (
  model: Model,
): ((position: Float64Array, gradient: Float64Array) => number) => {
  const { factors, n: count, p: coefficients, predictors } = model;
  const sigma = new Float64Array(factors.length);
  return (position, gradient) => {
    gradient.fill(0);
    for (let at = 0; at < factors.length; at++) sigma[at] = Math.exp(position[coefficients + at]!);
    let lp = 0;
    for (let row = 0; row < count; row++) {
      const eta = logOdds(model, position, sigma, row);
      const trials = model.trials[row]!;
      const successes = model.successes[row]!;
      lp += successes * eta - trials * Special.log1pExp(eta);
      const residual = successes - trials * Special.expit(eta);
      for (let column = 0; column < coefficients; column++)
        gradient[column]! += residual * predictors[row * coefficients + column]!;
      for (let at = 0; at < factors.length; at++) {
        const level = factors[at]!.index[row]!;
        if (level >= 0) gradient[factors[at]!.start + level]! += residual;
      }
    }
    return lp + addPriors(model, position, sigma, gradient);
  };
};

/**
 * Where to start: small scales and coefficients just off 0, because 0 is the
 * mode for perfectly balanced data, and L-BFGS has no path to follow from there.
 */
export const start = (model: Model): Float64Array => {
  const last = model.factors[model.factors.length - 1];
  const width = last === undefined ? model.p : last.start + last.levels;
  const position = new Float64Array(width);
  position.fill(0.1 * model.priorSd, 0, model.p);
  position.fill(Math.log(0.5 / model.rate), model.p, model.p + model.factors.length);
  return position;
};

/** Rewrites rows of coordinates in place as coefficients, each `σ`, and the intercepts `σ·z`. */
export const constrain = (model: Model, data: Float64Array, width: number): void => {
  for (let row = 0; row < data.length; row += width) {
    for (let at = 0; at < model.factors.length; at++) {
      const { levels, start: first } = model.factors[at]!;
      const scale = Math.exp(data[row + model.p + at]!);
      data[row + model.p + at] = scale;
      for (let level = first; level < first + levels; level++) data[row + level]! *= scale;
    }
  }
};
