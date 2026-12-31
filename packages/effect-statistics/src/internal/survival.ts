/**
 * Survival kernels for right-censored data: risk-set tables, the Cox
 * partial likelihood with Breslow or Efron ties (as R's `coxph`), and the
 * accelerated failure time log-likelihood (as R's `survreg`).
 *
 * @internal
 */

import * as Array from "effect/Array";
import * as Option from "effect/Option";
import * as Order from "effect/Order";
import * as Special from "./special.ts";

/** Each distinct time, ascending, with the counts at risk, failing and censored there. */
export interface Table {
  readonly time: Float64Array;
  readonly atRisk: Float64Array;
  readonly events: Float64Array;
  readonly censored: Float64Array;
}

/** Indices sorted by time ascending. */
export const byTime = (time: ArrayLike<number>, indices: ReadonlyArray<number>): Array<number> =>
  Array.sort(
    indices,
    Order.mapInput(Order.Number, (row: number) => time[row]!),
  );

/** The risk-set table of the observations `indices`. */
export const table = (
  time: ArrayLike<number>,
  event: ArrayLike<number>,
  indices: ReadonlyArray<number>,
): Table => {
  const sorted = byTime(time, indices);
  const times: Array<number> = [];
  const events: Array<number> = [];
  const censored: Array<number> = [];
  for (const row of sorted) {
    const timeEntry = time[row]!;
    if (times.at(-1) !== timeEntry) {
      times.push(timeEntry);
      events.push(0);
      censored.push(0);
    }
    const last = times.length - 1;
    if (event[row]! > 0) events[last] = events[last]! + 1;
    else censored[last] = censored[last]! + 1;
  }
  const atRisk = new Float64Array(times.length);
  let remaining = sorted.length;
  for (let inner = 0; inner < times.length; inner++) {
    atRisk[inner] = remaining;
    remaining -= events[inner]! + censored[inner]!;
  }
  return {
    time: Float64Array.from(times),
    atRisk,
    events: Float64Array.from(events),
    censored: Float64Array.from(censored),
  };
};

export type Ties = "efron" | "breslow";

export interface CoxData {
  /** Row-major `n × p`, centred. */
  readonly x: Float64Array;
  readonly n: number;
  readonly p: number;
  readonly time: ArrayLike<number>;
  readonly event: ArrayLike<number>;
  /** Each stratum's indices, sorted by time descending. */
  readonly strata: ReadonlyArray<ReadonlyArray<number>>;
  readonly ties: Ties;
}

export interface CoxStep {
  readonly logLikelihood: number;
  readonly score: Float64Array;
  /** The observed information, `p × p`. */
  readonly information: Float64Array;
}

/**
 * The partial log-likelihood, its gradient and the observed information at
 * `beta`, accumulating each stratum's risk sets from the latest time back.
 */
// fallow-ignore-next-line complexity -- risk-set sums with tied deaths, as coxph's agfit
export const coxStep = (coxData: CoxData, beta: Float64Array): CoxStep => {
  const { x: design, p: parameters } = coxData;
  let logLikelihood = 0;
  const score = new Float64Array(parameters);
  const information = new Float64Array(parameters * parameters);
  const s1 = new Float64Array(parameters);
  const s2 = new Float64Array(parameters * parameters);
  const d1 = new Float64Array(parameters);
  const d2 = new Float64Array(parameters * parameters);
  const phi1 = new Float64Array(parameters);
  for (const stratum of coxData.strata) {
    let s0 = 0;
    s1.fill(0);
    s2.fill(0);
    let count = 0;
    while (count < stratum.length) {
      const timeEntry = coxData.time[stratum[count]!]!;
      let deaths = 0;
      let d0 = 0;
      d1.fill(0);
      d2.fill(0);
      for (; count < stratum.length && coxData.time[stratum[count]!] === timeEntry; count++) {
        const stratumEntry = stratum[count]!;
        let eta = 0;
        for (let index = 0; index < parameters; index++)
          eta += design[stratumEntry * parameters + index]! * beta[index]!;
        const exponential = Math.exp(eta);
        s0 += exponential;
        for (let index = 0; index < parameters; index++) {
          s1[index] = s1[index]! + exponential * design[stratumEntry * parameters + index]!;
          for (let other = 0; other <= index; other++)
            s2[index * parameters + other] =
              s2[index * parameters + other]! +
              exponential *
                design[stratumEntry * parameters + index]! *
                design[stratumEntry * parameters + other]!;
        }
        if (coxData.event[stratumEntry]! > 0) {
          deaths++;
          d0 += exponential;
          logLikelihood += eta;
          for (let index = 0; index < parameters; index++) {
            score[index] = score[index]! + design[stratumEntry * parameters + index]!;
            d1[index] = d1[index]! + exponential * design[stratumEntry * parameters + index]!;
            for (let other = 0; other <= index; other++)
              d2[index * parameters + other] =
                d2[index * parameters + other]! +
                exponential *
                  design[stratumEntry * parameters + index]! *
                  design[stratumEntry * parameters + other]!;
          }
        }
      }
      for (let index = 0; index < deaths; index++) {
        const quotient = coxData.ties === "efron" ? index / deaths : 0;
        const phi0 = s0 - quotient * d0;
        logLikelihood -= Math.log(phi0);
        for (let amount = 0; amount < parameters; amount++) {
          phi1[amount] = (s1[amount]! - quotient * d1[amount]!) / phi0;
          score[amount] = score[amount]! - phi1[amount]!;
        }
        for (let amount = 0; amount < parameters; amount++)
          for (let other = 0; other <= amount; other++)
            information[amount * parameters + other] =
              information[amount * parameters + other]! +
              (s2[amount * parameters + other]! - quotient * d2[amount * parameters + other]!) /
                phi0 -
              phi1[amount]! * phi1[other]!;
      }
    }
  }
  for (let index = 0; index < parameters; index++)
    for (let other = 0; other < index; other++)
      information[other * parameters + index] = information[index * parameters + other]!;
  return { logLikelihood, score, information };
};

/** A cumulative hazard at each distinct time. */
export interface Hazard {
  readonly time: Float64Array;
  readonly hazard: Float64Array;
}

/** The baseline cumulative hazard at each distinct time of one stratum (uncentred), as R's `basehaz`. */
export const baselineHazard = (
  coxData: CoxData,
  stratum: ReadonlyArray<number>,
  eta: Float64Array,
): Hazard => {
  const times: Array<number> = [];
  const increments: Array<number> = [];
  let s0 = 0;
  let count = 0;
  while (count < stratum.length) {
    const timeEntry = coxData.time[stratum[count]!]!;
    let deaths = 0;
    let d0 = 0;
    for (; count < stratum.length && coxData.time[stratum[count]!] === timeEntry; count++) {
      const exponential = Math.exp(eta[stratum[count]!]!);
      s0 += exponential;
      if (coxData.event[stratum[count]!]! > 0) {
        deaths++;
        d0 += exponential;
      }
    }
    let step = 0;
    for (let index = 0; index < deaths; index++)
      step += 1 / (s0 - (coxData.ties === "efron" ? index / deaths : 0) * d0);
    times.push(timeEntry);
    increments.push(step);
  }
  times.reverse();
  increments.reverse();
  let total = 0;
  return {
    time: Float64Array.from(times),
    hazard: Float64Array.from(increments, (h) => (total += h)),
  };
};

export type Distribution = "extreme" | "logistic" | "gaussian";

const LOG_SQRT_2PI = 0.5 * Math.log(2 * Math.PI);

/** `log f(z)`, `log S(z)` and their derivatives in `z`, for the standardised error. */
const errorTerms = (dist: Distribution, score: number) => {
  if (dist === "extreme") {
    const exponential = Math.exp(score);
    return {
      logF: score - exponential,
      dLogF: 1 - exponential,
      logS: -exponential,
      dLogS: -exponential,
    };
  }
  if (dist === "logistic") {
    const expitValue = Special.expit(score);
    const log1pe = Special.log1pExp(score);
    return {
      logF: score - 2 * log1pe,
      dLogF: 1 - 2 * expitValue,
      logS: -log1pe,
      dLogS: -expitValue,
    };
  }
  const logS = Math.log(0.5 * Special.erfc(score / Math.SQRT2));
  const logPhi = -0.5 * score * score - LOG_SQRT_2PI;
  return { logF: logPhi, dLogF: -score, logS, dLogS: -Math.exp(logPhi - logS) };
};

export interface AftData {
  readonly x: Float64Array;
  readonly n: number;
  readonly p: number;
  readonly logTime: Float64Array;
  readonly event: ArrayLike<number>;
  readonly dist: Distribution;
}

/**
 * The log-likelihood on the time scale and its gradient in `(β, log σ)`,
 * or in `β` alone when `fixedScale` is given.
 */
export const aftLogLikelihood = (
  aftData: AftData,
  theta: Float64Array,
  fixedScale: Option.Option<number>,
  gradient: Float64Array,
): number => {
  const { x: design, n: count, p: parameters } = aftData;
  const free = Option.isNone(fixedScale);
  const logSigma = Option.match(fixedScale, { onNone: () => theta[parameters]!, onSome: Math.log });
  const sigma = Math.exp(logSigma);
  gradient.fill(0);
  let total = 0;
  for (let row = 0; row < count; row++) {
    let eta = 0;
    for (let index = 0; index < parameters; index++)
      eta += design[row * parameters + index]! * theta[index]!;
    const quotient = (aftData.logTime[row]! - eta) / sigma;
    const terms = errorTerms(aftData.dist, quotient);
    const failed = aftData.event[row]! > 0;
    total += failed ? terms.logF - logSigma - aftData.logTime[row]! : terms.logS;
    const dLogF = failed ? terms.dLogF : terms.dLogS;
    for (let index = 0; index < parameters; index++)
      gradient[index] = gradient[index]! - (dLogF * design[row * parameters + index]!) / sigma;
    if (free) gradient[parameters] = gradient[parameters]! - dLogF * quotient - (failed ? 1 : 0);
  }
  return total;
};
