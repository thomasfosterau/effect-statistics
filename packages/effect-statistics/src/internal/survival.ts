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
    Order.mapInput(Order.Number, (i: number) => time[i]!),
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
  for (const i of sorted) {
    const t = time[i]!;
    if (times.at(-1) !== t) {
      times.push(t);
      events.push(0);
      censored.push(0);
    }
    const last = times.length - 1;
    if (event[i]! > 0) events[last] = events[last]! + 1;
    else censored[last] = censored[last]! + 1;
  }
  const atRisk = new Float64Array(times.length);
  let remaining = sorted.length;
  for (let k = 0; k < times.length; k++) {
    atRisk[k] = remaining;
    remaining -= events[k]! + censored[k]!;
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
export const coxStep = (d: CoxData, beta: Float64Array): CoxStep => {
  const { x, p } = d;
  let logLikelihood = 0;
  const score = new Float64Array(p);
  const information = new Float64Array(p * p);
  const s1 = new Float64Array(p);
  const s2 = new Float64Array(p * p);
  const d1 = new Float64Array(p);
  const d2 = new Float64Array(p * p);
  const phi1 = new Float64Array(p);
  for (const stratum of d.strata) {
    let s0 = 0;
    s1.fill(0);
    s2.fill(0);
    let k = 0;
    while (k < stratum.length) {
      const t = d.time[stratum[k]!]!;
      let deaths = 0;
      let d0 = 0;
      d1.fill(0);
      d2.fill(0);
      for (; k < stratum.length && d.time[stratum[k]!] === t; k++) {
        const i = stratum[k]!;
        let eta = 0;
        for (let a = 0; a < p; a++) eta += x[i * p + a]! * beta[a]!;
        const r = Math.exp(eta);
        s0 += r;
        for (let a = 0; a < p; a++) {
          s1[a] = s1[a]! + r * x[i * p + a]!;
          for (let b = 0; b <= a; b++)
            s2[a * p + b] = s2[a * p + b]! + r * x[i * p + a]! * x[i * p + b]!;
        }
        if (d.event[i]! > 0) {
          deaths++;
          d0 += r;
          logLikelihood += eta;
          for (let a = 0; a < p; a++) {
            score[a] = score[a]! + x[i * p + a]!;
            d1[a] = d1[a]! + r * x[i * p + a]!;
            for (let b = 0; b <= a; b++)
              d2[a * p + b] = d2[a * p + b]! + r * x[i * p + a]! * x[i * p + b]!;
          }
        }
      }
      for (let m = 0; m < deaths; m++) {
        const f = d.ties === "efron" ? m / deaths : 0;
        const phi0 = s0 - f * d0;
        logLikelihood -= Math.log(phi0);
        for (let a = 0; a < p; a++) {
          phi1[a] = (s1[a]! - f * d1[a]!) / phi0;
          score[a] = score[a]! - phi1[a]!;
        }
        for (let a = 0; a < p; a++)
          for (let b = 0; b <= a; b++)
            information[a * p + b] =
              information[a * p + b]! +
              (s2[a * p + b]! - f * d2[a * p + b]!) / phi0 -
              phi1[a]! * phi1[b]!;
      }
    }
  }
  for (let a = 0; a < p; a++)
    for (let b = 0; b < a; b++) information[b * p + a] = information[a * p + b]!;
  return { logLikelihood, score, information };
};

/** A cumulative hazard at each distinct time. */
export interface Hazard {
  readonly time: Float64Array;
  readonly hazard: Float64Array;
}

/** The baseline cumulative hazard at each distinct time of one stratum (uncentred), as R's `basehaz`. */
export const baselineHazard = (
  d: CoxData,
  stratum: ReadonlyArray<number>,
  eta: Float64Array,
): Hazard => {
  const times: Array<number> = [];
  const increments: Array<number> = [];
  let s0 = 0;
  let k = 0;
  while (k < stratum.length) {
    const t = d.time[stratum[k]!]!;
    let deaths = 0;
    let d0 = 0;
    for (; k < stratum.length && d.time[stratum[k]!] === t; k++) {
      const r = Math.exp(eta[stratum[k]!]!);
      s0 += r;
      if (d.event[stratum[k]!]! > 0) {
        deaths++;
        d0 += r;
      }
    }
    let h = 0;
    for (let m = 0; m < deaths; m++) h += 1 / (s0 - (d.ties === "efron" ? m / deaths : 0) * d0);
    times.push(t);
    increments.push(h);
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
const errorTerms = (dist: Distribution, z: number) => {
  if (dist === "extreme") {
    const e = Math.exp(z);
    return { logF: z - e, dLogF: 1 - e, logS: -e, dLogS: -e };
  }
  if (dist === "logistic") {
    const s = Special.expit(z);
    const log1pe = Special.log1pExp(z);
    return { logF: z - 2 * log1pe, dLogF: 1 - 2 * s, logS: -log1pe, dLogS: -s };
  }
  const logS = Math.log(0.5 * Special.erfc(z / Math.SQRT2));
  const logPhi = -0.5 * z * z - LOG_SQRT_2PI;
  return { logF: logPhi, dLogF: -z, logS, dLogS: -Math.exp(logPhi - logS) };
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
  d: AftData,
  theta: Float64Array,
  fixedScale: Option.Option<number>,
  gradient: Float64Array,
): number => {
  const { x, n, p } = d;
  const free = Option.isNone(fixedScale);
  const logSigma = Option.match(fixedScale, { onNone: () => theta[p]!, onSome: Math.log });
  const sigma = Math.exp(logSigma);
  gradient.fill(0);
  let total = 0;
  for (let i = 0; i < n; i++) {
    let eta = 0;
    for (let a = 0; a < p; a++) eta += x[i * p + a]! * theta[a]!;
    const z = (d.logTime[i]! - eta) / sigma;
    const terms = errorTerms(d.dist, z);
    const failed = d.event[i]! > 0;
    total += failed ? terms.logF - logSigma - d.logTime[i]! : terms.logS;
    const g = failed ? terms.dLogF : terms.dLogS;
    for (let a = 0; a < p; a++) gradient[a] = gradient[a]! - (g * x[i * p + a]!) / sigma;
    if (free) gradient[p] = gradient[p]! - g * z - (failed ? 1 : 0);
  }
  return total;
};
