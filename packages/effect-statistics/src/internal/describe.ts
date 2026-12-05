/** Shape descriptors computed numerically, for families without closed forms. */
import * as Option from "effect/Option";
import * as Search from "./search.ts";

export interface Described {
  readonly discrete: boolean;
  readonly mean: number;
  readonly variance: number;
  readonly logDensity: (x: number) => number;
  readonly quantile: (p: number) => number;
  readonly inverseSurvival: (q: number) => number;
}

export interface Shape {
  readonly skewness: number;
  readonly kurtosis: number;
  readonly entropy: number;
}

const standardise = (variance: number, third: number, fourth: number, entropy: number): Shape =>
  variance > 0
    ? { skewness: third / variance ** 1.5, kurtosis: fourth / (variance * variance) - 3, entropy }
    : { skewness: Number.NaN, kurtosis: Number.NaN, entropy };

/** The central range holding all but about 1e-15 of a discrete distribution's mass. */
const centralRange = (d: Described): readonly [number, number] => [
  d.quantile(1e-16),
  d.inverseSurvival(1e-16),
];

const discreteShape = (d: Described): Shape => {
  const [from, to] = centralRange(d);
  let third = 0;
  let fourth = 0;
  let entropy = 0;
  for (let k = from; k <= to; k++) {
    const logP = d.logDensity(k);
    if (logP === -Infinity) continue;
    const p = Math.exp(logP);
    const x = k - d.mean;
    third += p * x * x * x;
    fourth += p * x * x * x * x;
    entropy -= p * logP;
  }
  return standardise(d.variance, third, fourth, entropy);
};

const continuousShape = (d: Described): Shape => {
  const at = (u: number, v: number) => (u < 0.5 ? d.quantile(u) : d.inverseSurvival(v));
  const power = (k: number) => Search.tanhSinh((u, v) => (at(u, v) - d.mean) ** k);
  const entropy = -Search.tanhSinh((u, v) => {
    const l = d.logDensity(at(u, v));
    return Number.isFinite(l) ? l : 0;
  });
  return standardise(d.variance, power(3), power(4), entropy);
};

/** Skewness, excess kurtosis and entropy (nats), by summing or by tanh–sinh quadrature of the quantile. */
export const shape = (d: Described): Shape => (d.discrete ? discreteShape(d) : continuousShape(d));

const INVERSE_PHI = (Math.sqrt(5) - 1) / 2;

/** The mode of a unimodal distribution: a hill-climb over the integers, or golden-section search. */
// fallow-ignore-next-line complexity -- two textbook searches side by side
export const mode = (d: Described): number => {
  if (d.discrete) {
    const [from, to] = centralRange(d);
    let k = Math.min(to, Math.max(from, Math.round(d.mean)));
    while (k < to && d.logDensity(k + 1) > d.logDensity(k)) k++;
    while (k > from && d.logDensity(k - 1) > d.logDensity(k)) k--;
    return k;
  }
  let a = d.quantile(1e-9);
  let b = d.inverseSurvival(1e-9);
  if (!(Number.isFinite(a) && Number.isFinite(b))) return Number.NaN;
  let c = b - INVERSE_PHI * (b - a);
  let e = a + INVERSE_PHI * (b - a);
  let fc = d.logDensity(c);
  let fe = d.logDensity(e);
  for (let i = 0; i < 200 && b - a > 1e-12 * Math.max(1, Math.abs(a) + Math.abs(b)); i++) {
    if (fc > fe) {
      b = e;
      e = c;
      fe = fc;
      c = b - INVERSE_PHI * (b - a);
      fc = d.logDensity(c);
    } else {
      a = c;
      c = e;
      fc = fe;
      e = a + INVERSE_PHI * (b - a);
      fe = d.logDensity(e);
    }
  }
  return (a + b) / 2;
};

/** A value computed once, on first use. */
export const lazy = <A>(f: () => A): (() => A) => {
  let cached: Option.Option<A> = Option.none();
  return () =>
    Option.getOrElse(cached, () => {
      const value = f();
      cached = Option.some(value);
      return value;
    });
};
