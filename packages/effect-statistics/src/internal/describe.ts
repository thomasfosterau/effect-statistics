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
const centralRange = (described: Described): readonly [number, number] => [
  described.quantile(1e-16),
  described.inverseSurvival(1e-16),
];

const discreteShape = (described: Described): Shape => {
  const [from, to] = centralRange(described);
  let third = 0;
  let fourth = 0;
  let entropy = 0;
  for (let inner = from; inner <= to; inner++) {
    const logP = described.logDensity(inner);
    if (logP === -Infinity) continue;
    const exponential = Math.exp(logP);
    const difference = inner - described.mean;
    third += exponential * difference * difference * difference;
    fourth += exponential * difference * difference * difference * difference;
    entropy -= exponential * logP;
  }
  return standardise(described.variance, third, fourth, entropy);
};

const continuousShape = (described: Described): Shape => {
  const at = (left: number, right: number) =>
    left < 0.5 ? described.quantile(left) : described.inverseSurvival(right);
  const power = (count: number) =>
    Search.tanhSinh((left, right) => (at(left, right) - described.mean) ** count);
  const entropy = -Search.tanhSinh((left, right) => {
    const logDensityValue = described.logDensity(at(left, right));
    return Number.isFinite(logDensityValue) ? logDensityValue : 0;
  });
  return standardise(described.variance, power(3), power(4), entropy);
};

/** Skewness, excess kurtosis and entropy (nats), by summing or by tanh–sinh quadrature of the quantile. */
export const shape = (described: Described): Shape =>
  described.discrete ? discreteShape(described) : continuousShape(described);

const INVERSE_PHI = (Math.sqrt(5) - 1) / 2;

/** The mode of a unimodal distribution: a hill-climb over the integers, or golden-section search. */
// fallow-ignore-next-line complexity -- two textbook searches side by side
export const mode = (described: Described): number => {
  if (described.discrete) {
    const [from, to] = centralRange(described);
    let smallest = Math.min(to, Math.max(from, Math.round(described.mean)));
    while (smallest < to && described.logDensity(smallest + 1) > described.logDensity(smallest))
      smallest++;
    while (smallest > from && described.logDensity(smallest - 1) > described.logDensity(smallest))
      smallest--;
    return smallest;
  }
  let quantileValue = described.quantile(1e-9);
  let inverseSurvivalValue = described.inverseSurvival(1e-9);
  if (!(Number.isFinite(quantileValue) && Number.isFinite(inverseSurvivalValue))) return Number.NaN;
  let difference = inverseSurvivalValue - INVERSE_PHI * (inverseSurvivalValue - quantileValue);
  let sum = quantileValue + INVERSE_PHI * (inverseSurvivalValue - quantileValue);
  let fc = described.logDensity(difference);
  let fe = described.logDensity(sum);
  for (
    let row = 0;
    row < 200 &&
    inverseSurvivalValue - quantileValue >
      1e-12 * Math.max(1, Math.abs(quantileValue) + Math.abs(inverseSurvivalValue));
    row++
  ) {
    if (fc > fe) {
      inverseSurvivalValue = sum;
      sum = difference;
      fe = fc;
      difference = inverseSurvivalValue - INVERSE_PHI * (inverseSurvivalValue - quantileValue);
      fc = described.logDensity(difference);
    } else {
      quantileValue = difference;
      difference = sum;
      fc = fe;
      sum = quantileValue + INVERSE_PHI * (inverseSurvivalValue - quantileValue);
      fe = described.logDensity(sum);
    }
  }
  return (quantileValue + inverseSurvivalValue) / 2;
};

/** A value computed once, on first use. */
export const lazy = <A>(transform: () => A): (() => A) => {
  let cached: Option.Option<A> = Option.none();
  return () =>
    Option.getOrElse(cached, () => {
      const value = transform();
      cached = Option.some(value);
      return value;
    });
};
