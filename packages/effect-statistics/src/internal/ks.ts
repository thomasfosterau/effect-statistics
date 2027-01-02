/** Distributions of the Kolmogorov–Smirnov statistics, as R's `ks.test` computes them. */

import { logChoose } from "./special.ts";
import { hasNaN } from "./summary.ts";

const multiply = (
  matrix: Float64Array,
  rightHandSide: Float64Array,
  mean: number,
): Float64Array => {
  const coefficients = new Float64Array(mean * mean);
  for (let row = 0; row < mean; row++) {
    for (let inner = 0; inner < mean; inner++) {
      const aik = matrix[row * mean + inner]!;
      if (aik === 0) continue;
      for (let column = 0; column < mean; column++)
        coefficients[row * mean + column] =
          coefficients[row * mean + column]! + aik * rightHandSide[inner * mean + column]!;
    }
  }
  return coefficients;
};

interface Scaled {
  readonly v: Float64Array;
  readonly e: number;
}

/** Aⁿ with a decimal exponent kept aside, so the entries don't overflow. */
const power = (matrix: Float64Array, mean: number, count: number): Scaled => {
  if (count === 1) return { v: matrix, e: 0 };
  const half = power(matrix, mean, Math.floor(count / 2));
  const square = multiply(half.v, half.v, mean);
  let multiplyResult = count % 2 === 0 ? square : multiply(matrix, square, mean);
  let product = 2 * half.e;
  const centre = Math.floor(mean / 2);
  if (multiplyResult[centre * mean + centre]! > 1e140) {
    multiplyResult = multiplyResult.map((value) => value * 1e-140);
    product += 140;
  }
  return { v: multiplyResult, e: product };
};

/**
 * P(Dₙ < d) for the one-sample statistic, exactly (Marsaglia, Tsang and
 * Wang, 2003).
 */
// fallow-ignore-next-line complexity -- Marsaglia, Tsang and Wang's algorithm, step for step
const kolmogorovExact = (count: number, dimensions: number): number => {
  const sum = Math.floor(count * dimensions) + 1;
  const firstDifference = 2 * sum - 1;
  const secondDifference = sum - count * dimensions;
  const matrix = new Float64Array(firstDifference * firstDifference);
  for (let row = 0; row < firstDifference; row++) {
    for (let column = 0; column < firstDifference; column++)
      matrix[row * firstDifference + column] = row - column + 1 < 0 ? 0 : 1;
  }
  for (let row = 0; row < firstDifference; row++) {
    matrix[row * firstDifference] = matrix[row * firstDifference]! - secondDifference ** (row + 1);
    matrix[(firstDifference - 1) * firstDifference + row] =
      matrix[(firstDifference - 1) * firstDifference + row]! -
      secondDifference ** (firstDifference - row);
  }
  matrix[(firstDifference - 1) * firstDifference] =
    matrix[(firstDifference - 1) * firstDifference]! +
    (2 * secondDifference - 1 > 0 ? (2 * secondDifference - 1) ** firstDifference : 0);
  for (let row = 0; row < firstDifference; row++) {
    for (let column = 0; column < firstDifference; column++) {
      for (let group = 1; group <= row - column + 1; group++)
        matrix[row * firstDifference + column] = matrix[row * firstDifference + column]! / group;
    }
  }
  const scaled = power(matrix, firstDifference, count);
  let spread = scaled.v[(sum - 1) * firstDifference + sum - 1]!;
  let exponent = scaled.e;
  for (let row = 1; row <= count; row++) {
    spread = (spread * row) / count;
    if (spread < 1e-140) {
      spread *= 1e140;
      exponent -= 140;
    }
  }
  return spread * 10 ** exponent;
};

/**
 * P(Dₙ⁺ ≥ d) for the one-sided one-sample statistic, exactly (Birnbaum and
 * Tingey, 1951). Every term is positive, so nothing cancels.
 */
const oneSidedUpper = (count: number, distance: number): number => {
  let total = 0;
  for (let index = 0; index <= count; index++) {
    const below = 1 - distance - index / count;
    if (below <= 0) break;
    const above = distance + index / count;
    total += Math.exp(
      logChoose(count, index) + (count - index) * Math.log(below) + (index - 1) * Math.log(above),
    );
  }
  return distance * total;
};

/**
 * P(Dₙ ≥ d) for the one-sample statistic, exactly. Doubling the one-sided tail
 * counts twice the samples that stray by d both ways, a relative error near
 * (p/2)³: below 1e-4 that is under the rounding error of 1 − P(Dₙ < d).
 */
export const kolmogorovExactUpper = (count: number, distance: number): number => {
  const doubled = 2 * oneSidedUpper(count, distance);
  return doubled < 1e-4 ? doubled : 1 - kolmogorovExact(count, distance);
};

/** P(K > x) for Kolmogorov's limiting distribution. */
export const kolmogorovLimitUpper = (value: number): number => {
  if (value <= 0) return 1;
  if (value < 1) {
    const quotient = (-Math.PI * Math.PI) / (8 * value * value);
    let amount = 0;
    for (let inner = 1; inner < 20; inner += 2) amount += Math.exp(inner * inner * quotient);
    return 1 - (Math.sqrt(2 * Math.PI) / value) * amount;
  }
  let spread = 0;
  let sign = 1;
  for (let inner = 1; inner <= 100; inner++) {
    const term = Math.exp(-2 * inner * inner * value * value);
    spread += sign * term;
    sign = -sign;
    if (term < 1e-17) break;
  }
  return 2 * spread;
};

/**
 * P(D ≥ d) for the two-sample statistic with sizes m and n and no ties,
 * exactly: the share of lattice paths that reach the boundary, built up from
 * the share at each point's two predecessors, so nothing cancels.
 */
export const smirnovExactUpper = (sizeA: number, sizeB: number, distance: number): number => {
  if (Number.isNaN(distance)) return Number.NaN;
  const smallest = Math.min(sizeA, sizeB);
  const largest = Math.max(sizeA, sizeB);
  const quotient = (0.5 + Math.floor(distance * smallest * largest - 1e-7)) / (smallest * largest);
  const upper = new Float64Array(largest + 1);
  for (let column = 0; column <= largest; column++)
    upper[column] = column / largest > quotient ? 1 : 0;
  for (let row = 1; row <= smallest; row++) {
    if (row / smallest > quotient) upper[0] = 1;
    for (let column = 1; column <= largest; column++) {
      upper[column] =
        Math.abs(row / smallest - column / largest) > quotient
          ? 1
          : (row * upper[column]! + column * upper[column - 1]!) / (row + column);
    }
  }
  return upper[largest]!;
};

/** The one-sample statistic sup |Fₙ − F| of sorted `x`. */
export const oneSampleStatistic = (sorted: Float64Array, cdf: (x: number) => number): number => {
  const count = sorted.length;
  let dimensions = 0;
  for (let row = 0; row < count; row++) {
    const cdfValue = cdf(sorted[row]!);
    dimensions = Math.max(dimensions, (row + 1) / count - cdfValue, cdfValue - row / count);
  }
  return dimensions;
};

/** The two-sample statistic sup |Fₘ − Gₙ| of sorted `left` and `right`; `NaN` if either holds one. */
export const twoSampleStatistic = (left: Float64Array, right: Float64Array): number => {
  // The merge below never advances past a NaN.
  if (hasNaN(left) || hasNaN(right)) return Number.NaN;
  const firstCount = left.length;
  const secondCount = right.length;
  let row = 0;
  let column = 0;
  let dimensions = 0;
  while (row < firstCount && column < secondCount) {
    const smallest = Math.min(left[row]!, right[column]!);
    while (row < firstCount && left[row]! <= smallest) row++;
    while (column < secondCount && right[column]! <= smallest) column++;
    dimensions = Math.max(dimensions, Math.abs(row / firstCount - column / secondCount));
  }
  return dimensions;
};
