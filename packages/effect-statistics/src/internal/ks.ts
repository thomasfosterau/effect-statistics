/** Distributions of the Kolmogorov–Smirnov statistics, as R's `ks.test` computes them. */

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
export const kolmogorovExact = (count: number, dimensions: number): number => {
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

/** P(K ≤ x) for Kolmogorov's limiting distribution. */
export const kolmogorovLimit = (value: number): number => {
  if (value <= 0) return 0;
  if (value < 1) {
    const quotient = (-Math.PI * Math.PI) / (8 * value * value);
    let amount = 0;
    for (let inner = 1; inner < 20; inner += 2) amount += Math.exp(inner * inner * quotient);
    return (Math.sqrt(2 * Math.PI) / value) * amount;
  }
  let spread = 0;
  let sign = 1;
  for (let inner = 1; inner <= 100; inner++) {
    const term = Math.exp(-2 * inner * inner * value * value);
    spread += sign * term;
    sign = -sign;
    if (term < 1e-17) break;
  }
  return 1 - 2 * spread;
};

/**
 * P(D < d) for the two-sample statistic with sizes m and n and no ties,
 * exactly, by counting lattice paths.
 */
export const smirnovExact = (sizeA: number, sizeB: number, dimensions: number): number => {
  const smallest = Math.min(sizeA, sizeB);
  const largest = Math.max(sizeA, sizeB);
  const quotient =
    (0.5 + Math.floor(dimensions * smallest * largest - 1e-7)) / (smallest * largest);
  const upper = new Float64Array(largest + 1);
  for (let column = 0; column <= largest; column++)
    upper[column] = column / largest > quotient ? 0 : 1;
  for (let row = 1; row <= smallest; row++) {
    const weight = row / (row + largest);
    upper[0] = row / smallest > quotient ? 0 : weight * upper[0]!;
    for (let column = 1; column <= largest; column++) {
      upper[column] =
        Math.abs(row / smallest - column / largest) > quotient
          ? 0
          : weight * upper[column]! + upper[column - 1]!;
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

/** The two-sample statistic sup |Fₘ − Gₙ| of sorted `left` and `right`. */
export const twoSampleStatistic = (left: Float64Array, right: Float64Array): number => {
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
