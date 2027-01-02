/** Ranks with ties, and sample autocorrelations. */
import { hasNaN } from "./summary.ts";

export type TieMethod = "average" | "min" | "max" | "dense" | "ordinal";

/** Indices of `design` in ascending order of value, stably. */
const order = (design: ArrayLike<number>): Int32Array => {
  const count = design.length;
  const index = Int32Array.from({ length: count }, (_, row) => row);
  return index.sort((left, right) => design[left]! - design[right]! || left - right);
};

// fallow-ignore-next-line complexity -- one pass over the sorted runs, with each tie rule inline
export const ranks = (design: ArrayLike<number>, method: TieMethod): Float64Array => {
  const count = design.length;
  if (hasNaN(design)) return new Float64Array(count).fill(Number.NaN);
  const sorted = order(design);
  const out = new Float64Array(count);
  let dense = 0;
  let row = 0;
  while (row < count) {
    let column = row;
    while (column + 1 < count && design[sorted[column + 1]!] === design[sorted[row]!]) column++;
    dense++;
    for (let inner = row; inner <= column; inner++) {
      const at = sorted[inner]!;
      out[at] =
        method === "average"
          ? (row + column) / 2 + 1
          : method === "min"
            ? row + 1
            : method === "max"
              ? column + 1
              : method === "dense"
                ? dense
                : inner + 1;
    }
    row = column + 1;
  }
  return out;
};

/** Autocorrelations at lags 0 … maxLag, about the mean, divided by n (as R's `acf`). */
export const autocorrelation = (design: ArrayLike<number>, maxLag: number): Float64Array => {
  const count = design.length;
  let mean = 0;
  for (let row = 0; row < count; row++) mean += design[row]!;
  mean /= count;
  const out = new Float64Array(maxLag + 1);
  for (let inner = 0; inner <= maxLag; inner++) {
    let scale = 0;
    for (let step = 0; step + inner < count; step++)
      scale += (design[step]! - mean) * (design[step + inner]! - mean);
    out[inner] = scale;
  }
  const c0 = out[0]!;
  for (let inner = 0; inner <= maxLag; inner++) out[inner] = out[inner]! / c0;
  return out;
};

/** Partial autocorrelations at lags 1 … maxLag from the autocorrelations, by Durbin–Levinson. */
export const partialAutocorrelation = (rho: Float64Array, maxLag: number): Float64Array => {
  const out = new Float64Array(maxLag);
  let phi = new Float64Array(maxLag + 1);
  let next = new Float64Array(maxLag + 1);
  for (let inner = 1; inner <= maxLag; inner++) {
    let num = rho[inner]!;
    let den = 1;
    for (let column = 1; column < inner; column++) {
      num -= phi[column]! * rho[inner - column]!;
      den -= phi[column]! * rho[column]!;
    }
    const quotient = num / den;
    next[inner] = quotient;
    for (let column = 1; column < inner; column++)
      next[column] = phi[column]! - quotient * phi[inner - column]!;
    [phi, next] = [next, phi];
    out[inner - 1] = quotient;
  }
  return out;
};
