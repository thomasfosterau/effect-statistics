/** Ranks with ties, and sample autocorrelations. */

export type TieMethod = "average" | "min" | "max" | "dense" | "ordinal";

/** Indices of `x` in ascending order of value, stably. */
const order = (x: ArrayLike<number>): Int32Array => {
  const n = x.length;
  const index = Int32Array.from({ length: n }, (_, i) => i);
  return index.sort((a, b) => x[a]! - x[b]! || a - b);
};

// fallow-ignore-next-line complexity -- one pass over the sorted runs, with each tie rule inline
export const ranks = (x: ArrayLike<number>, method: TieMethod): Float64Array => {
  const n = x.length;
  const sorted = order(x);
  const out = new Float64Array(n);
  let dense = 0;
  let i = 0;
  while (i < n) {
    let j = i;
    while (j + 1 < n && x[sorted[j + 1]!] === x[sorted[i]!]) j++;
    dense++;
    for (let k = i; k <= j; k++) {
      const at = sorted[k]!;
      out[at] =
        method === "average"
          ? (i + j) / 2 + 1
          : method === "min"
            ? i + 1
            : method === "max"
              ? j + 1
              : method === "dense"
                ? dense
                : k + 1;
    }
    i = j + 1;
  }
  return out;
};

/** Autocorrelations at lags 0 … maxLag, about the mean, divided by n (as R's `acf`). */
export const autocorrelation = (x: ArrayLike<number>, maxLag: number): Float64Array => {
  const n = x.length;
  let mean = 0;
  for (let i = 0; i < n; i++) mean += x[i]!;
  mean /= n;
  const out = new Float64Array(maxLag + 1);
  for (let k = 0; k <= maxLag; k++) {
    let s = 0;
    for (let t = 0; t + k < n; t++) s += (x[t]! - mean) * (x[t + k]! - mean);
    out[k] = s;
  }
  const c0 = out[0]!;
  for (let k = 0; k <= maxLag; k++) out[k] = out[k]! / c0;
  return out;
};

/** Partial autocorrelations at lags 1 … maxLag from the autocorrelations, by Durbin–Levinson. */
export const partialAutocorrelation = (rho: Float64Array, maxLag: number): Float64Array => {
  const out = new Float64Array(maxLag);
  let phi = new Float64Array(maxLag + 1);
  let next = new Float64Array(maxLag + 1);
  for (let k = 1; k <= maxLag; k++) {
    let num = rho[k]!;
    let den = 1;
    for (let j = 1; j < k; j++) {
      num -= phi[j]! * rho[k - j]!;
      den -= phi[j]! * rho[j]!;
    }
    const a = num / den;
    next[k] = a;
    for (let j = 1; j < k; j++) next[j] = phi[j]! - a * phi[k - j]!;
    [phi, next] = [next, phi];
    out[k - 1] = a;
  }
  return out;
};
