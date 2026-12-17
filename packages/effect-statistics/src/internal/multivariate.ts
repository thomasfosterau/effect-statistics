/**
 * Maximum-likelihood factor analysis as R's `factanal` fits it, over a
 * correlation matrix, and Kaiser's varimax rotation as R's `varimax`.
 *
 * @internal
 */

import * as Array from "effect/Array";
import * as Order from "effect/Order";
import * as Linalg from "./linalg.ts";

export interface Loadings {
  /** `p × q`, row-major. */
  readonly loadings: Float64Array;
  /** The eigenvalues of `Ψ^{-1/2} S Ψ^{-1/2}`, descending. */
  readonly values: Float64Array;
}

/** The loadings that maximise the likelihood for fixed uniquenesses `psi` (R's `FAout`). */
export const loadingsAt = (s: Float64Array, p: number, q: number, psi: Float64Array): Loadings => {
  const scaled = new Float64Array(p * p);
  for (let a = 0; a < p; a++)
    for (let b = 0; b < p; b++) scaled[a * p + b] = s[a * p + b]! / Math.sqrt(psi[a]! * psi[b]!);
  const e = Linalg.symmetricEigen(scaled, p);
  const values = Float64Array.from(e.values).reverse();
  const loadings = new Float64Array(p * q);
  for (let f = 0; f < q; f++) {
    const column = p - 1 - f;
    const length = Math.sqrt(Math.max(values[f]! - 1, 0));
    for (let a = 0; a < p; a++)
      loadings[a * q + f] = Math.sqrt(psi[a]!) * e.vectors[a * p + column]! * length;
  }
  return { loadings, values };
};

/** R's `FAfn`: the discrepancy at `psi`, after the loadings are profiled out. */
export const discrepancy = (values: Float64Array, p: number, q: number): number => {
  let s = 0;
  for (let j = q; j < p; j++) s += Math.log(values[j]!) - values[j]!;
  return -(s - q + p);
};

/** R's `FAgr`: the discrepancy's gradient in `psi`. */
export const discrepancyGradient = (
  s: Float64Array,
  p: number,
  q: number,
  psi: Float64Array,
  loadings: Float64Array,
): Float64Array =>
  Float64Array.from(psi, (v, a) => {
    let ll = 0;
    for (let f = 0; f < q; f++) ll += loadings[a * q + f]! ** 2;
    return (ll + v - s[a * p + a]!) / (v * v);
  });

/**
 * Kaiser's varimax with row normalisation, stopping when the criterion
 * gains less than a relative `eps`, exactly as R's `varimax` does.
 */
// fallow-ignore-next-line complexity -- R's varimax iteration
export const varimax = (loadings: Float64Array, p: number, q: number, eps = 1e-5): Float64Array => {
  if (q < 2) return Float64Array.from(loadings);
  const norms = new Float64Array(p);
  const x = new Float64Array(p * q);
  for (let a = 0; a < p; a++) {
    let s = 0;
    for (let f = 0; f < q; f++) s += loadings[a * q + f]! ** 2;
    norms[a] = Math.sqrt(s);
    for (let f = 0; f < q; f++) x[a * q + f] = loadings[a * q + f]! / norms[a]!;
  }
  let t: Float64Array = new Float64Array(q * q);
  for (let f = 0; f < q; f++) t[f * q + f] = 1;
  let d = 0;
  const z = new Float64Array(p * q);
  for (let iteration = 0; iteration < 1000; iteration++) {
    Linalg.matmul(x, t, p, q, q, z);
    const columnSquares = new Float64Array(q);
    for (let a = 0; a < p; a++)
      for (let f = 0; f < q; f++) columnSquares[f] = columnSquares[f]! + z[a * q + f]! ** 2;
    const inner = Float64Array.from(z, (v, i) => v ** 3 - (v * columnSquares[i % q]!) / p);
    const b = Linalg.matmul(
      Linalg.transpose(x, p, q, new Float64Array(q * p)),
      inner,
      q,
      p,
      q,
      new Float64Array(q * q),
    );
    // The polar factor U·Vᵀ of B = B·(BᵀB)^{-1/2}; the singular values sum to tr((BᵀB)^{1/2}).
    const btb = Linalg.matmul(
      Linalg.transpose(b, q, q, new Float64Array(q * q)),
      b,
      q,
      q,
      q,
      new Float64Array(q * q),
    );
    const e = Linalg.symmetricEigen(btb, q);
    const inverseRoot = new Float64Array(q * q);
    let sum = 0;
    for (let f = 0; f < q; f++) {
      const value = Math.max(e.values[f]!, 0);
      sum += Math.sqrt(value);
      for (let a = 0; a < q; a++)
        for (let c = 0; c < q; c++)
          inverseRoot[a * q + c] =
            inverseRoot[a * q + c]! +
            (e.vectors[a * q + f]! * e.vectors[c * q + f]!) / Math.sqrt(value);
    }
    t = Linalg.matmul(b, inverseRoot, q, q, q, new Float64Array(q * q));
    const past = d;
    d = sum;
    if (d < past * (1 + eps)) break;
  }
  Linalg.matmul(x, t, p, q, q, z);
  for (let a = 0; a < p; a++) for (let f = 0; f < q; f++) z[a * q + f] = z[a * q + f]! * norms[a]!;
  return z;
};

/** R's `sortLoadings`: columns by decreasing sum of squares, each with a positive sum. */
export const sortLoadings = (loadings: Float64Array, p: number, q: number): Float64Array => {
  const squares = globalThis.Array.from({ length: q }, (_, f) => {
    let s = 0;
    for (let a = 0; a < p; a++) s += loadings[a * q + f]! ** 2;
    return s;
  });
  // A stable sort, so tied columns keep their order as R's `order` does.
  const order = Array.sort(
    globalThis.Array.from({ length: q }, (_, f) => f),
    Order.mapInput(Order.flip(Order.Number), (f: number) => squares[f]!),
  );
  const out = new Float64Array(p * q);
  for (let f = 0; f < q; f++) {
    const from = order[f]!;
    let sum = 0;
    for (let a = 0; a < p; a++) sum += loadings[a * q + from]!;
    const sign = sum < 0 ? -1 : 1;
    for (let a = 0; a < p; a++) out[a * q + f] = sign * loadings[a * q + from]!;
  }
  return out;
};
