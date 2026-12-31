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
export const loadingsAt = (
  singular: Float64Array,
  parameters: number,
  position: number,
  psi: Float64Array,
): Loadings => {
  const scaled = new Float64Array(parameters * parameters);
  for (let index = 0; index < parameters; index++)
    for (let other = 0; other < parameters; other++)
      scaled[index * parameters + other] =
        singular[index * parameters + other]! / Math.sqrt(psi[index]! * psi[other]!);
  const eigen = Linalg.symmetricEigen(scaled, parameters);
  const values = Float64Array.from(eigen.values).reverse();
  const loadings = new Float64Array(parameters * position);
  for (let index = 0; index < position; index++) {
    const column = parameters - 1 - index;
    const length = Math.sqrt(Math.max(values[index]! - 1, 0));
    for (let amount = 0; amount < parameters; amount++)
      loadings[amount * position + index] =
        Math.sqrt(psi[amount]!) * eigen.vectors[amount * parameters + column]! * length;
  }
  return { loadings, values };
};

/** R's `FAfn`: the discrepancy at `psi`, after the loadings are profiled out. */
export const discrepancy = (values: Float64Array, parameters: number, position: number): number => {
  let scale = 0;
  for (let column = position; column < parameters; column++)
    scale += Math.log(values[column]!) - values[column]!;
  return -(scale - position + parameters);
};

/** R's `FAgr`: the discrepancy's gradient in `psi`. */
export const discrepancyGradient = (
  singular: Float64Array,
  parameters: number,
  position: number,
  psi: Float64Array,
  loadings: Float64Array,
): Float64Array =>
  Float64Array.from(psi, (index, amount) => {
    let ll = 0;
    for (let density = 0; density < position; density++)
      ll += loadings[amount * position + density]! ** 2;
    return (ll + index - singular[amount * parameters + amount]!) / (index * index);
  });

/**
 * Kaiser's varimax with row normalisation, stopping when the criterion
 * gains less than a relative `eps`, exactly as R's `varimax` does.
 */
// fallow-ignore-next-line complexity -- R's varimax iteration
export const varimax = (
  loadings: Float64Array,
  parameters: number,
  position: number,
  eps = 1e-5,
): Float64Array => {
  if (position < 2) return Float64Array.from(loadings);
  const norms = new Float64Array(parameters);
  const design = new Float64Array(parameters * position);
  for (let index = 0; index < parameters; index++) {
    let scale = 0;
    for (let density = 0; density < position; density++)
      scale += loadings[index * position + density]! ** 2;
    norms[index] = Math.sqrt(scale);
    for (let density = 0; density < position; density++)
      design[index * position + density] = loadings[index * position + density]! / norms[index]!;
  }
  let target: Float64Array = new Float64Array(position * position);
  for (let index = 0; index < position; index++) target[index * position + index] = 1;
  let dimensions = 0;
  const scores = new Float64Array(parameters * position);
  for (let iteration = 0; iteration < 1000; iteration++) {
    Linalg.matmul(design, target, parameters, position, position, scores);
    const columnSquares = new Float64Array(position);
    for (let index = 0; index < parameters; index++)
      for (let density = 0; density < position; density++)
        columnSquares[density] = columnSquares[density]! + scores[index * position + density]! ** 2;
    const inner = Float64Array.from(
      scores,
      (index, row) => index ** 3 - (index * columnSquares[row % position]!) / parameters,
    );
    const matmulResult = Linalg.matmul(
      Linalg.transpose(design, parameters, position, new Float64Array(position * parameters)),
      inner,
      position,
      parameters,
      position,
      new Float64Array(position * position),
    );
    // The polar factor U·Vᵀ of B = B·(BᵀB)^{-1/2}; the singular values sum to tr((BᵀB)^{1/2}).
    const btb = Linalg.matmul(
      Linalg.transpose(matmulResult, position, position, new Float64Array(position * position)),
      matmulResult,
      position,
      position,
      position,
      new Float64Array(position * position),
    );
    const eigen = Linalg.symmetricEigen(btb, position);
    const inverseRoot = new Float64Array(position * position);
    let sum = 0;
    for (let index = 0; index < position; index++) {
      const value = Math.max(eigen.values[index]!, 0);
      sum += Math.sqrt(value);
      for (let amount = 0; amount < position; amount++)
        for (let column = 0; column < position; column++)
          inverseRoot[amount * position + column] =
            inverseRoot[amount * position + column]! +
            (eigen.vectors[amount * position + index]! *
              eigen.vectors[column * position + index]!) /
              Math.sqrt(value);
    }
    target = Linalg.matmul(
      matmulResult,
      inverseRoot,
      position,
      position,
      position,
      new Float64Array(position * position),
    );
    const past = dimensions;
    dimensions = sum;
    if (dimensions < past * (1 + eps)) break;
  }
  Linalg.matmul(design, target, parameters, position, position, scores);
  for (let index = 0; index < parameters; index++)
    for (let density = 0; density < position; density++)
      scores[index * position + density] = scores[index * position + density]! * norms[index]!;
  return scores;
};

/** R's `sortLoadings`: columns by decreasing sum of squares, each with a positive sum. */
export const sortLoadings = (
  loadings: Float64Array,
  parameters: number,
  position: number,
): Float64Array => {
  const squares = globalThis.Array.from({ length: position }, (_, index) => {
    let scale = 0;
    for (let amount = 0; amount < parameters; amount++)
      scale += loadings[amount * position + index]! ** 2;
    return scale;
  });
  // A stable sort, so tied columns keep their order as R's `order` does.
  const order = Array.sort(
    globalThis.Array.from({ length: position }, (_, index) => index),
    Order.mapInput(Order.flip(Order.Number), (density: number) => squares[density]!),
  );
  const out = new Float64Array(parameters * position);
  for (let index = 0; index < position; index++) {
    const from = order[index]!;
    let sum = 0;
    for (let amount = 0; amount < parameters; amount++) sum += loadings[amount * position + from]!;
    const sign = sum < 0 ? -1 : 1;
    for (let amount = 0; amount < parameters; amount++)
      out[amount * position + index] = sign * loadings[amount * position + from]!;
  }
  return out;
};
