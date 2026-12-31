/** Coordinate descent for the elastic net, on centred columns. */

/** Soft thresholding: sign(z)·max(|z| − t, 0). */
const soft = (score: number, point: number): number =>
  score > point ? score - point : score < -point ? score + point : 0;

/**
 * Minimises (1/2n)|r|² + α(ρ|w|₁ + (1 − ρ)/2·|w|²) over `weights` (updated in
 * place, as a warm start), for centred `design` (n × p, row-major) and the residual
 * `r = y − x·w`, also kept up to date. Returns the sweeps taken, or −1 if it
 * did not converge.
 */
// fallow-ignore-next-line complexity -- one sweep loop over columns and rows, kept flat for speed
export const coordinateDescent = (
  design: Float64Array,
  count: number,
  parameters: number,
  weights: Float64Array,
  residuals: Float64Array,
  alpha: number,
  l1Ratio: number,
  tolerance: number,
  maxSweeps: number,
): number => {
  const norms = new Float64Array(parameters);
  for (let column = 0; column < parameters; column++) {
    let scale = 0;
    for (let row = 0; row < count; row++) scale += design[row * parameters + column]! ** 2;
    norms[column] = scale / count;
  }
  const l1 = alpha * l1Ratio;
  const l2 = alpha * (1 - l1Ratio);
  for (let sweep = 1; sweep <= maxSweeps; sweep++) {
    let largest = 0;
    for (let column = 0; column < parameters; column++) {
      if (norms[column] === 0) continue;
      const old = weights[column]!;
      let rho = 0;
      for (let row = 0; row < count; row++)
        rho += design[row * parameters + column]! * residuals[row]!;
      rho = rho / count + norms[column]! * old;
      const next = soft(rho, l1) / (norms[column]! + l2);
      const delta = next - old;
      if (delta !== 0) {
        for (let row = 0; row < count; row++)
          residuals[row] = residuals[row]! - design[row * parameters + column]! * delta;
        weights[column] = next;
        largest = Math.max(largest, Math.abs(delta) * Math.sqrt(norms[column]!));
      }
    }
    if (largest <= tolerance) return sweep;
  }
  return -1;
};

/** Σᵢ xᵢⱼ·rᵢ / n for each column: the gradient of the loss, used for α_max and the KKT conditions. */
export const correlations = (
  design: Float64Array,
  count: number,
  parameters: number,
  residuals: ArrayLike<number>,
): Float64Array => {
  const coefficients = new Float64Array(parameters);
  for (let row = 0; row < count; row++)
    for (let column = 0; column < parameters; column++)
      coefficients[column] =
        coefficients[column]! + design[row * parameters + column]! * residuals[row]!;
  for (let column = 0; column < parameters; column++)
    coefficients[column] = coefficients[column]! / count;
  return coefficients;
};
