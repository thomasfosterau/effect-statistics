/** Coordinate descent for the elastic net, on centred columns. */

/** Soft thresholding: sign(z)·max(|z| − t, 0). */
const soft = (z: number, t: number): number => (z > t ? z - t : z < -t ? z + t : 0);

/**
 * Minimises (1/2n)|r|² + α(ρ|w|₁ + (1 − ρ)/2·|w|²) over `w` (updated in
 * place, as a warm start), for centred `x` (n × p, row-major) and the residual
 * `r = y − x·w`, also kept up to date. Returns the sweeps taken, or −1 if it
 * did not converge.
 */
// fallow-ignore-next-line complexity -- one sweep loop over columns and rows, kept flat for speed
export const coordinateDescent = (
  x: Float64Array,
  n: number,
  p: number,
  w: Float64Array,
  r: Float64Array,
  alpha: number,
  l1Ratio: number,
  tolerance: number,
  maxSweeps: number,
): number => {
  const norms = new Float64Array(p);
  for (let j = 0; j < p; j++) {
    let s = 0;
    for (let i = 0; i < n; i++) s += x[i * p + j]! ** 2;
    norms[j] = s / n;
  }
  const l1 = alpha * l1Ratio;
  const l2 = alpha * (1 - l1Ratio);
  for (let sweep = 1; sweep <= maxSweeps; sweep++) {
    let largest = 0;
    for (let j = 0; j < p; j++) {
      if (norms[j] === 0) continue;
      const old = w[j]!;
      let rho = 0;
      for (let i = 0; i < n; i++) rho += x[i * p + j]! * r[i]!;
      rho = rho / n + norms[j]! * old;
      const next = soft(rho, l1) / (norms[j]! + l2);
      const delta = next - old;
      if (delta !== 0) {
        for (let i = 0; i < n; i++) r[i] = r[i]! - x[i * p + j]! * delta;
        w[j] = next;
        largest = Math.max(largest, Math.abs(delta) * Math.sqrt(norms[j]!));
      }
    }
    if (largest <= tolerance) return sweep;
  }
  return -1;
};

/** Σᵢ xᵢⱼ·rᵢ / n for each column: the gradient of the loss, used for α_max and the KKT conditions. */
export const correlations = (
  x: Float64Array,
  n: number,
  p: number,
  r: ArrayLike<number>,
): Float64Array => {
  const c = new Float64Array(p);
  for (let i = 0; i < n; i++) for (let j = 0; j < p; j++) c[j] = c[j]! + x[i * p + j]! * r[i]!;
  for (let j = 0; j < p; j++) c[j] = c[j]! / n;
  return c;
};
