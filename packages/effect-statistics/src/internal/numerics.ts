/** Kernels for quadrature and interpolation. */
import { upperBound } from "./summary.ts";

const XGK = [
  0.9914553711208126, 0.9491079123427585, 0.8648644233597691, 0.7415311855993945,
  0.5860872354676911, 0.4058451513773972, 0.20778495500789848, 0,
];
const WGK = [
  0.022935322010529224, 0.06309209262997856, 0.10479001032225019, 0.14065325971552592,
  0.1690047266392679, 0.19035057806478542, 0.20443294007529889, 0.20948214108472782,
];
const WG = [0.1294849661688697, 0.27970539148927664, 0.3818300505051189, 0.4179591836734694];

interface Segment {
  readonly a: number;
  readonly b: number;
  readonly value: number;
  readonly error: number;
}

/** The 15-point Kronrod estimate over [a, b], with QUADPACK's error estimate from the embedded 7-point Gauss rule. */
const kronrod15 = (transform: (x: number) => number, first: number, second: number): Segment => {
  const centre = (first + second) / 2;
  const half = (second - first) / 2;
  const fc = transform(centre);
  let kronrod = fc * WGK[7]!;
  let gauss = fc * WG[3]!;
  const values = new Float64Array(15);
  values[7] = fc;
  for (let column = 0; column < 7; column++) {
    const dx = half * XGK[column]!;
    const f1 = transform(centre - dx);
    const f2 = transform(centre + dx);
    values[column] = f1;
    values[14 - column] = f2;
    kronrod += WGK[column]! * (f1 + f2);
    if (column % 2 === 1) gauss += WG[(column - 1) / 2]! * (f1 + f2);
  }
  const mean = kronrod / 2;
  let asc = WGK[7]! * Math.abs(fc - mean);
  for (let column = 0; column < 7; column++) {
    asc +=
      WGK[column]! * (Math.abs(values[column]! - mean) + Math.abs(values[14 - column]! - mean));
  }
  const resasc = asc * Math.abs(half);
  let error = Math.abs((kronrod - gauss) * half);
  if (resasc !== 0 && error !== 0) error = resasc * Math.min(1, (200 * error) / resasc) ** 1.5;
  return { a: first, b: second, value: kronrod * half, error };
};

export interface Adaptive {
  readonly value: number;
  readonly error: number;
  readonly intervals: number;
  readonly converged: boolean;
}

/** Bisects the segment with the largest error until the total error meets the tolerance. */
export const adaptive = (
  transform: (x: number) => number,
  first: number,
  second: number,
  absolute: number,
  relative: number,
  limit: number,
): Adaptive => {
  const segments: Array<Segment> = [kronrod15(transform, first, second)];
  for (;;) {
    let value = 0;
    let error = 0;
    let worst = 0;
    for (let row = 0; row < segments.length; row++) {
      value += segments[row]!.value;
      error += segments[row]!.error;
      if (segments[row]!.error > segments[worst]!.error) worst = row;
    }
    if (error <= Math.max(absolute, relative * Math.abs(value)) || segments.length >= limit) {
      return { value, error, intervals: segments.length, converged: segments.length < limit };
    }
    const segment = segments[worst]!;
    const mid = (segment.a + segment.b) / 2;
    segments[worst] = kronrod15(transform, segment.a, mid);
    segments.push(kronrod15(transform, mid, segment.b));
  }
};

/** Gauss–Legendre nodes and weights on [−1, 1], by Newton's method on Pₙ. */
export const legendre = (count: number): readonly [Float64Array, Float64Array] => {
  const design = new Float64Array(count);
  const weights = new Float64Array(count);
  for (let row = 0; row < Math.ceil(count / 2); row++) {
    let cosine = Math.cos((Math.PI * (row + 0.75)) / (count + 0.5));
    let derivative = 0;
    for (let iteration = 0; iteration < 100; iteration++) {
      let p1 = 1;
      let p2 = 0;
      for (let column = 1; column <= count; column++) {
        const p3 = p2;
        p2 = p1;
        p1 = ((2 * column - 1) * cosine * p2 - (column - 1) * p3) / column;
      }
      derivative = (count * (cosine * p1 - p2)) / (cosine * cosine - 1);
      const step = p1 / derivative;
      cosine -= step;
      if (Math.abs(step) < 1e-16) break;
    }
    if (count === 1) derivative = 1;
    design[row] = -cosine;
    design[count - 1 - row] = cosine;
    weights[row] = 2 / ((1 - cosine * cosine) * derivative * derivative);
    weights[count - 1 - row] = weights[row]!;
  }
  return [design, weights];
};

/** Gauss–Hermite nodes and weights for the weight e^(−x²), by Newton's method on the orthonormal Hermite functions. */
// fallow-ignore-next-line complexity -- the initial guesses differ for the first few roots
export const hermite = (count: number): readonly [Float64Array, Float64Array] => {
  const design = new Float64Array(count);
  const weights = new Float64Array(count);
  const pim4 = 0.7511255444649425;
  let zScore = 0;
  for (let row = 0; row < Math.ceil(count / 2); row++) {
    if (row === 0) zScore = Math.sqrt(2 * count + 1) - 1.85575 * (2 * count + 1) ** -0.16667;
    else if (row === 1) zScore -= (1.14 * count ** 0.426) / zScore;
    else if (row === 2) zScore = 1.86 * zScore - 0.86 * design[count - 1]!;
    else if (row === 3) zScore = 1.91 * zScore - 0.91 * design[count - 2]!;
    else zScore = 2 * zScore - design[count - row + 1]!;
    let pp = 0;
    for (let iteration = 0; iteration < 100; iteration++) {
      let p1 = pim4;
      let p2 = 0;
      for (let column = 1; column <= count; column++) {
        const p3 = p2;
        p2 = p1;
        p1 = zScore * Math.sqrt(2 / column) * p2 - Math.sqrt((column - 1) / column) * p3;
      }
      pp = Math.sqrt(2 * count) * p2;
      const step = p1 / pp;
      zScore -= step;
      if (Math.abs(step) <= 1e-15 * Math.max(1, Math.abs(zScore))) break;
    }
    design[count - 1 - row] = zScore;
    design[row] = -zScore;
    weights[row] = 2 / (pp * pp);
    weights[count - 1 - row] = weights[row]!;
  }
  if (count % 2 === 1) design[(count - 1) / 2] = 0;
  return [design, weights];
};

/** The index of the knot interval for `t`, clamped to the end intervals so they extrapolate. */
export const interval = (xs: ArrayLike<number>, statistic: number): number =>
  Math.min(Math.max(upperBound(xs, statistic) - 1, 0), xs.length - 2);

/** PCHIP's one-sided slope at an end point, from the nearest two intervals and secants. */
const edge = (h0: number, h1: number, m0: number, m1: number): number => {
  const quotient = ((2 * h0 + h1) * m0 - h0 * m1) / (h0 + h1);
  if (Math.sign(quotient) !== Math.sign(m0)) return 0;
  if (Math.sign(m0) !== Math.sign(m1) && Math.abs(quotient) > 3 * Math.abs(m0)) return 3 * m0;
  return quotient;
};

/** SciPy's PCHIP slopes: weighted harmonic means of the secants, zero at extrema, with its one-sided end rule. */
// fallow-ignore-next-line complexity -- Fritsch–Butland's cases and the end rule as SciPy writes them
export const pchipSlopes = (xs: ArrayLike<number>, ys: ArrayLike<number>): Float64Array => {
  const count = xs.length;
  const hessian = new Float64Array(count - 1);
  const matrix = new Float64Array(count - 1);
  for (let row = 0; row < count - 1; row++) {
    hessian[row] = xs[row + 1]! - xs[row]!;
    matrix[row] = (ys[row + 1]! - ys[row]!) / hessian[row]!;
  }
  const diagonal = new Float64Array(count);
  if (count === 2) return diagonal.fill(matrix[0]!);
  for (let inner = 1; inner < count - 1; inner++) {
    const m0 = matrix[inner - 1]!;
    const m1 = matrix[inner]!;
    if (m0 === 0 || m1 === 0 || Math.sign(m0) !== Math.sign(m1)) continue;
    const w1 = 2 * hessian[inner]! + hessian[inner - 1]!;
    const w2 = hessian[inner]! + 2 * hessian[inner - 1]!;
    diagonal[inner] = (w1 + w2) / (w1 / m0 + w2 / m1);
  }
  diagonal[0] = edge(hessian[0]!, hessian[1]!, matrix[0]!, matrix[1]!);
  diagonal[count - 1] = edge(
    hessian[count - 2]!,
    hessian[count - 3]!,
    matrix[count - 2]!,
    matrix[count - 3]!,
  );
  return diagonal;
};

/** Second derivatives of the natural cubic spline through the points (tridiagonal, Thomas's algorithm). */
export const naturalSecondDerivatives = (
  xs: ArrayLike<number>,
  ys: ArrayLike<number>,
): Float64Array => {
  const count = xs.length;
  const matrix = new Float64Array(count);
  if (count < 3) return matrix;
  const coefficients = new Float64Array(count);
  const residuals = new Float64Array(count);
  for (let row = 1; row < count - 1; row++) {
    const h0 = xs[row]! - xs[row - 1]!;
    const h1 = xs[row + 1]! - xs[row]!;
    const rhs = 6 * ((ys[row + 1]! - ys[row]!) / h1 - (ys[row]! - ys[row - 1]!) / h0);
    const diag = 2 * (h0 + h1) - h0 * coefficients[row - 1]!;
    coefficients[row] = h1 / diag;
    residuals[row] = (rhs - h0 * residuals[row - 1]!) / diag;
  }
  for (let row = count - 2; row >= 1; row--)
    matrix[row] = residuals[row]! - coefficients[row]! * matrix[row + 1]!;
  return matrix;
};

/**
 * The fitted values of the cubic smoothing spline minimising
 * Σ wᵢ(yᵢ − g(xᵢ))² + λ∫g″², by Reinsch's algorithm: a banded solve of
 * (R + λQᵀW⁻¹Q)γ = Qᵀy, then g = y − λW⁻¹Qγ.
 */
// fallow-ignore-next-line complexity -- assembling and factorising the pentadiagonal system
export const smoothingValues = (
  xs: ArrayLike<number>,
  ys: ArrayLike<number>,
  weights: ArrayLike<number>,
  lambda: number,
): Float64Array => {
  const count = xs.length;
  const gradient = Float64Array.from(ys);
  if (count < 3) return gradient;
  const difference = count - 2;
  const hessian = new Float64Array(count - 1);
  for (let row = 0; row < count - 1; row++) hessian[row] = xs[row + 1]! - xs[row]!;
  // Column j of Q has entries at rows j, j + 1, j + 2.
  const q0 = new Float64Array(difference);
  const q1 = new Float64Array(difference);
  const q2 = new Float64Array(difference);
  for (let column = 0; column < difference; column++) {
    q0[column] = 1 / hessian[column]!;
    q1[column] = -1 / hessian[column]! - 1 / hessian[column + 1]!;
    q2[column] = 1 / hessian[column + 1]!;
  }
  const iw = (row: number) => 1 / weights[row]!;
  // Bands of the symmetric matrix A = R + λQᵀW⁻¹Q: diagonal, first and second off-diagonals.
  const a0 = new Float64Array(difference);
  const a1 = new Float64Array(difference);
  const a2 = new Float64Array(difference);
  const rhs = new Float64Array(difference);
  for (let column = 0; column < difference; column++) {
    a0[column] =
      (hessian[column]! + hessian[column + 1]!) / 3 +
      lambda *
        (q0[column]! ** 2 * iw(column) +
          q1[column]! ** 2 * iw(column + 1) +
          q2[column]! ** 2 * iw(column + 2));
    if (column + 1 < difference) {
      a1[column] =
        hessian[column + 1]! / 6 +
        lambda *
          (q1[column]! * q0[column + 1]! * iw(column + 1) +
            q2[column]! * q1[column + 1]! * iw(column + 2));
    }
    if (column + 2 < difference)
      a2[column] = lambda * q2[column]! * q0[column + 2]! * iw(column + 2);
    rhs[column] =
      q0[column]! * ys[column]! + q1[column]! * ys[column + 1]! + q2[column]! * ys[column + 2]!;
  }
  // LDLᵀ with bandwidth 2.
  const diagonal = new Float64Array(difference);
  const l1 = new Float64Array(difference);
  const l2 = new Float64Array(difference);
  for (let column = 0; column < difference; column++) {
    const back1 = column >= 1 ? l1[column - 1]! : 0;
    const back2 = column >= 2 ? l2[column - 2]! : 0;
    diagonal[column] =
      a0[column]! -
      (column >= 1 ? back1 * back1 * diagonal[column - 1]! : 0) -
      (column >= 2 ? back2 * back2 * diagonal[column - 2]! : 0);
    if (column + 1 < difference)
      l1[column] =
        (a1[column]! - (column >= 1 ? l2[column - 1]! * back1 * diagonal[column - 1]! : 0)) /
        diagonal[column]!;
    if (column + 2 < difference) l2[column] = a2[column]! / diagonal[column]!;
  }
  const gamma = new Float64Array(difference);
  for (let column = 0; column < difference; column++) {
    gamma[column] =
      rhs[column]! -
      (column >= 1 ? l1[column - 1]! * gamma[column - 1]! : 0) -
      (column >= 2 ? l2[column - 2]! * gamma[column - 2]! : 0);
  }
  for (let column = 0; column < difference; column++)
    gamma[column] = gamma[column]! / diagonal[column]!;
  for (let column = difference - 1; column >= 0; column--) {
    gamma[column] =
      gamma[column]! -
      (column + 1 < difference ? l1[column]! * gamma[column + 1]! : 0) -
      (column + 2 < difference ? l2[column]! * gamma[column + 2]! : 0);
  }
  for (let column = 0; column < difference; column++) {
    gradient[column] = gradient[column]! - lambda * iw(column) * q0[column]! * gamma[column]!;
    gradient[column + 1] =
      gradient[column + 1]! - lambda * iw(column + 1) * q1[column]! * gamma[column]!;
    gradient[column + 2] =
      gradient[column + 2]! - lambda * iw(column + 2) * q2[column]! * gamma[column]!;
  }
  return gradient;
};
