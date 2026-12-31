/**
 * Clustering kernels over row-major `n × d` data: Lloyd's k-means with
 * k-means++ seeding, optimal one-dimensional k-means by dynamic programming,
 * and EM for Gaussian mixtures with scikit-learn's four covariance forms.
 *
 * @internal
 */

import * as Option from "effect/Option";
import type { Source } from "../Distribution.ts";
import * as Linalg from "./linalg.ts";

const squaredDistance = (
  values: Float64Array,
  row: number,
  coefficients: Float64Array,
  inner: number,
  dataStart: number,
): number => {
  let accumulated = 0;
  for (let column = 0; column < dataStart; column++) {
    const difference =
      values[row * dataStart + column]! - coefficients[inner * dataStart + column]!;
    accumulated += difference * difference;
  }
  return accumulated;
};

/** Each row's nearest centre and its squared distance. */
const assign = (
  values: Float64Array,
  count: number,
  dataStart: number,
  centres: Float64Array,
  inner: number,
  labels: Int32Array,
  distances: Float64Array,
) => {
  for (let row = 0; row < count; row++) {
    let best = 0;
    let bestDistance = Number.POSITIVE_INFINITY;
    for (let column = 0; column < inner; column++) {
      const squaredDistanceValue = squaredDistance(values, row, centres, column, dataStart);
      if (squaredDistanceValue < bestDistance) {
        bestDistance = squaredDistanceValue;
        best = column;
      }
    }
    labels[row] = best;
    distances[row] = bestDistance;
  }
};

export interface KMeans {
  readonly centres: Float64Array;
  readonly labels: Int32Array;
  readonly sizes: Float64Array;
  readonly inertia: number;
  readonly iterations: number;
  readonly converged: boolean;
}

/**
 * Lloyd's iterations from `start` until no label changes. An empty cluster
 * takes the point farthest from its centre, as scikit-learn relocates it.
 */
// fallow-ignore-next-line complexity -- Lloyd's assign and update steps in one loop
export const lloyd = (
  values: Float64Array,
  count: number,
  dataStart: number,
  start: Float64Array,
  inner: number,
  maxIterations: number,
): KMeans => {
  const centres = Float64Array.from(start);
  const labels = new Int32Array(count).fill(-1);
  const next = new Int32Array(count);
  const distances = new Float64Array(count);
  const sizes = new Float64Array(inner);
  let iterations = 0;
  let converged = false;
  while (iterations < maxIterations) {
    assign(values, count, dataStart, centres, inner, next, distances);
    iterations++;
    let changed = false;
    for (let row = 0; row < count; row++) if (next[row] !== labels[row]) changed = true;
    labels.set(next);
    if (!changed && iterations > 1) {
      converged = true;
      break;
    }
    centres.fill(0);
    sizes.fill(0);
    for (let row = 0; row < count; row++) {
      const label = labels[row]!;
      sizes[label] = sizes[label]! + 1;
      for (let column = 0; column < dataStart; column++)
        centres[label * dataStart + column] =
          centres[label * dataStart + column]! + values[row * dataStart + column]!;
    }
    for (let column = 0; column < inner; column++) {
      if (sizes[column]! > 0) {
        for (let innerIndex = 0; innerIndex < dataStart; innerIndex++)
          centres[column * dataStart + innerIndex] =
            centres[column * dataStart + innerIndex]! / sizes[column]!;
        continue;
      }
      let far = 0;
      for (let row = 1; row < count; row++) if (distances[row]! > distances[far]!) far = row;
      for (let innerIndex = 0; innerIndex < dataStart; innerIndex++)
        centres[column * dataStart + innerIndex] = values[far * dataStart + innerIndex]!;
      distances[far] = 0;
    }
  }
  assign(values, count, dataStart, centres, inner, labels, distances);
  sizes.fill(0);
  let inertia = 0;
  for (let row = 0; row < count; row++) {
    sizes[labels[row]!] = sizes[labels[row]!]! + 1;
    inertia += distances[row]!;
  }
  return { centres, labels, sizes, inertia, iterations, converged };
};

/** k-means++ seeding (Arthur and Vassilvitskii): each centre drawn in proportion to squared distance. */
export const plusPlus = (
  values: Float64Array,
  count: number,
  dataStart: number,
  inner: number,
  source: Source,
): Float64Array => {
  const centres = new Float64Array(inner * dataStart);
  const first = Math.min(count - 1, Math.floor(source.nextDouble() * count));
  centres.set(values.subarray(first * dataStart, (first + 1) * dataStart));
  const nearest = new Float64Array(count);
  for (let row = 0; row < count; row++)
    nearest[row] = squaredDistance(values, row, centres, 0, dataStart);
  for (let column = 1; column < inner; column++) {
    let total = 0;
    for (let row = 0; row < count; row++) total += nearest[row]!;
    let target = source.nextDouble() * total;
    let pick = count - 1;
    for (let row = 0; row < count; row++) {
      target -= nearest[row]!;
      if (target < 0 && nearest[row]! > 0) {
        pick = row;
        break;
      }
    }
    centres.set(values.subarray(pick * dataStart, (pick + 1) * dataStart), column * dataStart);
    for (let row = 0; row < count; row++)
      nearest[row] = Math.min(
        nearest[row]!,
        squaredDistance(values, row, centres, column, dataStart),
      );
  }
  return centres;
};

export interface Ckmeans {
  /** The first sorted index of each cluster, with `n` at the end. */
  readonly starts: Int32Array;
}

/**
 * Optimal k-means in one dimension (Wang and Song's Ckmeans.1d.dp) over
 * sorted values: `D[c][i] = min_j D[c−1][j−1] + ssq(j..i)`, each row filled
 * by divide and conquer since the optimal `j` is monotone in `i`.
 */
// fallow-ignore-next-line complexity -- the dynamic programme and its backtrack
export const ckmeans = (sorted: Float64Array, inner: number): Ckmeans => {
  const count = sorted.length;
  const prefix = new Float64Array(count + 1);
  const prefix2 = new Float64Array(count + 1);
  const shift = sorted[Math.floor(count / 2)]!;
  for (let row = 0; row < count; row++) {
    const difference = sorted[row]! - shift;
    prefix[row + 1] = prefix[row]! + difference;
    prefix2[row + 1] = prefix2[row]! + difference * difference;
  }
  /** The within sum of squares of `sorted[j..i]`, inclusive. */
  const ssq = (column: number, row: number): number => {
    const sum = row - column + 1;
    const difference = prefix[row + 1]! - prefix[column]!;
    return Math.max(0, prefix2[row + 1]! - prefix2[column]! - (difference * difference) / sum);
  };
  const cost = Array.from({ length: inner }, () => new Float64Array(count));
  const back = Array.from({ length: inner }, () => new Int32Array(count));
  for (let row = 0; row < count; row++) cost[0]![row] = ssq(0, row);
  const fill = (targetStart: number, lo: number, hi: number, jlo: number, jhi: number): void => {
    if (lo > hi) return;
    const mid = (lo + hi) >> 1;
    let best = Number.POSITIVE_INFINITY;
    let at = Math.max(jlo, targetStart);
    for (let column = Math.max(jlo, targetStart); column <= Math.min(jhi, mid); column++) {
      const sum = cost[targetStart - 1]![column - 1]! + ssq(column, mid);
      if (sum < best) {
        best = sum;
        at = column;
      }
    }
    cost[targetStart]![mid] = best;
    back[targetStart]![mid] = at;
    fill(targetStart, lo, mid - 1, jlo, at);
    fill(targetStart, mid + 1, hi, at, jhi);
  };
  for (let column = 1; column < inner; column++) fill(column, column, count - 1, column, count - 1);
  const starts = new Int32Array(inner + 1);
  starts[inner] = count;
  let end = count - 1;
  for (let column = inner - 1; column >= 0; column--) {
    const innerIndex = column === 0 ? 0 : back[column]![end]!;
    starts[column] = innerIndex;
    end = innerIndex - 1;
  }
  return { starts };
};

export type CovarianceType = "full" | "tied" | "diag" | "spherical";

export interface Mixture {
  readonly weights: Float64Array;
  /** `k × d`. */
  readonly means: Float64Array;
  /** `k` full `d × d` covariances. */
  readonly covariances: Float64Array;
}

const LOG_2PI = Math.log(2 * Math.PI);

/**
 * Each row's log density under each component plus its log weight, into
 * `out` (`n × k`). `None` when a covariance is not positive definite.
 */
const weightedLogDensities = (
  values: Float64Array,
  count: number,
  dataStart: number,
  mixture: Mixture,
  inner: number,
  out: Float64Array,
): boolean => {
  const offDiagonal = new Float64Array(dataStart);
  for (let column = 0; column < inner; column++) {
    const factor = Linalg.cholesky(
      mixture.covariances.subarray(
        column * dataStart * dataStart,
        (column + 1) * dataStart * dataStart,
      ),
      dataStart,
    );
    if (Option.isNone(factor)) return false;
    const value = factor.value;
    let logDet = 0;
    for (let innerIndex = 0; innerIndex < dataStart; innerIndex++)
      logDet += 2 * Math.log(value[innerIndex * dataStart + innerIndex]!);
    const constant = Math.log(mixture.weights[column]!) - 0.5 * (dataStart * LOG_2PI + logDet);
    for (let row = 0; row < count; row++) {
      for (let innerIndex = 0; innerIndex < dataStart; innerIndex++)
        offDiagonal[innerIndex] =
          values[row * dataStart + innerIndex]! - mixture.means[column * dataStart + innerIndex]!;
      Linalg.forwardSubstitute(value, dataStart, offDiagonal);
      let basisStart = 0;
      for (let innerIndex = 0; innerIndex < dataStart; innerIndex++)
        basisStart += offDiagonal[innerIndex]! * offDiagonal[innerIndex]!;
      out[row * inner + column] = constant - 0.5 * basisStart;
    }
  }
  return true;
};

/** Turns weighted log densities into responsibilities in place, returning the log-likelihood. */
const normalise = (log: Float64Array, count: number, inner: number): number => {
  let total = 0;
  for (let row = 0; row < count; row++) {
    let max = Number.NEGATIVE_INFINITY;
    for (let column = 0; column < inner; column++) max = Math.max(max, log[row * inner + column]!);
    let accumulated = 0;
    for (let column = 0; column < inner; column++)
      accumulated += Math.exp(log[row * inner + column]! - max);
    const lse = max + Math.log(accumulated);
    total += lse;
    for (let column = 0; column < inner; column++)
      log[row * inner + column] = Math.exp(log[row * inner + column]! - lse);
  }
  return total;
};

const EPS = 2.220446049250313e-16;

/** The M step, as scikit-learn's: weights, means, then covariances of the given form plus `reg` on the diagonal. */
// fallow-ignore-next-line complexity -- one branch per covariance form
export const maximise = (
  values: Float64Array,
  count: number,
  dataStart: number,
  resp: Float64Array,
  inner: number,
  type: CovarianceType,
  reg: number,
): Mixture => {
  const nk = new Float64Array(inner).fill(10 * EPS);
  for (let row = 0; row < count; row++)
    for (let column = 0; column < inner; column++)
      nk[column] = nk[column]! + resp[row * inner + column]!;
  let total = 0;
  for (let column = 0; column < inner; column++) total += nk[column]!;
  const weights = Float64Array.from(nk, (index) => index / total);
  const means = new Float64Array(inner * dataStart);
  for (let row = 0; row < count; row++)
    for (let column = 0; column < inner; column++) {
      const respEntry = resp[row * inner + column]!;
      for (let innerIndex = 0; innerIndex < dataStart; innerIndex++)
        means[column * dataStart + innerIndex] =
          means[column * dataStart + innerIndex]! +
          respEntry * values[row * dataStart + innerIndex]!;
    }
  for (let column = 0; column < inner; column++)
    for (let innerIndex = 0; innerIndex < dataStart; innerIndex++)
      means[column * dataStart + innerIndex] =
        means[column * dataStart + innerIndex]! / nk[column]!;
  const covariances = new Float64Array(inner * dataStart * dataStart);
  for (let column = 0; column < inner; column++) {
    const block = covariances.subarray(
      column * dataStart * dataStart,
      (column + 1) * dataStart * dataStart,
    );
    for (let row = 0; row < count; row++) {
      const respEntry = resp[row * inner + column]!;
      for (let index = 0; index < dataStart; index++) {
        const ea = values[row * dataStart + index]! - means[column * dataStart + index]!;
        for (let other = 0; other <= index; other++)
          block[index * dataStart + other] =
            block[index * dataStart + other]! +
            respEntry *
              ea *
              (values[row * dataStart + other]! - means[column * dataStart + other]!);
      }
    }
    for (let index = 0; index < dataStart; index++)
      for (let other = 0; other <= index; other++) {
        block[index * dataStart + other] = block[index * dataStart + other]! / nk[column]!;
        block[other * dataStart + index] = block[index * dataStart + other]!;
      }
  }
  if (type === "tied") {
    const pooled = new Float64Array(dataStart * dataStart);
    for (let column = 0; column < inner; column++)
      for (let index = 0; index < dataStart * dataStart; index++)
        pooled[index] =
          pooled[index]! +
          (nk[column]! / total) * covariances[column * dataStart * dataStart + index]!;
    for (let column = 0; column < inner; column++)
      covariances.set(pooled, column * dataStart * dataStart);
  }
  for (let column = 0; column < inner; column++) {
    const block = covariances.subarray(
      column * dataStart * dataStart,
      (column + 1) * dataStart * dataStart,
    );
    if (type === "diag" || type === "spherical") {
      let mean = 0;
      for (let index = 0; index < dataStart; index++)
        mean += block[index * dataStart + index]! / dataStart;
      for (let index = 0; index < dataStart; index++)
        for (let other = 0; other < dataStart; other++)
          if (index !== other) block[index * dataStart + other] = 0;
      if (type === "spherical")
        for (let index = 0; index < dataStart; index++) block[index * dataStart + index] = mean;
    }
    for (let index = 0; index < dataStart; index++)
      block[index * dataStart + index] = block[index * dataStart + index]! + reg;
  }
  return { weights, means, covariances };
};

export interface Em {
  readonly mixture: Mixture;
  /** `n × k`. */
  readonly responsibilities: Float64Array;
  readonly logLikelihood: number;
  readonly iterations: number;
  readonly converged: boolean;
}

/**
 * EM from `start` until the mean log-likelihood changes by less than
 * `tolerance`, then a last E step so the responsibilities match the
 * returned parameters. `None` when a covariance collapses.
 */
export const em = (
  values: Float64Array,
  count: number,
  dataStart: number,
  start: Mixture,
  inner: number,
  type: CovarianceType,
  reg: number,
  tolerance: number,
  maxIterations: number,
): Option.Option<Em> => {
  const resp = new Float64Array(count * inner);
  let mixture = start;
  let previous = Number.NEGATIVE_INFINITY;
  let iterations = 0;
  let converged = false;
  while (iterations < maxIterations) {
    if (!weightedLogDensities(values, count, dataStart, mixture, inner, resp)) return Option.none();
    const current = normalise(resp, count, inner) / count;
    iterations++;
    mixture = maximise(values, count, dataStart, resp, inner, type, reg);
    if (Math.abs(current - previous) < tolerance) {
      converged = true;
      break;
    }
    previous = current;
  }
  if (!weightedLogDensities(values, count, dataStart, mixture, inner, resp)) return Option.none();
  const logLikelihood = normalise(resp, count, inner);
  return Option.some({ mixture, responsibilities: resp, logLikelihood, iterations, converged });
};
