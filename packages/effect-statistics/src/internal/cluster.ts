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
  x: Float64Array,
  i: number,
  c: Float64Array,
  k: number,
  d: number,
): number => {
  let s = 0;
  for (let j = 0; j < d; j++) {
    const e = x[i * d + j]! - c[k * d + j]!;
    s += e * e;
  }
  return s;
};

/** Each row's nearest centre and its squared distance. */
const assign = (
  x: Float64Array,
  n: number,
  d: number,
  centres: Float64Array,
  k: number,
  labels: Int32Array,
  distances: Float64Array,
) => {
  for (let i = 0; i < n; i++) {
    let best = 0;
    let bestDistance = Number.POSITIVE_INFINITY;
    for (let c = 0; c < k; c++) {
      const s = squaredDistance(x, i, centres, c, d);
      if (s < bestDistance) {
        bestDistance = s;
        best = c;
      }
    }
    labels[i] = best;
    distances[i] = bestDistance;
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
  x: Float64Array,
  n: number,
  d: number,
  start: Float64Array,
  k: number,
  maxIterations: number,
): KMeans => {
  const centres = Float64Array.from(start);
  const labels = new Int32Array(n).fill(-1);
  const next = new Int32Array(n);
  const distances = new Float64Array(n);
  const sizes = new Float64Array(k);
  let iterations = 0;
  let converged = false;
  while (iterations < maxIterations) {
    assign(x, n, d, centres, k, next, distances);
    iterations++;
    let changed = false;
    for (let i = 0; i < n; i++) if (next[i] !== labels[i]) changed = true;
    labels.set(next);
    if (!changed && iterations > 1) {
      converged = true;
      break;
    }
    centres.fill(0);
    sizes.fill(0);
    for (let i = 0; i < n; i++) {
      const c = labels[i]!;
      sizes[c] = sizes[c]! + 1;
      for (let j = 0; j < d; j++) centres[c * d + j] = centres[c * d + j]! + x[i * d + j]!;
    }
    for (let c = 0; c < k; c++) {
      if (sizes[c]! > 0) {
        for (let j = 0; j < d; j++) centres[c * d + j] = centres[c * d + j]! / sizes[c]!;
        continue;
      }
      let far = 0;
      for (let i = 1; i < n; i++) if (distances[i]! > distances[far]!) far = i;
      for (let j = 0; j < d; j++) centres[c * d + j] = x[far * d + j]!;
      distances[far] = 0;
    }
  }
  assign(x, n, d, centres, k, labels, distances);
  sizes.fill(0);
  let inertia = 0;
  for (let i = 0; i < n; i++) {
    sizes[labels[i]!] = sizes[labels[i]!]! + 1;
    inertia += distances[i]!;
  }
  return { centres, labels, sizes, inertia, iterations, converged };
};

/** k-means++ seeding (Arthur and Vassilvitskii): each centre drawn in proportion to squared distance. */
export const plusPlus = (
  x: Float64Array,
  n: number,
  d: number,
  k: number,
  source: Source,
): Float64Array => {
  const centres = new Float64Array(k * d);
  const first = Math.min(n - 1, Math.floor(source.nextDouble() * n));
  centres.set(x.subarray(first * d, (first + 1) * d));
  const nearest = new Float64Array(n);
  for (let i = 0; i < n; i++) nearest[i] = squaredDistance(x, i, centres, 0, d);
  for (let c = 1; c < k; c++) {
    let total = 0;
    for (let i = 0; i < n; i++) total += nearest[i]!;
    let target = source.nextDouble() * total;
    let pick = n - 1;
    for (let i = 0; i < n; i++) {
      target -= nearest[i]!;
      if (target < 0 && nearest[i]! > 0) {
        pick = i;
        break;
      }
    }
    centres.set(x.subarray(pick * d, (pick + 1) * d), c * d);
    for (let i = 0; i < n; i++)
      nearest[i] = Math.min(nearest[i]!, squaredDistance(x, i, centres, c, d));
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
export const ckmeans = (sorted: Float64Array, k: number): Ckmeans => {
  const n = sorted.length;
  const prefix = new Float64Array(n + 1);
  const prefix2 = new Float64Array(n + 1);
  const shift = sorted[Math.floor(n / 2)]!;
  for (let i = 0; i < n; i++) {
    const v = sorted[i]! - shift;
    prefix[i + 1] = prefix[i]! + v;
    prefix2[i + 1] = prefix2[i]! + v * v;
  }
  /** The within sum of squares of `sorted[j..i]`, inclusive. */
  const ssq = (j: number, i: number): number => {
    const m = i - j + 1;
    const s = prefix[i + 1]! - prefix[j]!;
    return Math.max(0, prefix2[i + 1]! - prefix2[j]! - (s * s) / m);
  };
  const cost = Array.from({ length: k }, () => new Float64Array(n));
  const back = Array.from({ length: k }, () => new Int32Array(n));
  for (let i = 0; i < n; i++) cost[0]![i] = ssq(0, i);
  const fill = (c: number, lo: number, hi: number, jlo: number, jhi: number): void => {
    if (lo > hi) return;
    const mid = (lo + hi) >> 1;
    let best = Number.POSITIVE_INFINITY;
    let at = Math.max(jlo, c);
    for (let j = Math.max(jlo, c); j <= Math.min(jhi, mid); j++) {
      const v = cost[c - 1]![j - 1]! + ssq(j, mid);
      if (v < best) {
        best = v;
        at = j;
      }
    }
    cost[c]![mid] = best;
    back[c]![mid] = at;
    fill(c, lo, mid - 1, jlo, at);
    fill(c, mid + 1, hi, at, jhi);
  };
  for (let c = 1; c < k; c++) fill(c, c, n - 1, c, n - 1);
  const starts = new Int32Array(k + 1);
  starts[k] = n;
  let end = n - 1;
  for (let c = k - 1; c >= 0; c--) {
    const j = c === 0 ? 0 : back[c]![end]!;
    starts[c] = j;
    end = j - 1;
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
  x: Float64Array,
  n: number,
  d: number,
  m: Mixture,
  k: number,
  out: Float64Array,
): boolean => {
  const e = new Float64Array(d);
  for (let c = 0; c < k; c++) {
    const factor = Linalg.cholesky(m.covariances.subarray(c * d * d, (c + 1) * d * d), d);
    if (Option.isNone(factor)) return false;
    const l = factor.value;
    let logDet = 0;
    for (let j = 0; j < d; j++) logDet += 2 * Math.log(l[j * d + j]!);
    const constant = Math.log(m.weights[c]!) - 0.5 * (d * LOG_2PI + logDet);
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < d; j++) e[j] = x[i * d + j]! - m.means[c * d + j]!;
      Linalg.forwardSubstitute(l, d, e);
      let q = 0;
      for (let j = 0; j < d; j++) q += e[j]! * e[j]!;
      out[i * k + c] = constant - 0.5 * q;
    }
  }
  return true;
};

/** Turns weighted log densities into responsibilities in place, returning the log-likelihood. */
const normalise = (log: Float64Array, n: number, k: number): number => {
  let total = 0;
  for (let i = 0; i < n; i++) {
    let max = Number.NEGATIVE_INFINITY;
    for (let c = 0; c < k; c++) max = Math.max(max, log[i * k + c]!);
    let s = 0;
    for (let c = 0; c < k; c++) s += Math.exp(log[i * k + c]! - max);
    const lse = max + Math.log(s);
    total += lse;
    for (let c = 0; c < k; c++) log[i * k + c] = Math.exp(log[i * k + c]! - lse);
  }
  return total;
};

const EPS = 2.220446049250313e-16;

/** The M step, as scikit-learn's: weights, means, then covariances of the given form plus `reg` on the diagonal. */
// fallow-ignore-next-line complexity -- one branch per covariance form
export const maximise = (
  x: Float64Array,
  n: number,
  d: number,
  resp: Float64Array,
  k: number,
  type: CovarianceType,
  reg: number,
): Mixture => {
  const nk = new Float64Array(k).fill(10 * EPS);
  for (let i = 0; i < n; i++) for (let c = 0; c < k; c++) nk[c] = nk[c]! + resp[i * k + c]!;
  let total = 0;
  for (let c = 0; c < k; c++) total += nk[c]!;
  const weights = Float64Array.from(nk, (v) => v / total);
  const means = new Float64Array(k * d);
  for (let i = 0; i < n; i++)
    for (let c = 0; c < k; c++) {
      const r = resp[i * k + c]!;
      for (let j = 0; j < d; j++) means[c * d + j] = means[c * d + j]! + r * x[i * d + j]!;
    }
  for (let c = 0; c < k; c++)
    for (let j = 0; j < d; j++) means[c * d + j] = means[c * d + j]! / nk[c]!;
  const covariances = new Float64Array(k * d * d);
  for (let c = 0; c < k; c++) {
    const block = covariances.subarray(c * d * d, (c + 1) * d * d);
    for (let i = 0; i < n; i++) {
      const r = resp[i * k + c]!;
      for (let a = 0; a < d; a++) {
        const ea = x[i * d + a]! - means[c * d + a]!;
        for (let b = 0; b <= a; b++)
          block[a * d + b] = block[a * d + b]! + r * ea * (x[i * d + b]! - means[c * d + b]!);
      }
    }
    for (let a = 0; a < d; a++)
      for (let b = 0; b <= a; b++) {
        block[a * d + b] = block[a * d + b]! / nk[c]!;
        block[b * d + a] = block[a * d + b]!;
      }
  }
  if (type === "tied") {
    const pooled = new Float64Array(d * d);
    for (let c = 0; c < k; c++)
      for (let a = 0; a < d * d; a++)
        pooled[a] = pooled[a]! + (nk[c]! / total) * covariances[c * d * d + a]!;
    for (let c = 0; c < k; c++) covariances.set(pooled, c * d * d);
  }
  for (let c = 0; c < k; c++) {
    const block = covariances.subarray(c * d * d, (c + 1) * d * d);
    if (type === "diag" || type === "spherical") {
      let mean = 0;
      for (let a = 0; a < d; a++) mean += block[a * d + a]! / d;
      for (let a = 0; a < d; a++) for (let b = 0; b < d; b++) if (a !== b) block[a * d + b] = 0;
      if (type === "spherical") for (let a = 0; a < d; a++) block[a * d + a] = mean;
    }
    for (let a = 0; a < d; a++) block[a * d + a] = block[a * d + a]! + reg;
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
  x: Float64Array,
  n: number,
  d: number,
  start: Mixture,
  k: number,
  type: CovarianceType,
  reg: number,
  tolerance: number,
  maxIterations: number,
): Option.Option<Em> => {
  const resp = new Float64Array(n * k);
  let mixture = start;
  let previous = Number.NEGATIVE_INFINITY;
  let iterations = 0;
  let converged = false;
  while (iterations < maxIterations) {
    if (!weightedLogDensities(x, n, d, mixture, k, resp)) return Option.none();
    const current = normalise(resp, n, k) / n;
    iterations++;
    mixture = maximise(x, n, d, resp, k, type, reg);
    if (Math.abs(current - previous) < tolerance) {
      converged = true;
      break;
    }
    previous = current;
  }
  if (!weightedLogDensities(x, n, d, mixture, k, resp)) return Option.none();
  const logLikelihood = normalise(resp, n, k);
  return Option.some({ mixture, responsibilities: resp, logLikelihood, iterations, converged });
};
