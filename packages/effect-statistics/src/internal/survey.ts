/**
 * Design-based variance kernels after R's `survey`: the with-replacement
 * (ultimate cluster) linearisation variance of PSU totals within strata,
 * replicate-weight variance, and the replicate weights themselves
 * (JK1, JKn, BRR and the Rao–Wu rescaled bootstrap).
 *
 * @internal
 */

import * as MutableHashMap from "effect/MutableHashMap";
import * as Option from "effect/Option";

/** Each label's index in order of first appearance. */
export const indices = (labels: ReadonlyArray<string>): Int32Array => {
  const seen = MutableHashMap.empty<string, number>();
  return Int32Array.from(labels, (key) =>
    Option.getOrElse(MutableHashMap.get(seen, key), () => {
      const index = MutableHashMap.size(seen);
      MutableHashMap.set(seen, key, index);
      return index;
    }),
  );
};

/** Rows grouped into strata and primary sampling units. */
export interface Layout {
  readonly n: number;
  /** Row → PSU index. */
  readonly psu: Int32Array;
  /** PSU → stratum index. */
  readonly psuStratum: Int32Array;
  readonly psus: number;
  readonly strata: number;
  /** PSUs sampled in each stratum. */
  readonly sampled: Int32Array;
  /** Each stratum's sampling fraction, `0` without a finite population correction. */
  readonly fraction: Float64Array;
}

/**
 * `Σₕ (1 − fₕ) nₕ/(nₕ − 1) Σⱼ (tₕⱼ − t̄ₕ)(tₕⱼ − t̄ₕ)ᵀ` over the PSU totals `t`
 * of the influence values `z` (`n × k`). A stratum with one PSU adds
 * nothing (it is `"remove"`d; constructing the design rejects it otherwise).
 */
export const linearised = (layout: Layout, z: Float64Array, k: number): Float64Array => {
  const { psu, psuStratum, psus, sampled, strata } = layout;
  const totals = new Float64Array(psus * k);
  for (let i = 0; i < layout.n; i++)
    for (let a = 0; a < k; a++) totals[psu[i]! * k + a] = totals[psu[i]! * k + a]! + z[i * k + a]!;
  const means = new Float64Array(strata * k);
  for (let j = 0; j < psus; j++) {
    const h = psuStratum[j]!;
    for (let a = 0; a < k; a++)
      means[h * k + a] = means[h * k + a]! + totals[j * k + a]! / sampled[h]!;
  }
  const out = new Float64Array(k * k);
  for (let j = 0; j < psus; j++) {
    const h = psuStratum[j]!;
    const nh = sampled[h]!;
    if (nh < 2) continue;
    const scale = ((1 - layout.fraction[h]!) * nh) / (nh - 1);
    for (let a = 0; a < k; a++) {
      const da = totals[j * k + a]! - means[h * k + a]!;
      for (let b = 0; b < k; b++)
        out[a * k + b] = out[a * k + b]! + scale * da * (totals[j * k + b]! - means[h * k + b]!);
    }
  }
  return out;
};

/** `scale · Σᵣ rscaleᵣ (θᵣ − θ̄)(θᵣ − θ̄)ᵀ` over replicate estimates `thetas` (`R × k`). */
export const replicated = (
  thetas: Float64Array,
  k: number,
  scale: number,
  rscales: Float64Array,
): Float64Array => {
  const r = rscales.length;
  const mean = new Float64Array(k);
  for (let s = 0; s < r; s++)
    for (let a = 0; a < k; a++) mean[a] = mean[a]! + thetas[s * k + a]! / r;
  const out = new Float64Array(k * k);
  for (let s = 0; s < r; s++)
    for (let a = 0; a < k; a++) {
      const da = thetas[s * k + a]! - mean[a]!;
      for (let b = 0; b < k; b++)
        out[a * k + b] =
          out[a * k + b]! + scale * rscales[s]! * da * (thetas[s * k + b]! - mean[b]!);
    }
  return out;
};

/** Replicate weights, `R × n`, with their scale factors. */
export interface Replicates {
  readonly weights: Float64Array;
  readonly count: number;
  readonly scale: number;
  readonly rscales: Float64Array;
}

/** Delete-one-PSU jackknife within strata (JKn); with one stratum and `pooled`, JK1. */
export const jackknife = (layout: Layout, w: Float64Array, pooled: boolean): Replicates => {
  const { n, psu, psuStratum, psus, sampled } = layout;
  const weights = new Float64Array(psus * n);
  const rscales = new Float64Array(psus);
  for (let j = 0; j < psus; j++) {
    const h = psuStratum[j]!;
    const nh = sampled[h]!;
    rscales[j] = pooled ? 1 : ((nh - 1) / nh) * (1 - layout.fraction[h]!);
    for (let i = 0; i < n; i++) {
      const own = psu[i]!;
      weights[j * n + i] = own === j ? 0 : psuStratum[own] === h ? (w[i]! * nh) / (nh - 1) : w[i]!;
    }
  }
  const n0 = sampled[0]!;
  return {
    weights,
    count: psus,
    scale: pooled ? ((n0 - 1) / n0) * (1 - layout.fraction[0]!) : 1,
    rscales,
  };
};

/** The Sylvester–Hadamard matrix of the smallest power-of-two order above `m`, as ±1 rows. */
const hadamard = (m: number): Array<Int8Array> => {
  let h: Array<Int8Array> = [Int8Array.of(1)];
  while (h.length <= m) {
    const size = h.length;
    h = Array.from({ length: 2 * size }, (_, i) => {
      const row = new Int8Array(2 * size);
      const top = h[i % size]!;
      for (let j = 0; j < size; j++) {
        row[j] = top[j]!;
        row[size + j] = i < size ? top[j]! : -top[j]!;
      }
      return row;
    });
  }
  return h;
};

/**
 * Balanced repeated replication for two PSUs per stratum: replicate `r`
 * doubles stratum `h`'s first or second PSU by the sign of Hadamard entry
 * `(r, h + 1)`, the first column (all ones) skipped.
 */
export const brr = (layout: Layout, w: Float64Array): Replicates => {
  const { n, psu, psuStratum, strata } = layout;
  const h = hadamard(strata);
  const count = h.length;
  // The first PSU seen in each stratum is its "first".
  const first = new Int32Array(strata).fill(-1);
  for (let i = 0; i < n; i++)
    if (first[psuStratum[psu[i]!]!] === -1) first[psuStratum[psu[i]!]!] = psu[i]!;
  const weights = new Float64Array(count * n);
  for (let r = 0; r < count; r++)
    for (let i = 0; i < n; i++) {
      const s = psuStratum[psu[i]!]!;
      const keepFirst = h[r]![s + 1]! > 0;
      weights[r * n + i] = (psu[i] === first[s]) === keepFirst ? 2 * w[i]! : 0;
    }
  return { weights, count, scale: 1 / count, rscales: new Float64Array(count).fill(1) };
};

/**
 * The Rao–Wu rescaled bootstrap: each replicate draws `nₕ − 1` of stratum
 * `h`'s PSUs with replacement and multiplies each PSU's weights by
 * `nₕ/(nₕ − 1)` times its count.
 */
export const bootstrap = (
  layout: Layout,
  w: Float64Array,
  count: number,
  next: () => number,
): Replicates => {
  const { n, psu, psuStratum, psus, sampled, strata } = layout;
  const members: Array<Array<number>> = Array.from({ length: strata }, () => []);
  for (let j = 0; j < psus; j++) members[psuStratum[j]!]!.push(j);
  const weights = new Float64Array(count * n);
  const multiplier = new Float64Array(psus);
  for (let r = 0; r < count; r++) {
    multiplier.fill(0);
    for (let s = 0; s < strata; s++) {
      const group = members[s]!;
      const nh = sampled[s]!;
      for (let d = 0; d < nh - 1; d++) {
        const j = group[Math.floor(next() * nh)]!;
        multiplier[j] = multiplier[j]! + nh / (nh - 1);
      }
    }
    for (let i = 0; i < n; i++) weights[r * n + i] = w[i]! * multiplier[psu[i]!]!;
  }
  return { weights, count, scale: 1 / (count - 1), rscales: new Float64Array(count).fill(1) };
};
