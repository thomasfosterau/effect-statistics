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
export const linearised = (layout: Layout, scores: Float64Array, count: number): Float64Array => {
  const { psu, psuStratum, psus, sampled, strata } = layout;
  const totals = new Float64Array(psus * count);
  for (let row = 0; row < layout.n; row++)
    for (let index = 0; index < count; index++)
      totals[psu[row]! * count + index] =
        totals[psu[row]! * count + index]! + scores[row * count + index]!;
  const means = new Float64Array(strata * count);
  for (let column = 0; column < psus; column++) {
    const psuStratumEntry = psuStratum[column]!;
    for (let index = 0; index < count; index++)
      means[psuStratumEntry * count + index] =
        means[psuStratumEntry * count + index]! +
        totals[column * count + index]! / sampled[psuStratumEntry]!;
  }
  const out = new Float64Array(count * count);
  for (let column = 0; column < psus; column++) {
    const psuStratumEntry = psuStratum[column]!;
    const nh = sampled[psuStratumEntry]!;
    if (nh < 2) continue;
    const scale = ((1 - layout.fraction[psuStratumEntry]!) * nh) / (nh - 1);
    for (let index = 0; index < count; index++) {
      const da = totals[column * count + index]! - means[psuStratumEntry * count + index]!;
      for (let other = 0; other < count; other++)
        out[index * count + other] =
          out[index * count + other]! +
          scale * da * (totals[column * count + other]! - means[psuStratumEntry * count + other]!);
    }
  }
  return out;
};

/** `scale · Σᵣ rscaleᵣ (θᵣ − θ̄)(θᵣ − θ̄)ᵀ` over replicate estimates `thetas` (`R × k`). */
export const replicated = (
  thetas: Float64Array,
  count: number,
  scale: number,
  rscales: Float64Array,
): Float64Array => {
  const length = rscales.length;
  const mean = new Float64Array(count);
  for (let step = 0; step < length; step++)
    for (let index = 0; index < count; index++)
      mean[index] = mean[index]! + thetas[step * count + index]! / length;
  const out = new Float64Array(count * count);
  for (let step = 0; step < length; step++)
    for (let index = 0; index < count; index++) {
      const da = thetas[step * count + index]! - mean[index]!;
      for (let other = 0; other < count; other++)
        out[index * count + other] =
          out[index * count + other]! +
          scale * rscales[step]! * da * (thetas[step * count + other]! - mean[other]!);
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
export const jackknife = (layout: Layout, values: Float64Array, pooled: boolean): Replicates => {
  const { n: count, psu, psuStratum, psus, sampled } = layout;
  const weights = new Float64Array(psus * count);
  const rscales = new Float64Array(psus);
  for (let column = 0; column < psus; column++) {
    const psuStratumEntry = psuStratum[column]!;
    const nh = sampled[psuStratumEntry]!;
    rscales[column] = pooled ? 1 : ((nh - 1) / nh) * (1 - layout.fraction[psuStratumEntry]!);
    for (let row = 0; row < count; row++) {
      const own = psu[row]!;
      weights[column * count + row] =
        own === column
          ? 0
          : psuStratum[own] === psuStratumEntry
            ? (values[row]! * nh) / (nh - 1)
            : values[row]!;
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
const hadamard = (value: number): Array<Int8Array> => {
  let hessian: Array<Int8Array> = [Int8Array.of(1)];
  while (hessian.length <= value) {
    const size = hessian.length;
    hessian = Array.from({ length: 2 * size }, (_, index) => {
      const row = new Int8Array(2 * size);
      const top = hessian[index % size]!;
      for (let column = 0; column < size; column++) {
        row[column] = top[column]!;
        row[size + column] = index < size ? top[column]! : -top[column]!;
      }
      return row;
    });
  }
  return hessian;
};

/**
 * Balanced repeated replication for two PSUs per stratum: replicate `r`
 * doubles stratum `h`'s first or second PSU by the sign of Hadamard entry
 * `(r, h + 1)`, the first column (all ones) skipped.
 */
export const brr = (layout: Layout, values: Float64Array): Replicates => {
  const { n: total, psu, psuStratum, strata } = layout;
  const hadamardResult = hadamard(strata);
  const count = hadamardResult.length;
  // The first PSU seen in each stratum is its "first".
  const first = new Int32Array(strata).fill(-1);
  for (let row = 0; row < total; row++)
    if (first[psuStratum[psu[row]!]!] === -1) first[psuStratum[psu[row]!]!] = psu[row]!;
  const weights = new Float64Array(count * total);
  for (let row = 0; row < count; row++)
    for (let index = 0; index < total; index++) {
      const psuStratumEntry = psuStratum[psu[index]!]!;
      const keepFirst = hadamardResult[row]![psuStratumEntry + 1]! > 0;
      weights[row * total + index] =
        (psu[index] === first[psuStratumEntry]) === keepFirst ? 2 * values[index]! : 0;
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
  values: Float64Array,
  count: number,
  next: () => number,
): Replicates => {
  const { n: total, psu, psuStratum, psus, sampled, strata } = layout;
  const members: Array<Array<number>> = Array.from({ length: strata }, () => []);
  for (let column = 0; column < psus; column++) members[psuStratum[column]!]!.push(column);
  const weights = new Float64Array(count * total);
  const multiplier = new Float64Array(psus);
  for (let row = 0; row < count; row++) {
    multiplier.fill(0);
    for (let step = 0; step < strata; step++) {
      const group = members[step]!;
      const nh = sampled[step]!;
      for (let depth = 0; depth < nh - 1; depth++) {
        const groupEntry = group[Math.floor(next() * nh)]!;
        multiplier[groupEntry] = multiplier[groupEntry]! + nh / (nh - 1);
      }
    }
    for (let index = 0; index < total; index++)
      weights[row * total + index] = values[index]! * multiplier[psu[index]!]!;
  }
  return { weights, count, scale: 1 / (count - 1), rscales: new Float64Array(count).fill(1) };
};
