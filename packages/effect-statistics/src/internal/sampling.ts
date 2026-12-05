/**
 * The sampling kernels: each draws from a source of doubles in `[0, 1)` and
 * assumes its parameters were validated by the public constructor. @internal
 */
import { logGamma } from "./special.ts";

/** A source of uniform doubles in `[0, 1)`. @internal */
export interface Uniform {
  nextDouble(): number;
}

/** A writable array of numbers: any typed array or a plain array. @internal */
export interface Writable {
  readonly length: number;
  [index: number]: number;
}

const TWO_PI = 2 * Math.PI;

/** One standard normal by Box–Muller (`1 - u` keeps the logarithm finite). @internal */
export const standardNormal = (u: Uniform): number =>
  Math.sqrt(-2 * Math.log(1 - u.nextDouble())) * Math.cos(TWO_PI * u.nextDouble());

/** Fills `out` with `mean + sd · N(0, 1)`, using both values of each Box–Muller pair. @internal */
export const fillNormal = (u: Uniform, out: Writable, mean: number, sd: number): void => {
  const n = out.length;
  let i = 0;
  for (; i + 1 < n; i += 2) {
    const r = sd * Math.sqrt(-2 * Math.log(1 - u.nextDouble()));
    const theta = TWO_PI * u.nextDouble();
    out[i] = mean + r * Math.cos(theta);
    out[i + 1] = mean + r * Math.sin(theta);
  }
  if (i < n) out[i] = mean + sd * standardNormal(u);
};

/**
 * One draw from Gamma(shape, 1): Marsaglia and Tsang's method for
 * `shape >= 1`, boosted by `U^(1/shape)` below 1. @internal
 */
export const standardGamma = (u: Uniform, shape: number): number => {
  if (shape < 1) return standardGamma(u, shape + 1) * Math.pow(1 - u.nextDouble(), 1 / shape);
  const d = shape - 1 / 3;
  const c = 1 / Math.sqrt(9 * d);
  for (;;) {
    let x: number;
    let v: number;
    do {
      x = standardNormal(u);
      v = 1 + c * x;
    } while (v <= 0);
    v = v * v * v;
    const w = 1 - u.nextDouble();
    const x2 = x * x;
    if (w < 1 - 0.0331 * x2 * x2) return d * v;
    if (Math.log(w) < 0.5 * x2 + d * (1 - v + Math.log(v))) return d * v;
  }
};

/**
 * One draw from Beta(a, b): Jöhnk's method (in log space when both powers
 * underflow) when both parameters are at most 1, else a ratio of gammas. @internal
 */
export const beta = (u: Uniform, a: number, b: number): number => {
  if (a <= 1 && b <= 1) {
    for (;;) {
      const logX = Math.log(1 - u.nextDouble()) / a;
      const logY = Math.log(1 - u.nextDouble()) / b;
      const x = Math.exp(logX);
      const y = Math.exp(logY);
      if (x + y <= 1) {
        if (x + y > 0) return x / (x + y);
        const m = Math.max(logX, logY);
        const lx = logX - m;
        return Math.exp(lx - Math.log(Math.exp(lx) + Math.exp(logY - m)));
      }
    }
  }
  const x = standardGamma(u, a);
  return x / (x + standardGamma(u, b));
};

/** Inversion by sequential search (BINV), for `n · p` below about 30 and `p <= 0.5`. @internal */
const binomialInversion = (u: Uniform, n: number, p: number): number => {
  const q = 1 - p;
  const s = p / q;
  const a = (n + 1) * s;
  for (;;) {
    let r = Math.pow(q, n);
    let v = u.nextDouble();
    let x = 0;
    while (v > r) {
      v -= r;
      x++;
      if (x > n) break;
      r *= a / x - s;
    }
    if (x <= n) return x;
  }
};

/**
 * One draw from Binomial(n, p). Large `n` is split by beta-distributed order
 * statistics (Knuth, TAOCP 3.4.1) until inversion is cheap: exact, and
 * `O(log n)` betas. @internal
 */
export const binomial = (u: Uniform, nIn: number, pIn: number): number => {
  let n = nIn;
  let p = pIn;
  let k = 0;
  while (n * Math.min(p, 1 - p) >= 30) {
    const a = 1 + Math.floor(n / 2);
    const b = n + 1 - a;
    const x = beta(u, a, b);
    if (x >= p) {
      n = a - 1;
      p /= x;
    } else {
      k += a;
      n = b - 1;
      p = (p - x) / (1 - x);
    }
  }
  if (n === 0 || p <= 0) return k;
  if (p >= 1) return k + n;
  return p <= 0.5 ? k + binomialInversion(u, n, p) : k + n - binomialInversion(u, n, 1 - p);
};

/** Poisson by multiplying uniforms (Knuth), for small means. @internal */
const poissonMultiplication = (u: Uniform, lambda: number): number => {
  const limit = Math.exp(-lambda);
  let k = 0;
  let product = 1 - u.nextDouble();
  while (product > limit) {
    k++;
    product *= 1 - u.nextDouble();
  }
  return k;
};

/** Poisson by transformed rejection with squeeze (Hörmann's PTRS), for means of 10 and more. @internal */
const poissonPtrs = (u: Uniform, lambda: number): number => {
  const slam = Math.sqrt(lambda);
  const logLambda = Math.log(lambda);
  const b = 0.931 + 2.53 * slam;
  const a = -0.059 + 0.02483 * b;
  const invAlpha = 1.1239 + 1.1328 / (b - 3.4);
  const vr = 0.9277 - 3.6224 / (b - 2);
  for (;;) {
    const U = u.nextDouble() - 0.5;
    const V = u.nextDouble();
    const us = 0.5 - Math.abs(U);
    const k = Math.floor(((2 * a) / us + b) * U + lambda + 0.43);
    if (us >= 0.07 && V <= vr) return k;
    if (k < 0 || (us < 0.013 && V > us)) continue;
    if (
      Math.log(V) + Math.log(invAlpha) - Math.log(a / (us * us) + b) <=
      -lambda + k * logLambda - logGamma(k + 1)
    ) {
      return k;
    }
  }
};

/** One draw from Poisson(lambda). @internal */
export const poisson = (u: Uniform, lambda: number): number =>
  lambda === 0 ? 0 : lambda < 10 ? poissonMultiplication(u, lambda) : poissonPtrs(u, lambda);

/** An alias table (Vose): `probability[i]` keeps `i`, otherwise `alias[i]`. @internal */
export interface AliasTable {
  readonly probability: Float64Array;
  readonly alias: Uint32Array;
}

/** Builds Vose's alias table from non-negative weights with a positive, finite sum. @internal */
export const aliasTable = (weights: ArrayLike<number>, total: number): AliasTable => {
  const n = weights.length;
  const probability = new Float64Array(n);
  const alias = new Uint32Array(n);
  const scaled = new Float64Array(n);
  const small = new Uint32Array(n);
  const large = new Uint32Array(n);
  let s = 0;
  let l = 0;
  for (let i = 0; i < n; i++) {
    scaled[i] = (weights[i]! * n) / total;
    if (scaled[i]! < 1) small[s++] = i;
    else large[l++] = i;
  }
  while (s > 0 && l > 0) {
    const less = small[--s]!;
    const more = large[--l]!;
    probability[less] = scaled[less]!;
    alias[less] = more;
    scaled[more] = scaled[more]! + scaled[less]! - 1;
    if (scaled[more]! < 1) small[s++] = more;
    else large[l++] = more;
  }
  while (l > 0) probability[large[--l]!] = 1;
  while (s > 0) probability[small[--s]!] = 1;
  return { probability, alias };
};

/** One index from an alias table, from a single double (its integer and fractional parts). @internal */
export const aliasSample = (u: Uniform, table: AliasTable): number => {
  const n = table.probability.length;
  const x = u.nextDouble() * n;
  // `nextDouble() * n` can round up to `n` itself for some `n`.
  const i = Math.min(Math.floor(x), n - 1);
  return x - i < table.probability[i]! ? i : table.alias[i]!;
};

/**
 * Fills `out` with one Dirichlet(alpha) draw: normalised gammas, or beta
 * stick-breaking when every `alpha` is below 0.1 (where the gammas can all
 * underflow to 0), as NumPy does. @internal
 */
export const dirichlet = (u: Uniform, alpha: ArrayLike<number>, out: Writable): void => {
  const k = alpha.length;
  let maxAlpha = 0;
  for (let i = 0; i < k; i++) maxAlpha = Math.max(maxAlpha, alpha[i]!);
  if (maxAlpha < 0.1) {
    let remainingAlpha = 0;
    for (let i = 0; i < k; i++) remainingAlpha += alpha[i]!;
    let remaining = 1;
    for (let i = 0; i < k - 1; i++) {
      remainingAlpha -= alpha[i]!;
      const x = remaining * beta(u, alpha[i]!, remainingAlpha);
      out[i] = x;
      remaining -= x;
    }
    out[k - 1] = Math.max(remaining, 0);
    return;
  }
  let sum = 0;
  for (let i = 0; i < k; i++) {
    const g = standardGamma(u, alpha[i]!);
    out[i] = g;
    sum += g;
  }
  for (let i = 0; i < k; i++) out[i] = out[i]! / sum;
};

/** Fills `out` with draws of `draw`. @internal */
export const fillWith = (out: Writable, draw: () => number): void => {
  for (let i = 0; i < out.length; i++) out[i] = draw();
};

/** Applies `f` to every element of `out` in place. @internal */
export const mapInPlace = (out: Writable, f: (x: number) => number): void => {
  for (let i = 0; i < out.length; i++) out[i] = f(out[i]!);
};
