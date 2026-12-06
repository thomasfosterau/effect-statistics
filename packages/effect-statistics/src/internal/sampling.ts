/**
 * The sampling kernels: each draws from a source of doubles in `[0, 1)` and
 * assumes its parameters were validated by the public constructor. @internal
 */
import { logBinomialRaw, logGamma } from "./special.ts";

/** A source of uniform doubles in `[0, 1)`. @internal */
export interface Uniform {
  nextDouble(): number;
}

/** A writable array of numbers: any typed array or a plain array. @internal */
export interface Writable {
  readonly length: number;
  [index: number]: number;
}

// The ziggurat's base-layer edge and the area of each of its 256 layers.
const ZIGGURAT_R = 3.6541528853610088;
const ZIGGURAT_V = 0.00492867323399;
const LAYERS = 256;

/** The ziggurat's layer edges `x` (`x[0]` the base layer's equivalent width) and `f = φ(x)` unnormalised. */
const zigguratTables = () => {
  const x = new Float64Array(LAYERS + 1);
  const f = new Float64Array(LAYERS + 1);
  const density = (t: number) => Math.exp(-0.5 * t * t);
  x[0] = ZIGGURAT_V / density(ZIGGURAT_R);
  x[1] = ZIGGURAT_R;
  for (let i = 1; i < LAYERS - 1; i++)
    x[i + 1] = Math.sqrt(-2 * Math.log(ZIGGURAT_V / x[i]! + density(x[i]!)));
  x[LAYERS] = 0;
  for (let i = 0; i <= LAYERS; i++) f[i] = density(x[i]!);
  return { x, f };
};
const { x: ZX, f: ZF } = zigguratTables();

/**
 * One standard normal by Marsaglia and Tsang's ziggurat (256 layers, as
 * NumPy): one uniform supplies the layer, the sign and the abscissa (44
 * bits), and about 99% of draws need nothing more. @internal
 */
export const standardNormal = (u: Uniform): number => {
  for (;;) {
    const scaled = u.nextDouble() * (2 * LAYERS);
    const j = scaled | 0;
    const i = j >> 1;
    // The lowest bit is the sign, applied without a branch: a random sign
    // mispredicts half the time.
    const sign = 1 - 2 * (j & 1);
    const x = (scaled - j) * ZX[i]!;
    if (x < ZX[i + 1]!) return sign * x;
    if (i === 0) {
      let a: number;
      let b: number;
      do {
        a = -Math.log(1 - u.nextDouble()) / ZIGGURAT_R;
        b = -Math.log(1 - u.nextDouble());
      } while (b + b < a * a);
      return sign * (ZIGGURAT_R + a);
    }
    if (ZF[i + 1]! + u.nextDouble() * (ZF[i]! - ZF[i + 1]!) < Math.exp(-0.5 * x * x))
      return sign * x;
  }
};

/** Fills `out` with `mean + sd · N(0, 1)`. @internal */
export const fillNormal = (u: Uniform, out: Writable, mean: number, sd: number): void => {
  for (let i = 0; i < out.length; i++) out[i] = mean + sd * standardNormal(u);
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

/** BTPE's four-region hat for Binomial(n, p), `p ≤ ½`, `n · p ≥ 30`. */
interface Btpe {
  readonly n: number;
  readonly p: number;
  readonly q: number;
  readonly m: number;
  readonly xm: number;
  readonly xl: number;
  readonly xr: number;
  readonly c: number;
  readonly lambdaL: number;
  readonly lambdaR: number;
  readonly p1: number;
  readonly p2: number;
  readonly p3: number;
  readonly p4: number;
  readonly npq: number;
}

const btpeSetup = (n: number, p: number): Btpe => {
  const q = 1 - p;
  const fm = n * p + p;
  const m = Math.floor(fm);
  const npq = n * p * q;
  const p1 = Math.floor(2.195 * Math.sqrt(npq) - 4.6 * q) + 0.5;
  const xm = m + 0.5;
  const xl = xm - p1;
  const xr = xm + p1;
  const c = 0.134 + 20.5 / (15.3 + m);
  const al = (fm - xl) / (fm - xl * p);
  const lambdaL = al * (1 + al / 2);
  const ar = (xr - fm) / (xr * q);
  const lambdaR = ar * (1 + ar / 2);
  const p2 = p1 * (1 + 2 * c);
  const p3 = p2 + c / lambdaL;
  const p4 = p3 + c / lambdaR;
  return { n, p, q, m, xm, xl, xr, c, lambdaL, lambdaR, p1, p2, p3, p4, npq };
};

/**
 * BTPE's acceptance test, `v ≤ f(y) / f(m)`: by the mass recurrence near
 * the mode, else by squeezes on the logarithm, else exactly with Loader's
 * accurate log mass (where Kachitvichyanukul and Schmeiser use Stirling).
 */
const btpeAccepts = (b: Btpe, y: number, v: number): boolean => {
  const k = Math.abs(y - b.m);
  if (k <= 20 || k >= b.npq / 2 - 1) {
    const s = b.p / b.q;
    const a = s * (b.n + 1);
    let f = 1;
    if (b.m < y) for (let i = b.m + 1; i <= y; i++) f *= a / i - s;
    else for (let i = y + 1; i <= b.m; i++) f /= a / i - s;
    return v <= f;
  }
  const rho = (k / b.npq) * ((k * (k / 3 + 0.625) + 1 / 6) / b.npq + 0.5);
  const t = (-k * k) / (2 * b.npq);
  const logV = Math.log(v);
  if (logV < t - rho) return true;
  if (logV > t + rho) return false;
  return logV <= logBinomialRaw(y, b.n, b.p, b.q) - logBinomialRaw(b.m, b.n, b.p, b.q);
};

/**
 * One candidate from BTPE's hat (a triangle, two parallelograms and two
 * exponential tails), with the uniform to test it against; `-1` to reject
 * outright.
 */
// fallow-ignore-next-line complexity -- the hat's four regions, as in the paper
const btpeCandidate = (u: Uniform, b: Btpe): readonly [number, number] => {
  const r = u.nextDouble() * b.p4;
  let v = u.nextDouble();
  if (r <= b.p1) return [Math.floor(b.xm - b.p1 * v + r), -1];
  if (r <= b.p2) {
    const x = b.xl + (r - b.p1) / b.c;
    v = v * b.c + 1 - Math.abs(b.m - x + 0.5) / b.p1;
    return v > 1 ? [-1, 0] : [Math.floor(x), v];
  }
  if (r <= b.p3) {
    const y = Math.floor(b.xl + Math.log(v) / b.lambdaL);
    return y < 0 || v === 0 ? [-1, 0] : [y, v * (r - b.p2) * b.lambdaL];
  }
  const y = Math.floor(b.xr - Math.log(v) / b.lambdaR);
  return y > b.n || v === 0 ? [-1, 0] : [y, v * (r - b.p3) * b.lambdaR];
};

/**
 * Binomial(n, p) for `p ≤ ½` and `n · p ≥ 30` by Kachitvichyanukul and
 * Schmeiser's BTPE (1988), as NumPy and R use: about one and a bit uniforms
 * pairs per draw, whatever `n`. A candidate in the hat's triangle is
 * accepted at once (`v = −1`).
 */
const binomialBtpe = (u: Uniform, b: Btpe): number => {
  for (;;) {
    const [y, v] = btpeCandidate(u, b);
    if (y < 0) continue;
    if (v < 0 || btpeAccepts(b, y, v)) return y;
  }
};

/**
 * A Binomial(n, p) sampler with its setup done once: inversion when
 * `n · min(p, 1 − p) < 30`, else BTPE, on the smaller of `p` and `1 − p`. @internal
 */
export const binomialSampler = (n: number, p: number): ((u: Uniform) => number) => {
  if (n === 0 || p <= 0) return () => 0;
  if (p >= 1) return () => n;
  const small = Math.min(p, 1 - p);
  const flip = p > 0.5;
  if (n * small < 30) {
    return flip ? (u) => n - binomialInversion(u, n, small) : (u) => binomialInversion(u, n, small);
  }
  const b = btpeSetup(n, small);
  return flip ? (u) => n - binomialBtpe(u, b) : (u) => binomialBtpe(u, b);
};

/** One draw from Binomial(n, p): `binomialSampler`'s method, set up for one draw. @internal */
export const binomial = (u: Uniform, n: number, p: number): number => binomialSampler(n, p)(u);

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
