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

/** The normal density, unnormalised. */
const kernel = (statistic: number): number => Math.exp(-0.5 * statistic * statistic);

/** The ziggurat's layer edges `x` (`x[0]` the base layer's equivalent width) and `f = φ(x)` unnormalised. */
const zigguratTables = () => {
  const design = new Float64Array(LAYERS + 1);
  const frequencies = new Float64Array(LAYERS + 1);
  design[0] = ZIGGURAT_V / kernel(ZIGGURAT_R);
  design[1] = ZIGGURAT_R;
  for (let row = 1; row < LAYERS - 1; row++)
    design[row + 1] = Math.sqrt(-2 * Math.log(ZIGGURAT_V / design[row]! + kernel(design[row]!)));
  design[LAYERS] = 0;
  for (let row = 0; row <= LAYERS; row++) frequencies[row] = kernel(design[row]!);
  return { x: design, f: frequencies };
};
const { x: ZX, f: ZF } = zigguratTables();

/**
 * One standard normal by Marsaglia and Tsang's ziggurat (256 layers, as
 * NumPy): one uniform supplies the layer, the sign and the abscissa (44
 * bits), and about 99% of draws need nothing more. @internal
 */
export const standardNormal = (uniform: Uniform): number => {
  for (;;) {
    const scaled = uniform.nextDouble() * (2 * LAYERS);
    const combined = scaled | 0;
    const shifted = combined >> 1;
    // The lowest bit is the sign, applied without a branch: a random sign
    // mispredicts half the time.
    const sign = 1 - 2 * (combined & 1);
    const product = (scaled - combined) * ZX[shifted]!;
    if (product < ZX[shifted + 1]!) return sign * product;
    if (shifted === 0) {
      let first: number;
      let second: number;
      do {
        first = -Math.log(1 - uniform.nextDouble()) / ZIGGURAT_R;
        second = -Math.log(1 - uniform.nextDouble());
      } while (second + second < first * first);
      return sign * (ZIGGURAT_R + first);
    }
    if (
      ZF[shifted + 1]! + uniform.nextDouble() * (ZF[shifted]! - ZF[shifted + 1]!) <
      Math.exp(-0.5 * product * product)
    )
      return sign * product;
  }
};

/** Fills `out` with `mean + sd · N(0, 1)`. @internal */
export const fillNormal = (uniform: Uniform, out: Writable, mean: number, sd: number): void => {
  for (let row = 0; row < out.length; row++) out[row] = mean + sd * standardNormal(uniform);
};

/**
 * One draw from Gamma(shape, 1): Marsaglia and Tsang's method for
 * `shape >= 1`, boosted by `U^(1/shape)` below 1. @internal
 */
export const standardGamma = (uniform: Uniform, shape: number): number => {
  if (shape < 1)
    return standardGamma(uniform, shape + 1) * Math.pow(1 - uniform.nextDouble(), 1 / shape);
  const difference = shape - 1 / 3;
  const quotient = 1 / Math.sqrt(9 * difference);
  for (;;) {
    let value: number;
    let variance: number;
    do {
      value = standardNormal(uniform);
      variance = 1 + quotient * value;
    } while (variance <= 0);
    variance = variance * variance * variance;
    const weight = 1 - uniform.nextDouble();
    const x2 = value * value;
    if (weight < 1 - 0.0331 * x2 * x2) return difference * variance;
    if (Math.log(weight) < 0.5 * x2 + difference * (1 - variance + Math.log(variance)))
      return difference * variance;
  }
};

/**
 * One draw from Beta(a, b): Jöhnk's method (in log space when both powers
 * underflow) when both parameters are at most 1, else a ratio of gammas. @internal
 */
export const beta = (uniform: Uniform, first: number, second: number): number => {
  if (first <= 1 && second <= 1) {
    for (;;) {
      const logX = Math.log(1 - uniform.nextDouble()) / first;
      const logY = Math.log(1 - uniform.nextDouble()) / second;
      const exponential = Math.exp(logX);
      const response = Math.exp(logY);
      if (exponential + response <= 1) {
        if (exponential + response > 0) return exponential / (exponential + response);
        const largest = Math.max(logX, logY);
        const lx = logX - largest;
        return Math.exp(lx - Math.log(Math.exp(lx) + Math.exp(logY - largest)));
      }
    }
  }
  const value = standardGamma(uniform, first);
  return value / (value + standardGamma(uniform, second));
};

/** Inversion by sequential search (BINV), for `n · p` below about 30 and `p <= 0.5`. @internal */
const binomialInversion = (uniform: Uniform, count: number, probability: number): number => {
  const difference = 1 - probability;
  const quotient = probability / difference;
  const product = (count + 1) * quotient;
  for (;;) {
    let power = Math.pow(difference, count);
    let drawn = uniform.nextDouble();
    let value = 0;
    while (drawn > power) {
      drawn -= power;
      value++;
      if (value > count) break;
      power *= product / value - quotient;
    }
    if (value <= count) return value;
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

const btpeSetup = (count: number, probability: number): Btpe => {
  const difference = 1 - probability;
  const fm = count * probability + probability;
  const whole = Math.floor(fm);
  const npq = count * probability * difference;
  const p1 = Math.floor(2.195 * Math.sqrt(npq) - 4.6 * difference) + 0.5;
  const xm = whole + 0.5;
  const xl = xm - p1;
  const xr = xm + p1;
  const sum = 0.134 + 20.5 / (15.3 + whole);
  const al = (fm - xl) / (fm - xl * probability);
  const lambdaL = al * (1 + al / 2);
  const ar = (xr - fm) / (xr * difference);
  const lambdaR = ar * (1 + ar / 2);
  const p2 = p1 * (1 + 2 * sum);
  const p3 = p2 + sum / lambdaL;
  const p4 = p3 + sum / lambdaR;
  return {
    n: count,
    p: probability,
    q: difference,
    m: whole,
    xm,
    xl,
    xr,
    c: sum,
    lambdaL,
    lambdaR,
    p1,
    p2,
    p3,
    p4,
    npq,
  };
};

/**
 * BTPE's acceptance test, `v ≤ f(y) / f(m)`: by the mass recurrence near
 * the mode, else by squeezes on the logarithm, else exactly with Loader's
 * accurate log mass (where Kachitvichyanukul and Schmeiser use Stirling).
 */
const btpeAccepts = (btpe: Btpe, response: number, variance: number): boolean => {
  const magnitude = Math.abs(response - btpe.m);
  if (magnitude <= 20 || magnitude >= btpe.npq / 2 - 1) {
    const spread = btpe.p / btpe.q;
    const product = spread * (btpe.n + 1);
    let density = 1;
    if (btpe.m < response)
      for (let row = btpe.m + 1; row <= response; row++) density *= product / row - spread;
    else for (let row = response + 1; row <= btpe.m; row++) density /= product / row - spread;
    return variance <= density;
  }
  const rho =
    (magnitude / btpe.npq) * ((magnitude * (magnitude / 3 + 0.625) + 1 / 6) / btpe.npq + 0.5);
  const quotient = (-magnitude * magnitude) / (2 * btpe.npq);
  const logV = Math.log(variance);
  if (logV < quotient - rho) return true;
  if (logV > quotient + rho) return false;
  return (
    logV <=
    logBinomialRaw(response, btpe.n, btpe.p, btpe.q) -
      logBinomialRaw(btpe.m, btpe.n, btpe.p, btpe.q)
  );
};

/**
 * One candidate from BTPE's hat (a triangle, two parallelograms and two
 * exponential tails), with the uniform to test it against; `-1` to reject
 * outright.
 */
// fallow-ignore-next-line complexity -- the hat's four regions, as in the paper
const btpeCandidate = (uniform: Uniform, btpe: Btpe): readonly [number, number] => {
  const product = uniform.nextDouble() * btpe.p4;
  let drawn = uniform.nextDouble();
  if (product <= btpe.p1) return [Math.floor(btpe.xm - btpe.p1 * drawn + product), -1];
  if (product <= btpe.p2) {
    const sum = btpe.xl + (product - btpe.p1) / btpe.c;
    drawn = drawn * btpe.c + 1 - Math.abs(btpe.m - sum + 0.5) / btpe.p1;
    return drawn > 1 ? [-1, 0] : [Math.floor(sum), drawn];
  }
  if (product <= btpe.p3) {
    const response = Math.floor(btpe.xl + Math.log(drawn) / btpe.lambdaL);
    return response < 0 || drawn === 0
      ? [-1, 0]
      : [response, drawn * (product - btpe.p2) * btpe.lambdaL];
  }
  const whole = Math.floor(btpe.xr - Math.log(drawn) / btpe.lambdaR);
  return whole > btpe.n || drawn === 0
    ? [-1, 0]
    : [whole, drawn * (product - btpe.p3) * btpe.lambdaR];
};

/**
 * Binomial(n, p) for `p ≤ ½` and `n · p ≥ 30` by Kachitvichyanukul and
 * Schmeiser's BTPE (1988), as NumPy and R use: about one and a bit uniforms
 * pairs per draw, whatever `n`. A candidate in the hat's triangle is
 * accepted at once (`v = −1`).
 */
const binomialBtpe = (uniform: Uniform, btpe: Btpe): number => {
  for (;;) {
    const [response, value] = btpeCandidate(uniform, btpe);
    if (response < 0) continue;
    if (value < 0 || btpeAccepts(btpe, response, value)) return response;
  }
};

/**
 * A Binomial(n, p) sampler with its setup done once: inversion when
 * `n · min(p, 1 − p) < 30`, else BTPE, on the smaller of `p` and `1 − p`. @internal
 */
export const binomialSampler = (count: number, probability: number): ((u: Uniform) => number) => {
  if (count === 0 || probability <= 0) return () => 0;
  if (probability >= 1) return () => count;
  const small = Math.min(probability, 1 - probability);
  const flip = probability > 0.5;
  if (count * small < 30) {
    return flip
      ? (uniform) => count - binomialInversion(uniform, count, small)
      : (uniform) => binomialInversion(uniform, count, small);
  }
  const btpe = btpeSetup(count, small);
  return flip
    ? (uniform) => count - binomialBtpe(uniform, btpe)
    : (uniform) => binomialBtpe(uniform, btpe);
};

/** One draw from Binomial(n, p): `binomialSampler`'s method, set up for one draw. @internal */
export const binomial = (uniform: Uniform, count: number, probability: number): number =>
  binomialSampler(count, probability)(uniform);

/** Poisson by multiplying uniforms (Knuth), for small means. @internal */
const poissonMultiplication = (uniform: Uniform, lambda: number): number => {
  const limit = Math.exp(-lambda);
  let component = 0;
  let product = 1 - uniform.nextDouble();
  while (product > limit) {
    component++;
    product *= 1 - uniform.nextDouble();
  }
  return component;
};

/** Poisson by transformed rejection with squeeze (Hörmann's PTRS), for means of 10 and more. @internal */
const poissonPtrs = (uniform: Uniform, lambda: number): number => {
  const slam = Math.sqrt(lambda);
  const logLambda = Math.log(lambda);
  const firstSum = 0.931 + 2.53 * slam;
  const secondSum = -0.059 + 0.02483 * firstSum;
  const invAlpha = 1.1239 + 1.1328 / (firstSum - 3.4);
  const vr = 0.9277 - 3.6224 / (firstSum - 2);
  for (;;) {
    const difference = uniform.nextDouble() - 0.5;
    const drawn = uniform.nextDouble();
    const us = 0.5 - Math.abs(difference);
    const whole = Math.floor(((2 * secondSum) / us + firstSum) * difference + lambda + 0.43);
    if (us >= 0.07 && drawn <= vr) return whole;
    if (whole < 0 || (us < 0.013 && drawn > us)) continue;
    if (
      Math.log(drawn) + Math.log(invAlpha) - Math.log(secondSum / (us * us) + firstSum) <=
      -lambda + whole * logLambda - logGamma(whole + 1)
    ) {
      return whole;
    }
  }
};

/** One draw from Poisson(lambda). @internal */
export const poisson = (uniform: Uniform, lambda: number): number =>
  lambda === 0
    ? 0
    : lambda < 10
      ? poissonMultiplication(uniform, lambda)
      : poissonPtrs(uniform, lambda);

/** An alias table (Vose): `probability[i]` keeps `i`, otherwise `alias[i]`. @internal */
export interface AliasTable {
  readonly probability: Float64Array;
  readonly alias: Uint32Array;
}

/** Builds Vose's alias table from non-negative weights with a positive, finite sum. @internal */
export const aliasTable = (weights: ArrayLike<number>, total: number): AliasTable => {
  const count = weights.length;
  const probability = new Float64Array(count);
  const alias = new Uint32Array(count);
  const scaled = new Float64Array(count);
  const small = new Uint32Array(count);
  const large = new Uint32Array(count);
  let spread = 0;
  let level = 0;
  for (let row = 0; row < count; row++) {
    scaled[row] = (weights[row]! * count) / total;
    if (scaled[row]! < 1) small[spread++] = row;
    else large[level++] = row;
  }
  while (spread > 0 && level > 0) {
    const less = small[--spread]!;
    const more = large[--level]!;
    probability[less] = scaled[less]!;
    alias[less] = more;
    scaled[more] = scaled[more]! + scaled[less]! - 1;
    if (scaled[more] < 1) small[spread++] = more;
    else large[level++] = more;
  }
  while (level > 0) probability[large[--level]!] = 1;
  while (spread > 0) probability[small[--spread]!] = 1;
  return { probability, alias };
};

/** One index from an alias table, from a single double (its integer and fractional parts). @internal */
export const aliasSample = (uniform: Uniform, table: AliasTable): number => {
  const count = table.probability.length;
  const product = uniform.nextDouble() * count;
  // `nextDouble() * n` can round up to `n` itself for some `n`.
  const smallest = Math.min(Math.floor(product), count - 1);
  return product - smallest < table.probability[smallest]! ? smallest : table.alias[smallest]!;
};

/**
 * Fills `out` with one Dirichlet(alpha) draw: normalised gammas, or beta
 * stick-breaking when every `alpha` is below 0.1 (where the gammas can all
 * underflow to 0), as NumPy does. @internal
 */
export const dirichlet = (uniform: Uniform, alpha: ArrayLike<number>, out: Writable): void => {
  const length = alpha.length;
  let maxAlpha = 0;
  for (let row = 0; row < length; row++) maxAlpha = Math.max(maxAlpha, alpha[row]!);
  if (maxAlpha < 0.1) {
    let remainingAlpha = 0;
    for (let row = 0; row < length; row++) remainingAlpha += alpha[row]!;
    let remaining = 1;
    for (let row = 0; row < length - 1; row++) {
      remainingAlpha -= alpha[row]!;
      const product = remaining * beta(uniform, alpha[row]!, remainingAlpha);
      out[row] = product;
      remaining -= product;
    }
    out[length - 1] = Math.max(remaining, 0);
    return;
  }
  let sum = 0;
  for (let row = 0; row < length; row++) {
    const standardGammaValue = standardGamma(uniform, alpha[row]!);
    out[row] = standardGammaValue;
    sum += standardGammaValue;
  }
  for (let row = 0; row < length; row++) out[row] = out[row]! / sum;
};

/** Fills `out` with draws of `draw`. @internal */
export const fillWith = (out: Writable, draw: () => number): void => {
  for (let row = 0; row < out.length; row++) out[row] = draw();
};

/** Applies `transform` to every element of `out` in place. @internal */
export const mapInPlace = (out: Writable, transform: (x: number) => number): void => {
  for (let row = 0; row < out.length; row++) out[row] = transform(out[row]!);
};
