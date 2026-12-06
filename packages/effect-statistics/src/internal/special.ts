/**
 * Special-function kernels. Densities follow Loader's saddle-point method
 * (`stirlerr`, `bd0`), as R's `dbinom` and `dpois` do, so they stay accurate
 * for large arguments where differences of `logGamma` cancel.
 *
 * @internal
 */

const EPS = 2.220446049250313e-16;
const FPMIN = 1e-300;
/** `ln √(2π)`. */
export const LN_SQRT_2PI = 0.9189385332046728;
const LN_2PI = 1.8378770664093453;
const SQRT2 = Math.SQRT2;
const SQRT_2PI = 2.5066282746310002;
const MAX_ITERATIONS = 100_000;

/** Lentz's guard: keeps a continued fraction's terms away from zero. */
const awayFromZero = (v: number): number => (Math.abs(v) < FPMIN ? FPMIN : v);

/** A rough `Φ⁻¹` of the smaller tail (Abramowitz and Stegun 26.2.22), as a starting point. */
const roughNormalQuantile = (p: number, q: number): number => {
  const t = Math.sqrt(-2 * Math.log(p < 0.5 ? p : q));
  const z = (2.30753 + t * 0.27061) / (1 + t * (0.99229 + t * 0.04481)) - t;
  return p < 0.5 ? -z : z;
};

const LANCZOS = [
  0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313,
  -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6,
  1.5056327351493116e-7,
] as const;

const lanczos = (x: number): number => {
  const z = x - 1;
  let sum = LANCZOS[0];
  for (let i = 1; i < 9; i++) sum += LANCZOS[i]! / (z + i);
  const t = z + 7.5;
  return LN_SQRT_2PI + (z + 0.5) * Math.log(t) - t + Math.log(sum);
};

/**
 * The Stirling correction `ln Γ(z) − ((z − ½) ln z − z + ln √(2π))`, which
 * tends to `1 / (12z)`.
 */
export const stirlerr = (z: number): number => {
  if (z >= 15) {
    const r = 1 / z;
    const r2 = r * r;
    return r * (1 / 12 - r2 * (1 / 360 - r2 * (1 / 1260 - r2 * (1 / 1680 - (r2 * 1) / 1188))));
  }
  return lanczos(z) - (z - 0.5) * Math.log(z) + z - LN_SQRT_2PI;
};

/** `ln |Γ(x)|`: Lanczos below 15, Stirling with its correction above. */
export const logGamma = (x: number): number => {
  if (Number.isNaN(x)) return Number.NaN;
  if (x === Infinity) return Infinity;
  if (x <= 0 && Number.isInteger(x)) return Infinity;
  if (x < 0.5) return Math.log(Math.PI / Math.abs(Math.sin(Math.PI * x))) - logGamma(1 - x);
  if (x >= 15) return (x - 0.5) * Math.log(x) - x + LN_SQRT_2PI + stirlerr(x);
  return lanczos(x);
};

/** `Γ(x)`, signed. */
export const gammaFn = (x: number): number => {
  if (Number.isInteger(x) && x > 0 && x <= 171) {
    let result = 1;
    for (let i = 2; i < x; i++) result *= i;
    return result;
  }
  if (x <= 0 && Number.isInteger(x)) return Number.NaN;
  const magnitude = Math.exp(logGamma(x));
  // Γ is negative on (−2k − 1, −2k).
  return x < 0 && Math.floor(x) % 2 !== 0 ? -magnitude : magnitude;
};

/** `ln B(a, b)`, without cancellation when both are large. */
export const logBeta = (a: number, b: number): number => {
  const lo = Math.min(a, b);
  const hi = Math.max(a, b);
  const c = a + b;
  if (lo >= 15) {
    return (
      (lo - 0.5) * Math.log(lo / c) +
      hi * Math.log1p(-lo / c) -
      0.5 * Math.log(hi) +
      LN_SQRT_2PI +
      stirlerr(lo) +
      stirlerr(hi) -
      stirlerr(c)
    );
  }
  if (hi >= 15) {
    // ln Γ(hi) − ln Γ(hi + lo), by Stirling, then ln Γ(lo) directly.
    const diff =
      (hi - 0.5) * Math.log1p(-lo / c) - lo * Math.log(c) + lo + stirlerr(hi) - stirlerr(c);
    return logGamma(lo) + diff;
  }
  return logGamma(a) + logGamma(b) - logGamma(c);
};

/** `ψ(x)`, the digamma function. */
export const digamma = (xIn: number): number => {
  let x = xIn;
  if (Number.isNaN(x) || x === -Infinity) return Number.NaN;
  if (x <= 0 && Number.isInteger(x)) return Number.NaN;
  let result = 0;
  if (x < 0) {
    result = -Math.PI / Math.tan(Math.PI * x);
    x = 1 - x;
  }
  while (x < 12) {
    result -= 1 / x;
    x += 1;
  }
  const f = 1 / (x * x);
  return (
    result +
    Math.log(x) -
    0.5 / x -
    f * (1 / 12 - f * (1 / 120 - f * (1 / 252 - f * (1 / 240 - f / 132))))
  );
};

/** `ψ′(x)`, the trigamma function. */
export const trigamma = (xIn: number): number => {
  let x = xIn;
  if (Number.isNaN(x)) return Number.NaN;
  if (x <= 0 && Number.isInteger(x)) return Infinity;
  if (x < 0) {
    const s = Math.PI / Math.sin(Math.PI * x);
    return -trigamma(1 - x) + s * s;
  }
  let result = 0;
  while (x < 12) {
    result += 1 / (x * x);
    x += 1;
  }
  const r = 1 / x;
  const f = r * r;
  return result + r + f / 2 + r * f * (1 / 6 - f * (1 / 30 - f * (1 / 42 - f / 30)));
};

/** `ln(1 + t) − t`, accurate for small `t`. */
export const log1pmx = (t: number): number => {
  if (Math.abs(t) > 0.25) return Math.log1p(t) - t;
  // ln(1 + t) = 2 atanh(y) with y = t / (2 + t); its leading term 2y − t is −t² / (2 + t).
  const y = t / (2 + t);
  const y2 = y * y;
  let term = y * y2;
  let sum = 0;
  for (let k = 3; ; k += 2) {
    const next = term / k;
    sum += next;
    if (Math.abs(next) <= Math.abs(sum) * EPS) break;
    term *= y2;
  }
  return (-t * t) / (2 + t) + 2 * sum;
};

/** Loader's deviance `k ln(k / m) + m − k`, accurate when `k ≈ m`. */
const bd0 = (k: number, m: number): number => {
  if (k === 0) return m;
  if (m === 0) return Infinity;
  const t = (k - m) / m;
  return m * (log1pmx(t) + t * Math.log1p(t));
};

/** `ln` of the Poisson mass at real `k` with mean `lambda`. */
export const logPoissonRaw = (k: number, lambda: number): number => {
  if (lambda === 0) return k === 0 ? 0 : -Infinity;
  if (k === 0) return -lambda;
  if (!Number.isFinite(lambda)) return -Infinity;
  return -stirlerr(k) - bd0(k, lambda) - 0.5 * (LN_2PI + Math.log(k));
};

/** With `p` or `q` zero the mass is a point at `0` or `n`. */
const logBinomialDegenerate = (k: number, n: number, p: number): number =>
  k === (p === 0 ? 0 : n) ? 0 : -Infinity;

/** The mass at `k = 0` or `k = n`: `qⁿ` or `pⁿ`, through `log1p` when the base is near 1. */
const logBinomialEnd = (k: number, n: number, p: number, q: number): number => {
  if (n === 0) return 0;
  const base = k === 0 ? q : p;
  const other = k === 0 ? p : q;
  return other < 0.1 ? n * Math.log1p(-other) : n * Math.log(base);
};

/** `ln` of the binomial mass at real `k` of `n` with probabilities `p`, `q = 1 − p`. */
export const logBinomialRaw = (k: number, n: number, p: number, q: number): number => {
  if (p === 0 || q === 0) return logBinomialDegenerate(k, n, p);
  if (k < 0 || k > n) return -Infinity;
  if (k === 0 || k === n) return logBinomialEnd(k, n, p, q);
  const lc = stirlerr(n) - stirlerr(k) - stirlerr(n - k) - bd0(k, n * p) - bd0(n - k, n * q);
  const lf = LN_2PI + Math.log(k) + Math.log1p(-k / n);
  return lc - 0.5 * lf;
};

// One-entry memos of `ln Γ(a)` and `ln B(a, b)` for the incomplete gamma and
// beta functions: a distribution's CDF calls them with the same shape every
// time, and these logarithms were a third of each call. Slots: the
// arguments, then the value.
const logGammaMemo = new Float64Array([Number.NaN, Number.NaN]);
const logBetaMemo = new Float64Array([Number.NaN, Number.NaN, Number.NaN]);

const logGammaOfShape = (a: number): number => {
  if (a !== logGammaMemo[0]) {
    logGammaMemo[1] = logGamma(a);
    logGammaMemo[0] = a;
  }
  return logGammaMemo[1]!;
};

const logBetaOfShape = (a: number, b: number): number => {
  if (a !== logBetaMemo[0] || b !== logBetaMemo[1]) {
    logBetaMemo[2] = logBeta(a, b);
    logBetaMemo[0] = a;
    logBetaMemo[1] = b;
  }
  return logBetaMemo[2]!;
};

/** `a ln x − x − ln Γ(a)`, the incomplete gamma functions' common factor. */
const logGammaPrefix = (a: number, x: number): number =>
  a < 10
    ? a * Math.log(x) - x - logGammaOfShape(a)
    : -bd0(a, x) + 0.5 * Math.log(a) - LN_SQRT_2PI - stirlerr(a);

const gammaSeries = (a: number, x: number): number => {
  let ap = a;
  let del = 1 / a;
  let sum = del;
  for (let i = 0; i < MAX_ITERATIONS; i++) {
    ap += 1;
    del *= x / ap;
    sum += del;
    if (Math.abs(del) < Math.abs(sum) * EPS) break;
  }
  return sum * Math.exp(logGammaPrefix(a, x));
};

const gammaContinuedFraction = (a: number, x: number): number => {
  let b = x + 1 - a;
  let c = 1 / FPMIN;
  let d = 1 / b;
  let h = d;
  for (let i = 1; i < MAX_ITERATIONS; i++) {
    const an = -i * (i - a);
    b += 2;
    d = 1 / awayFromZero(an * d + b);
    c = awayFromZero(b + an / c);
    const del = d * c;
    h *= del;
    if (Math.abs(del - 1) < EPS) break;
  }
  return Math.exp(logGammaPrefix(a, x)) * h;
};

/** The regularised lower incomplete gamma function `P(a, x)`. */
export const gammaP = (a: number, x: number): number => {
  if (Number.isNaN(a) || Number.isNaN(x)) return Number.NaN;
  if (x <= 0) return 0;
  if (x === Infinity) return 1;
  return x < a + 1 ? gammaSeries(a, x) : 1 - gammaContinuedFraction(a, x);
};

/** The regularised upper incomplete gamma function `Q(a, x) = 1 − P(a, x)`. */
export const gammaQ = (a: number, x: number): number => {
  if (Number.isNaN(a) || Number.isNaN(x)) return Number.NaN;
  if (x <= 0) return 1;
  if (x === Infinity) return 0;
  return x < a + 1 ? 1 - gammaSeries(a, x) : gammaContinuedFraction(a, x);
};

/** `x` with `P(a, x) = p` (or `Q(a, x) = q`, given `q = 1 − p` exactly). Halley's method. */
// fallow-ignore-next-line complexity -- Numerical Recipes' invgammp, kept step for step
export const gammaPInverse = (a: number, p: number, q = 1 - p): number => {
  if (Number.isNaN(a) || Number.isNaN(p)) return Number.NaN;
  if (p <= 0) return 0;
  if (q <= 0) return Infinity;
  const lnGammaA = logGammaOfShape(a);
  const a1 = a - 1;
  const lna1 = a > 1 ? Math.log(a1) : 0;
  const afac = a > 1 ? Math.exp(a1 * (lna1 - 1) - lnGammaA) : 0;
  let x: number;
  if (a > 1) {
    const z = roughNormalQuantile(p, q);
    x = Math.max(1e-3, a * (1 - 1 / (9 * a) - z / (3 * Math.sqrt(a))) ** 3);
  } else {
    const t = 1 - a * (0.253 + a * 0.12);
    x = p < t ? (p / t) ** (1 / a) : 1 - Math.log1p(-(p - t) / (1 - t));
  }
  for (let j = 0; j < 100; j++) {
    if (x <= 0) return 0;
    // Work on whichever tail is smaller, so the error is relative to it.
    const err = p < 0.5 ? gammaP(a, x) - p : q - gammaQ(a, x);
    const density =
      a > 1
        ? afac * Math.exp(-(x - a1) + a1 * (Math.log(x) - lna1))
        : Math.exp(-x + a1 * Math.log(x) - lnGammaA);
    if (density === 0) break;
    const u = err / density;
    const step = u / (1 - 0.5 * Math.min(1, u * ((a - 1) / x - 1)));
    x -= step;
    if (x <= 0) x = 0.5 * (x + step);
    if (Math.abs(step) < EPS * 4 * x) break;
  }
  return x;
};

/** `ln(x^a (1 − x)^b / B(a, b))`, without cancellation for large `a` and `b`. */
const logBetaPrefix = (a: number, b: number, x: number, y: number): number => {
  if (Math.min(a, b) < 10) {
    const lnX = x < 0.5 ? Math.log(x) : Math.log1p(-y);
    const lnY = y < 0.5 ? Math.log(y) : Math.log1p(-x);
    return a * lnX + b * lnY - logBetaOfShape(a, b);
  }
  const c = a + b;
  return (
    -bd0(a, x * c) -
    bd0(b, y * c) +
    0.5 * Math.log((a / c) * b) -
    LN_SQRT_2PI -
    stirlerr(a) -
    stirlerr(b) +
    stirlerr(c)
  );
};

const betaContinuedFraction = (a: number, b: number, x: number): number => {
  const qab = a + b;
  const qap = a + 1;
  const qam = a - 1;
  let c = 1;
  let d = 1 / awayFromZero(1 - (qab * x) / qap);
  let h = d;
  for (let m = 1; m < MAX_ITERATIONS; m++) {
    const m2 = 2 * m;
    const even = (m * (b - m) * x) / ((qam + m2) * (a + m2));
    d = 1 / awayFromZero(1 + even * d);
    c = awayFromZero(1 + even / c);
    h *= d * c;
    const odd = (-(a + m) * (qab + m) * x) / ((a + m2) * (qap + m2));
    d = 1 / awayFromZero(1 + odd * d);
    c = awayFromZero(1 + odd / c);
    const del = d * c;
    h *= del;
    if (Math.abs(del - 1) < EPS) break;
  }
  return h;
};

/** `I_x(a, b)` by its continued fraction, for `x` below the mean. */
const betaLowerTail = (a: number, b: number, x: number, y: number): number =>
  (Math.exp(logBetaPrefix(a, b, x, y)) * betaContinuedFraction(a, b, x)) / a;

/**
 * The regularised incomplete beta function `I_x(a, b)`. Pass `y = 1 − x` when
 * it is known more exactly than `1 − x`.
 */
export const betaI = (a: number, b: number, x: number, y = 1 - x): number => {
  if (Number.isNaN(a) || Number.isNaN(b) || Number.isNaN(x)) return Number.NaN;
  if (x <= 0) return 0;
  if (y <= 0) return 1;
  return x < (a + 1) / (a + b + 2) ? betaLowerTail(a, b, x, y) : 1 - betaLowerTail(b, a, y, x);
};

/** `1 − I_x(a, b) = I_{1−x}(b, a)`, accurate when small. */
export const betaIComplement = (a: number, b: number, x: number, y = 1 - x): number => {
  if (Number.isNaN(a) || Number.isNaN(b) || Number.isNaN(x)) return Number.NaN;
  if (x <= 0) return 1;
  if (y <= 0) return 0;
  return x < (a + 1) / (a + b + 2) ? 1 - betaLowerTail(a, b, x, y) : betaLowerTail(b, a, y, x);
};

/** `x` with `I_x(a, b) = p` (given `q = 1 − p` exactly). Halley's method with a bracket. */
export const betaIInverse = (a: number, b: number, p: number, q = 1 - p): number => {
  if (Number.isNaN(a) || Number.isNaN(b) || Number.isNaN(p)) return Number.NaN;
  if (p <= 0) return 0;
  if (q <= 0) return 1;
  // Solve the smaller tail: I_x(a, b) = p or, by symmetry, I_{1−x}(b, a) = q.
  if (p > 0.5) return 1 - betaIInverseLower(b, a, q, p);
  return betaIInverseLower(a, b, p, q);
};

// fallow-ignore-next-line complexity -- Numerical Recipes' invbetai with a bisection safeguard
const betaIInverseLower = (a: number, b: number, p: number, q: number): number => {
  const a1 = a - 1;
  const b1 = b - 1;
  let x: number;
  if (a >= 1 && b >= 1) {
    const z = roughNormalQuantile(p, q);
    const al = (z * z - 3) / 6;
    const h = 2 / (1 / (2 * a - 1) + 1 / (2 * b - 1));
    const w =
      (z * Math.sqrt(al + h)) / h -
      (1 / (2 * b - 1) - 1 / (2 * a - 1)) * (al + 5 / 6 - 2 / (3 * h));
    x = a / (a + b * Math.exp(2 * w));
  } else {
    const lna = Math.log(a / (a + b));
    const lnb = Math.log(b / (a + b));
    const t = Math.exp(a * lna) / a;
    const u = Math.exp(b * lnb) / b;
    const w = t + u;
    x = p < t / w ? (a * w * p) ** (1 / a) : 1 - (b * w * q) ** (1 / b);
  }
  if (!(x > 0 && x < 1)) x = 0.5;
  const lnBeta = logBetaOfShape(a, b);
  let lo = 0;
  let hi = 1;
  for (let j = 0; j < 200; j++) {
    const err = betaI(a, b, x) - p;
    if (err === 0) return x;
    if (err < 0) lo = x;
    else hi = x;
    const density = Math.exp(a1 * Math.log(x) + b1 * Math.log1p(-x) - lnBeta);
    let next: number;
    if (density > 0 && Number.isFinite(density)) {
      const u = err / density;
      const step = u / (1 - 0.5 * Math.min(1, u * (a1 / x - b1 / (1 - x))));
      if (Math.abs(step) <= EPS * 4 * x) return x - step;
      next = x - step;
    } else {
      next = Number.NaN;
    }
    if (!(next > lo && next < hi)) next = 0.5 * (lo + hi);
    if (Math.abs(next - x) <= EPS * 4 * Math.max(x, FPMIN) || hi - lo <= EPS * 4 * hi) {
      return next;
    }
    x = next;
  }
  return x;
};

// Horner's rule at fixed degrees, unrolled: a loop over the coefficients
// costs twice as much. `monic` polynomials have an implicit leading 1.
const poly4 = (x: number, c: ReadonlyArray<number>): number =>
  (((c[0]! * x + c[1]!) * x + c[2]!) * x + c[3]!) * x + c[4]!;
const poly5 = (x: number, c: ReadonlyArray<number>): number => poly4(x, c) * x + c[5]!;
const poly8 = (x: number, c: ReadonlyArray<number>): number =>
  (((poly4(x, c) * x + c[5]!) * x + c[6]!) * x + c[7]!) * x + c[8]!;
const monic5 = (x: number, c: ReadonlyArray<number>): number =>
  ((((x + c[0]!) * x + c[1]!) * x + c[2]!) * x + c[3]!) * x + c[4]!;
const monic6 = (x: number, c: ReadonlyArray<number>): number => monic5(x, c) * x + c[5]!;
const monic8 = (x: number, c: ReadonlyArray<number>): number =>
  (monic6(x, c) * x + c[6]!) * x + c[7]!;

// Cephes' rational approximations (Moshier, as in SciPy's `xsf`): `erf` on
// [0, 1] in `x²`, `erfc / exp(−x²)` on [1, 8] and [8, ∞).
const ERF_T = [
  9.604973739870516, 90.02601972038427, 2232.005345946843, 7003.325141128051, 55592.30130103949,
] as const;
const ERF_U = [
  33.56171416475031, 521.3579497801527, 4594.323829709801, 22629.000061389095, 49267.39426086359,
] as const;
const ERFC_P = [
  2.461969814735305e-10, 0.5641895648310689, 7.463210564422699, 48.63719709856814,
  196.5208329560771, 526.4451949954773, 934.5285271719576, 1027.5518868951572, 557.5353353693994,
] as const;
const ERFC_Q = [
  13.228195115474499, 86.70721408859897, 354.9377788878199, 975.7085017432055, 1823.9091668790973,
  2246.3376081871097, 1656.6630919416134, 557.5353408177277,
] as const;
const ERFC_R = [
  0.5641895835477551, 1.275366707599781, 5.019050422511805, 6.160210979930536, 7.4097426995044895,
  2.9788666537210022,
] as const;
const ERFC_S = [
  2.2605286322011726, 9.396035249380015, 12.048953980809666, 17.08144507475659, 9.608968090632859,
  3.369076451000815,
] as const;

/** `erf(x)` for `|x| ≤ 1`. */
const erfSmall = (x: number): number => {
  const z = x * x;
  return (x * poly4(z, ERF_T)) / monic5(z, ERF_U);
};

/**
 * `exp(−x²)` without the relative error that rounding `x²` would cost in
 * the tail: `x = h + l` with `h` a multiple of 1/16, so `h²` is exact.
 */
const expMinusSquare = (x: number): number => {
  const h = Math.trunc(x * 16) / 16;
  return Math.exp(-h * h) * Math.exp(-(x - h) * (x + h));
};

// Past this `erfc` underflows; before it, halving `h²` keeps the product normal.
const ERFC_UNDERFLOW = 27.3;

/** `erfc(x)` for `x ≥ 0`, keeping its relative accuracy in the tail. */
const erfcPositive = (x: number): number => {
  if (x < 1) return 1 - erfSmall(x);
  if (x > ERFC_UNDERFLOW) return 0;
  if (x < 8) return expMinusSquare(x) * (poly8(x, ERFC_P) / monic8(x, ERFC_Q));
  // exp(−h²) alone would be subnormal past x ≈ 26.6: apply it in two halves.
  const h = Math.trunc(x * 16) / 16;
  const half = Math.exp((-h * h) / 2);
  const ratio = poly5(x, ERFC_R) / monic6(x, ERFC_S);
  return half * ratio * Math.exp(-(x - h) * (x + h)) * half;
};

/**
 * `erf(x)` for `x > 1`: `1 − erfc(x)`, where `erfc(x)`'s relative error
 * hardly matters, so one `exp` of the rounded `x²` will do.
 */
const erfLarge = (x: number): number => {
  if (x >= 6) return 1;
  const ratio = poly8(x, ERFC_P) / monic8(x, ERFC_Q);
  return 1 - Math.exp(-x * x) * ratio;
};

/** The error function. */
export const erf = (x: number): number => {
  if (Number.isNaN(x)) return Number.NaN;
  if (Math.abs(x) <= 1) return erfSmall(x);
  return x > 0 ? erfLarge(x) : -erfLarge(-x);
};

/** The complementary error function `1 − erf(x)`. */
export const erfc = (x: number): number => {
  if (Number.isNaN(x)) return Number.NaN;
  return x >= 0 ? erfcPositive(x) : 2 - erfcPositive(-x);
};

/** The standard normal CDF `Φ(z)`. */
export const normalCdf = (z: number): number => 0.5 * erfc(-z / SQRT2);

// Cephes' `ndtri` (Moshier, as in SciPy's `xsf`): a rational function of
// `p − ½` in the centre, and of `1/z`, `z = √(−2 ln p)`, in two tail ranges.
const NDTRI_P0 = [
  -59.96335010141079, 98.00107541859997, -56.67628574690703, 13.931260938727968,
  -1.2391658386738125,
] as const;
const NDTRI_Q0 = [
  1.9544885833814176, 4.676279128988815, 86.36024213908905, -225.46268785411937, 200.26021238006066,
  -82.03722561683334, 15.90562251262117, -1.1833162112133,
] as const;
const NDTRI_P1 = [
  4.0554489230596245, 31.525109459989388, 57.16281922464213, 44.08050738932008, 14.684956192885803,
  2.1866330685079025, -0.1402560791713545, -0.03504246268278482, -0.0008574567851546854,
] as const;
const NDTRI_Q1 = [
  15.779988325646675, 45.39076351288792, 41.3172038254672, 15.04253856929075, 2.504649462083094,
  -0.14218292285478779, -0.03808064076915783, -0.0009332594808954574,
] as const;
const NDTRI_P2 = [
  3.2377489177694603, 6.915228890689842, 3.9388102529247444, 1.3330346081580755,
  0.20148538954917908, 0.012371663481782003, 0.00030158155350823543, 2.6580697468673755e-6,
  6.239745391849833e-9,
] as const;
const NDTRI_Q2 = [
  6.02427039364742, 3.6798356385616087, 1.3770209948908132, 0.21623699359449663,
  0.013420400608854318, 0.00032801446468212774, 2.8924786474538068e-6, 6.790194080099813e-9,
] as const;
const EXP_MINUS_2 = 0.1353352832366127;

/** `Φ⁻¹(p)` for `0 < p ≤ ½`, to a few ulps. */
const normalQuantileLower = (p: number): number => {
  if (p > EXP_MINUS_2) {
    const y = p - 0.5;
    const y2 = y * y;
    return (y + y * ((y2 * poly4(y2, NDTRI_P0)) / monic8(y2, NDTRI_Q0))) * SQRT_2PI;
  }
  const x = Math.sqrt(-2 * Math.log(p));
  const z = 1 / x;
  const tail =
    x < 8
      ? (z * poly8(z, NDTRI_P1)) / monic8(z, NDTRI_Q1)
      : (z * poly8(z, NDTRI_P2)) / monic8(z, NDTRI_Q2);
  return -(x - Math.log(x) / x - tail);
};

/** The standard normal quantile `Φ⁻¹(p)`. */
export const normalQuantile = (p: number): number => {
  if (Number.isNaN(p) || p < 0 || p > 1) return Number.NaN;
  if (p === 0) return -Infinity;
  if (p === 1) return Infinity;
  return p <= 0.5 ? normalQuantileLower(p) : -normalQuantileLower(1 - p);
};

/** `z` with `1 − Φ(z) = q`, accurate for tiny `q`. */
export const normalQuantileUpper = (q: number): number => -normalQuantile(q);

/** The inverse complementary error function. */
export const erfcInverse = (y: number): number => {
  if (Number.isNaN(y) || y < 0 || y > 2) return Number.NaN;
  if (y === 0) return Infinity;
  if (y === 2) return -Infinity;
  return y <= 1 ? -normalQuantileLower(y / 2) / SQRT2 : normalQuantileLower(1 - y / 2) / SQRT2;
};

/** The inverse error function. */
export const erfInverse = (y: number): number => {
  if (Number.isNaN(y) || y < -1 || y > 1) return Number.NaN;
  if (y === 1) return Infinity;
  if (y === -1) return -Infinity;
  if (Math.abs(y) >= 0.5) return y > 0 ? erfcInverse(1 - y) : -erfcInverse(1 + y);
  // Near zero, Newton on erf itself keeps the relative accuracy that 1 ± y loses.
  let x = (y * Math.sqrt(Math.PI)) / 2;
  for (let i = 0; i < 6; i++) {
    const step = (erf(x) - y) / ((2 / Math.sqrt(Math.PI)) * Math.exp(-x * x));
    x -= step;
    if (Math.abs(step) <= Math.abs(x) * EPS) break;
  }
  return x;
};

/** `ln Σ exp(xs)`, shifted by the maximum so it neither overflows nor underflows. */
export const logSumExp = (xs: ArrayLike<number>): number => {
  let max = -Infinity;
  for (let i = 0; i < xs.length; i++) if (xs[i]! > max) max = xs[i]!;
  if (max === -Infinity || max === Infinity) return max;
  let sum = 0;
  for (let i = 0; i < xs.length; i++) sum += Math.exp(xs[i]! - max);
  return max + Math.log(sum);
};

/** `ln(1 + eˣ)`, the softplus, without overflow. */
export const log1pExp = (x: number): number =>
  x <= -37 ? Math.exp(x) : x <= 18 ? Math.log1p(Math.exp(x)) : x <= 33.3 ? x + Math.exp(-x) : x;

/** The logistic function `1 / (1 + e⁻ˣ)`. */
export const expit = (x: number): number =>
  x >= 0 ? 1 / (1 + Math.exp(-x)) : Math.exp(x) / (1 + Math.exp(x));

/** The log-odds `ln(p / (1 − p))`. */
export const logit = (p: number): number => Math.log(p / (1 - p));

/** `ln C(n, k)` for real `n ≥ k ≥ 0`. */
export const logChoose = (n: number, k: number): number =>
  k < 0 || k > n
    ? -Infinity
    : k === 0 || k === n
      ? 0
      : -Math.log(n + 1) - logBeta(n - k + 1, k + 1);

/** A root search's outcome. */
export interface BrentResult {
  readonly root: number;
  readonly iterations: number;
  readonly converged: boolean;
}

/**
 * The root of `f` in `[lo, hi]`, where `f(lo)` and `f(hi)` differ in sign, by
 * Brent's method.
 */
// fallow-ignore-next-line complexity -- Brent's published algorithm, kept branch for branch
export const brent = (
  f: (x: number) => number,
  loIn: number,
  hiIn: number,
  tolerance = 4 * EPS,
  maxIterations = 200,
): BrentResult => {
  let a = loIn;
  let b = hiIn;
  let fa = f(a);
  let fb = f(b);
  if (fa === 0) return { root: a, iterations: 0, converged: true };
  if (fb === 0) return { root: b, iterations: 0, converged: true };
  if (fa * fb > 0) return { root: Number.NaN, iterations: 0, converged: false };
  let c = a;
  let fc = fa;
  let d = b - a;
  let e = d;
  for (let i = 1; i <= maxIterations; i++) {
    if (fb * fc > 0) {
      c = a;
      fc = fa;
      d = b - a;
      e = d;
    }
    if (Math.abs(fc) < Math.abs(fb)) {
      a = b;
      b = c;
      c = a;
      fa = fb;
      fb = fc;
      fc = fa;
    }
    const tol = 2 * EPS * Math.abs(b) + 0.5 * tolerance;
    const m = 0.5 * (c - b);
    if (Math.abs(m) <= tol || fb === 0) return { root: b, iterations: i, converged: true };
    if (Math.abs(e) >= tol && Math.abs(fa) > Math.abs(fb)) {
      const s = fb / fa;
      let p: number;
      let q: number;
      if (a === c) {
        p = 2 * m * s;
        q = 1 - s;
      } else {
        const qq = fa / fc;
        const r = fb / fc;
        p = s * (2 * m * qq * (qq - r) - (b - a) * (r - 1));
        q = (qq - 1) * (r - 1) * (s - 1);
      }
      if (p > 0) q = -q;
      else p = -p;
      if (2 * p < Math.min(3 * m * q - Math.abs(tol * q), Math.abs(e * q))) {
        e = d;
        d = p / q;
      } else {
        d = m;
        e = m;
      }
    } else {
      d = m;
      e = m;
    }
    a = b;
    fa = fb;
    b += Math.abs(d) > tol ? d : m > 0 ? tol : -tol;
    fb = f(b);
  }
  return { root: b, iterations: maxIterations, converged: false };
};

/**
 * `ln Φ(z)`, accurate far into the lower tail where `Φ` underflows: the
 * asymptotic series of Mills' ratio below −20.
 */
export const logNormalCdf = (z: number): number => {
  if (z >= -20) return Math.log(normalCdf(z));
  const r = 1 / (z * z);
  let term = 1;
  let sum = 1;
  for (let k = 1; k < 12; k++) {
    term *= -(2 * k - 1) * r;
    sum += term;
  }
  return -0.5 * z * z - LN_SQRT_2PI - Math.log(-z) + Math.log(sum);
};

/** `e⁻ˣ·I_ν(x)` for `ν` = 0 or 1 and `x ≥ 0`: the power series below 30, Hankel's expansion above. */
const besselIScaled = (nu: 0 | 1, x: number): number => {
  if (x < 30) {
    const q = (x * x) / 4;
    let term = nu === 0 ? 1 : x / 2;
    let sum = term;
    for (let k = 1; k < 500; k++) {
      term *= q / (k * (k + nu));
      sum += term;
      if (term < sum * EPS) break;
    }
    return sum * Math.exp(-x);
  }
  const mu = 4 * nu * nu;
  let term = 1;
  let sum = 1;
  for (let k = 1; k < 200; k++) {
    const next = (term * -(mu - (2 * k - 1) ** 2)) / (8 * k * x);
    if (Math.abs(next) >= Math.abs(term)) break;
    term = next;
    sum += term;
    if (Math.abs(term) < sum * EPS) break;
  }
  return sum / Math.sqrt(2 * Math.PI * x);
};

/** `e^{−|x|}·I₀(x)`, the scaled modified Bessel function of order zero. */
export const besselI0e = (x: number): number =>
  Number.isNaN(x)
    ? Number.NaN
    : x === Infinity || x === -Infinity
      ? 0
      : besselIScaled(0, Math.abs(x));

/** `e^{−|x|}·I₁(x)`, the scaled modified Bessel function of order one. */
export const besselI1e = (x: number): number =>
  Number.isNaN(x)
    ? Number.NaN
    : x === Infinity || x === -Infinity
      ? 0
      : Math.sign(x) * besselIScaled(1, Math.abs(x));

/** `T(h, a)` for `0 ≤ a ≤ 1` by tanh–sinh quadrature, the peak `e^{−h²/2}` factored out. */
const owensTUnit = (h: number, a: number): number => {
  const h2 = (h * h) / 2;
  let sum = 0;
  const step = 1 / 32;
  for (let i = -160; i <= 160; i++) {
    const t = i * step;
    const s = (Math.PI / 2) * Math.sinh(t);
    const e = Math.exp(-2 * Math.abs(s));
    const small = e / (1 + e);
    if (small === 0) continue;
    const u = s < 0 ? small : 1 - small;
    const cosh = Math.cosh(s);
    const weight = (step * (Math.PI / 4) * Math.cosh(t)) / (cosh * cosh);
    const x2 = a * a * u * u;
    sum += (weight * Math.exp(-h2 * x2)) / (1 + x2);
  }
  return ((a * Math.exp(-h2)) / (2 * Math.PI)) * sum;
};

/**
 * Owen's T function `T(h, a) = (1/2π) ∫₀ᵃ e^{−h²(1+x²)/2} / (1 + x²) dx`, the
 * bivariate normal and skew-normal CDF kernel. For `|a| > 1` it uses
 * `T(h, a) = ½Φ(h) + ½Φ(ah) − Φ(h)Φ(ah) − T(ah, 1/a)` (for `h ≥ 0`).
 */
export const owensT = (hIn: number, aIn: number): number => {
  if (Number.isNaN(hIn) || Number.isNaN(aIn)) return Number.NaN;
  const h = Math.abs(hIn);
  const a = Math.abs(aIn);
  const sign = Math.sign(aIn);
  if (a === 0) return 0;
  if (a === Infinity) return sign * (h === 0 ? 0.25 : 0.5 * normalCdf(-h));
  if (a <= 1) return sign * owensTUnit(h, a);
  const ah = a * h;
  // Upper tails, so the two Φ products don't cancel to rounding error.
  const qh = normalCdf(-h);
  const qah = normalCdf(-ah);
  const value =
    h === 0 ? 0.25 - owensTUnit(0, 1 / a) : 0.5 * (qh + qah) - qh * qah - owensTUnit(ah, 1 / a);
  return sign * value;
};

/** The multivariate log-gamma `ln Γ_p(a) = p(p − 1)/4 · ln π + Σⱼ ln Γ(a + (1 − j)/2)`. */
export const logMultivariateGamma = (p: number, a: number): number => {
  let sum = (p * (p - 1) * Math.log(Math.PI)) / 4;
  for (let j = 1; j <= p; j++) sum += logGamma(a + (1 - j) / 2);
  return sum;
};

/**
 * Hill's approximation (ACM Algorithm 396) to the Student t quantile with
 * two-sided tail probability `P` (so `P(|T| > t) = P`), for `ν ≥ 1`: a start
 * for Newton's method, good to a few significant digits or better.
 */
const studentTQuantileStart = (df: number, twoSided: number): number => {
  const a = 1 / (df - 0.5);
  const b = 48 / (a * a);
  let c = (((20700 * a) / b - 98) * a - 16) * a + 96.36;
  const d = ((94.5 / (b + c) - 3) / b + 1) * Math.sqrt(a * Math.PI * 0.5) * df;
  let y = (d * twoSided) ** (2 / df);
  if (y > 0.05 + a) {
    const x = normalQuantile(0.5 * twoSided);
    y = x * x;
    if (df < 5) c += 0.3 * (df - 4.5) * (x + 0.6);
    c = (((0.05 * d * x - 5) * x - 7) * x - 2) * x + b + c;
    y = (((((0.4 * y + 6.3) * y + 36) * y + 94.5) / c - y - 3) / b + 1) * x;
    y = Math.expm1(a * y * y);
  } else {
    y =
      ((1 / (((df + 6) / (df * y) - 0.089 * d - 0.822) * (df + 2) * 3) + 0.5 / (df + 4)) * y - 1) *
        ((df + 1) / (df + 2)) +
      1 / y;
  }
  return Math.sqrt(df * y);
};

/**
 * The standard Student t with `P(T > t) = r` (`r ≤ ½`, `ν ≥ 3`): Hill's
 * start polished by Halley's method on `upperTail`; `NaN` if it fails to
 * settle. Halley's step triples the digits, so one tail evaluation usually
 * suffices. `logNormaliser` is the log of the density's constant.
 */
export const studentTUpperQuantile = (
  df: number,
  r: number,
  logNormaliser: number,
  upperTail: (t: number) => number,
): number => {
  let t = studentTQuantileStart(df, 2 * r);
  for (let i = 0; i < 8 && t > 0 && Number.isFinite(t); i++) {
    const t2 = t * t;
    const density = Math.exp(logNormaliser - ((df + 1) / 2) * Math.log1p(t2 / df));
    // Near the centre `r − P(T > t)` cancels; `I_x(½, ν/2) = 1 − 2 P(T > t)` doesn't.
    const residual =
      r > 0.25
        ? (betaI(0.5, df / 2, t2 / (df + t2), df / (df + t2)) - (1 - 2 * r)) / 2
        : r - upperTail(t);
    const u = residual / density;
    const step = u / (1 + (u * (df + 1) * t) / (2 * (df + t2)));
    t -= step;
    if (Math.abs(step) <= 1e-7 * t) return t;
  }
  return Number.NaN;
};

/**
 * The standard Student t with `P(T > t) = r` (`0 < r ≤ ½`) in closed form
 * for `ν` = 1, 2 and 4 (Shaw's, for 4, rearranged so it keeps its digits
 * near the centre); `NaN` for any other `ν`.
 */
export const studentTUpperQuantileClosed = (df: number, r: number): number => {
  if (df === 1) return r > 0.25 ? Math.tan(Math.PI * (0.5 - r)) : 1 / Math.tan(Math.PI * r);
  if (df === 2) return (1 - 2 * r) / Math.sqrt(2 * r * (1 - r));
  if (df !== 4) return Number.NaN;
  const c = Math.sqrt(4 * r * (1 - r));
  const theta = r < 0.25 ? Math.acos(c) : Math.asin(1 - 2 * r);
  return 2 * Math.sqrt((2 * Math.sin((2 * theta) / 3) * Math.sin(theta / 3)) / c);
};
