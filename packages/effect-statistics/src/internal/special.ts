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

/** `a ln x − x − ln Γ(a)`, the incomplete gamma functions' common factor. */
const logGammaPrefix = (a: number, x: number): number =>
  a < 10
    ? a * Math.log(x) - x - logGamma(a)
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
  const lnGammaA = logGamma(a);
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
    return a * lnX + b * lnY - logBeta(a, b);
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
  const lnBeta = logBeta(a, b);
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

/** `erfc(x)` for `x ≥ 0`, through `Q(½, x²)` so it keeps its relative accuracy in the tail. */
const erfcPositive = (x: number): number => (x < 0.5 ? 1 - erfSmall(x) : gammaQ(0.5, x * x));

/** `erf(x)` for small `|x|`, by its Maclaurin series. */
const erfSmall = (x: number): number => {
  const x2 = x * x;
  let term = x;
  let sum = x;
  for (let n = 1; n < 100; n++) {
    term *= -x2 / n;
    const next = term / (2 * n + 1);
    sum += next;
    if (Math.abs(next) <= Math.abs(sum) * EPS) break;
  }
  return (2 / Math.sqrt(Math.PI)) * sum;
};

/** The error function. */
export const erf = (x: number): number => {
  if (Number.isNaN(x)) return Number.NaN;
  if (Math.abs(x) < 0.5) return erfSmall(x);
  return x > 0 ? 1 - erfcPositive(x) : erfcPositive(-x) - 1;
};

/** The complementary error function `1 − erf(x)`. */
export const erfc = (x: number): number => {
  if (Number.isNaN(x)) return Number.NaN;
  return x >= 0 ? erfcPositive(x) : 2 - erfcPositive(-x);
};

/** The standard normal CDF `Φ(z)`. */
export const normalCdf = (z: number): number => 0.5 * erfc(-z / SQRT2);

const ACKLAM_A = [
  -3.969683028665376e1, 2.209460984245205e2, -2.759285104469687e2, 1.38357751867269e2,
  -3.066479806614716e1, 2.506628277459239,
] as const;
const ACKLAM_B = [
  -5.447609879822406e1, 1.615858368580409e2, -1.556989798598866e2, 6.680131188771972e1,
  -1.328068155288572e1,
] as const;
const ACKLAM_C = [
  -7.784894002430293e-3, -3.223964580411365e-1, -2.400758277161838, -2.549732539343734,
  4.374664141464968, 2.938163982698783,
] as const;
const ACKLAM_D = [
  7.784695709041462e-3, 3.224671290700398e-1, 2.445134137142996, 3.754408661907416,
] as const;

/** Acklam's approximation to `Φ⁻¹(p)` for `p ≤ ½`, good to about 1e-9. */
const acklamLower = (p: number): number => {
  if (p < 0.02425) {
    const q = Math.sqrt(-2 * Math.log(p));
    return (
      (((((ACKLAM_C[0] * q + ACKLAM_C[1]) * q + ACKLAM_C[2]) * q + ACKLAM_C[3]) * q + ACKLAM_C[4]) *
        q +
        ACKLAM_C[5]) /
      ((((ACKLAM_D[0] * q + ACKLAM_D[1]) * q + ACKLAM_D[2]) * q + ACKLAM_D[3]) * q + 1)
    );
  }
  const q = p - 0.5;
  const r = q * q;
  return (
    ((((((ACKLAM_A[0] * r + ACKLAM_A[1]) * r + ACKLAM_A[2]) * r + ACKLAM_A[3]) * r + ACKLAM_A[4]) *
      r +
      ACKLAM_A[5]) *
      q) /
    (((((ACKLAM_B[0] * r + ACKLAM_B[1]) * r + ACKLAM_B[2]) * r + ACKLAM_B[3]) * r + ACKLAM_B[4]) *
      r +
      1)
  );
};

/** `Φ⁻¹(p)` for `p ≤ ½`: Acklam, then two Halley steps against `erfc`. */
const normalQuantileLower = (p: number): number => {
  let x = acklamLower(p);
  for (let i = 0; i < 2; i++) {
    const e = 0.5 * erfc(-x / SQRT2) - p;
    const u = e * SQRT_2PI * Math.exp((x * x) / 2);
    x -= u / (1 + (x * u) / 2);
  }
  return x;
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
