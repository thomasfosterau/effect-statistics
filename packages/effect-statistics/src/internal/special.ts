/**
 * Special-function kernels. Densities follow Loader's saddle-point method
 * (`stirlerr`, `bd0`), as R's `dbinom` and `dpois` do, so they stay accurate
 * for large arguments where differences of `logGamma` cancel.
 *
 * @internal
 */
import { legendre } from "./numerics.ts";

const EPS = 2.220446049250313e-16;
const FPMIN = 1e-300;
/** `ln √(2π)`. */
export const LN_SQRT_2PI = 0.9189385332046728;
const LN_2PI = 1.8378770664093453;
const SQRT2 = Math.SQRT2;
const SQRT_2PI = 2.5066282746310002;
const MAX_ITERATIONS = 100_000;

/** Lentz's guard: keeps a continued fraction's terms away from zero. */
const awayFromZero = (variance: number): number => (Math.abs(variance) < FPMIN ? FPMIN : variance);

/** A rough `Φ⁻¹` of the smaller tail (Abramowitz and Stegun 26.2.22), as a starting point. */
const roughNormalQuantile = (left: number, right: number): number => {
  const root = Math.sqrt(-2 * Math.log(left < 0.5 ? left : right));
  const difference = (2.30753 + root * 0.27061) / (1 + root * (0.99229 + root * 0.04481)) - root;
  return left < 0.5 ? -difference : difference;
};

const LANCZOS = [
  0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313,
  -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6,
  1.5056327351493116e-7,
] as const;

const lanczos = (value: number): number => {
  const difference = value - 1;
  let sum = LANCZOS[0];
  for (let row = 1; row < 9; row++) sum += LANCZOS[row]! / (difference + row);
  const statistic = difference + 7.5;
  return LN_SQRT_2PI + (difference + 0.5) * Math.log(statistic) - statistic + Math.log(sum);
};

/**
 * The Stirling correction `ln Γ(z) − ((z − ½) ln z − z + ln √(2π))`, which
 * tends to `1 / (12z)`.
 */
const stirlerr = (zScore: number): number => {
  if (zScore >= 15) {
    const quotient = 1 / zScore;
    const r2 = quotient * quotient;
    return (
      quotient * (1 / 12 - r2 * (1 / 360 - r2 * (1 / 1260 - r2 * (1 / 1680 - (r2 * 1) / 1188))))
    );
  }
  return lanczos(zScore) - (zScore - 0.5) * Math.log(zScore) + zScore - LN_SQRT_2PI;
};

/** `ln |Γ(x)|`: Lanczos below 15, Stirling with its correction above. */
export const logGamma = (value: number): number => {
  if (Number.isNaN(value)) return Number.NaN;
  if (value === Infinity) return Infinity;
  if (value <= 0 && Number.isInteger(value)) return Infinity;
  if (value < 0.5)
    return Math.log(Math.PI / Math.abs(Math.sin(Math.PI * value))) - logGamma(1 - value);
  if (value >= 15) return (value - 0.5) * Math.log(value) - value + LN_SQRT_2PI + stirlerr(value);
  return lanczos(value);
};

/** `Γ(x)`, signed. */
export const gammaFn = (value: number): number => {
  if (Number.isInteger(value) && value > 0 && value <= 171) {
    let result = 1;
    for (let row = 2; row < value; row++) result *= row;
    return result;
  }
  if (value <= 0 && Number.isInteger(value)) return Number.NaN;
  const magnitude = Math.exp(logGamma(value));
  // Γ is negative on (−2k − 1, −2k).
  return value < 0 && Math.floor(value) % 2 !== 0 ? -magnitude : magnitude;
};

/** `ln B(a, b)`, without cancellation when both are large. */
export const logBeta = (left: number, right: number): number => {
  const lo = Math.min(left, right);
  const hi = Math.max(left, right);
  const sum = left + right;
  if (lo >= 15) {
    return (
      (lo - 0.5) * Math.log(lo / sum) +
      hi * Math.log1p(-lo / sum) -
      0.5 * Math.log(hi) +
      LN_SQRT_2PI +
      stirlerr(lo) +
      stirlerr(hi) -
      stirlerr(sum)
    );
  }
  if (hi >= 15) {
    // ln Γ(hi) − ln Γ(hi + lo), by Stirling, then ln Γ(lo) directly.
    const diff =
      (hi - 0.5) * Math.log1p(-lo / sum) - lo * Math.log(sum) + lo + stirlerr(hi) - stirlerr(sum);
    return logGamma(lo) + diff;
  }
  return logGamma(left) + logGamma(right) - logGamma(sum);
};

/** `ln x − 1 / (2x) − ψ(x)` for `x ≥ 12`, by its asymptotic series. */
const digammaTail = (value: number): number => {
  const quotient = 1 / (value * value);
  return (
    quotient *
    (1 / 12 - quotient * (1 / 120 - quotient * (1 / 252 - quotient * (1 / 240 - quotient / 132))))
  );
};

/** `ψ(x)`, the digamma function. */
export const digamma = (xIn: number): number => {
  let currentXIn = xIn;
  if (Number.isNaN(currentXIn) || currentXIn === -Infinity) return Number.NaN;
  if (currentXIn <= 0 && Number.isInteger(currentXIn)) return Number.NaN;
  let result = 0;
  if (currentXIn < 0) {
    result = -Math.PI / Math.tan(Math.PI * currentXIn);
    currentXIn = 1 - currentXIn;
  }
  while (currentXIn < 12) {
    result -= 1 / currentXIn;
    currentXIn += 1;
  }
  return result + Math.log(currentXIn) - 0.5 / currentXIn - digammaTail(currentXIn);
};

/** `ψ(x + step) − ψ(x)` for positive arguments, without cancellation for a large `x`. */
export const digammaStep = (value: number, step: number): number => {
  const raised = value + step;
  if (value < 12) return digamma(raised) - digamma(value);
  return (
    Math.log1p(step / value) +
    (0.5 * (step / value)) / raised +
    digammaTail(value) -
    digammaTail(raised)
  );
};

/** What is left of a shape's terms in `betaEntropyCore` once Stirling's leading parts cancel. */
const entropyRest = (value: number): number => stirlerr(value) + value * digammaTail(value);

/**
 * `ln B(a, b) + a (ψ(a + b) − ψ(a)) + b (ψ(a + b) − ψ(b))`, the part of a beta
 * variable's entropy whose terms grow with the shapes and cancel.
 */
export const betaEntropyCore = (left: number, right: number): number => {
  const sum = left + right;
  if (Math.min(left, right) < 15)
    return (
      logBeta(left, right) + left * digammaStep(left, right) + right * digammaStep(right, left)
    );
  return (
    LN_SQRT_2PI +
    0.5 * (1 + Math.log(sum / left) - Math.log(right)) +
    entropyRest(left) +
    entropyRest(right) -
    entropyRest(sum)
  );
};

/** `ψ′(x)`, the trigamma function. */
export const trigamma = (xIn: number): number => {
  let currentXIn = xIn;
  if (Number.isNaN(currentXIn)) return Number.NaN;
  if (currentXIn <= 0 && Number.isInteger(currentXIn)) return Infinity;
  if (currentXIn < 0) {
    const spread = Math.PI / Math.sin(Math.PI * currentXIn);
    return -trigamma(1 - currentXIn) + spread * spread;
  }
  let result = 0;
  while (currentXIn < 12) {
    result += 1 / (currentXIn * currentXIn);
    currentXIn += 1;
  }
  const quotient = 1 / currentXIn;
  const product = quotient * quotient;
  return (
    result +
    quotient +
    product / 2 +
    quotient * product * (1 / 6 - product * (1 / 30 - product * (1 / 42 - product / 30)))
  );
};

/** `ln(1 + t) − t`, accurate for small `t`. */
export const log1pmx = (statistic: number): number => {
  // Negated so that NaN, for which the series never settles, leaves here too.
  if (!(Math.abs(statistic) <= 0.25)) return Math.log1p(statistic) - statistic;
  // ln(1 + t) = 2 atanh(y) with y = t / (2 + t); its leading term 2y − t is −t² / (2 + t).
  const quotient = statistic / (2 + statistic);
  const y2 = quotient * quotient;
  let term = quotient * y2;
  let sum = 0;
  for (let inner = 3; ; inner += 2) {
    const next = term / inner;
    sum += next;
    if (Math.abs(next) <= Math.abs(sum) * EPS) break;
    term *= y2;
  }
  return (-statistic * statistic) / (2 + statistic) + 2 * sum;
};

/** Loader's deviance `k ln(k / m) + m − k`, accurate when `k ≈ m`. */
const bd0 = (component: number, mean: number): number => {
  if (component === 0) return mean;
  if (mean === 0) return Infinity;
  const quotient = (component - mean) / mean;
  return mean * (log1pmx(quotient) + quotient * Math.log1p(quotient));
};

/** `ln` of the Poisson mass at real `k` with mean `lambda`. */
export const logPoissonRaw = (component: number, lambda: number): number => {
  if (lambda === 0) return component === 0 ? 0 : -Infinity;
  if (component === 0) return -lambda;
  if (!Number.isFinite(lambda)) return -Infinity;
  return -stirlerr(component) - bd0(component, lambda) - 0.5 * (LN_2PI + Math.log(component));
};

/** With `probability` or `q` zero the mass is a point at `0` or `count`. */
const logBinomialDegenerate = (component: number, count: number, probability: number): number =>
  component === (probability === 0 ? 0 : count) ? 0 : -Infinity;

/** The mass at `k = 0` or `k = n`: `qⁿ` or `pⁿ`, through `log1p` when the base is near 1. */
const logBinomialEnd = (
  component: number,
  count: number,
  probability: number,
  quantile: number,
): number => {
  if (count === 0) return 0;
  const base = component === 0 ? quantile : probability;
  const other = component === 0 ? probability : quantile;
  return other < 0.1 ? count * Math.log1p(-other) : count * Math.log(base);
};

/** `ln` of the binomial mass at real `k` of `n` with probabilities `p`, `q = 1 − p`. */
export const logBinomialRaw = (
  component: number,
  count: number,
  probability: number,
  quantile: number,
): number => {
  if (probability === 0 || quantile === 0)
    return logBinomialDegenerate(component, count, probability);
  if (component < 0 || component > count) return -Infinity;
  if (component === 0 || component === count)
    return logBinomialEnd(component, count, probability, quantile);
  const lc =
    stirlerr(count) -
    stirlerr(component) -
    stirlerr(count - component) -
    bd0(component, count * probability) -
    bd0(count - component, count * quantile);
  const lf = LN_2PI + Math.log(component) + Math.log1p(-component / count);
  return lc - 0.5 * lf;
};

// One-entry memos of `ln Γ(a)` and `ln B(a, b)` for the incomplete gamma and
// beta functions: a distribution's CDF calls them with the same shape every
// time, and these logarithms were a third of each call. Slots: the
// arguments, then the value.
const logGammaMemo = new Float64Array([Number.NaN, Number.NaN]);
const logBetaMemo = new Float64Array([Number.NaN, Number.NaN, Number.NaN]);

const logGammaOfShape = (amount: number): number => {
  if (amount !== logGammaMemo[0]) {
    logGammaMemo[1] = logGamma(amount);
    logGammaMemo[0] = amount;
  }
  return logGammaMemo[1]!;
};

const logBetaOfShape = (left: number, right: number): number => {
  if (left !== logBetaMemo[0] || right !== logBetaMemo[1]) {
    logBetaMemo[2] = logBeta(left, right);
    logBetaMemo[0] = left;
    logBetaMemo[1] = right;
  }
  return logBetaMemo[2]!;
};

/** `a ln x − x − ln Γ(a)`, the incomplete gamma functions' common factor. */
const logGammaPrefix = (amount: number, value: number): number =>
  amount < 10
    ? amount * Math.log(value) - value - logGammaOfShape(amount)
    : -bd0(amount, value) + 0.5 * Math.log(amount) - LN_SQRT_2PI - stirlerr(amount);

const gammaSeries = (amount: number, value: number): number => {
  let ap = amount;
  let del = 1 / amount;
  let sum = del;
  for (let row = 0; row < MAX_ITERATIONS; row++) {
    ap += 1;
    del *= value / ap;
    sum += del;
    if (Math.abs(del) < Math.abs(sum) * EPS) break;
  }
  return sum * Math.exp(logGammaPrefix(amount, value));
};

const gammaContinuedFraction = (amount: number, value: number): number => {
  let difference = value + 1 - amount;
  let firstQuotient = 1 / FPMIN;
  let secondQuotient = 1 / difference;
  let step = secondQuotient;
  for (let row = 1; row < MAX_ITERATIONS; row++) {
    const an = -row * (row - amount);
    difference += 2;
    secondQuotient = 1 / awayFromZero(an * secondQuotient + difference);
    firstQuotient = awayFromZero(difference + an / firstQuotient);
    const del = secondQuotient * firstQuotient;
    step *= del;
    if (Math.abs(del - 1) < EPS) break;
  }
  return Math.exp(logGammaPrefix(amount, value)) * step;
};

/**
 * `ln Γ(h + ½) − ln Γ(h) − ½ ln h`, which tends to `−1 / (8h)`, to full
 * precision: by Stirling's series, after raising a small `h` by recurrence.
 */
export const logGammaHalfStep = (half: number): number => {
  let raised = half;
  let sum = 0;
  // The step from `h` to `h + 1` is ½ ln((h + ½)² / (h(h + 1))).
  for (; raised < 15; raised++) sum -= 0.5 * Math.log1p(0.25 / (raised * (raised + 1)));
  return sum + raised * log1pmx(0.5 / raised) + stirlerr(raised + 0.5) - stirlerr(raised);
};

// Temme's uniform expansion (DLMF 8.12.7): the coefficients of `a⁻ᵏ` as Taylor
// series in `η`, constant term last. Cut off for `a ≥ TEMME_SHAPE` and
// `|x − a| ≤ TEMME_RANGE · a`, where what is left out is below an ulp.
const TEMME_SHAPE = 1e5;
const TEMME_RANGE = 0.1;
const TEMME_C0 = [
  -1.7665952736826078e-7, 8.296711340953087e-7, -0.00000185406221071516, -0.0000021854485106799924,
  0.00003919263178522438, -0.0001787551440329218, 0.0003527336860670194, 0.0011574074074074073,
  -0.014814814814814815, 0.08333333333333333, -0.3333333333333333,
] as const;
const TEMME_C1 = [
  -0.000018098550334489977, -4.018775720164609e-7, 0.00020576131687242798, -0.0009902263374485596,
  0.0026455026455026454, -0.003472222222222222, -0.001851851851851852,
] as const;
const TEMME_C2 = [
  0.0000020093878600823047, 0.0007716049382716049, -0.0026813271604938273, 0.004133597883597883,
] as const;
const TEMME_C3 = 0.0006494341563786008;

/** A polynomial, highest degree first. */
export const horner = (value: number, code: ReadonlyArray<number>): number => {
  let sum = 0;
  for (let row = 0; row < code.length; row++) sum = sum * value + code[row]!;
  return sum;
};

/** `P(a, x)` for `x < a`, or `Q(a, x)` above: the tail on the side of `x`, in a fixed number of terms. */
const gammaTemmeTail = (amount: number, value: number): number => {
  const deviance = bd0(amount, value);
  const sign = value < amount ? -1 : 1;
  const eta = sign * Math.sqrt((2 * deviance) / amount);
  const series =
    horner(eta, TEMME_C0) +
    (horner(eta, TEMME_C1) + (horner(eta, TEMME_C2) + TEMME_C3 / amount) / amount) / amount;
  return (
    0.5 * erfc(Math.sqrt(deviance)) +
    (sign * Math.exp(-deviance) * series) / (SQRT_2PI * Math.sqrt(amount))
  );
};

/**
 * `P(a, x)` (`isLower`) or `Q(a, x)` for a large shape. Kept out of `gammaP`
 * and `gammaQ`, which are small enough to inline without it.
 */
const gammaLargeShape = (amount: number, value: number, isLower: boolean): number => {
  const isBelow = value < amount;
  const tail =
    Math.abs(value - amount) <= TEMME_RANGE * amount
      ? gammaTemmeTail(amount, value)
      : isBelow
        ? gammaSeries(amount, value)
        : gammaContinuedFraction(amount, value);
  return isBelow === isLower ? tail : 1 - tail;
};

/** The regularised lower incomplete gamma function `P(a, x)`. */
export const gammaP = (amount: number, value: number): number => {
  if (Number.isNaN(amount) || Number.isNaN(value)) return Number.NaN;
  if (value <= 0) return 0;
  if (value === Infinity) return 1;
  if (amount >= TEMME_SHAPE) return gammaLargeShape(amount, value, true);
  return value < amount + 1
    ? gammaSeries(amount, value)
    : 1 - gammaContinuedFraction(amount, value);
};

/** The regularised upper incomplete gamma function `Q(a, x) = 1 − P(a, x)`. */
export const gammaQ = (amount: number, value: number): number => {
  if (Number.isNaN(amount) || Number.isNaN(value)) return Number.NaN;
  if (value <= 0) return 1;
  if (value === Infinity) return 0;
  if (amount >= TEMME_SHAPE) return gammaLargeShape(amount, value, false);
  return value < amount + 1
    ? 1 - gammaSeries(amount, value)
    : gammaContinuedFraction(amount, value);
};

/** `x` with `P(a, x) = p` (or `Q(a, x) = q`, given `q = 1 − p` exactly). Halley's method. */
// fallow-ignore-next-line complexity -- Numerical Recipes' invgammp, kept step for step
export const gammaPInverse = (
  amount: number,
  probability: number,
  difference = 1 - probability,
): number => {
  if (Number.isNaN(amount) || Number.isNaN(probability)) return Number.NaN;
  if (probability <= 0) return 0;
  if (difference <= 0) return Infinity;
  let value: number;
  if (amount > 1) {
    const zScore = roughNormalQuantile(probability, difference);
    value = Math.max(1e-3, amount * (1 - 1 / (9 * amount) - zScore / (3 * Math.sqrt(amount))) ** 3);
  } else {
    const statistic = 1 - amount * (0.253 + amount * 0.12);
    value =
      probability < statistic
        ? (probability / statistic) ** (1 / amount)
        : 1 - Math.log(difference / (1 - statistic));
    // The leading term, `x^a / Γ(a + 1) = p`, is exact here, where `1 / x` overflows below.
    if (value < FPMIN) return Math.exp((Math.log(probability) + logGamma(amount + 1)) / amount);
  }
  for (let column = 0; column < 100; column++) {
    if (value <= 0) return 0;
    // Work on whichever tail is smaller, so the error is relative to it.
    const err =
      probability < 0.5 ? gammaP(amount, value) - probability : difference - gammaQ(amount, value);
    const density = Math.exp(logGammaPrefix(amount, value)) / value;
    if (density === 0) break;
    const quotient = err / density;
    const step = quotient / (1 - 0.5 * Math.min(1, quotient * ((amount - 1) / value - 1)));
    value -= step;
    if (value <= 0) value = 0.5 * (value + step);
    if (Math.abs(step) < EPS * 4 * value) break;
  }
  return value;
};

/** `ln(x^a (1 − x)^b / B(a, b))`, without cancellation for large `first` and `second`. */
export const logBetaPrefix = (
  first: number,
  second: number,
  value: number,
  response: number,
): number => {
  // `bd0` would overflow for an `x` this close to an end.
  if (Math.min(first, second) < 10 || Math.min(value, response) < 1e-100) {
    const lnX = value < 0.5 ? Math.log(value) : Math.log1p(-response);
    const lnY = response < 0.5 ? Math.log(response) : Math.log1p(-value);
    return first * lnX + second * lnY - logBetaOfShape(first, second);
  }
  const sum = first + second;
  return (
    -bd0(first, value * sum) -
    bd0(second, response * sum) +
    0.5 * Math.log((first / sum) * second) -
    LN_SQRT_2PI -
    stirlerr(first) -
    stirlerr(second) +
    stirlerr(sum)
  );
};

const betaContinuedFraction = (first: number, second: number, value: number): number => {
  const qab = first + second;
  const qap = first + 1;
  const qam = first - 1;
  let third = 1;
  let quotient = 1 / awayFromZero(1 - (qab * value) / qap);
  let step = quotient;
  for (let index = 1; index < MAX_ITERATIONS; index++) {
    const m2 = 2 * index;
    const even = (index * (second - index) * value) / ((qam + m2) * (first + m2));
    quotient = 1 / awayFromZero(1 + even * quotient);
    third = awayFromZero(1 + even / third);
    step *= quotient * third;
    const odd = (-(first + index) * (qab + index) * value) / ((first + m2) * (qap + m2));
    quotient = 1 / awayFromZero(1 + odd * quotient);
    third = awayFromZero(1 + odd / third);
    const del = quotient * third;
    step *= del;
    if (Math.abs(del - 1) < EPS) break;
  }
  return step;
};

/** `I_x(a, b)` for `value` below the mean, by its continued fraction unless both shapes are large. */
const betaLowerTail = (first: number, second: number, value: number, response: number): number =>
  Math.min(first, second) >= SMOOTH_SHAPE
    ? betaByQuadrature(first, second, value, response)
    : (Math.exp(logBetaPrefix(first, second, value, response)) *
        betaContinuedFraction(first, second, value)) /
      first;

// From here `a` is large enough, next to `b`, for the gamma form of `I_x(a, b)`.
const LARGE_SHAPE = 1e5;

/** Whether what `betaByGamma` leaves out for `I_x(large, other)` is below an ulp. */
const isLopsided = (large: number, other: number): boolean =>
  large >= LARGE_SHAPE && (other / large) * (other / large) * other <= 1e-7;

/**
 * `I_x(a, b)` for a large `a`, or its complement, where the continued fraction
 * loses digits. With `T = a + (b − 1) / 2` and `v = −T ln x`, the integrand is
 * that of the gamma function's tail at `v` times `1 + (b − 1) v² / (24 T²) + …`
 * (after DiDonato and Morris, 1992, algorithm BGRAT).
 */
const betaByGamma = (
  large: number,
  other: number,
  value: number,
  difference: number,
  gammaTail: (amount: number, value: number) => number,
): number => {
  const shape = large + (other - 1) / 2;
  const tail = -shape * (value < 0.5 ? Math.log(value) : Math.log1p(-difference));
  const correction = ((other / shape) * ((other * other - 1) / shape)) / 24;
  return (gammaTail(other, tail) + correction * gammaTail(other + 2, tail)) / (1 + correction);
};

// Where both shapes are at least this, `betaLowerTail` integrates the density.
const SMOOTH_SHAPE = 1e4;
const TAIL_POINTS = 32;
const TAIL_RULE = /* @__PURE__ */ legendre(TAIL_POINTS);

/**
 * `I_x(a, b)` for `x` below the mean and two large shapes, by Gauss–Legendre
 * quadrature of the density from `x` down, relative to its value there. In
 * units of the density's width it is close to `exp(−λt − t²/2)`, so a fixed
 * rule does; the continued fraction takes about `√a` steps, and loses digits.
 */
const betaByQuadrature = (
  first: number,
  second: number,
  value: number,
  response: number,
): number => {
  const density = Math.exp(logBetaPrefix(first, second, value, response));
  if (density === 0) return 0;
  const [nodes, weights] = TAIL_RULE;
  const left = (first - 1) / value;
  const right = (second - 1) / response;
  const width = 1 / Math.sqrt(left / value + right / response);
  const slope = (left - right) * width;
  // Where the integrand has fallen to e⁻⁴⁵.
  const half = 45 / (slope + Math.sqrt(slope * slope + 90));
  let sum = 0;
  for (let index = 0; index < TAIL_POINTS; index++) {
    const distance = half * (1 + nodes[index]!);
    const step = distance * width;
    sum +=
      weights[index]! *
      Math.exp(
        -slope * distance +
          (first - 1) * log1pmx(-step / value) +
          (second - 1) * log1pmx(step / response),
      );
  }
  return density * ((width / value) * (half / response)) * sum;
};

/**
 * The regularised incomplete beta function `I_x(a, b)`. Pass `y = 1 − x` when
 * it is known more exactly than `1 − x`.
 */
export const betaI = (
  first: number,
  second: number,
  value: number,
  difference = 1 - value,
): number => {
  if (Number.isNaN(first) || Number.isNaN(second) || Number.isNaN(value)) return Number.NaN;
  if (value <= 0) return 0;
  if (difference <= 0) return 1;
  if (isLopsided(first, second)) return betaByGamma(first, second, value, difference, gammaQ);
  if (isLopsided(second, first)) return betaByGamma(second, first, difference, value, gammaP);
  return value < (first + 1) / (first + second + 2)
    ? betaLowerTail(first, second, value, difference)
    : 1 - betaLowerTail(second, first, difference, value);
};

/** `1 − I_x(a, b) = I_{1−x}(b, a)`, accurate when small. */
export const betaIComplement = (
  first: number,
  second: number,
  value: number,
  difference = 1 - value,
): number => {
  if (Number.isNaN(first) || Number.isNaN(second) || Number.isNaN(value)) return Number.NaN;
  if (value <= 0) return 1;
  if (difference <= 0) return 0;
  if (isLopsided(first, second)) return betaByGamma(first, second, value, difference, gammaP);
  if (isLopsided(second, first)) return betaByGamma(second, first, difference, value, gammaQ);
  return value < (first + 1) / (first + second + 2)
    ? 1 - betaLowerTail(first, second, value, difference)
    : betaLowerTail(second, first, difference, value);
};

/**
 * `−ln x` for the `x` with `1 − I_x(large, other) = p`: the gamma function's
 * quantile, moved by the first-order effect of `betaByGamma`'s correction.
 */
const betaInverseByGamma = (
  large: number,
  other: number,
  probability: number,
  difference: number,
): number => {
  const shape = large + (other - 1) / 2;
  const tail = gammaPInverse(other, probability, difference);
  return (tail / shape) * (1 + (((other - 1) / shape) * ((other + 1 + tail) / shape)) / 24);
};

/** `x` with `I_x(a, b) = p` (given `q = 1 − p` exactly). Halley's method with a bracket. */
export const betaIInverse = (
  first: number,
  second: number,
  probability: number,
  difference = 1 - probability,
): number => {
  if (Number.isNaN(first) || Number.isNaN(second) || Number.isNaN(probability)) return Number.NaN;
  if (probability <= 0) return 0;
  if (difference <= 0) return 1;
  if (isLopsided(first, second))
    return Math.exp(-betaInverseByGamma(first, second, difference, probability));
  if (isLopsided(second, first))
    return -Math.expm1(-betaInverseByGamma(second, first, probability, difference));
  // Solve the smaller tail: I_x(a, b) = p or, by symmetry, I_{1−x}(b, a) = q.
  if (probability > 0.5) {
    const complement = betaIInverseLower(second, first, difference, probability);
    // This close to 1 it has lost digits of `x`, which `p` still has unless `q` is tiny.
    if (complement < 0.999 || (difference < 0.01 && Math.min(first, second) < SMOOTH_SHAPE))
      return 1 - complement;
  }
  return betaIInverseLower(first, second, probability, difference);
};

/**
 * `ln x` for the leading term of `I_x(a, b) = p`, `x^a / (a B(a, b)) = p`. It
 * is all there is for an `x` too small for a double, and otherwise a bound on
 * the root: from below when `b ≥ 1`, from above when `b ≤ 1`.
 */
export const logBetaIInverseLeading = (
  first: number,
  second: number,
  probability: number,
): number => (Math.log(probability) + Math.log(first) + logBetaOfShape(first, second)) / first;

/** `I_x(a, b)` by its leading term, given `ln x`, for an `x` too small for a double. */
export const betaILeading = (first: number, second: number, logValue: number): number =>
  Math.exp(first * logValue - Math.log(first) - logBetaOfShape(first, second));

/** Below this, `x` is subnormal or nearly so, and the leading term is exact. */
export const BETA_LEADING_ONLY = FPMIN;

// fallow-ignore-next-line complexity -- Numerical Recipes' invbetai with a bisection safeguard
const betaIInverseLower = (
  first: number,
  second: number,
  probability: number,
  quantile: number,
): number => {
  const a1 = first - 1;
  const b1 = second - 1;
  const leading = Math.exp(logBetaIInverseLeading(first, second, probability));
  if (leading < BETA_LEADING_ONLY) return leading;
  let value: number;
  if (first >= 1 && second >= 1) {
    const zScore = roughNormalQuantile(probability, quantile);
    const al = (zScore * zScore - 3) / 6;
    const quotient = 2 / (1 / (2 * first - 1) + 1 / (2 * second - 1));
    const difference =
      (zScore * Math.sqrt(al + quotient)) / quotient -
      (1 / (2 * second - 1) - 1 / (2 * first - 1)) * (al + 5 / 6 - 2 / (3 * quotient));
    value = Math.max(leading, first / (first + second * Math.exp(2 * difference)));
  } else {
    const lna = Math.log(first / (first + second));
    const lnb = Math.log(second / (first + second));
    const firstQuotient = Math.exp(first * lna) / first;
    const secondQuotient = Math.exp(second * lnb) / second;
    const sum = firstQuotient + secondQuotient;
    value =
      probability < firstQuotient / sum ? leading : 1 - (second * sum * quantile) ** (1 / second);
  }
  if (!(value > 0 && value < 1)) value = 0.5;
  const lnBeta = logBetaOfShape(first, second);
  const isSmooth = Math.min(first, second) >= SMOOTH_SHAPE;
  let lo = 0;
  let hi = 1;
  for (let column = 0; column < 200; column++) {
    const reached = betaI(first, second, value);
    // The smaller tail, so the error is relative to it.
    const err =
      probability > 0.5 ? quantile - betaIComplement(first, second, value) : reached - probability;
    if (err === 0) return value;
    if (err < 0) lo = value;
    else hi = value;
    const density = isSmooth
      ? Math.exp(logBetaPrefix(first, second, value, 1 - value)) / value / (1 - value)
      : Math.exp(a1 * Math.log(value) + b1 * Math.log1p(-value) - lnBeta);
    let next: number;
    if (reached < 0.5 * probability || reached > 2 * probability) {
      // Far from a tail's root Halley's steps are tiny. Newton's on `ln I` in `ln x`, nearly a
      // straight line there, lands close to it. It is NaN, so bisects, if `reached` underflowed.
      next = value * Math.exp((reached / (density * value)) * Math.log(probability / reached));
    } else if (density > 0 && Number.isFinite(density)) {
      const quotient = err / density;
      const step = quotient / (1 - 0.5 * Math.min(1, quotient * (a1 / value - b1 / (1 - value))));
      if (Math.abs(step) <= EPS * 4 * value) return value - step;
      next = value - step;
    } else {
      next = Number.NaN;
    }
    if (!(next > lo && next < hi)) next = 0.5 * (lo + hi);
    if (Math.abs(next - value) <= EPS * 4 * Math.max(value, FPMIN) || hi - lo <= EPS * 4 * hi) {
      return next;
    }
    value = next;
  }
  return Number.NaN;
};

// Horner's rule at fixed degrees, unrolled: a loop over the coefficients
// costs twice as much. `monic` polynomials have an implicit leading 1.
const poly4 = (value: number, code: ReadonlyArray<number>): number =>
  (((code[0]! * value + code[1]!) * value + code[2]!) * value + code[3]!) * value + code[4]!;
const poly5 = (value: number, code: ReadonlyArray<number>): number =>
  poly4(value, code) * value + code[5]!;
const poly8 = (value: number, code: ReadonlyArray<number>): number =>
  (((poly4(value, code) * value + code[5]!) * value + code[6]!) * value + code[7]!) * value +
  code[8]!;
const monic5 = (value: number, code: ReadonlyArray<number>): number =>
  ((((value + code[0]!) * value + code[1]!) * value + code[2]!) * value + code[3]!) * value +
  code[4]!;
const monic6 = (value: number, code: ReadonlyArray<number>): number =>
  monic5(value, code) * value + code[5]!;
const monic8 = (value: number, code: ReadonlyArray<number>): number =>
  (monic6(value, code) * value + code[6]!) * value + code[7]!;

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
const erfSmall = (value: number): number => {
  const product = value * value;
  return (value * poly4(product, ERF_T)) / monic5(product, ERF_U);
};

/**
 * `exp(−x²)` without the relative error that rounding `x²` would cost in
 * the tail: `x = h + l` with `h` a multiple of 1/16, so `h²` is exact.
 */
const expMinusSquare = (value: number): number => {
  const quotient = Math.trunc(value * 16) / 16;
  return Math.exp(-quotient * quotient) * Math.exp(-(value - quotient) * (value + quotient));
};

// Past this `erfc` underflows; before it, halving `h²` keeps the product normal.
const ERFC_UNDERFLOW = 27.3;

/** `erfc(x)` for `x ≥ 0`, keeping its relative accuracy in the tail. */
const erfcPositive = (value: number): number => {
  if (value < 1) return 1 - erfSmall(value);
  if (value > ERFC_UNDERFLOW) return 0;
  if (value < 8) return expMinusSquare(value) * (poly8(value, ERFC_P) / monic8(value, ERFC_Q));
  // exp(−h²) alone would be subnormal past x ≈ 26.6: apply it in two halves.
  const quotient = Math.trunc(value * 16) / 16;
  const half = Math.exp((-quotient * quotient) / 2);
  const ratio = poly5(value, ERFC_R) / monic6(value, ERFC_S);
  return half * ratio * Math.exp(-(value - quotient) * (value + quotient)) * half;
};

/**
 * `erf(x)` for `x > 1`: `1 − erfc(x)`, where `erfc(x)`'s relative error
 * hardly matters, so one `exp` of the rounded `x²` will do.
 */
const erfLarge = (value: number): number => {
  if (value >= 6) return 1;
  const ratio = poly8(value, ERFC_P) / monic8(value, ERFC_Q);
  return 1 - Math.exp(-value * value) * ratio;
};

/** The error function. */
export const erf = (value: number): number => {
  if (Number.isNaN(value)) return Number.NaN;
  if (Math.abs(value) <= 1) return erfSmall(value);
  return value > 0 ? erfLarge(value) : -erfLarge(-value);
};

/** The complementary error function `1 − erf(x)`. */
export const erfc = (value: number): number => {
  if (Number.isNaN(value)) return Number.NaN;
  return value >= 0 ? erfcPositive(value) : 2 - erfcPositive(-value);
};

/** The standard normal CDF `Φ(z)`. */
export const normalCdf = (zScore: number): number => 0.5 * erfc(-zScore / SQRT2);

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
const normalQuantileLower = (probability: number): number => {
  if (probability > EXP_MINUS_2) {
    const difference = probability - 0.5;
    const y2 = difference * difference;
    return (
      (difference + difference * ((y2 * poly4(y2, NDTRI_P0)) / monic8(y2, NDTRI_Q0))) * SQRT_2PI
    );
  }
  const root = Math.sqrt(-2 * Math.log(probability));
  const quotient = 1 / root;
  const tail =
    root < 8
      ? (quotient * poly8(quotient, NDTRI_P1)) / monic8(quotient, NDTRI_Q1)
      : (quotient * poly8(quotient, NDTRI_P2)) / monic8(quotient, NDTRI_Q2);
  return -(root - Math.log(root) / root - tail);
};

/** The standard normal quantile `Φ⁻¹(p)`. */
export const normalQuantile = (probability: number): number => {
  if (Number.isNaN(probability) || probability < 0 || probability > 1) return Number.NaN;
  if (probability === 0) return -Infinity;
  if (probability === 1) return Infinity;
  return probability <= 0.5
    ? normalQuantileLower(probability)
    : -normalQuantileLower(1 - probability);
};

/** `z` with `1 − Φ(z) = q`, accurate for tiny `q`. */
export const normalQuantileUpper = (quantile: number): number => -normalQuantile(quantile);

/** The inverse complementary error function. */
export const erfcInverse = (response: number): number => {
  if (Number.isNaN(response) || response < 0 || response > 2) return Number.NaN;
  if (response === 0) return Infinity;
  if (response === 2) return -Infinity;
  return response <= 1
    ? -normalQuantileLower(response / 2) / SQRT2
    : normalQuantileLower(1 - response / 2) / SQRT2;
};

/** The inverse error function. */
export const erfInverse = (response: number): number => {
  if (Number.isNaN(response) || response < -1 || response > 1) return Number.NaN;
  if (response === 1) return Infinity;
  if (response === -1) return -Infinity;
  if (Math.abs(response) >= 0.5)
    return response > 0 ? erfcInverse(1 - response) : -erfcInverse(1 + response);
  // Near zero, Newton on erf itself keeps the relative accuracy that 1 ± y loses.
  let quotient = (response * Math.sqrt(Math.PI)) / 2;
  for (let row = 0; row < 6; row++) {
    const step =
      (erf(quotient) - response) / ((2 / Math.sqrt(Math.PI)) * Math.exp(-quotient * quotient));
    quotient -= step;
    if (Math.abs(step) <= Math.abs(quotient) * EPS) break;
  }
  return quotient;
};

/** `ln Σ exp(xs)`, shifted by the maximum so it neither overflows nor underflows. */
export const logSumExp = (xs: ArrayLike<number>): number => {
  let max = -Infinity;
  for (let row = 0; row < xs.length; row++) if (xs[row]! > max) max = xs[row]!;
  if (max === -Infinity || max === Infinity) return max;
  let sum = 0;
  for (let row = 0; row < xs.length; row++) sum += Math.exp(xs[row]! - max);
  return max + Math.log(sum);
};

/** `ln(1 + eˣ)`, the softplus, without overflow. */
export const log1pExp = (value: number): number =>
  value <= -37
    ? Math.exp(value)
    : value <= 18
      ? Math.log1p(Math.exp(value))
      : value <= 33.3
        ? value + Math.exp(-value)
        : value;

/** The logistic function `1 / (1 + e⁻ˣ)`. */
export const expit = (value: number): number =>
  value >= 0 ? 1 / (1 + Math.exp(-value)) : Math.exp(value) / (1 + Math.exp(value));

/** The log-odds `ln(p / (1 − p))`. */
export const logit = (probability: number): number => Math.log(probability / (1 - probability));

/** `ln C(n, k)` for real `n ≥ k ≥ 0`. */
export const logChoose = (count: number, component: number): number =>
  component < 0 || component > count
    ? -Infinity
    : component === 0 || component === count
      ? 0
      : -Math.log(count + 1) - logBeta(count - component + 1, component + 1);

/** A root search's outcome. */
export interface BrentResult {
  readonly root: number;
  readonly iterations: number;
  readonly converged: boolean;
}

/** Both positive or both negative. Their product would underflow to 0 for tiny values. */
const sameSign = (left: number, right: number): boolean =>
  (left > 0 && right > 0) || (left < 0 && right < 0);

/**
 * The root of `f` in `[lo, hi]`, where `f(lo)` and `f(hi)` differ in sign, by
 * Brent's method.
 */
// fallow-ignore-next-line complexity -- Brent's published algorithm, kept branch for branch
export const brent = (
  transform: (x: number) => number,
  loIn: number,
  hiIn: number,
  tolerance = 4 * EPS,
  maxIterations = 200,
): BrentResult => {
  let currentLoIn = loIn;
  let currentHiIn = hiIn;
  let fa = transform(currentLoIn);
  let fb = transform(currentHiIn);
  if (fa === 0) return { root: currentLoIn, iterations: 0, converged: true };
  if (fb === 0) return { root: currentHiIn, iterations: 0, converged: true };
  if (sameSign(fa, fb)) return { root: Number.NaN, iterations: 0, converged: false };
  let third = currentLoIn;
  let fc = fa;
  let difference = currentHiIn - currentLoIn;
  let exponent = difference;
  for (let row = 1; row <= maxIterations; row++) {
    if (sameSign(fb, fc)) {
      third = currentLoIn;
      fc = fa;
      difference = currentHiIn - currentLoIn;
      exponent = difference;
    }
    if (Math.abs(fc) < Math.abs(fb)) {
      currentLoIn = currentHiIn;
      currentHiIn = third;
      third = currentLoIn;
      fa = fb;
      fb = fc;
      fc = fa;
    }
    const tol = 2 * EPS * Math.abs(currentHiIn) + 0.5 * tolerance;
    const product = 0.5 * (third - currentHiIn);
    if (Math.abs(product) <= tol || fb === 0)
      return { root: currentHiIn, iterations: row, converged: true };
    if (Math.abs(exponent) >= tol && Math.abs(fa) > Math.abs(fb)) {
      const quotient = fb / fa;
      let probability: number;
      let quantile: number;
      if (currentLoIn === third) {
        probability = 2 * product * quotient;
        quantile = 1 - quotient;
      } else {
        const qq = fa / fc;
        const correlation = fb / fc;
        probability =
          quotient *
          (2 * product * qq * (qq - correlation) - (currentHiIn - currentLoIn) * (correlation - 1));
        quantile = (qq - 1) * (correlation - 1) * (quotient - 1);
      }
      if (probability > 0) quantile = -quantile;
      else probability = -probability;
      if (
        2 * probability <
        Math.min(3 * product * quantile - Math.abs(tol * quantile), Math.abs(exponent * quantile))
      ) {
        exponent = difference;
        difference = probability / quantile;
      } else {
        difference = product;
        exponent = product;
      }
    } else {
      difference = product;
      exponent = product;
    }
    currentLoIn = currentHiIn;
    fa = fb;
    currentHiIn += Math.abs(difference) > tol ? difference : product > 0 ? tol : -tol;
    fb = transform(currentHiIn);
  }
  return { root: currentHiIn, iterations: maxIterations, converged: false };
};

/**
 * `ln Φ(z)`, accurate far into the lower tail where `Φ` underflows: the
 * asymptotic series of Mills' ratio below −20.
 */
export const logNormalCdf = (zScore: number): number => {
  if (zScore >= -20) return Math.log(normalCdf(zScore));
  const quotient = 1 / (zScore * zScore);
  let term = 1;
  let sum = 1;
  for (let inner = 1; inner < 12; inner++) {
    term *= -(2 * inner - 1) * quotient;
    sum += term;
  }
  return -0.5 * zScore * zScore - LN_SQRT_2PI - Math.log(-zScore) + Math.log(sum);
};

/** `e⁻ˣ·I_ν(x)` for `ν` = 0 or 1 and `x ≥ 0`: the power series below 30, Hankel's expansion above. */
const besselIScaled = (nu: 0 | 1, value: number): number => {
  if (value < 30) {
    const quotient = (value * value) / 4;
    let term = nu === 0 ? 1 : value / 2;
    let sum = term;
    for (let inner = 1; inner < 500; inner++) {
      term *= quotient / (inner * (inner + nu));
      sum += term;
      if (term < sum * EPS) break;
    }
    return sum * Math.exp(-value);
  }
  const mu = 4 * nu * nu;
  let term = 1;
  let sum = 1;
  for (let inner = 1; inner < 200; inner++) {
    const next = (term * -(mu - (2 * inner - 1) ** 2)) / (8 * inner * value);
    if (Math.abs(next) >= Math.abs(term)) break;
    term = next;
    sum += term;
    if (Math.abs(term) < sum * EPS) break;
  }
  return sum / Math.sqrt(2 * Math.PI * value);
};

/** `e^{−|x|}·I₀(x)`, the scaled modified Bessel function of order zero. */
export const besselI0e = (value: number): number =>
  Number.isNaN(value)
    ? Number.NaN
    : value === Infinity || value === -Infinity
      ? 0
      : besselIScaled(0, Math.abs(value));

/** `e^{−|x|}·I₁(x)`, the scaled modified Bessel function of order one. */
export const besselI1e = (value: number): number =>
  Number.isNaN(value)
    ? Number.NaN
    : value === Infinity || value === -Infinity
      ? 0
      : Math.sign(value) * besselIScaled(1, Math.abs(value));

/** `T(h, a)` for `0 ≤ a ≤ 1` by tanh–sinh quadrature, the peak `e^{−h²/2}` factored out. */
const owensTUnit = (h: number, amount: number): number => {
  const h2 = (h * h) / 2;
  let sum = 0;
  const step = 1 / 32;
  for (let row = -160; row <= 160; row++) {
    const firstProduct = row * step;
    const secondProduct = (Math.PI / 2) * Math.sinh(firstProduct);
    const exponential = Math.exp(-2 * Math.abs(secondProduct));
    const small = exponential / (1 + exponential);
    if (small === 0) continue;
    const difference = secondProduct < 0 ? small : 1 - small;
    const cosh = Math.cosh(secondProduct);
    const weight = (step * (Math.PI / 4) * Math.cosh(firstProduct)) / (cosh * cosh);
    const x2 = amount * amount * difference * difference;
    sum += (weight * Math.exp(-h2 * x2)) / (1 + x2);
  }
  return ((amount * Math.exp(-h2)) / (2 * Math.PI)) * sum;
};

/**
 * Owen's T function `T(h, a) = (1/2π) ∫₀ᵃ e^{−h²(1+x²)/2} / (1 + x²) dx`, the
 * bivariate normal and skew-normal CDF kernel. For `|a| > 1` it uses
 * `T(h, a) = ½Φ(h) + ½Φ(ah) − Φ(h)Φ(ah) − T(ah, 1/a)` (for `h ≥ 0`).
 */
export const owensT = (hIn: number, aIn: number): number => {
  if (Number.isNaN(hIn) || Number.isNaN(aIn)) return Number.NaN;
  const firstMagnitude = Math.abs(hIn);
  const secondMagnitude = Math.abs(aIn);
  const sign = Math.sign(aIn);
  if (secondMagnitude === 0) return 0;
  if (secondMagnitude === Infinity)
    return sign * (firstMagnitude === 0 ? 0.25 : 0.5 * normalCdf(-firstMagnitude));
  if (secondMagnitude <= 1) return sign * owensTUnit(firstMagnitude, secondMagnitude);
  const ah = secondMagnitude * firstMagnitude;
  // Upper tails, so the two Φ products don't cancel to rounding error.
  const qh = normalCdf(-firstMagnitude);
  const qah = normalCdf(-ah);
  const value =
    firstMagnitude === 0
      ? 0.25 - owensTUnit(0, 1 / secondMagnitude)
      : 0.5 * (qh + qah) - qh * qah - owensTUnit(ah, 1 / secondMagnitude);
  return sign * value;
};

/** The multivariate log-gamma `ln Γ_p(a) = p(p − 1)/4 · ln π + Σⱼ ln Γ(a + (1 − j)/2)`. */
export const logMultivariateGamma = (probability: number, amount: number): number => {
  let sum = (probability * (probability - 1) * Math.log(Math.PI)) / 4;
  for (let column = 1; column <= probability; column++) sum += logGamma(amount + (1 - column) / 2);
  return sum;
};

// Above this, the normal's quantile with its `1 / ν` correction starts closer than Hill's.
const NEARLY_NORMAL_DF = 1e6;

/**
 * Hill's approximation (ACM Algorithm 396) to the Student t quantile with
 * two-sided tail probability `P` (so `P(|T| > t) = P`), for `ν ≥ 1`: a start
 * for Newton's method, good to a few significant digits or better.
 */
const studentTQuantileStart = (df: number, twoSided: number): number => {
  if (df > NEARLY_NORMAL_DF) {
    const normal = -normalQuantile(0.5 * twoSided);
    return normal + (normal * (normal * normal + 1)) / (4 * df);
  }
  const firstQuotient = 1 / (df - 0.5);
  const secondQuotient = 48 / (firstQuotient * firstQuotient);
  let sum =
    (((20700 * firstQuotient) / secondQuotient - 98) * firstQuotient - 16) * firstQuotient + 96.36;
  const product =
    ((94.5 / (secondQuotient + sum) - 3) / secondQuotient + 1) *
    Math.sqrt(firstQuotient * Math.PI * 0.5) *
    df;
  let power = (product * twoSided) ** (2 / df);
  if (power > 0.05 + firstQuotient) {
    const value = normalQuantile(0.5 * twoSided);
    power = value * value;
    if (df < 5) sum += 0.3 * (df - 4.5) * (value + 0.6);
    sum = (((0.05 * product * value - 5) * value - 7) * value - 2) * value + secondQuotient + sum;
    power =
      (((((0.4 * power + 6.3) * power + 36) * power + 94.5) / sum - power - 3) / secondQuotient +
        1) *
      value;
    power = Math.expm1(firstQuotient * power * power);
  } else {
    power =
      ((1 / (((df + 6) / (df * power) - 0.089 * product - 0.822) * (df + 2) * 3) + 0.5 / (df + 4)) *
        power -
        1) *
        ((df + 1) / (df + 2)) +
      1 / power;
  }
  return Math.sqrt(df * power);
};

/**
 * The standard Student t with `P(T > t) = r` (`r ≤ ½`, `ν ≥ 3`): Hill's
 * start polished by Halley's method on `upperTail`; `NaN` if it fails to
 * settle. Halley's step triples the digits, so one tail evaluation usually
 * suffices. `logNormaliser` is the log of the density's constant.
 */
export const studentTUpperQuantile = (
  df: number,
  correlation: number,
  logNormaliser: number,
  upperTail: (t: number) => number,
): number => {
  let studentTQuantileStartValue = studentTQuantileStart(df, 2 * correlation);
  for (
    let row = 0;
    row < 8 && studentTQuantileStartValue > 0 && Number.isFinite(studentTQuantileStartValue);
    row++
  ) {
    const t2 = studentTQuantileStartValue * studentTQuantileStartValue;
    const density = Math.exp(logNormaliser - ((df + 1) / 2) * Math.log1p(t2 / df));
    // Near the centre `r − P(T > t)` cancels; `I_x(½, ν/2) = 1 − 2 P(T > t)` doesn't.
    const residual =
      correlation > 0.25
        ? (betaI(0.5, df / 2, t2 / (df + t2), df / (df + t2)) - (1 - 2 * correlation)) / 2
        : correlation - upperTail(studentTQuantileStartValue);
    const quotient = residual / density;
    const step =
      quotient / (1 + (quotient * (df + 1) * studentTQuantileStartValue) / (2 * (df + t2)));
    studentTQuantileStartValue -= step;
    if (Math.abs(step) <= 1e-7 * studentTQuantileStartValue) return studentTQuantileStartValue;
  }
  return Number.NaN;
};

/**
 * The standard Student t with `P(T > t) = r` (`0 < r ≤ ½`) in closed form
 * for `ν` = 1, 2 and 4 (Shaw's, for 4, rearranged so it keeps its digits
 * near the centre); `NaN` for any other `ν`.
 */
export const studentTUpperQuantileClosed = (df: number, correlation: number): number => {
  if (df === 1)
    return correlation > 0.25
      ? Math.tan(Math.PI * (0.5 - correlation))
      : 1 / Math.tan(Math.PI * correlation);
  if (df === 2) return (1 - 2 * correlation) / Math.sqrt(2 * correlation * (1 - correlation));
  if (df !== 4) return Number.NaN;
  const root = Math.sqrt(4 * correlation * (1 - correlation));
  const theta = correlation < 0.25 ? Math.acos(root) : Math.asin(1 - 2 * correlation);
  return 2 * Math.sqrt((2 * Math.sin((2 * theta) / 3) * Math.sin(theta / 3)) / root);
};
