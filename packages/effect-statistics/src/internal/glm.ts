/**
 * Iteratively reweighted least squares for generalised linear models,
 * following R's `glm.fit`: the same starting values, link clamps and
 * convergence test, so fits agree with R's to its tolerance.
 *
 * @internal
 */

import * as Array from "effect/Array";
import * as Linalg from "./linalg.ts";
import * as Special from "./special.ts";

const EPS = 2.220446049250313e-16;

/** A link: `η = g(μ)`, its inverse and `dμ/dη`. */
export interface LinkFunctions {
  readonly link: (mu: number) => number;
  readonly inverse: (eta: number) => number;
  readonly derivative: (eta: number) => number;
}

const PROBIT_THRESHOLD = -Special.normalQuantile(EPS);

export const links = {
  identity: { link: (mu) => mu, inverse: (eta) => eta, derivative: () => 1 },
  log: {
    link: Math.log,
    inverse: (eta) => Math.max(Math.exp(eta), EPS),
    derivative: (eta) => Math.max(Math.exp(eta), EPS),
  },
  logit: {
    link: Special.logit,
    inverse: (eta) => {
      const t = eta < -30 ? EPS : eta > 30 ? 1 / EPS : Math.exp(eta);
      return t / (1 + t);
    },
    derivative: (eta) => {
      if (eta < -30 || eta > 30) return EPS;
      const t = Math.exp(eta);
      return t / ((1 + t) * (1 + t));
    },
  },
  probit: {
    link: Special.normalQuantile,
    inverse: (eta) =>
      Special.normalCdf(Math.min(Math.max(eta, -PROBIT_THRESHOLD), PROBIT_THRESHOLD)),
    derivative: (eta) => Math.max(Math.exp(-0.5 * eta * eta - Special.LN_SQRT_2PI), EPS),
  },
  inverse: {
    link: (mu) => 1 / mu,
    inverse: (eta) => 1 / eta,
    derivative: (eta) => -1 / (eta * eta),
  },
  inverseSquare: {
    link: (mu) => 1 / (mu * mu),
    inverse: (eta) => 1 / Math.sqrt(eta),
    derivative: (eta) => -1 / (2 * eta ** 1.5),
  },
  sqrt: {
    link: Math.sqrt,
    inverse: (eta) => eta * eta,
    derivative: (eta) => 2 * eta,
  },
  cloglog: {
    link: (mu) => Math.log(-Math.log1p(-mu)),
    inverse: (eta) => Math.max(Math.min(-Math.expm1(-Math.exp(eta)), 1 - EPS), EPS),
    derivative: (eta) => {
      const e = Math.min(eta, 700);
      return Math.max(Math.exp(e) * Math.exp(-Math.exp(e)), EPS);
    },
  },
} satisfies Record<string, LinkFunctions>;

/** A family: variance function, deviance residuals and starting means. */
export interface FamilyFunctions {
  readonly variance: (mu: number) => number;
  /** The unit deviance, times the prior weight. */
  readonly deviance: (y: number, mu: number, weight: number) => number;
  readonly start: (y: number, weight: number) => number;
  /** Whether the dispersion is estimated rather than fixed at 1. */
  readonly estimatesDispersion: boolean;
}

/** `y·log(y/μ)`, which is 0 at `y = 0`. */
const yLogYOverMu = (y: number, mu: number) => (y === 0 ? 0 : y * Math.log(y / mu));

export const families = {
  gaussian: {
    variance: () => 1,
    deviance: (y, mu, w) => w * (y - mu) * (y - mu),
    start: (y) => y,
    estimatesDispersion: true,
  },
  binomial: {
    variance: (mu) => mu * (1 - mu),
    deviance: (y, mu, w) => 2 * w * (yLogYOverMu(y, mu) + yLogYOverMu(1 - y, 1 - mu)),
    start: (y, w) => (w * y + 0.5) / (w + 1),
    estimatesDispersion: false,
  },
  poisson: {
    variance: (mu) => mu,
    deviance: (y, mu, w) => 2 * w * (yLogYOverMu(y, mu) - (y - mu)),
    start: (y) => y + 0.1,
    estimatesDispersion: false,
  },
  gamma: {
    variance: (mu) => mu * mu,
    deviance: (y, mu, w) => -2 * w * (Math.log(y === 0 ? 1 : y / mu) - (y - mu) / mu),
    start: (y) => y,
    estimatesDispersion: true,
  },
  inverseGaussian: {
    variance: (mu) => mu * mu * mu,
    deviance: (y, mu, w) => (w * (y - mu) * (y - mu)) / (y * mu * mu),
    start: (y) => y,
    estimatesDispersion: true,
  },
} satisfies Record<string, FamilyFunctions>;

/** The negative binomial with known `theta` (MASS's `negative.binomial(theta)`). */
export const negativeBinomial = (theta: number): FamilyFunctions => ({
  variance: (mu) => mu + (mu * mu) / theta,
  deviance: (y, mu, w) =>
    2 *
    w *
    (y * Math.log(Math.max(1, y) / mu) - (y + theta) * Math.log((y + theta) / (mu + theta))),
  start: (y) => y + (y === 0 ? 1 / 6 : 0),
  estimatesDispersion: false,
});

/** The Tweedie family with variance `μ^power`, `1 < power < 2` (statmod's `tweedie(var.power)`). */
export const tweedie = (power: number): FamilyFunctions => ({
  variance: (mu) => mu ** power,
  deviance: (y, mu, w) =>
    2 *
    w *
    ((y === 0 ? 0 : y ** (2 - power) / ((1 - power) * (2 - power))) -
      (y * mu ** (1 - power)) / (1 - power) +
      mu ** (2 - power) / (2 - power)),
  start: (y) => y + (y === 0 ? 0.1 : 0),
  estimatesDispersion: true,
});

/**
 * The Tweedie log density for `1 < power < 2`: the point mass at zero, and
 * Dunn and Smyth's series for the compound Poisson–gamma density elsewhere,
 * summed outward from its largest term.
 */
export const tweedieLogDensity = (y: number, mu: number, phi: number, power: number): number => {
  const kappa = mu ** (2 - power) / (2 - power);
  if (y === 0) return -kappa / phi;
  const alpha = (2 - power) / (1 - power);
  const base =
    -alpha * Math.log(y) +
    alpha * Math.log(power - 1) -
    (1 - alpha) * Math.log(phi) -
    Math.log(2 - power);
  const term = (j: number) => j * base - Special.logGamma(j + 1) - Special.logGamma(-j * alpha);
  const peak = Math.max(1, Math.round(y ** (2 - power) / (phi * (2 - power))));
  const top = term(peak);
  let sum = 1;
  for (let j = peak + 1; ; j++) {
    const t = term(j) - top;
    sum += Math.exp(t);
    if (t < -37) break;
  }
  for (let j = peak - 1; j >= 1; j--) {
    const t = term(j) - top;
    sum += Math.exp(t);
    if (t < -37) break;
  }
  const theta = mu ** (1 - power) / (1 - power);
  return -Math.log(y) + top + Math.log(sum) + (y * theta - kappa) / phi;
};

/** The negative binomial log-likelihood at `mu`, as MASS's `glm.nb` computes it. */
export const negativeBinomialLogLikelihood = (
  theta: number,
  y: ArrayLike<number>,
  mu: ArrayLike<number>,
  weights: ArrayLike<number>,
): number => {
  let ll = 0;
  for (let i = 0; i < y.length; i++) {
    const yi = y[i]!;
    ll +=
      weights[i]! *
      (Special.logGamma(theta + yi) -
        Special.logGamma(theta) -
        Special.logGamma(yi + 1) +
        theta * Math.log(theta) +
        yi * Math.log(mu[i]! + (yi === 0 ? 1 : 0)) -
        (theta + yi) * Math.log(theta + mu[i]!));
  }
  return ll;
};

/** MASS's `theta.ml`: Newton's method for the negative binomial's θ at fixed means. */
export const thetaMaximumLikelihood = (
  y: ArrayLike<number>,
  mu: ArrayLike<number>,
  weights: ArrayLike<number>,
  limit: number,
) => {
  let total = 0;
  let spread = 0;
  for (let i = 0; i < y.length; i++) {
    total += weights[i]!;
    spread += weights[i]! * (y[i]! / mu[i]! - 1) ** 2;
  }
  let theta = total / spread;
  let information = 0;
  for (let it = 0; it < limit; it++) {
    theta = Math.abs(theta);
    let score = 0;
    information = 0;
    for (let i = 0; i < y.length; i++) {
      const yi = y[i]!;
      const m = mu[i]!;
      const w = weights[i]!;
      score +=
        w *
        (Special.digamma(theta + yi) -
          Special.digamma(theta) +
          Math.log(theta) +
          1 -
          Math.log(theta + m) -
          (yi + theta) / (m + theta));
      information +=
        w *
        (-Special.trigamma(theta + yi) +
          Special.trigamma(theta) -
          1 / theta +
          2 / (m + theta) -
          (yi + theta) / (m + theta) ** 2);
    }
    const delta = score / information;
    theta += delta;
    if (Math.abs(delta) <= 1e-12 * Math.max(1, theta)) break;
  }
  return { theta, standardError: Math.sqrt(1 / information) };
};

/** A model's data, after the public module has checked shapes. */
export interface Problem {
  /** `n × p`, row-major. */
  readonly x: Float64Array;
  readonly n: number;
  readonly p: number;
  /** The response: for the binomial, the proportion of successes. */
  readonly y: Float64Array;
  /** Prior weights: for the binomial, these include the trials. */
  readonly weights: Float64Array;
  readonly offset: Float64Array;
  readonly family: FamilyFunctions;
  readonly link: LinkFunctions;
}

/** The state of an IRLS fit. */
export interface State {
  readonly coefficients: Float64Array;
  readonly eta: Float64Array;
  readonly mu: Float64Array;
  readonly deviance: number;
  readonly iterations: number;
  readonly converged: boolean;
  readonly rankDeficient: boolean;
}

const totalDeviance = (problem: Problem, mu: Float64Array): number => {
  let d = 0;
  for (let i = 0; i < problem.n; i++) {
    d += problem.family.deviance(problem.y[i]!, mu[i]!, problem.weights[i]!);
  }
  return d;
};

/** `η = X·β + offset` and `μ = g⁻¹(η)`. */
const predict = (problem: Problem, beta: Float64Array, eta: Float64Array, mu: Float64Array) => {
  const { n, p, x } = problem;
  for (let i = 0; i < n; i++) {
    let s = problem.offset[i]!;
    for (let j = 0; j < p; j++) s += x[i * p + j]! * beta[j]!;
    eta[i] = s;
    mu[i] = problem.link.inverse(s);
  }
};

/** `√W·X` and `√W`. */
export interface Whitened {
  readonly sx: Float64Array;
  readonly sqrtW: Float64Array;
}

/** `√W·X` for the working weights at `η`, `μ`. */
export const whitened = (problem: Problem, eta: Float64Array, mu: Float64Array): Whitened => {
  const { n, p, x } = problem;
  const sx = new Float64Array(n * p);
  const sqrtW = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const d = problem.link.derivative(eta[i]!);
    const w = Math.sqrt((problem.weights[i]! * d * d) / problem.family.variance(mu[i]!));
    sqrtW[i] = Number.isFinite(w) ? w : 0;
    for (let j = 0; j < p; j++) sx[i * p + j] = x[i * p + j]! * sqrtW[i]!;
  }
  return { sx, sqrtW };
};

/** Whether `R` (from QR) has a diagonal entry too small for full column rank. */
export const rankDeficient = (r: Float64Array, n: number, p: number): boolean => {
  const scale = Linalg.maxAbs(r);
  for (let i = 0; i < p; i++) {
    if (!(Math.abs(r[i * p + i]!) > Math.max(n, p) * EPS * scale)) return true;
  }
  return false;
};

/** `Σ wᵢ yᵢ / Σ wᵢ`. */
export const weightedMean = (y: Float64Array, weights: Float64Array): number => {
  let sum = 0;
  let total = 0;
  for (let i = 0; i < y.length; i++) {
    sum += weights[i]! * y[i]!;
    total += weights[i]!;
  }
  return sum / total;
};

/** One weighted least-squares step: the coefficients for the working response at `η`, `μ`. */
const step = (problem: Problem, eta: Float64Array, mu: Float64Array) => {
  const { n, p, x } = problem;
  // `√W·X` and the whitened working response `√W·z` in one pass, with one `dμ/dη` per row.
  const sx = new Float64Array(n * p);
  const z = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const d = problem.link.derivative(eta[i]!);
    const w = Math.sqrt((problem.weights[i]! * d * d) / problem.family.variance(mu[i]!));
    const sqrtW = Number.isFinite(w) ? w : 0;
    for (let j = 0; j < p; j++) sx[i * p + j] = x[i * p + j]! * sqrtW;
    z[i] = (eta[i]! - problem.offset[i]! + (problem.y[i]! - mu[i]!) / d) * sqrtW;
  }
  const { r, solution } = Linalg.qrSolve(sx, n, p, z);
  return rankDeficient(r, n, p) ? undefined : solution;
};

/**
 * IRLS from R's starting means, halving a step whose deviance is not finite,
 * until the deviance changes by less than `tolerance` relative (R's test).
 * `extra` iterations run past convergence to watch for separation.
 */
// fallow-ignore-next-line complexity -- R's glm.fit loop, kept step for step
export const irls = (
  problem: Problem,
  tolerance: number,
  maxIterations: number,
  from?: State,
): State => {
  const { n, p } = problem;
  const eta = new Float64Array(n);
  const mu = new Float64Array(n);
  let beta: Float64Array = new Float64Array(p);
  if (from === undefined) {
    for (let i = 0; i < n; i++) {
      eta[i] = problem.link.link(problem.family.start(problem.y[i]!, problem.weights[i]!));
      mu[i] = problem.link.inverse(eta[i]!);
    }
  } else {
    eta.set(from.eta);
    mu.set(from.mu);
    beta = Float64Array.from(from.coefficients);
  }
  let devOld = totalDeviance(problem, mu);
  const start = from?.iterations ?? 0;
  for (let it = 1; it <= maxIterations; it++) {
    const next = step(problem, eta, mu);
    if (next === undefined) {
      return {
        coefficients: beta,
        eta,
        mu,
        deviance: devOld,
        iterations: start + it,
        converged: false,
        rankDeficient: true,
      };
    }
    predict(problem, next, eta, mu);
    let dev = totalDeviance(problem, mu);
    for (let halvings = 0; !Number.isFinite(dev) && it > 1 && halvings < 30; halvings++) {
      for (let j = 0; j < p; j++) next[j] = (next[j]! + beta[j]!) / 2;
      predict(problem, next, eta, mu);
      dev = totalDeviance(problem, mu);
    }
    beta = next;
    if (Math.abs(dev - devOld) / (Math.abs(dev) + 0.1) < tolerance) {
      return {
        coefficients: beta,
        eta,
        mu,
        deviance: dev,
        iterations: start + it,
        converged: true,
        rankDeficient: false,
      };
    }
    devOld = dev;
  }
  return {
    coefficients: beta,
    eta,
    mu,
    deviance: devOld,
    iterations: start + maxIterations,
    converged: false,
    rankDeficient: false,
  };
};

/** The largest `|η|` among the observations. */
export const maxAbsEta = (eta: Float64Array): number => Linalg.maxAbs(eta);

/** `(XᵀWX)⁻¹ = R⁻¹R⁻ᵀ` from `R` of the QR of `√W·X`. */
export const unscaledCovariance = (r: Float64Array, p: number): Float64Array => {
  const rInv = new Float64Array(p * p);
  for (let j = 0; j < p; j++) {
    const e = new Float64Array(p);
    e[j] = 1;
    const col = Linalg.upperSolve(r, p, e);
    for (let i = 0; i < p; i++) rInv[i * p + j] = col[i]!;
  }
  const out = new Float64Array(p * p);
  for (let i = 0; i < p; i++) {
    for (let j = 0; j < p; j++) {
      let s = 0;
      for (let k = Math.max(i, j); k < p; k++) s += rInv[i * p + k]! * rInv[j * p + k]!;
      out[i * p + j] = s;
    }
  }
  return out;
};

/**
 * The sandwich `U·Xᵀ·diag(ωᵢ)·X·U` for the unscaled covariance `U`, where
 * `ωᵢ` are the squared estimating-function residuals, adjusted by `scale`.
 */
export const sandwich = (
  x: Float64Array,
  n: number,
  p: number,
  u: Float64Array,
  omega: Float64Array,
): Float64Array => {
  const meat = new Float64Array(p * p);
  for (let i = 0; i < n; i++) {
    const w = omega[i]!;
    if (w === 0) continue;
    for (let j = 0; j < p; j++) {
      const xj = x[i * p + j]! * w;
      for (let k = 0; k < p; k++) meat[j * p + k]! += xj * x[i * p + k]!;
    }
  }
  const um = Linalg.matmul(u, meat, p, p, p, new Float64Array(p * p));
  return Linalg.matmul(um, u, p, p, p, new Float64Array(p * p));
};

/** The leverages `hᵢ = (√W·X·U·Xᵀ·√W)ᵢᵢ`. */
export const leverages = (
  sx: Float64Array,
  n: number,
  p: number,
  u: Float64Array,
): Float64Array => {
  const h = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let s = 0;
    for (let j = 0; j < p; j++) {
      let t = 0;
      for (let k = 0; k < p; k++) t += u[j * p + k]! * sx[i * p + k]!;
      s += sx[i * p + j]! * t;
    }
    h[i] = s;
  }
  return h;
};

/** `ln P(k successes of n)` at probability `p`, exact at `p` of 0 or 1. */
const binomialLogMass = (k: number, n: number, p: number): number =>
  (n === 1 ? 0 : Special.logChoose(n, k)) +
  (k === 0 ? 0 : k * Math.log(p)) +
  (n - k === 0 ? 0 : (n - k) * Math.log1p(-p));

/** Whether binomial trials are all 1, when R counts prior weights as trials instead. */
export const isBinary = (family: keyof typeof families, n: number, trials: Float64Array): boolean =>
  family === "binomial" && Array.every(Array.range(0, n - 1), (i) => trials[i] === 1);

/** Observation `i`'s log-likelihood at mean `mu`, for the binomial and Poisson families. */
export const observationLogLikelihood = (
  family: keyof typeof families,
  problem: Problem,
  mu: number,
  i: number,
  binary: boolean,
  priorWeights: Float64Array,
  trials: Float64Array,
): number => {
  const yi = problem.y[i] ?? 0;
  if (family === "poisson")
    return (problem.weights[i] ?? 0) * (yi * Math.log(mu) - mu - Special.logGamma(yi + 1));
  // As R does, binary responses with prior weights count the weights as trials.
  const m = binary ? (priorWeights[i] ?? 0) : (trials[i] ?? 0);
  if (!(m > 0)) return 0;
  const scale = binary ? 1 : (priorWeights[i] ?? 0);
  return scale * binomialLogMass(Math.round(m * yi), Math.round(m), mu);
};

/** R's log-likelihood for each family, at the fitted means. */
export const logLikelihood = (
  family: keyof typeof families,
  problem: Problem,
  mu: Float64Array,
  deviance: number,
  priorWeights: Float64Array,
  trials: Float64Array,
): number => {
  const { n, weights, y } = problem;
  const indices = Array.range(0, n - 1);
  if (family === "gaussian") {
    const logWeights = Array.reduce(indices, 0, (s, i) => s + Math.log(weights[i] ?? 1));
    return -0.5 * (n * (Math.log((2 * Math.PI * deviance) / n) + 1) - logWeights);
  }
  if (family === "gamma" || family === "inverseGaussian") {
    // R's aic: the dispersion is the deviance over the total weight.
    const totalWeight = Array.reduce(indices, 0, (s, i) => s + (weights[i] ?? 0));
    const dispersion = deviance / totalWeight;
    if (family === "inverseGaussian") {
      const logY = Array.reduce(indices, 0, (s, i) => s + (weights[i] ?? 0) * Math.log(y[i] ?? 1));
      return -0.5 * (totalWeight * (Math.log(dispersion * 2 * Math.PI) + 1) + 3 * logY);
    }
    const shape = 1 / dispersion;
    return Array.reduce(indices, 0, (s, i) => {
      const yi = y[i] ?? 0;
      const scale = (mu[i] ?? 0) * dispersion;
      return (
        s +
        (weights[i] ?? 0) *
          (-Special.logGamma(shape) -
            shape * Math.log(scale) +
            (shape - 1) * Math.log(yi) -
            yi / scale)
      );
    });
  }
  const binary = isBinary(family, n, trials);
  return Array.reduce(
    indices,
    0,
    (s, i) =>
      s + observationLogLikelihood(family, problem, mu[i] ?? 0, i, binary, priorWeights, trials),
  );
};

/** The Tweedie log-likelihood with prior weights `w` (dispersion `φ / w`); zero weights drop out. */
export const tweedieLogLikelihood = (
  y: ArrayLike<number>,
  mu: ArrayLike<number>,
  weights: ArrayLike<number>,
  dispersion: number,
  power: number,
): number => {
  let sum = 0;
  for (let i = 0; i < y.length; i++) {
    const w = weights[i]!;
    if (w > 0) sum += tweedieLogDensity(y[i]!, mu[i]!, dispersion / w, power);
  }
  return sum;
};
