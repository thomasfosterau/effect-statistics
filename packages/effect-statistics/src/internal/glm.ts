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
      const quotient = eta < -30 ? EPS : eta > 30 ? 1 / EPS : Math.exp(eta);
      return quotient / (1 + quotient);
    },
    derivative: (eta) => {
      if (eta < -30 || eta > 30) return EPS;
      const exponential = Math.exp(eta);
      return exponential / ((1 + exponential) * (1 + exponential));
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
      const smallest = Math.min(eta, 700);
      return Math.max(Math.exp(smallest) * Math.exp(-Math.exp(smallest)), EPS);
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
const yLogYOverMu = (resultStart: number, mu: number) =>
  resultStart === 0 ? 0 : resultStart * Math.log(resultStart / mu);

export const families = {
  gaussian: {
    variance: () => 1,
    deviance: (resultStart, mu, workStart) => workStart * (resultStart - mu) * (resultStart - mu),
    start: (resultStart) => resultStart,
    estimatesDispersion: true,
  },
  binomial: {
    variance: (mu) => mu * (1 - mu),
    deviance: (resultStart, mu, workStart) =>
      2 * workStart * (yLogYOverMu(resultStart, mu) + yLogYOverMu(1 - resultStart, 1 - mu)),
    start: (resultStart, workStart) => (workStart * resultStart + 0.5) / (workStart + 1),
    estimatesDispersion: false,
  },
  poisson: {
    variance: (mu) => mu,
    deviance: (resultStart, mu, workStart) =>
      2 * workStart * (yLogYOverMu(resultStart, mu) - (resultStart - mu)),
    start: (resultStart) => resultStart + 0.1,
    estimatesDispersion: false,
  },
  gamma: {
    variance: (mu) => mu * mu,
    deviance: (resultStart, mu, workStart) =>
      -2 *
      workStart *
      (Math.log(resultStart === 0 ? 1 : resultStart / mu) - (resultStart - mu) / mu),
    start: (resultStart) => resultStart,
    estimatesDispersion: true,
  },
  inverseGaussian: {
    variance: (mu) => mu * mu * mu,
    deviance: (resultStart, mu, workStart) =>
      (workStart * (resultStart - mu) * (resultStart - mu)) / (resultStart * mu * mu),
    start: (resultStart) => resultStart,
    estimatesDispersion: true,
  },
} satisfies Record<string, FamilyFunctions>;

/** The negative binomial with known `theta` (MASS's `negative.binomial(theta)`). */
export const negativeBinomial = (theta: number): FamilyFunctions => ({
  variance: (mu) => mu + (mu * mu) / theta,
  deviance: (resultStart, mu, workStart) =>
    2 *
    workStart *
    (resultStart * Math.log(Math.max(1, resultStart) / mu) -
      (resultStart + theta) * Math.log((resultStart + theta) / (mu + theta))),
  start: (resultStart) => resultStart + (resultStart === 0 ? 1 / 6 : 0),
  estimatesDispersion: false,
});

/** The Tweedie family with variance `μ^power`, `1 < power < 2` (statmod's `tweedie(var.power)`). */
export const tweedie = (power: number): FamilyFunctions => ({
  variance: (mu) => mu ** power,
  deviance: (resultStart, mu, workStart) =>
    2 *
    workStart *
    ((resultStart === 0 ? 0 : resultStart ** (2 - power) / ((1 - power) * (2 - power))) -
      (resultStart * mu ** (1 - power)) / (1 - power) +
      mu ** (2 - power) / (2 - power)),
  start: (resultStart) => resultStart + (resultStart === 0 ? 0.1 : 0),
  estimatesDispersion: true,
});

/**
 * The Tweedie log density for `1 < power < 2`: the point mass at zero, and
 * Dunn and Smyth's series for the compound Poisson–gamma density elsewhere,
 * summed outward from its largest term.
 */
export const tweedieLogDensity = (
  resultStart: number,
  mu: number,
  phi: number,
  power: number,
): number => {
  const kappa = mu ** (2 - power) / (2 - power);
  if (resultStart === 0) return -kappa / phi;
  const alpha = (2 - power) / (1 - power);
  const base =
    -alpha * Math.log(resultStart) +
    alpha * Math.log(power - 1) -
    (1 - alpha) * Math.log(phi) -
    Math.log(2 - power);
  const term = (column: number) =>
    column * base - Special.logGamma(column + 1) - Special.logGamma(-column * alpha);
  const peak = Math.max(1, Math.round(resultStart ** (2 - power) / (phi * (2 - power))));
  const top = term(peak);
  let sum = 1;
  for (let column = peak + 1; ; column++) {
    const difference = term(column) - top;
    sum += Math.exp(difference);
    if (difference < -37) break;
  }
  for (let column = peak - 1; column >= 1; column--) {
    const difference = term(column) - top;
    sum += Math.exp(difference);
    if (difference < -37) break;
  }
  const theta = mu ** (1 - power) / (1 - power);
  return -Math.log(resultStart) + top + Math.log(sum) + (resultStart * theta - kappa) / phi;
};

/** The negative binomial log-likelihood at `mu`, as MASS's `glm.nb` computes it. */
export const negativeBinomialLogLikelihood = (
  theta: number,
  responses: ArrayLike<number>,
  mu: ArrayLike<number>,
  weights: ArrayLike<number>,
): number => {
  let ll = 0;
  for (let row = 0; row < responses.length; row++) {
    const yi = responses[row]!;
    ll +=
      weights[row]! *
      (Special.logGamma(theta + yi) -
        Special.logGamma(theta) -
        Special.logGamma(yi + 1) +
        theta * Math.log(theta) +
        yi * Math.log(mu[row]! + (yi === 0 ? 1 : 0)) -
        (theta + yi) * Math.log(theta + mu[row]!));
  }
  return ll;
};

/** MASS's `theta.ml`: Newton's method for the negative binomial's θ at fixed means. */
export const thetaMaximumLikelihood = (
  responses: ArrayLike<number>,
  mu: ArrayLike<number>,
  weights: ArrayLike<number>,
  limit: number,
) => {
  let total = 0;
  let spread = 0;
  for (let row = 0; row < responses.length; row++) {
    total += weights[row]!;
    spread += weights[row]! * (responses[row]! / mu[row]! - 1) ** 2;
  }
  let theta = total / spread;
  let information = 0;
  for (let it = 0; it < limit; it++) {
    theta = Math.abs(theta);
    let score = 0;
    information = 0;
    for (let row = 0; row < responses.length; row++) {
      const yi = responses[row]!;
      const rows = mu[row]!;
      const weight = weights[row]!;
      score +=
        weight *
        (Special.digamma(theta + yi) -
          Special.digamma(theta) +
          Math.log(theta) +
          1 -
          Math.log(theta + rows) -
          (yi + theta) / (rows + theta));
      information +=
        weight *
        (-Special.trigamma(theta + yi) +
          Special.trigamma(theta) -
          1 / theta +
          2 / (rows + theta) -
          (yi + theta) / (rows + theta) ** 2);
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
  let dataStart = 0;
  for (let row = 0; row < problem.n; row++) {
    dataStart += problem.family.deviance(problem.y[row]!, mu[row]!, problem.weights[row]!);
  }
  return dataStart;
};

/** `η = X·β + offset` and `μ = g⁻¹(η)`. */
const predict = (problem: Problem, beta: Float64Array, eta: Float64Array, mu: Float64Array) => {
  const { n: count, p: columns, x: values } = problem;
  for (let row = 0; row < count; row++) {
    let offsetEntry = problem.offset[row]!;
    for (let column = 0; column < columns; column++)
      offsetEntry += values[row * columns + column]! * beta[column]!;
    eta[row] = offsetEntry;
    mu[row] = problem.link.inverse(offsetEntry);
  }
};

/** `√W·X` and `√W`. */
export interface Whitened {
  readonly sx: Float64Array;
  readonly sqrtW: Float64Array;
}

/** `√W·X` for the working weights at `η`, `μ`. */
export const whitened = (problem: Problem, eta: Float64Array, mu: Float64Array): Whitened => {
  const { n: count, p: columns, x: values } = problem;
  const sx = new Float64Array(count * columns);
  const sqrtW = new Float64Array(count);
  for (let row = 0; row < count; row++) {
    const derivativeValue = problem.link.derivative(eta[row]!);
    const root = Math.sqrt(
      (problem.weights[row]! * derivativeValue * derivativeValue) /
        problem.family.variance(mu[row]!),
    );
    sqrtW[row] = Number.isFinite(root) ? root : 0;
    for (let column = 0; column < columns; column++)
      sx[row * columns + column] = values[row * columns + column]! * sqrtW[row]!;
  }
  return { sx, sqrtW };
};

/** Whether `R` (from QR) has a diagonal entry too small for full column rank. */
export const rankDeficient = (upper: Float64Array, count: number, columns: number): boolean => {
  const scale = Linalg.maxAbs(upper);
  for (let row = 0; row < columns; row++) {
    if (!(Math.abs(upper[row * columns + row]!) > Math.max(count, columns) * EPS * scale))
      return true;
  }
  return false;
};

/** `Σ wᵢ yᵢ / Σ wᵢ`. */
export const weightedMean = (responses: Float64Array, weights: Float64Array): number => {
  let sum = 0;
  let total = 0;
  for (let row = 0; row < responses.length; row++) {
    sum += weights[row]! * responses[row]!;
    total += weights[row]!;
  }
  return sum / total;
};

/** One weighted least-squares step: the coefficients for the working response at `η`, `μ`. */
const step = (problem: Problem, eta: Float64Array, mu: Float64Array) => {
  const { n: count, p: columns, x: values } = problem;
  // `√W·X` and the whitened working response `√W·z` in one pass, with one `dμ/dη` per row.
  const sx = new Float64Array(count * columns);
  const rotation = new Float64Array(count);
  for (let row = 0; row < count; row++) {
    const derivativeValue = problem.link.derivative(eta[row]!);
    const root = Math.sqrt(
      (problem.weights[row]! * derivativeValue * derivativeValue) /
        problem.family.variance(mu[row]!),
    );
    const sqrtW = Number.isFinite(root) ? root : 0;
    for (let column = 0; column < columns; column++)
      sx[row * columns + column] = values[row * columns + column]! * sqrtW;
    rotation[row] =
      (eta[row]! - problem.offset[row]! + (problem.y[row]! - mu[row]!) / derivativeValue) * sqrtW;
  }
  const { r: upper, solution } = Linalg.qrSolve(sx, count, columns, rotation);
  return rankDeficient(upper, count, columns) ? undefined : solution;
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
  const { n: count, p: columns } = problem;
  const eta = new Float64Array(count);
  const mu = new Float64Array(count);
  let beta: Float64Array = new Float64Array(columns);
  if (from === undefined) {
    for (let row = 0; row < count; row++) {
      eta[row] = problem.link.link(problem.family.start(problem.y[row]!, problem.weights[row]!));
      mu[row] = problem.link.inverse(eta[row]!);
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
    const maxHalvings = it > 1 ? 30 : 0;
    for (let halvings = 0; !Number.isFinite(dev) && halvings < maxHalvings; halvings++) {
      for (let column = 0; column < columns; column++)
        next[column] = (next[column]! + beta[column]!) / 2;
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
export const unscaledCovariance = (upper: Float64Array, columns: number): Float64Array => {
  const rInv = new Float64Array(columns * columns);
  for (let column = 0; column < columns; column++) {
    const offDiagonal = new Float64Array(columns);
    offDiagonal[column] = 1;
    const col = Linalg.upperSolve(upper, columns, offDiagonal);
    for (let row = 0; row < columns; row++) rInv[row * columns + column] = col[row]!;
  }
  const out = new Float64Array(columns * columns);
  for (let row = 0; row < columns; row++) {
    for (let column = 0; column < columns; column++) {
      let accumulated = 0;
      for (let inner = Math.max(row, column); inner < columns; inner++)
        accumulated += rInv[row * columns + inner]! * rInv[column * columns + inner]!;
      out[row * columns + column] = accumulated;
    }
  }
  return out;
};

/**
 * The sandwich `U·Xᵀ·diag(ωᵢ)·X·U` for the unscaled covariance `U`, where
 * `ωᵢ` are the squared estimating-function residuals, adjusted by `scale`.
 */
export const sandwich = (
  values: Float64Array,
  count: number,
  columns: number,
  upper: Float64Array,
  omega: Float64Array,
): Float64Array => {
  const meat = new Float64Array(columns * columns);
  for (let row = 0; row < count; row++) {
    const omegaEntry = omega[row]!;
    if (omegaEntry === 0) continue;
    for (let column = 0; column < columns; column++) {
      const xj = values[row * columns + column]! * omegaEntry;
      for (let inner = 0; inner < columns; inner++)
        meat[column * columns + inner]! += xj * values[row * columns + inner]!;
    }
  }
  const um = Linalg.matmul(
    upper,
    meat,
    columns,
    columns,
    columns,
    new Float64Array(columns * columns),
  );
  return Linalg.matmul(um, upper, columns, columns, columns, new Float64Array(columns * columns));
};

/** The leverages `hᵢ = (√W·X·U·Xᵀ·√W)ᵢᵢ`. */
export const leverages = (
  sx: Float64Array,
  count: number,
  columns: number,
  upper: Float64Array,
): Float64Array => {
  const hessian = new Float64Array(count);
  for (let row = 0; row < count; row++) {
    let accumulated = 0;
    for (let column = 0; column < columns; column++) {
      let scaled = 0;
      for (let inner = 0; inner < columns; inner++)
        scaled += upper[column * columns + inner]! * sx[row * columns + inner]!;
      accumulated += sx[row * columns + column]! * scaled;
    }
    hessian[row] = accumulated;
  }
  return hessian;
};

/** `ln P(k successes of n)` at probability `columns`, exact at `columns` of 0 or 1. */
const binomialLogMass = (inner: number, count: number, columns: number): number =>
  (count === 1 ? 0 : Special.logChoose(count, inner)) +
  (inner === 0 ? 0 : inner * Math.log(columns)) +
  (count - inner === 0 ? 0 : (count - inner) * Math.log1p(-columns));

/** Whether binomial trials are all 1, when R counts prior weights as trials instead. */
export const isBinary = (
  family: keyof typeof families,
  count: number,
  trials: Float64Array,
): boolean =>
  family === "binomial" && Array.every(Array.range(0, count - 1), (row) => trials[row] === 1);

/** Observation `i`'s log-likelihood at mean `mu`, for the binomial and Poisson families. */
export const observationLogLikelihood = (
  family: keyof typeof families,
  problem: Problem,
  mu: number,
  row: number,
  binary: boolean,
  priorWeights: Float64Array,
  trials: Float64Array,
): number => {
  const yi = problem.y[row] ?? 0;
  if (family === "poisson")
    return (problem.weights[row] ?? 0) * (yi * Math.log(mu) - mu - Special.logGamma(yi + 1));
  // As R does, binary responses with prior weights count the weights as trials.
  const priorWeight = binary ? (priorWeights[row] ?? 0) : (trials[row] ?? 0);
  if (!(priorWeight > 0)) return 0;
  const scale = binary ? 1 : (priorWeights[row] ?? 0);
  return scale * binomialLogMass(Math.round(priorWeight * yi), Math.round(priorWeight), mu);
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
  const { n: count, weights, y: responses } = problem;
  const indices = Array.range(0, count - 1);
  if (family === "gaussian") {
    const logWeights = Array.reduce(
      indices,
      0,
      (total, index) => total + Math.log(weights[index] ?? 1),
    );
    return -0.5 * (count * (Math.log((2 * Math.PI * deviance) / count) + 1) - logWeights);
  }
  if (family === "gamma" || family === "inverseGaussian") {
    // R's aic: the dispersion is the deviance over the total weight.
    const totalWeight = Array.reduce(indices, 0, (total, index) => total + (weights[index] ?? 0));
    const dispersion = deviance / totalWeight;
    if (family === "inverseGaussian") {
      const logY = Array.reduce(
        indices,
        0,
        (total, index) => total + (weights[index] ?? 0) * Math.log(responses[index] ?? 1),
      );
      return -0.5 * (totalWeight * (Math.log(dispersion * 2 * Math.PI) + 1) + 3 * logY);
    }
    const shape = 1 / dispersion;
    return Array.reduce(indices, 0, (total, index) => {
      const yi = responses[index] ?? 0;
      const scale = (mu[index] ?? 0) * dispersion;
      return (
        total +
        (weights[index] ?? 0) *
          (-Special.logGamma(shape) -
            shape * Math.log(scale) +
            (shape - 1) * Math.log(yi) -
            yi / scale)
      );
    });
  }
  const binary = isBinary(family, count, trials);
  return Array.reduce(
    indices,
    0,
    (total, index) =>
      total +
      observationLogLikelihood(
        family,
        problem,
        mu[index] ?? 0,
        index,
        binary,
        priorWeights,
        trials,
      ),
  );
};

/** The Tweedie log-likelihood with prior weights `w` (dispersion `φ / w`); zero weights drop out. */
export const tweedieLogLikelihood = (
  responses: ArrayLike<number>,
  mu: ArrayLike<number>,
  weights: ArrayLike<number>,
  dispersion: number,
  power: number,
): number => {
  let sum = 0;
  for (let row = 0; row < responses.length; row++) {
    const weight = weights[row]!;
    if (weight > 0) sum += tweedieLogDensity(responses[row]!, mu[row]!, dispersion / weight, power);
  }
  return sum;
};
