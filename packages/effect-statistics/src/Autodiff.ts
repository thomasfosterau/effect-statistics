/**
 * Reverse-mode automatic differentiation: record a computation on a tape of
 * f64 operations, then read its gradient in one backward pass, as Stan Math
 * does. The tape lives in growable typed arrays and a `Var` is an index into
 * it, so recording allocates nothing per operation. Log densities of the
 * distribution families come built in, for HMC, variational inference and
 * exact-gradient optimisation.
 *
 * @example
 * ```ts
 * import * as Autodiff from "@thomasfosterau/effect-statistics/Autodiff"
 *
 * // ∇ of the normal log density with respect to (μ, σ), at x = 1.
 * const { gradient } = Autodiff.gradient(
 *   (t, [mu, sigma]) => Autodiff.normalLogDensity(t, t.constant(1), mu, sigma),
 *   [0, 2],
 * )
 * gradient // [0.25, −0.375]
 * ```
 *
 * @since 0.3.0
 */
import * as Brand from "effect/Brand";
import * as Kernel from "./internal/special.ts";
import * as Tapes from "./internal/tape.ts";
import type * as Optimise from "./Optimise.ts";

/**
 * A value recorded on a tape: an index into it, meaningful only with the tape
 * that made it.
 *
 * @category models
 * @since 0.3.0
 */
export type Var = Brand.Branded<number, "effect-statistics/Autodiff/Var">;

const asVar = Brand.nominal<Var>();

/**
 * A tape: makes inputs and constants and records operations on them, each
 * returning a new `Var`.
 *
 * @category models
 * @since 0.3.0
 */
export interface Tape {
  /** An input to differentiate with respect to (or a constant: the tape doesn't distinguish). */
  readonly variable: (x: number) => Var;
  /** A constant. */
  readonly constant: (c: number) => Var;
  /** The recorded value of `v`. */
  readonly value: (v: Var) => number;
  /** `∂output/∂input` for each input, into `out` (a new array by default). */
  readonly gradient: (output: Var, inputs: ReadonlyArray<Var>, out?: Float64Array) => Float64Array;
  /** Forgets every recorded node, keeping the storage, so a loop can reuse the tape. */
  readonly reset: () => void;
  readonly add: (a: Var, b: Var) => Var;
  readonly sub: (a: Var, b: Var) => Var;
  readonly mul: (a: Var, b: Var) => Var;
  readonly div: (a: Var, b: Var) => Var;
  /** `aᵇ` for positive `a`. */
  readonly pow: (a: Var, b: Var) => Var;
  /** `a + c` for a plain number `c`. */
  readonly addConstant: (a: Var, c: number) => Var;
  /** `c·a` for a plain number `c`. */
  readonly scale: (a: Var, c: number) => Var;
  /** `aᶜ` for a plain number `c`. */
  readonly powConstant: (a: Var, c: number) => Var;
  readonly neg: (a: Var) => Var;
  readonly exp: (a: Var) => Var;
  readonly log: (a: Var) => Var;
  readonly log1p: (a: Var) => Var;
  readonly expm1: (a: Var) => Var;
  readonly sqrt: (a: Var) => Var;
  readonly square: (a: Var) => Var;
  readonly sin: (a: Var) => Var;
  readonly cos: (a: Var) => Var;
  readonly tanh: (a: Var) => Var;
  /** `|a|`, with derivative 0 at 0. */
  readonly abs: (a: Var) => Var;
  /** The logistic function `1 / (1 + e⁻ᵃ)`. */
  readonly expit: (a: Var) => Var;
  /** `ln(1 + eᵃ)`, the softplus. */
  readonly log1pExp: (a: Var) => Var;
  readonly logGamma: (a: Var) => Var;
  readonly digamma: (a: Var) => Var;
  readonly logBeta: (a: Var, b: Var) => Var;
  readonly erf: (a: Var) => Var;
  /** The standard normal CDF `Φ(a)`. */
  readonly normalCdf: (a: Var) => Var;
  readonly sum: (xs: ReadonlyArray<Var>) => Var;
  readonly dot: (xs: ReadonlyArray<Var>, ys: ReadonlyArray<Var>) => Var;
  /** `ln Σ exp(xs)`, shifted by the maximum. */
  readonly logSumExp: (xs: ReadonlyArray<Var>) => Var;
}

const TWO_OVER_SQRT_PI = 1.1283791670955126;

/**
 * A new, empty tape.
 *
 * @example
 * ```ts
 * import * as Autodiff from "@thomasfosterau/effect-statistics/Autodiff"
 *
 * const t = Autodiff.make()
 * const x = t.variable(3)
 * const y = t.mul(x, t.log(x)) // x ln x
 * t.gradient(y, [x]) // [ln 3 + 1]
 * ```
 *
 * @category constructors
 * @since 0.3.0
 */
export const make = (): Tape => {
  const tapes = Tapes.make();
  const callback = (item: Var) => tapes.values[item] ?? Number.NaN;
  const leaf = (value: number) => asVar(Tapes.leaf(tapes, value));
  const unary = (innerVar: Var, value: number, da: number) =>
    asVar(Tapes.unary(tapes, value, innerVar, da));
  const binary = (firstVar: Var, secondVar: Var, value: number, da: number, db: number) =>
    asVar(Tapes.binary(tapes, value, firstVar, da, secondVar, db));
  return {
    variable: leaf,
    constant: leaf,
    value: callback,
    reset: () => Tapes.reset(tapes),
    gradient: (output, inputs, out = new Float64Array(inputs.length)) => {
      Tapes.backward(tapes, output);
      inputs.forEach((input, index) => {
        out[index] = tapes.adjoints[input] ?? Number.NaN;
      });
      return out;
    },
    add: (left, right) => binary(left, right, callback(left) + callback(right), 1, 1),
    sub: (left, right) => binary(left, right, callback(left) - callback(right), 1, -1),
    mul: (left, right) =>
      binary(left, right, callback(left) * callback(right), callback(right), callback(left)),
    div: (left, right) =>
      binary(
        left,
        right,
        callback(left) / callback(right),
        1 / callback(right),
        -callback(left) / (callback(right) * callback(right)),
      ),
    pow: (left, right) => {
      const power = callback(left) ** callback(right);
      return binary(
        left,
        right,
        power,
        callback(right) * callback(left) ** (callback(right) - 1),
        power * Math.log(callback(left)),
      );
    },
    addConstant: (first, third) => unary(first, callback(first) + third, 1),
    scale: (first, third) => unary(first, third * callback(first), third),
    powConstant: (first, third) =>
      unary(
        first,
        callback(first) ** third,
        third === 0 ? 0 : third * callback(first) ** (third - 1),
      ),
    neg: (value) => unary(value, -callback(value), -1),
    exp: (value) => {
      const exponential = Math.exp(callback(value));
      return unary(value, exponential, exponential);
    },
    log: (value) => unary(value, Math.log(callback(value)), 1 / callback(value)),
    log1p: (value) => unary(value, Math.log1p(callback(value)), 1 / (1 + callback(value))),
    expm1: (value) => unary(value, Math.expm1(callback(value)), Math.exp(callback(value))),
    sqrt: (value) => {
      const root = Math.sqrt(callback(value));
      return unary(value, root, 0.5 / root);
    },
    square: (value) => unary(value, callback(value) * callback(value), 2 * callback(value)),
    sin: (value) => unary(value, Math.sin(callback(value)), Math.cos(callback(value))),
    cos: (value) => unary(value, Math.cos(callback(value)), -Math.sin(callback(value))),
    tanh: (value) => {
      const response = Math.tanh(callback(value));
      return unary(value, response, 1 - response * response);
    },
    abs: (value) => unary(value, Math.abs(callback(value)), Math.sign(callback(value))),
    expit: (value) => {
      const response = Kernel.expit(callback(value));
      return unary(value, response, response * (1 - response));
    },
    log1pExp: (value) =>
      unary(value, Kernel.log1pExp(callback(value)), Kernel.expit(callback(value))),
    logGamma: (value) =>
      unary(value, Kernel.logGamma(callback(value)), Kernel.digamma(callback(value))),
    digamma: (value) =>
      unary(value, Kernel.digamma(callback(value)), Kernel.trigamma(callback(value))),
    logBeta: (left, right) => {
      const both = Kernel.digamma(callback(left) + callback(right));
      return binary(
        left,
        right,
        Kernel.logBeta(callback(left), callback(right)),
        Kernel.digamma(callback(left)) - both,
        Kernel.digamma(callback(right)) - both,
      );
    },
    erf: (value) =>
      unary(
        value,
        Kernel.erf(callback(value)),
        TWO_OVER_SQRT_PI * Math.exp(-callback(value) * callback(value)),
      ),
    normalCdf: (value) =>
      unary(
        value,
        Kernel.normalCdf(callback(value)),
        Math.exp(-0.5 * callback(value) * callback(value) - Kernel.LN_SQRT_2PI),
      ),
    sum: (xs) =>
      asVar(
        Tapes.nary(
          tapes,
          xs.reduce((total, item) => total + callback(item), 0),
          xs,
          () => 1,
        ),
      ),
    dot: (xs, ys) => {
      const parents = [...xs, ...ys];
      const count = xs.length;
      const value = xs.reduce(
        (total, item, index) => total + callback(item) * callback(ys[index] ?? asVar(-1)),
        0,
      );
      // ∂/∂xₖ = yₖ and ∂/∂yₖ = xₖ.
      return asVar(
        Tapes.nary(tapes, value, parents, (position) =>
          callback(parents[position < count ? position + count : position - count] ?? asVar(-1)),
        ),
      );
    },
    logSumExp: (xs) => {
      const values = xs.map(callback);
      const total = Kernel.logSumExp(values);
      return asVar(
        Tapes.nary(tapes, total, xs, (count) => Math.exp((values[count] ?? Number.NaN) - total)),
      );
    },
  };
};

/**
 * A function's value and gradient.
 *
 * @category models
 * @since 0.3.0
 */
export interface Gradient {
  readonly value: number;
  readonly gradient: Float64Array;
}

/**
 * `transform` and its gradient at `at`: `transform` receives a fresh tape and one input per
 * coordinate, and returns its output.
 *
 * @example
 * ```ts
 * import * as Autodiff from "@thomasfosterau/effect-statistics/Autodiff"
 *
 * Autodiff.gradient((t, [x, y]) => t.mul(t.square(x), y), [3, 2]).gradient // [12, 9]
 * ```
 *
 * @category differentiation
 * @since 0.3.0
 */
export const gradient = (
  transform: (t: Tape, inputs: ReadonlyArray<Var>) => Var,
  at: ArrayLike<number>,
): Gradient => {
  const tape = make();
  const inputs = Array.from(at, (index) => tape.variable(index));
  const output = transform(tape, inputs);
  return { value: tape.value(output), gradient: tape.gradient(output, inputs) };
};

/**
 * An `Optimise.Objective` from a recorded function, for `Optimise.lbfgs`:
 * each call replays `transform` on one reused tape, so repeated evaluations allocate
 * nothing once the tape has grown.
 *
 * @example
 * ```ts
 * import { Result } from "effect"
 * import * as Autodiff from "@thomasfosterau/effect-statistics/Autodiff"
 * import * as Optimise from "@thomasfosterau/effect-statistics/Optimise"
 *
 * // The normal's maximum-likelihood fit, on log σ so it stays positive.
 * const data = [1.2, 0.4, 2.2, 1.9, 0.8]
 * const nll = Autodiff.objective((t, [mu, logSigma]) =>
 *   t.neg(t.sum(data.map((x) => Autodiff.normalLogDensity(t, t.constant(x), mu, t.exp(logSigma))))),
 * )
 * Result.getOrThrow(Optimise.lbfgs(nll, [0, 0])).x // [1.3, ln σ̂]
 * ```
 *
 * @category differentiation
 * @since 0.3.0
 */
export const objective = (
  transform: (t: Tape, inputs: ReadonlyArray<Var>) => Var,
): Optimise.Objective => {
  const tape = make();
  return (design, out) => {
    tape.reset();
    const inputs = Array.from(design, (xi) => tape.variable(xi));
    const output = transform(tape, inputs);
    tape.gradient(output, inputs, out);
    return tape.value(output);
  };
};

const LN_PI = Math.log(Math.PI);

/**
 * The normal log density at `item` with mean `mean` and standard deviation `sd`.
 *
 * @example
 * ```ts
 * import * as Autodiff from "@thomasfosterau/effect-statistics/Autodiff"
 *
 * const t = Autodiff.make()
 * t.value(Autodiff.normalLogDensity(t, t.constant(0), t.constant(0), t.constant(1))) // −0.9189…
 * ```
 *
 * @category log densities
 * @since 0.3.0
 */
export const normalLogDensity = (tape: Tape, item: Var, mean: Var, sd: Var): Var => {
  const divResult = tape.div(tape.sub(item, mean), sd);
  return tape.addConstant(
    tape.sub(tape.scale(tape.square(divResult), -0.5), tape.log(sd)),
    -Kernel.LN_SQRT_2PI,
  );
};

/**
 * The lognormal log density at `x > 0` with log-scale mean `mu` and standard
 * deviation `sigma`.
 *
 * @example
 * ```ts
 * import * as Autodiff from "@thomasfosterau/effect-statistics/Autodiff"
 *
 * Autodiff.gradient((t, [mu, sigma]) => Autodiff.lognormalLogDensity(t, t.constant(2), mu, sigma), [0, 1])
 * ```
 *
 * @category log densities
 * @since 0.3.0
 */
export const lognormalLogDensity = (tape: Tape, item: Var, mu: Var, sigma: Var): Var => {
  const logX = tape.log(item);
  return tape.sub(normalLogDensity(tape, logX, mu, sigma), logX);
};

/**
 * The exponential log density at `x ≥ 0` with rate `rate`.
 *
 * @example
 * ```ts
 * import * as Autodiff from "@thomasfosterau/effect-statistics/Autodiff"
 *
 * Autodiff.gradient((t, [rate]) => Autodiff.exponentialLogDensity(t, t.constant(2), rate), [0.5]).gradient // [0]
 * ```
 *
 * @category log densities
 * @since 0.3.0
 */
export const exponentialLogDensity = (tape: Tape, item: Var, rate: Var): Var =>
  tape.sub(tape.log(rate), tape.mul(rate, item));

/**
 * The uniform log density on `[lower, upper]`, for `x` inside it.
 *
 * @example
 * ```ts
 * import * as Autodiff from "@thomasfosterau/effect-statistics/Autodiff"
 *
 * Autodiff.gradient((t, [a, b]) => Autodiff.uniformLogDensity(t, t.constant(0.5), a, b), [0, 2]).gradient // [0.5, −0.5]
 * ```
 *
 * @category log densities
 * @since 0.3.0
 */
export const uniformLogDensity = (tape: Tape, _x: Var, lower: Var, upper: Var): Var =>
  tape.neg(tape.log(tape.sub(upper, lower)));

/**
 * The gamma log density at `x > 0` with shape `shape` and scale `scale`.
 *
 * @example
 * ```ts
 * import * as Autodiff from "@thomasfosterau/effect-statistics/Autodiff"
 *
 * Autodiff.gradient((t, [k, theta]) => Autodiff.gammaLogDensity(t, t.constant(3), k, theta), [2, 1.5])
 * ```
 *
 * @category log densities
 * @since 0.3.0
 */
export const gammaLogDensity = (tape: Tape, item: Var, shape: Var, scale: Var): Var =>
  tape.sub(
    tape.sub(tape.mul(tape.addConstant(shape, -1), tape.log(item)), tape.div(item, scale)),
    tape.add(tape.logGamma(shape), tape.mul(shape, tape.log(scale))),
  );

/**
 * The beta log density at `x ∈ (0, 1)` with shapes `secondVar` and `thirdVar`.
 *
 * @example
 * ```ts
 * import * as Autodiff from "@thomasfosterau/effect-statistics/Autodiff"
 *
 * Autodiff.gradient((t, [a, b]) => Autodiff.betaLogDensity(t, t.constant(0.3), a, b), [2, 5])
 * ```
 *
 * @category log densities
 * @since 0.3.0
 */
export const betaLogDensity = (tape: Tape, firstVar: Var, secondVar: Var, thirdVar: Var): Var =>
  tape.sub(
    tape.add(
      tape.mul(tape.addConstant(secondVar, -1), tape.log(firstVar)),
      tape.mul(tape.addConstant(thirdVar, -1), tape.log1p(tape.neg(firstVar))),
    ),
    tape.logBeta(secondVar, thirdVar),
  );

/**
 * Student's t log density at `item` with `df` degrees of freedom, location
 * `location` and scale `scale`.
 *
 * @example
 * ```ts
 * import * as Autodiff from "@thomasfosterau/effect-statistics/Autodiff"
 *
 * Autodiff.gradient((t, [nu]) => Autodiff.studentTLogDensity(t, t.constant(1), nu, t.constant(0), t.constant(1)), [4])
 * ```
 *
 * @category log densities
 * @since 0.3.0
 */
export const studentTLogDensity = (
  tape: Tape,
  item: Var,
  df: Var,
  location: Var,
  scale: Var,
): Var => {
  const divResult = tape.div(tape.sub(item, location), scale);
  const half = tape.scale(df, 0.5);
  const normaliser = tape.sub(
    tape.logGamma(tape.addConstant(half, 0.5)),
    tape.add(tape.logGamma(half), tape.scale(tape.addConstant(tape.log(df), LN_PI), 0.5)),
  );
  const kernel = tape.mul(
    tape.addConstant(half, 0.5),
    tape.log1p(tape.div(tape.square(divResult), df)),
  );
  return tape.sub(tape.sub(normaliser, tape.log(scale)), kernel);
};

/**
 * The Pareto log density at `x ≥ scale` with shape `shape`.
 *
 * @example
 * ```ts
 * import * as Autodiff from "@thomasfosterau/effect-statistics/Autodiff"
 *
 * Autodiff.gradient((t, [alpha]) => Autodiff.paretoLogDensity(t, t.constant(3), alpha, t.constant(1)), [2])
 * ```
 *
 * @category log densities
 * @since 0.3.0
 */
export const paretoLogDensity = (tape: Tape, item: Var, shape: Var, scale: Var): Var =>
  tape.sub(
    tape.add(tape.log(shape), tape.mul(shape, tape.log(scale))),
    tape.mul(tape.addConstant(shape, 1), tape.log(item)),
  );

/**
 * The Poisson log mass at the count `count` with rate `lambda`.
 *
 * @example
 * ```ts
 * import * as Autodiff from "@thomasfosterau/effect-statistics/Autodiff"
 *
 * Autodiff.gradient((t, [lambda]) => Autodiff.poissonLogDensity(t, 3, lambda), [2]).gradient // [0.5]
 * ```
 *
 * @category log densities
 * @since 0.3.0
 */
export const poissonLogDensity = (tape: Tape, count: number, lambda: Var): Var =>
  tape.addConstant(
    tape.sub(tape.scale(tape.log(lambda), count), lambda),
    -Kernel.logGamma(count + 1),
  );

/**
 * The binomial log mass at `firstCount` successes in `secondCount` trials of probability `part`.
 *
 * @example
 * ```ts
 * import * as Autodiff from "@thomasfosterau/effect-statistics/Autodiff"
 *
 * Autodiff.gradient((t, [p]) => Autodiff.binomialLogDensity(t, 3, 10, p), [0.3]).gradient // [0]
 * ```
 *
 * @category log densities
 * @since 0.3.0
 */
export const binomialLogDensity = (
  tape: Tape,
  firstCount: number,
  secondCount: number,
  part: Var,
): Var =>
  tape.addConstant(
    tape.add(
      tape.scale(tape.log(part), firstCount),
      tape.scale(tape.log1p(tape.neg(part)), secondCount - firstCount),
    ),
    Kernel.logChoose(secondCount, firstCount),
  );

/**
 * The Bernoulli–logit log mass of `y ∈ {0, 1}` with log-odds `eta`: the
 * likelihood term of a logistic regression, stable for any `eta`.
 *
 * @example
 * ```ts
 * import * as Autodiff from "@thomasfosterau/effect-statistics/Autodiff"
 *
 * Autodiff.gradient((t, [eta]) => Autodiff.bernoulliLogitLogDensity(t, 1, eta), [0]).gradient // [0.5]
 * ```
 *
 * @category log densities
 * @since 0.3.0
 */
export const bernoulliLogitLogDensity = (tape: Tape, response: 0 | 1, eta: Var): Var =>
  tape.neg(tape.log1pExp(response === 1 ? tape.neg(eta) : eta));

/**
 * The negative binomial log mass at `count` failures before the `firstVar`-th success,
 * with success probability `secondVar`.
 *
 * @example
 * ```ts
 * import * as Autodiff from "@thomasfosterau/effect-statistics/Autodiff"
 *
 * Autodiff.gradient((t, [r, p]) => Autodiff.negativeBinomialLogDensity(t, 4, r, p), [2.5, 0.4])
 * ```
 *
 * @category log densities
 * @since 0.3.0
 */
export const negativeBinomialLogDensity = (
  tape: Tape,
  count: number,
  firstVar: Var,
  secondVar: Var,
): Var =>
  tape.addConstant(
    tape.add(
      tape.sub(tape.logGamma(tape.addConstant(firstVar, count)), tape.logGamma(firstVar)),
      tape.add(
        tape.mul(firstVar, tape.log(secondVar)),
        tape.scale(tape.log1p(tape.neg(secondVar)), count),
      ),
    ),
    -Kernel.logGamma(count + 1),
  );

/**
 * The categorical log mass of category `count` under unnormalised log-weights
 * `logits` (a softmax).
 *
 * @example
 * ```ts
 * import * as Autodiff from "@thomasfosterau/effect-statistics/Autodiff"
 *
 * Autodiff.gradient((t, logits) => Autodiff.categoricalLogitLogDensity(t, 0, logits), [0, 0]).gradient // [0.5, −0.5]
 * ```
 *
 * @category log densities
 * @since 0.3.0
 */
export const categoricalLogitLogDensity = (
  tape: Tape,
  count: number,
  logits: ReadonlyArray<Var>,
): Var => tape.sub(logits[count] ?? tape.constant(Number.NaN), tape.logSumExp(logits));

/**
 * The Dirichlet log density at the probability vector `vars` with
 * concentrations `alpha`.
 *
 * @example
 * ```ts
 * import * as Autodiff from "@thomasfosterau/effect-statistics/Autodiff"
 *
 * const x = [0.2, 0.3, 0.5]
 * Autodiff.gradient((t, alpha) => Autodiff.dirichletLogDensity(t, x.map((v) => t.constant(v)), alpha), [1, 2, 3])
 * ```
 *
 * @category log densities
 * @since 0.3.0
 */
export const dirichletLogDensity = (
  tape: Tape,
  vars: ReadonlyArray<Var>,
  alpha: ReadonlyArray<Var>,
): Var => {
  const normaliser = tape.sub(
    tape.logGamma(tape.sum(alpha)),
    tape.sum(alpha.map((value) => tape.logGamma(value))),
  );
  const kernel = tape.sum(
    alpha.map((value, index) =>
      tape.mul(tape.addConstant(value, -1), tape.log(vars[index] ?? tape.constant(Number.NaN))),
    ),
  );
  return tape.add(normaliser, kernel);
};

/**
 * The multivariate normal log density at `vars` with mean `mean` and covariance
 * `L·Lᵀ`, given the lower Cholesky factor `L` as rows (only the lower
 * triangle is read): the parameterisation HMC samples, since any `L` with a
 * positive diagonal is valid.
 *
 * @example
 * ```ts
 * import * as Autodiff from "@thomasfosterau/effect-statistics/Autodiff"
 *
 * Autodiff.gradient((t, [m0, m1]) => {
 *   const l = [[t.constant(2)], [t.constant(1), t.constant(1)]]
 *   return Autodiff.multivariateNormalCholeskyLogDensity(t, [t.constant(1), t.constant(0)], [m0, m1], l)
 * }, [0, 0])
 * ```
 *
 * @category log densities
 * @since 0.3.0
 */
export const multivariateNormalCholeskyLogDensity = (
  tape: Tape,
  vars: ReadonlyArray<Var>,
  mean: ReadonlyArray<Var>,
  lower: ReadonlyArray<ReadonlyArray<Var>>,
): Var => {
  const nan = tape.constant(Number.NaN);
  const at = (row: number, right: number) => lower[row]?.[right] ?? nan;
  // Forward substitution on the tape: z = L⁻¹(x − μ).
  const scores = vars.reduce<Array<Var>>((solved, xi, index) => {
    const residual = tape.sub(xi, mean[index] ?? nan);
    const known = tape.dot(
      solved,
      solved.map((_, column) => at(index, column)),
    );
    solved.push(tape.div(tape.sub(residual, known), at(index, index)));
    return solved;
  }, []);
  const logDeterminant = tape.sum(vars.map((_, index) => tape.log(at(index, index))));
  return tape.addConstant(
    tape.sub(tape.scale(tape.dot(scores, scores), -0.5), logDeterminant),
    -vars.length * Kernel.LN_SQRT_2PI,
  );
};
