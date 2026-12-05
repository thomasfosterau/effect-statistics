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
  const t = Tapes.make();
  const v = (i: Var) => t.values[i] ?? Number.NaN;
  const leaf = (x: number) => asVar(Tapes.leaf(t, x));
  const unary = (a: Var, value: number, da: number) => asVar(Tapes.unary(t, value, a, da));
  const binary = (a: Var, b: Var, value: number, da: number, db: number) =>
    asVar(Tapes.binary(t, value, a, da, b, db));
  return {
    variable: leaf,
    constant: leaf,
    value: v,
    reset: () => Tapes.reset(t),
    gradient: (output, inputs, out = new Float64Array(inputs.length)) => {
      Tapes.backward(t, output);
      inputs.forEach((input, k) => {
        out[k] = t.adjoints[input] ?? Number.NaN;
      });
      return out;
    },
    add: (a, b) => binary(a, b, v(a) + v(b), 1, 1),
    sub: (a, b) => binary(a, b, v(a) - v(b), 1, -1),
    mul: (a, b) => binary(a, b, v(a) * v(b), v(b), v(a)),
    div: (a, b) => binary(a, b, v(a) / v(b), 1 / v(b), -v(a) / (v(b) * v(b))),
    pow: (a, b) => {
      const y = v(a) ** v(b);
      return binary(a, b, y, v(b) * v(a) ** (v(b) - 1), y * Math.log(v(a)));
    },
    addConstant: (a, c) => unary(a, v(a) + c, 1),
    scale: (a, c) => unary(a, c * v(a), c),
    powConstant: (a, c) => unary(a, v(a) ** c, c === 0 ? 0 : c * v(a) ** (c - 1)),
    neg: (a) => unary(a, -v(a), -1),
    exp: (a) => {
      const y = Math.exp(v(a));
      return unary(a, y, y);
    },
    log: (a) => unary(a, Math.log(v(a)), 1 / v(a)),
    log1p: (a) => unary(a, Math.log1p(v(a)), 1 / (1 + v(a))),
    expm1: (a) => unary(a, Math.expm1(v(a)), Math.exp(v(a))),
    sqrt: (a) => {
      const y = Math.sqrt(v(a));
      return unary(a, y, 0.5 / y);
    },
    square: (a) => unary(a, v(a) * v(a), 2 * v(a)),
    sin: (a) => unary(a, Math.sin(v(a)), Math.cos(v(a))),
    cos: (a) => unary(a, Math.cos(v(a)), -Math.sin(v(a))),
    tanh: (a) => {
      const y = Math.tanh(v(a));
      return unary(a, y, 1 - y * y);
    },
    abs: (a) => unary(a, Math.abs(v(a)), Math.sign(v(a))),
    expit: (a) => {
      const y = Kernel.expit(v(a));
      return unary(a, y, y * (1 - y));
    },
    log1pExp: (a) => unary(a, Kernel.log1pExp(v(a)), Kernel.expit(v(a))),
    logGamma: (a) => unary(a, Kernel.logGamma(v(a)), Kernel.digamma(v(a))),
    digamma: (a) => unary(a, Kernel.digamma(v(a)), Kernel.trigamma(v(a))),
    logBeta: (a, b) => {
      const both = Kernel.digamma(v(a) + v(b));
      return binary(
        a,
        b,
        Kernel.logBeta(v(a), v(b)),
        Kernel.digamma(v(a)) - both,
        Kernel.digamma(v(b)) - both,
      );
    },
    erf: (a) => unary(a, Kernel.erf(v(a)), TWO_OVER_SQRT_PI * Math.exp(-v(a) * v(a))),
    normalCdf: (a) =>
      unary(a, Kernel.normalCdf(v(a)), Math.exp(-0.5 * v(a) * v(a) - Kernel.LN_SQRT_2PI)),
    sum: (xs) =>
      asVar(
        Tapes.nary(
          t,
          xs.reduce((s, x) => s + v(x), 0),
          xs,
          () => 1,
        ),
      ),
    dot: (xs, ys) => {
      const parents = [...xs, ...ys];
      const n = xs.length;
      const value = xs.reduce((s, x, k) => s + v(x) * v(ys[k] ?? asVar(-1)), 0);
      // ∂/∂xₖ = yₖ and ∂/∂yₖ = xₖ.
      return asVar(
        Tapes.nary(t, value, parents, (k) => v(parents[k < n ? k + n : k - n] ?? asVar(-1))),
      );
    },
    logSumExp: (xs) => {
      const values = xs.map(v);
      const total = Kernel.logSumExp(values);
      return asVar(Tapes.nary(t, total, xs, (k) => Math.exp((values[k] ?? Number.NaN) - total)));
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
 * `f` and its gradient at `at`: `f` receives a fresh tape and one input per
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
  f: (t: Tape, inputs: ReadonlyArray<Var>) => Var,
  at: ArrayLike<number>,
): Gradient => {
  const t = make();
  const inputs = Array.from(at, (x) => t.variable(x));
  const output = f(t, inputs);
  return { value: t.value(output), gradient: t.gradient(output, inputs) };
};

/**
 * An `Optimise.Objective` from a recorded function, for `Optimise.lbfgs`:
 * each call replays `f` on one reused tape, so repeated evaluations allocate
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
export const objective = (f: (t: Tape, inputs: ReadonlyArray<Var>) => Var): Optimise.Objective => {
  const t = make();
  return (x, out) => {
    t.reset();
    const inputs = Array.from(x, (xi) => t.variable(xi));
    const output = f(t, inputs);
    t.gradient(output, inputs, out);
    return t.value(output);
  };
};

const LN_PI = Math.log(Math.PI);

/**
 * The normal log density at `x` with mean `mean` and standard deviation `sd`.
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
export const normalLogDensity = (t: Tape, x: Var, mean: Var, sd: Var): Var => {
  const z = t.div(t.sub(x, mean), sd);
  return t.addConstant(t.sub(t.scale(t.square(z), -0.5), t.log(sd)), -Kernel.LN_SQRT_2PI);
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
export const lognormalLogDensity = (t: Tape, x: Var, mu: Var, sigma: Var): Var => {
  const logX = t.log(x);
  return t.sub(normalLogDensity(t, logX, mu, sigma), logX);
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
export const exponentialLogDensity = (t: Tape, x: Var, rate: Var): Var =>
  t.sub(t.log(rate), t.mul(rate, x));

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
export const uniformLogDensity = (t: Tape, _x: Var, lower: Var, upper: Var): Var =>
  t.neg(t.log(t.sub(upper, lower)));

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
export const gammaLogDensity = (t: Tape, x: Var, shape: Var, scale: Var): Var =>
  t.sub(
    t.sub(t.mul(t.addConstant(shape, -1), t.log(x)), t.div(x, scale)),
    t.add(t.logGamma(shape), t.mul(shape, t.log(scale))),
  );

/**
 * The beta log density at `x ∈ (0, 1)` with shapes `a` and `b`.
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
export const betaLogDensity = (t: Tape, x: Var, a: Var, b: Var): Var =>
  t.sub(
    t.add(t.mul(t.addConstant(a, -1), t.log(x)), t.mul(t.addConstant(b, -1), t.log1p(t.neg(x)))),
    t.logBeta(a, b),
  );

/**
 * Student's t log density at `x` with `df` degrees of freedom, location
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
export const studentTLogDensity = (t: Tape, x: Var, df: Var, location: Var, scale: Var): Var => {
  const z = t.div(t.sub(x, location), scale);
  const half = t.scale(df, 0.5);
  const normaliser = t.sub(
    t.logGamma(t.addConstant(half, 0.5)),
    t.add(t.logGamma(half), t.scale(t.addConstant(t.log(df), LN_PI), 0.5)),
  );
  const kernel = t.mul(t.addConstant(half, 0.5), t.log1p(t.div(t.square(z), df)));
  return t.sub(t.sub(normaliser, t.log(scale)), kernel);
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
export const paretoLogDensity = (t: Tape, x: Var, shape: Var, scale: Var): Var =>
  t.sub(t.add(t.log(shape), t.mul(shape, t.log(scale))), t.mul(t.addConstant(shape, 1), t.log(x)));

/**
 * The Poisson log mass at the count `k` with rate `lambda`.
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
export const poissonLogDensity = (t: Tape, k: number, lambda: Var): Var =>
  t.addConstant(t.sub(t.scale(t.log(lambda), k), lambda), -Kernel.logGamma(k + 1));

/**
 * The binomial log mass at `k` successes in `n` trials of probability `p`.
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
export const binomialLogDensity = (t: Tape, k: number, n: number, p: Var): Var =>
  t.addConstant(
    t.add(t.scale(t.log(p), k), t.scale(t.log1p(t.neg(p)), n - k)),
    Kernel.logChoose(n, k),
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
export const bernoulliLogitLogDensity = (t: Tape, y: 0 | 1, eta: Var): Var =>
  t.neg(t.log1pExp(y === 1 ? t.neg(eta) : eta));

/**
 * The negative binomial log mass at `k` failures before the `r`-th success,
 * with success probability `p`.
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
export const negativeBinomialLogDensity = (t: Tape, k: number, r: Var, p: Var): Var =>
  t.addConstant(
    t.add(
      t.sub(t.logGamma(t.addConstant(r, k)), t.logGamma(r)),
      t.add(t.mul(r, t.log(p)), t.scale(t.log1p(t.neg(p)), k)),
    ),
    -Kernel.logGamma(k + 1),
  );

/**
 * The categorical log mass of category `k` under unnormalised log-weights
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
export const categoricalLogitLogDensity = (t: Tape, k: number, logits: ReadonlyArray<Var>): Var =>
  t.sub(logits[k] ?? t.constant(Number.NaN), t.logSumExp(logits));

/**
 * The Dirichlet log density at the probability vector `x` with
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
  t: Tape,
  x: ReadonlyArray<Var>,
  alpha: ReadonlyArray<Var>,
): Var => {
  const normaliser = t.sub(t.logGamma(t.sum(alpha)), t.sum(alpha.map((a) => t.logGamma(a))));
  const kernel = t.sum(
    alpha.map((a, i) => t.mul(t.addConstant(a, -1), t.log(x[i] ?? t.constant(Number.NaN)))),
  );
  return t.add(normaliser, kernel);
};

/**
 * The multivariate normal log density at `x` with mean `mean` and covariance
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
  t: Tape,
  x: ReadonlyArray<Var>,
  mean: ReadonlyArray<Var>,
  lower: ReadonlyArray<ReadonlyArray<Var>>,
): Var => {
  const nan = t.constant(Number.NaN);
  const at = (i: number, j: number) => lower[i]?.[j] ?? nan;
  // Forward substitution on the tape: z = L⁻¹(x − μ).
  const z = x.reduce<Array<Var>>((solved, xi, i) => {
    const residual = t.sub(xi, mean[i] ?? nan);
    const known = t.dot(
      solved,
      solved.map((_, j) => at(i, j)),
    );
    return [...solved, t.div(t.sub(residual, known), at(i, i))];
  }, []);
  const logDeterminant = t.sum(x.map((_, i) => t.log(at(i, i))));
  return t.addConstant(
    t.sub(t.scale(t.dot(z, z), -0.5), logDeterminant),
    -x.length * Kernel.LN_SQRT_2PI,
  );
};
