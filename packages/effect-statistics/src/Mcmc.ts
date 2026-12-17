/**
 * Markov chain Monte Carlo: adaptive random-walk Metropolis and slice
 * sampling for any log density, NUTS and static HMC for one with a gradient,
 * blocked Gibbs sampling that composes them, and Pólya-Gamma Gibbs sampling
 * for logistic models with random intercepts. Every sampler runs several chains, each on
 * its own keyed stream, into `Draws`, whose R-hat and effective sample sizes
 * say whether to trust them.
 *
 * @example
 * ```ts
 * import * as Random from "@thomasfosterau/effect-ext/Random"
 * import * as Draws from "@thomasfosterau/effect-statistics/Draws"
 * import * as Mcmc from "@thomasfosterau/effect-statistics/Mcmc"
 *
 * // A standard bivariate normal with correlation 0.9.
 * const logDensity = (x: Float64Array) => {
 *   const [a = 0, b = 0] = x
 *   return -(a * a - 1.8 * a * b + b * b) / (2 * 0.19)
 * }
 * const run = Mcmc.metropolis(logDensity, [0, 0], {
 *   parameters: ["a", "b"],
 *   stream: (chain) => Random.philox(7, { stream: chain }),
 * })
 * Draws.rhat(run.draws, "a") // ≈ 1
 * ```
 *
 * @since 0.2.0
 */
import * as Array from "effect/Array";
import * as Option from "effect/Option";
import * as Predicate from "effect/Predicate";
import type { Source } from "./Distribution.ts";
import * as Draws from "./Draws.ts";
import * as LinalgKernel from "./internal/linalg.ts";
import * as Hmc from "./internal/hmc.ts";
import * as Kernel from "./internal/mcmc.ts";
import * as Special from "./internal/special.ts";
import * as Linalg from "./Linalg.ts";

/**
 * How many chains and draws, and where each chain's randomness comes from.
 *
 * @category models
 * @since 0.2.0
 */
export interface ChainOptions {
  /** The parameters' names, one per coordinate. */
  readonly parameters: ReadonlyArray<string>;
  /**
   * The random stream for chain `c`: key it by `c` (effect-ext's
   * `Random.philox(seed, { stream: c })`) so each chain is reproducible alone.
   */
  readonly stream: (chain: number) => Source;
  /** Default 4. */
  readonly chains?: number;
  /** Iterations to adapt and discard before keeping any. Default 1000. */
  readonly warmup?: number;
  /** Draws to keep per chain. Default 1000. */
  readonly draws?: number;
}

/**
 * A sampler's output: the draws after warmup, and each chain's acceptance
 * rate after warmup (1 for Gibbs and slice sampling).
 *
 * @category models
 * @since 0.2.0
 */
export interface Sampled {
  readonly draws: Draws.Draws;
  readonly acceptance: ReadonlyArray<number>;
}

const require = (condition: boolean, reason: string): void => {
  if (!condition) throw new Draws.DrawsError({ reason });
};

interface Run<S> {
  readonly draws: Draws.Draws;
  readonly chains: ReadonlyArray<S>;
}

const runChainsWith = <S>(
  options: ChainOptions,
  dimension: number,
  chain: (source: Source, warmup: number, draws: number, out: Float64Array) => S,
): Run<S> => {
  require(options.parameters.length === dimension, `needs ${dimension} parameter names`);
  const chains = options.chains ?? 4;
  const warmup = options.warmup ?? 1000;
  const draws = options.draws ?? 1000;
  const data = new Float64Array(chains * draws * dimension);
  const results = Array.makeBy(chains, (c) =>
    chain(
      options.stream(c),
      warmup,
      draws,
      data.subarray(c * draws * dimension, (c + 1) * draws * dimension),
    ),
  );
  return { draws: Draws.make(chains, draws, options.parameters, data), chains: results };
};

const runChains = (
  options: ChainOptions,
  dimension: number,
  chain: (source: Source, warmup: number, draws: number, out: Float64Array) => number,
): Sampled => {
  const run = runChainsWith(options, dimension, chain);
  return { draws: run.draws, acceptance: run.chains };
};

/** The sample covariance of `rows` (each `d` wide), plus a small ridge. */
const covarianceOf = (rows: ReadonlyArray<Float64Array>, d: number): Float64Array => {
  const n = rows.length;
  const mean = new Float64Array(d);
  Array.forEach(rows, (r) =>
    Array.forEach(Array.range(0, d - 1), (j) => {
      mean[j] = (mean[j] ?? 0) + (r[j] ?? 0) / n;
    }),
  );
  return Float64Array.from({ length: d * d }, (_, at) => {
    const i = Math.floor(at / d);
    const j = at % d;
    const c = Array.reduce(
      rows,
      0,
      (s, r) => s + ((r[i] ?? 0) - (mean[i] ?? 0)) * ((r[j] ?? 0) - (mean[j] ?? 0)),
    );
    return c / Math.max(1, n - 1) + (i === j ? 1e-8 : 0);
  });
};

/**
 * Adaptive random-walk Metropolis: Gaussian proposals whose scale adapts
 * during warmup towards a 23.4% acceptance rate, and whose shape becomes the
 * warmup draws' covariance halfway through warmup (Haario, Saksman and
 * Tamminen, 2001; Roberts and Rosenthal, 2009). Fixed after warmup, so the
 * kept draws are a proper Markov chain. Suits a handful of parameters.
 *
 * @example
 * ```ts
 * import * as Random from "@thomasfosterau/effect-ext/Random"
 * import * as Mcmc from "@thomasfosterau/effect-statistics/Mcmc"
 *
 * Mcmc.metropolis((x) => -0.5 * (x[0] ?? 0) ** 2, [3], {
 *   parameters: ["z"],
 *   stream: (chain) => Random.philox(1, { stream: chain }),
 * }).acceptance // ≈ [0.44, …]
 * ```
 *
 * @category samplers
 * @since 0.2.0
 */
export const metropolis = (
  logDensity: (x: Float64Array) => number,
  start: ArrayLike<number>,
  options: ChainOptions & {
    /** Each coordinate's initial proposal standard deviation. Default 0.1. */
    readonly scale?: ArrayLike<number>;
  },
): Sampled => {
  const d = start.length;
  return runChains(options, d, (source, warmup, draws, out) => {
    let x = Float64Array.from(start);
    let lp = logDensity(x);
    let shape: Float64Array = Float64Array.from({ length: d * d }, (_, at) =>
      Math.floor(at / d) === at % d ? (options.scale?.[at % d] ?? 0.1) : 0,
    );
    let logScale = 0;
    const history: Array<Float64Array> = [];
    let accepted = 0;
    Array.forEach(Array.range(1, warmup + draws), (t) => {
      const z = Float64Array.from({ length: d }, () => Kernel.normal(source));
      const step = new Float64Array(d);
      LinalgKernel.lowerTimes(shape, d, z, step);
      const s = Math.exp(logScale);
      const proposal = Float64Array.from(x, (xi, i) => xi + s * (step[i] ?? 0));
      const lq = logDensity(proposal);
      const alpha = Number.isFinite(lq) ? Math.min(1, Math.exp(lq - lp)) : 0;
      const take = source.nextDouble() < alpha;
      if (take) {
        x = proposal;
        lp = lq;
      }
      if (t <= warmup) {
        logScale += (alpha - 0.234) / t ** 0.6;
        if (t > warmup / 4) history.push(Float64Array.from(x));
        if (t === Math.floor(warmup / 2) && history.length > 2 * d) {
          const factor = LinalgKernel.cholesky(covarianceOf(history, d), d);
          if (Option.isSome(factor)) {
            shape = factor.value;
            logScale = Math.log(2.38 / Math.sqrt(d));
          }
        }
        return;
      }
      if (take) accepted++;
      out.set(x, (t - warmup - 1) * d);
    });
    return draws > 0 ? accepted / draws : Number.NaN;
  });
};

/**
 * Slice sampling, one coordinate at a time, with Neal's stepping-out and
 * shrinkage: no proposal to tune, and robust to scale. Each coordinate's
 * initial width adapts during warmup to twice its average move.
 *
 * @example
 * ```ts
 * import * as Random from "@thomasfosterau/effect-ext/Random"
 * import * as Mcmc from "@thomasfosterau/effect-statistics/Mcmc"
 *
 * // A gamma(3, 1) on the positive half-line.
 * Mcmc.slice((x) => ((x[0] ?? 0) > 0 ? 2 * Math.log(x[0] ?? 0) - (x[0] ?? 0) : -Infinity), [1], {
 *   parameters: ["x"],
 *   stream: (chain) => Random.philox(2, { stream: chain }),
 * })
 * ```
 *
 * @category samplers
 * @since 0.2.0
 */
export const slice = (
  logDensity: (x: Float64Array) => number,
  start: ArrayLike<number>,
  options: ChainOptions & {
    /** Each coordinate's initial width. Default 1. */
    readonly width?: ArrayLike<number>;
  },
): Sampled => {
  const d = start.length;
  return runChains(options, d, (source, warmup, draws, out) => {
    const x = Float64Array.from(start);
    let lp = logDensity(x);
    const width = Float64Array.from({ length: d }, (_, j) => options.width?.[j] ?? 1);
    const moved = new Float64Array(d);
    Array.forEach(Array.range(1, warmup + draws), (t) => {
      Array.forEach(Array.range(0, d - 1), (j) => {
        const before = x[j] ?? 0;
        lp = Kernel.sliceStep(logDensity, x, lp, j, width[j] ?? 1, source);
        moved[j] = (moved[j] ?? 0) + Math.abs((x[j] ?? 0) - before);
        if (t <= warmup) width[j] = Math.max(1e-8, (2 * (moved[j] ?? 0)) / t);
      });
      if (t > warmup) out.set(x, (t - warmup - 1) * d);
    });
    return 1;
  });
};

/**
 * A grouping factor whose levels get normal random intercepts.
 *
 * @category models
 * @since 0.2.0
 */
export interface RandomIntercept {
  readonly name: string;
  /** Each observation's level, from 0. */
  readonly levels: ArrayLike<number>;
  /** How many levels. Default one more than the largest. */
  readonly count?: number;
}

/**
 * Priors and data for `logistic`.
 *
 * @category models
 * @since 0.2.0
 */
export interface LogisticOptions extends Omit<ChainOptions, "parameters"> {
  /** Trials behind each count of successes. Default 1 (binary outcomes). */
  readonly trials?: ArrayLike<number>;
  /** The normal prior's standard deviation for each coefficient (mean 0). Default 2.5. */
  readonly priorSd?: number | ArrayLike<number>;
  /** Random intercepts, each `N(0, σ²)` with `σ ~ Exponential(sigmaRate)`. */
  readonly random?: ReadonlyArray<RandomIntercept>;
  /** The exponential prior's rate on each random intercept's standard deviation. Default 1. */
  readonly sigmaRate?: number;
}

/**
 * Pólya-Gamma Gibbs sampling for a logistic (binomial) regression with
 * normal priors on the coefficients and optional random intercepts (Polson,
 * Scott and Windle, 2013): each sweep draws the Pólya-Gamma latent variables,
 * then every coefficient and intercept jointly from their Gaussian
 * conditional, then each group's standard deviation. No tuning, and no
 * rejections.
 *
 * Parameters are `beta[j]`, `sigma[name]` and `name[level]`.
 *
 * @example
 * ```ts
 * import * as Random from "@thomasfosterau/effect-ext/Random"
 * import * as Linalg from "@thomasfosterau/effect-statistics/Linalg"
 * import * as Mcmc from "@thomasfosterau/effect-statistics/Mcmc"
 *
 * const x = Linalg.fromRows([[1, -1], [1, 0], [1, 1], [1, 2]])
 * Mcmc.logistic(x, [1, 3, 6, 9], {
 *   trials: [10, 10, 10, 10],
 *   stream: (chain) => Random.philox(3, { stream: chain }),
 * }).draws.parameters // ["beta[0]", "beta[1]"]
 * ```
 *
 * @category samplers
 * @since 0.2.0
 */
export const logistic = (
  design: Linalg.Matrix,
  y: ArrayLike<number>,
  options: LogisticOptions,
): Sampled => {
  const { cols: p, rows: n } = design;
  require(y.length === n, `y needs ${n} entries, got ${y.length}`);
  const trials = Int32Array.from({ length: n }, (_, i) => options.trials?.[i] ?? 1);
  const random = options.random ?? [];
  const factors = random.reduce<ReadonlyArray<Kernel.Intercepts>>((acc, r) => {
    require(r.levels.length === n, `${r.name} needs ${n} levels`);
    const index = Int32Array.from(r.levels);
    const levels = r.count ?? Math.max(0, ...index) + 1;
    const last = acc[acc.length - 1];
    return [...acc, { index, levels, start: last === undefined ? p : last.start + last.levels }];
  }, []);
  const model: Kernel.Logistic = {
    x: design.data,
    n,
    p,
    trials,
    kappa: Float64Array.from({ length: n }, (_, i) => (y[i] ?? 0) - (trials[i] ?? 1) / 2),
    factors,
    priorPrecision: Float64Array.from({ length: p }, (_, j) => {
      const sd = Predicate.isNumber(options.priorSd)
        ? options.priorSd
        : (options.priorSd?.[j] ?? 2.5);
      return 1 / (sd * sd);
    }),
    rate: options.sigmaRate ?? 1,
    m: p + factors.reduce((s, f) => s + f.levels, 0),
  };
  const parameters = [
    ...Array.makeBy(p, (j) => `beta[${j}]`),
    ...Array.map(random, (r) => `sigma[${r.name}]`),
    ...random.flatMap((r, k) => Array.makeBy(factors[k]?.levels ?? 0, (l) => `${r.name}[${l}]`)),
  ];
  const width = parameters.length;
  return runChains({ ...options, parameters }, width, (source, warmup, draws, out) => {
    const theta = new Float64Array(model.m);
    const sigma = Float64Array.from(factors, () => 1);
    Array.forEach(Array.range(1, warmup + draws), (t) => {
      Kernel.logisticSweep(model, source, theta, sigma);
      if (t <= warmup) return;
      const row = out.subarray((t - warmup - 1) * width, (t - warmup) * width);
      row.set(theta.subarray(0, p));
      row.set(sigma, p);
      row.set(theta.subarray(p), p + factors.length);
    });
    return 1;
  });
};

/**
 * The log density of a logistic regression's coefficients under independent
 * normal priors, for `metropolis` or `slice`: a reference model, and a
 * template for others.
 *
 * @example
 * ```ts
 * import * as Linalg from "@thomasfosterau/effect-statistics/Linalg"
 * import * as Mcmc from "@thomasfosterau/effect-statistics/Mcmc"
 *
 * const logDensity = Mcmc.logisticLogDensity(Linalg.fromRows([[1, 0], [1, 1]]), [0, 1])
 * logDensity(Float64Array.from([0, 0]))
 * ```
 *
 * @category models
 * @since 0.2.0
 */
export const logisticLogDensity = (
  design: Linalg.Matrix,
  y: ArrayLike<number>,
  options: { readonly trials?: ArrayLike<number>; readonly priorSd?: number } = {},
): ((beta: Float64Array) => number) => {
  const { cols: p, rows: n } = design;
  const sd = options.priorSd ?? 2.5;
  return (beta) => {
    const prior = Array.reduce(
      Array.range(0, p - 1),
      0,
      (s, j) => s - 0.5 * ((beta[j] ?? 0) / sd) ** 2,
    );
    return Array.reduce(Array.range(0, n - 1), prior, (s, i) => {
      const eta = Array.reduce(
        Array.range(0, p - 1),
        0,
        (e, j) => e + (design.data[i * p + j] ?? 0) * (beta[j] ?? 0),
      );
      const trialsI = options.trials?.[i] ?? 1;
      return s + (y[i] ?? 0) * eta - trialsI * Special.log1pExp(eta);
    });
  };
};

/**
 * A log density that also writes its gradient: `Autodiff.objective` builds
 * one from a recorded function. Return `-Infinity` (or `NaN`) outside the
 * support; a Hamiltonian sampler treats the step as divergent.
 *
 * @category models
 * @since 0.3.0
 */
export type GradientLogDensity = (x: Float64Array, gradient: Float64Array) => number;

/**
 * The mass matrix a Hamiltonian sampler adapts during warmup: none (`unit`),
 * each coordinate's variance (`diagonal`), or the full covariance (`dense`),
 * which suits strongly correlated posteriors of moderate dimension.
 *
 * @category models
 * @since 0.3.0
 */
export type Metric = "unit" | "diagonal" | "dense";

/**
 * Tuning shared by the Hamiltonian samplers. The defaults are Stan's.
 *
 * @category models
 * @since 0.3.0
 */
export interface HamiltonianTuning {
  /** Default `"diagonal"`. */
  readonly metric?: Metric;
  /** The average acceptance probability that dual averaging aims for. Default 0.8. */
  readonly targetAcceptance?: number;
  /** The initial step size, before the heuristic and adaptation. Default 1. */
  readonly stepSize?: number;
}

/**
 * Options for `nuts`.
 *
 * @category models
 * @since 0.3.0
 */
export interface NutsOptions extends ChainOptions, HamiltonianTuning {
  /** The deepest tree: at most `2^maxTreeDepth` leapfrog steps per draw. Default 10. */
  readonly maxTreeDepth?: number;
}

/**
 * Options for `hmc`.
 *
 * @category models
 * @since 0.3.0
 */
export interface HmcOptions extends ChainOptions, HamiltonianTuning {
  /** Leapfrog steps per draw. */
  readonly steps: number;
}

/**
 * A Hamiltonian sampler's output: the draws, and for each chain after
 * warmup its average acceptance statistic, divergent transitions, adapted
 * step size, inverse metric and leapfrog steps per draw. Any divergence
 * means the sampler missed part of the posterior: reparameterise, or raise
 * `targetAcceptance`.
 *
 * @category models
 * @since 0.3.0
 */
export interface HamiltonianSampled extends Sampled {
  readonly divergences: ReadonlyArray<number>;
  readonly stepSize: ReadonlyArray<number>;
  /** The adapted inverse metric: `d` variances, or `d²` covariances for a dense metric. */
  readonly inverseMetric: ReadonlyArray<Float64Array>;
  readonly leapfrogs: ReadonlyArray<number>;
}

interface HamiltonianChain {
  readonly acceptance: number;
  readonly divergences: number;
  readonly stepSize: number;
  readonly inverseMetric: Float64Array;
  readonly leapfrogs: number;
}

const runHamiltonian = (
  logDensity: GradientLogDensity,
  start: ArrayLike<number>,
  options: ChainOptions & HamiltonianTuning,
  maxDepth: number,
  transition: (s: Hmc.Sampler, source: Source) => Hmc.Transition,
): HamiltonianSampled => {
  const d = start.length;
  const delta = options.targetAcceptance ?? 0.8;
  require(delta > 0 && delta < 1, "targetAcceptance must be in (0, 1)");
  const run = runChainsWith(options, d, (source, warmup, draws, out): HamiltonianChain => {
    const s = Hmc.sampler(
      logDensity,
      start,
      Hmc.unitMetric(options.metric ?? "diagonal", d),
      maxDepth,
      options.stepSize ?? 1,
    );
    require(Number.isFinite(s.z.lp), "the log density is not finite at the start");
    Hmc.initialiseStepSize(s, source);
    const adaptation = Hmc.adaptation(s, delta, warmup);
    Array.forEach(Array.range(1, warmup), () =>
      Hmc.adapt(adaptation, s, source, transition(s, source).acceptance),
    );
    Hmc.finishAdaptation(adaptation, s);
    const kept = Array.map(Array.range(1, draws), (t) => {
      const step = transition(s, source);
      out.set(s.z.q, (t - 1) * d);
      return step;
    });
    return {
      acceptance: Array.reduce(kept, 0, (sum, k) => sum + k.acceptance) / draws,
      divergences: Array.reduce(kept, 0, (sum, k) => sum + (k.divergent ? 1 : 0)),
      stepSize: s.stepSize,
      inverseMetric: Float64Array.from(s.metric.inverse),
      leapfrogs: Array.reduce(kept, 0, (sum, k) => sum + k.leapfrogs) / draws,
    };
  });
  return {
    draws: run.draws,
    acceptance: Array.map(run.chains, (c) => c.acceptance),
    divergences: Array.map(run.chains, (c) => c.divergences),
    stepSize: Array.map(run.chains, (c) => c.stepSize),
    inverseMetric: Array.map(run.chains, (c) => c.inverseMetric),
    leapfrogs: Array.map(run.chains, (c) => c.leapfrogs),
  };
};

/**
 * The No-U-Turn sampler as Stan runs it: multinomial sampling along a
 * trajectory doubled until it turns back on itself (Hoffman and Gelman, 2014;
 * Betancourt, 2017), with the step size tuned by dual averaging and the
 * metric estimated in Stan's doubling warmup windows. Needs the gradient, and
 * works on unconstrained coordinates: map a positive parameter through `exp`
 * and add its log-Jacobian.
 *
 * @example
 * ```ts
 * import * as Random from "@thomasfosterau/effect-ext/Random"
 * import * as Autodiff from "@thomasfosterau/effect-statistics/Autodiff"
 * import * as Mcmc from "@thomasfosterau/effect-statistics/Mcmc"
 *
 * // The mean and log standard deviation of a normal sample.
 * const ys = [1.2, 0.4, 2.2, 1.9, 0.8]
 * const logDensity = Autodiff.objective((t, [mu, logSigma]) =>
 *   t.sum(ys.map((y) => Autodiff.normalLogDensity(t, t.constant(y), mu, t.exp(logSigma)))),
 * )
 * const run = Mcmc.nuts(logDensity, [0, 0], {
 *   parameters: ["mu", "logSigma"],
 *   stream: (chain) => Random.philox(4, { stream: chain }),
 * })
 * run.divergences // [0, 0, 0, 0]
 * ```
 *
 * @category samplers
 * @since 0.3.0
 */
export const nuts = (
  logDensity: GradientLogDensity,
  start: ArrayLike<number>,
  options: NutsOptions,
): HamiltonianSampled =>
  runHamiltonian(logDensity, start, options, options.maxTreeDepth ?? 10, Hmc.nutsTransition);

/**
 * Hamiltonian Monte Carlo with a fixed number of leapfrog steps per draw
 * (Neal, 2011), and the step size and metric adapted as in `nuts`. NUTS
 * chooses the trajectory length itself; this suits a model whose good length
 * is known, or a comparison.
 *
 * @example
 * ```ts
 * import * as Random from "@thomasfosterau/effect-ext/Random"
 * import * as Mcmc from "@thomasfosterau/effect-statistics/Mcmc"
 *
 * // A standard normal, written by hand.
 * const logDensity: Mcmc.GradientLogDensity = (x, g) => {
 *   g[0] = -(x[0] ?? 0)
 *   return -0.5 * (x[0] ?? 0) ** 2
 * }
 * Mcmc.hmc(logDensity, [1], {
 *   parameters: ["z"],
 *   steps: 8,
 *   stream: (chain) => Random.philox(5, { stream: chain }),
 * }).stepSize
 * ```
 *
 * @category samplers
 * @since 0.3.0
 */
export const hmc = (
  logDensity: GradientLogDensity,
  start: ArrayLike<number>,
  options: HmcOptions,
): HamiltonianSampled => {
  require(Number.isInteger(options.steps) &&
    options.steps >= 1, "steps must be a positive integer");
  return runHamiltonian(logDensity, start, options, 0, (s, source) =>
    Hmc.staticTransition(s, source, options.steps),
  );
};

/**
 * One chain's update of a block of coordinates in `gibbs`: it reads and
 * writes the whole state `x` in place, and returns its acceptance statistic
 * (1 for an exact draw).
 *
 * @category models
 * @since 0.3.0
 */
export type BlockStep = (x: Float64Array, source: Source, iteration: number) => number;

/**
 * How `gibbs` updates a block: `make` builds each chain's `BlockStep` for
 * the block's coordinates, given the warmup length, so a step can adapt
 * during warmup. `nutsUpdate`, `sliceUpdate` and `conditionalUpdate` make
 * the common ones.
 *
 * @category models
 * @since 0.3.0
 */
export interface Update {
  readonly make: (indices: ReadonlyArray<number>, start: Float64Array, warmup: number) => BlockStep;
}

/**
 * A block of parameters, by name, and how to update it.
 *
 * @category models
 * @since 0.3.0
 */
export interface Block {
  readonly parameters: ReadonlyArray<string>;
  readonly update: Update;
}

const gather = (from: Float64Array, indices: ReadonlyArray<number>, to: Float64Array): void =>
  Array.forEach(indices, (j, k) => {
    to[k] = from[j] ?? Number.NaN;
  });

const scatter = (from: Float64Array, indices: ReadonlyArray<number>, to: Float64Array): void =>
  Array.forEach(indices, (j, k) => {
    to[j] = from[k] ?? Number.NaN;
  });

/**
 * Updates a block by one NUTS transition on its conditional, from the joint
 * log density and its full gradient; the block keeps its own step size and
 * metric, adapted during warmup.
 *
 * @example
 * ```ts
 * import * as Autodiff from "@thomasfosterau/effect-statistics/Autodiff"
 * import * as Mcmc from "@thomasfosterau/effect-statistics/Mcmc"
 *
 * const joint = Autodiff.objective((t, [a, b]) =>
 *   t.add(Autodiff.normalLogDensity(t, a, t.constant(0), t.constant(1)), Autodiff.normalLogDensity(t, b, a, t.constant(1))),
 * )
 * const block: Mcmc.Block = { parameters: ["a"], update: Mcmc.nutsUpdate(joint) }
 * ```
 *
 * @category updates
 * @since 0.3.0
 */
export const nutsUpdate = (
  logDensity: GradientLogDensity,
  tuning: HamiltonianTuning & { readonly maxTreeDepth?: number } = {},
): Update => ({
  make: (indices, start, warmup) => {
    const full = new Float64Array(start.length);
    let state: Float64Array = Float64Array.from(start);
    const target: Hmc.Target = (q, g) => {
      scatter(q, indices, state);
      const lp = logDensity(state, full);
      gather(full, indices, g);
      return lp;
    };
    const q = new Float64Array(indices.length);
    gather(start, indices, q);
    const s = Hmc.sampler(
      target,
      q,
      Hmc.unitMetric(tuning.metric ?? "diagonal", indices.length),
      tuning.maxTreeDepth ?? 10,
      tuning.stepSize ?? 1,
    );
    const adaptation = Hmc.adaptation(s, tuning.targetAcceptance ?? 0.8, warmup);
    return (x, source, iteration) => {
      state = x;
      gather(x, indices, s.z.q);
      Hmc.refresh(s);
      if (iteration === 1) Hmc.initialiseStepSize(s, source);
      const { acceptance } = Hmc.nutsTransition(s, source);
      if (iteration <= warmup) Hmc.adapt(adaptation, s, source, acceptance);
      if (iteration === warmup) Hmc.finishAdaptation(adaptation, s);
      scatter(s.z.q, indices, x);
      return acceptance;
    };
  },
});

/**
 * Updates a block by slice sampling each of its coordinates in turn, as
 * `slice` does, from the joint log density.
 *
 * @example
 * ```ts
 * import * as Mcmc from "@thomasfosterau/effect-statistics/Mcmc"
 *
 * const block: Mcmc.Block = {
 *   parameters: ["logTau"],
 *   update: Mcmc.sliceUpdate((x) => -0.5 * (x[0] ?? 0) ** 2),
 * }
 * ```
 *
 * @category updates
 * @since 0.3.0
 */
export const sliceUpdate = (
  logDensity: (x: Float64Array) => number,
  options: { readonly width?: number } = {},
): Update => ({
  make: (indices, _start, warmup) => {
    const width = Float64Array.from(indices, () => options.width ?? 1);
    const moved = new Float64Array(indices.length);
    return (x, source, iteration) => {
      let lp = logDensity(x);
      Array.forEach(indices, (j, k) => {
        const before = x[j] ?? 0;
        lp = Kernel.sliceStep(logDensity, x, lp, j, width[k] ?? 1, source);
        moved[k] = (moved[k] ?? 0) + Math.abs((x[j] ?? 0) - before);
        if (iteration <= warmup) width[k] = Math.max(1e-8, (2 * (moved[k] ?? 0)) / iteration);
      });
      return 1;
    };
  },
});

/**
 * Updates a block by an exact draw from its full conditional, such as a
 * conjugate normal or gamma: `draw` writes the block's new values into `x`.
 *
 * @example
 * ```ts
 * import * as Mcmc from "@thomasfosterau/effect-statistics/Mcmc"
 * import * as Distribution from "@thomasfosterau/effect-statistics/Distribution"
 *
 * // mu | rest ~ N(x[1], 1): a toy conditional.
 * const block: Mcmc.Block = {
 *   parameters: ["mu"],
 *   update: Mcmc.conditionalUpdate((x, source) => {
 *     x[0] = Distribution.normal(x[1] ?? 0, 1).sample(source)
 *   }),
 * }
 * ```
 *
 * @category updates
 * @since 0.3.0
 */
export const conditionalUpdate = (draw: (x: Float64Array, source: Source) => void): Update => ({
  make: () => (x, source) => {
    draw(x, source);
    return 1;
  },
});

/**
 * Blocked (Metropolis-within-)Gibbs sampling: each iteration updates every
 * block in turn, each by its own method given the rest, as Turing's `Gibbs`
 * composes samplers. Mix NUTS for continuous blocks with exact conditionals
 * and slice sampling where gradients are awkward. A chain's acceptance is
 * the average over blocks and kept iterations.
 *
 * @example
 * ```ts
 * import * as Random from "@thomasfosterau/effect-ext/Random"
 * import * as Mcmc from "@thomasfosterau/effect-statistics/Mcmc"
 *
 * const logDensity = (x: Float64Array) => -0.5 * ((x[0] ?? 0) ** 2 + ((x[1] ?? 0) - (x[0] ?? 0)) ** 2)
 * Mcmc.gibbs(
 *   [
 *     { parameters: ["a"], update: Mcmc.sliceUpdate(logDensity) },
 *     { parameters: ["b"], update: Mcmc.sliceUpdate(logDensity) },
 *   ],
 *   [0, 0],
 *   { parameters: ["a", "b"], stream: (chain) => Random.philox(6, { stream: chain }) },
 * )
 * ```
 *
 * @category samplers
 * @since 0.3.0
 */
export const gibbs = (
  blocks: ReadonlyArray<Block>,
  start: ArrayLike<number>,
  options: ChainOptions,
): Sampled => {
  const d = start.length;
  const indices = Array.map(blocks, (b) =>
    Array.map(b.parameters, (name) => {
      const j = options.parameters.indexOf(name);
      require(j >= 0, `no parameter named ${name}`);
      return j;
    }),
  );
  return runChains(options, d, (source, warmup, draws, out) => {
    const x = Float64Array.from(start);
    const steps = Array.map(blocks, (b, k) =>
      b.update.make(indices[k] ?? [], Float64Array.from(x), warmup),
    );
    let accepted = 0;
    Array.forEach(Array.range(1, warmup + draws), (t) => {
      const acceptance = Array.reduce(steps, 0, (s, step) => s + step(x, source, t)) / steps.length;
      if (t <= warmup) return;
      accepted += acceptance;
      out.set(x, (t - warmup - 1) * d);
    });
    return draws > 0 ? accepted / draws : Number.NaN;
  });
};
