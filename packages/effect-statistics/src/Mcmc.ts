/**
 * Markov chain Monte Carlo: adaptive random-walk Metropolis and slice
 * sampling for any log density, and Pólya-Gamma Gibbs sampling for logistic
 * models with random intercepts. Every sampler runs several chains, each on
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
import * as Arr from "effect/Array";
import * as Option from "effect/Option";
import * as P from "effect/Predicate";
import type { Source } from "./Distribution.ts";
import * as Draws from "./Draws.ts";
import * as LinalgKernel from "./internal/linalg.ts";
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

interface Chain {
  readonly rows: Float64Array;
  readonly acceptance: number;
}

const runChains = (
  options: ChainOptions,
  dimension: number,
  chain: (source: Source, warmup: number, draws: number, out: Float64Array) => number,
): Sampled => {
  require(options.parameters.length === dimension, `needs ${dimension} parameter names`);
  const chains = options.chains ?? 4;
  const warmup = options.warmup ?? 1000;
  const draws = options.draws ?? 1000;
  const results: ReadonlyArray<Chain> = Arr.makeBy(chains, (c) => {
    const rows = new Float64Array(draws * dimension);
    const acceptance = chain(options.stream(c), warmup, draws, rows);
    return { rows, acceptance };
  });
  const data = new Float64Array(chains * draws * dimension);
  Arr.forEach(results, (r, c) => data.set(r.rows, c * draws * dimension));
  return {
    draws: Draws.make(chains, draws, options.parameters, data),
    acceptance: Arr.map(results, (r) => r.acceptance),
  };
};

/** The sample covariance of `rows` (each `d` wide), plus a small ridge. */
const covarianceOf = (rows: ReadonlyArray<Float64Array>, d: number): Float64Array => {
  const n = rows.length;
  const mean = new Float64Array(d);
  Arr.forEach(rows, (r) =>
    Arr.forEach(Arr.range(0, d - 1), (j) => {
      mean[j] = (mean[j] ?? 0) + (r[j] ?? 0) / n;
    }),
  );
  return Float64Array.from({ length: d * d }, (_, at) => {
    const i = Math.floor(at / d);
    const j = at % d;
    const c = Arr.reduce(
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
    Arr.forEach(Arr.range(1, warmup + draws), (t) => {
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
    Arr.forEach(Arr.range(1, warmup + draws), (t) => {
      Arr.forEach(Arr.range(0, d - 1), (j) => {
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
      const sd = P.isNumber(options.priorSd) ? options.priorSd : (options.priorSd?.[j] ?? 2.5);
      return 1 / (sd * sd);
    }),
    rate: options.sigmaRate ?? 1,
    m: p + factors.reduce((s, f) => s + f.levels, 0),
  };
  const parameters = [
    ...Arr.makeBy(p, (j) => `beta[${j}]`),
    ...Arr.map(random, (r) => `sigma[${r.name}]`),
    ...random.flatMap((r, k) => Arr.makeBy(factors[k]?.levels ?? 0, (l) => `${r.name}[${l}]`)),
  ];
  const width = parameters.length;
  return runChains({ ...options, parameters }, width, (source, warmup, draws, out) => {
    const theta = new Float64Array(model.m);
    const sigma = Float64Array.from(factors, () => 1);
    Arr.forEach(Arr.range(1, warmup + draws), (t) => {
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
    const prior = Arr.reduce(
      Arr.range(0, p - 1),
      0,
      (s, j) => s - 0.5 * ((beta[j] ?? 0) / sd) ** 2,
    );
    return Arr.reduce(Arr.range(0, n - 1), prior, (s, i) => {
      const eta = Arr.reduce(
        Arr.range(0, p - 1),
        0,
        (e, j) => e + (design.data[i * p + j] ?? 0) * (beta[j] ?? 0),
      );
      const trialsI = options.trials?.[i] ?? 1;
      return s + (y[i] ?? 0) * eta - trialsI * Special.log1pExp(eta);
    });
  };
};
