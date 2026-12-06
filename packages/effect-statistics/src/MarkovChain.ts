/**
 * Finite discrete-time Markov chains: stationary distributions, n-step
 * transitions, mean first passage times, absorbing-chain analysis,
 * estimation from an observed sequence, and simulation.
 *
 * @example
 * ```ts
 * import { Result } from "effect"
 * import * as Linalg from "@thomasfosterau/effect-statistics/Linalg"
 * import * as MarkovChain from "@thomasfosterau/effect-statistics/MarkovChain"
 *
 * // Voters moving between three parties from one election to the next.
 * const flows = Linalg.fromRows([[0.7, 0.2, 0.1], [0.3, 0.5, 0.2], [0.2, 0.3, 0.5]])
 * Result.getOrThrow(MarkovChain.stationary(flows)) // the long-run shares
 * ```
 *
 * @since 0.3.0
 */
import * as Result from "effect/Result";
import type * as Distribution from "./Distribution.ts";
import * as Linalg from "./Linalg.ts";

const check = (p: Linalg.Matrix, operation: string) => {
  const n = p.rows;
  const stochastic =
    p.cols === n &&
    Array.from({ length: n }, (_, i) => {
      const row = p.data.subarray(i * n, (i + 1) * n);
      return row.every((v) => v >= 0) && Math.abs(row.reduce((s, v) => s + v, 0) - 1) < 1e-9;
    }).every(Boolean);
  if (!stochastic)
    throw new RangeError(
      `MarkovChain.${operation}: needs a square matrix of non-negative rows summing to 1`,
    );
  return n;
};

/**
 * The stationary distribution `π = π·P`, `Σπ = 1`, of an irreducible
 * chain. Fails when it is not unique (the chain is reducible).
 *
 * @category analysis
 * @since 0.3.0
 */
export const stationary = (
  p: Linalg.Matrix,
): Result.Result<Float64Array, Linalg.SingularMatrixError> => {
  const n = check(p, "stationary");
  // (Pᵀ − I)·π = 0 with the last equation replaced by Σπ = 1.
  const a = Float64Array.from({ length: n * n }, (_, e) => {
    const i = Math.floor(e / n);
    const j = e % n;
    return i === n - 1 ? 1 : Linalg.get(p, j, i) - (i === j ? 1 : 0);
  });
  return Linalg.solve(
    Linalg.make(n, n, a),
    Array.from({ length: n }, (_, i) => (i === n - 1 ? 1 : 0)),
  );
};

/**
 * The `steps`-step transition matrix `Pⁿ`, by repeated squaring.
 *
 * @category analysis
 * @since 0.3.0
 */
export const power = (p: Linalg.Matrix, steps: number): Linalg.Matrix => {
  const n = check(p, "power");
  if (!(Number.isInteger(steps) && steps >= 0))
    throw new RangeError("MarkovChain.power: steps must be a non-negative integer");
  const go = (base: Linalg.Matrix, k: number, acc: Linalg.Matrix): Linalg.Matrix =>
    k === 0
      ? acc
      : go(
          Linalg.multiply(base, base),
          Math.floor(k / 2),
          k % 2 === 1 ? Linalg.multiply(acc, base) : acc,
        );
  return go(p, steps, Linalg.identity(n));
};

/**
 * Mean first passage times: entry `(i, j)` is the expected number of steps
 * from `i` to first reach `j`, and the diagonal holds the mean recurrence
 * times `1 / πⱼ`.
 *
 * @category analysis
 * @since 0.3.0
 */
export const meanFirstPassage = (
  p: Linalg.Matrix,
): Result.Result<Linalg.Matrix, Linalg.SingularMatrixError> => {
  const n = check(p, "meanFirstPassage");
  return Result.flatMap(stationary(p), (pi) => {
    const columns = Array.from({ length: n }, (_, j) => {
      const others = Array.from({ length: n - 1 }, (_, k) => (k < j ? k : k + 1));
      const q = Linalg.make(
        n - 1,
        n - 1,
        Float64Array.from({ length: (n - 1) ** 2 }, (_, e) => {
          const a = Math.floor(e / (n - 1));
          const b = e % (n - 1);
          return (a === b ? 1 : 0) - Linalg.get(p, others[a] ?? 0, others[b] ?? 0);
        }),
      );
      return Result.map(Linalg.solve(q, new Float64Array(n - 1).fill(1)), (t) => ({
        j,
        others,
        t,
      }));
    });
    return Result.map(Result.all(columns), (solved) => {
      const m = new Float64Array(n * n);
      solved.forEach(({ j, others, t }) => {
        m[j * n + j] = 1 / (pi[j] ?? Number.NaN);
        others.forEach((i, k) => {
          m[i * n + j] = t[k] ?? Number.NaN;
        });
      });
      return Linalg.make(n, n, m);
    });
  });
};

/**
 * An absorbing chain's canonical analysis.
 *
 * @category models
 * @since 0.3.0
 */
export interface Absorbing {
  /** The transient states, in order. */
  readonly transient: ReadonlyArray<number>;
  /** The absorbing states (`Pᵢᵢ = 1`), in order. */
  readonly absorbing: ReadonlyArray<number>;
  /** `N = (I − Q)⁻¹`: expected visits to each transient state from each transient state. */
  readonly fundamental: Linalg.Matrix;
  /** `N·R`: the probability of ending in each absorbing state, from each transient state. */
  readonly absorption: Linalg.Matrix;
  /** `N·1`: expected steps before absorption, from each transient state. */
  readonly steps: Float64Array;
}

/**
 * Splits a chain into transient and absorbing states and solves for
 * absorption probabilities and times. Fails when some transient state
 * cannot reach an absorbing one.
 *
 * @example
 * ```ts
 * import { Result } from "effect"
 * import * as Linalg from "@thomasfosterau/effect-statistics/Linalg"
 * import * as MarkovChain from "@thomasfosterau/effect-statistics/MarkovChain"
 *
 * // A walk on 0…3 that stops at either end.
 * const walk = Linalg.fromRows([[1, 0, 0, 0], [0.5, 0, 0.5, 0], [0, 0.5, 0, 0.5], [0, 0, 0, 1]])
 * Result.map(MarkovChain.absorbing(walk), (a) => a.steps) // [2, 2]
 * ```
 *
 * @category analysis
 * @since 0.3.0
 */
export const absorbing = (
  p: Linalg.Matrix,
): Result.Result<Absorbing, Linalg.SingularMatrixError> => {
  const n = check(p, "absorbing");
  const states = Array.from({ length: n }, (_, i) => i);
  const sink = states.filter((i) => Linalg.get(p, i, i) === 1);
  const transient = states.filter((i) => Linalg.get(p, i, i) !== 1);
  const t = transient.length;
  const pick = (rows: ReadonlyArray<number>, cols: ReadonlyArray<number>) =>
    Float64Array.from({ length: rows.length * cols.length }, (_, e) =>
      Linalg.get(p, rows[Math.floor(e / cols.length)] ?? 0, cols[e % cols.length] ?? 0),
    );
  const q = pick(transient, transient);
  const iMinusQ = Linalg.make(
    t,
    t,
    q.map((v, e) => (Math.floor(e / t) === e % t ? 1 : 0) - v),
  );
  return Result.map(Linalg.inverse(iMinusQ), (fundamental) => ({
    transient,
    absorbing: sink,
    fundamental,
    absorption: Linalg.multiply(fundamental, Linalg.make(t, sink.length, pick(transient, sink))),
    steps: Linalg.multiplyVector(fundamental, new Float64Array(t).fill(1)),
  }));
};

/**
 * The maximum-likelihood transition matrix from a sequence of states
 * `0 … states − 1`: each row's transition counts over its total. A state
 * never left has a row of zeros.
 *
 * @example
 * ```ts
 * import * as Linalg from "@thomasfosterau/effect-statistics/Linalg"
 * import * as MarkovChain from "@thomasfosterau/effect-statistics/MarkovChain"
 *
 * Linalg.toRows(MarkovChain.estimate([0, 1, 1, 0, 1], 2)) // [[0, 1], [0.5, 0.5]]
 * ```
 *
 * @category fitting
 * @since 0.3.0
 */
export const estimate = (sequence: ArrayLike<number>, states: number): Linalg.Matrix => {
  const counts = new Float64Array(states * states);
  const valid = (x: number) => Number.isInteger(x) && x >= 0 && x < states;
  if (!Array.from(sequence).every(valid))
    throw new RangeError(`MarkovChain.estimate: states must be integers in [0, ${states})`);
  Array.from({ length: Math.max(0, sequence.length - 1) }, (_, t) => {
    const from = sequence[t] ?? 0;
    const to = sequence[t + 1] ?? 0;
    counts[from * states + to] = (counts[from * states + to] ?? 0) + 1;
  });
  const totals = Array.from({ length: states }, (_, i) =>
    counts.subarray(i * states, (i + 1) * states).reduce((s, v) => s + v, 0),
  );
  return Linalg.make(
    states,
    states,
    counts.map((c, e) => {
      const total = totals[Math.floor(e / states)] ?? 0;
      return total > 0 ? c / total : 0;
    }),
  );
};

/**
 * A path of `steps` transitions from `start`, drawn from `source`: the
 * returned states include `start`, so there are `steps + 1`.
 *
 * @example
 * ```ts
 * import * as Linalg from "@thomasfosterau/effect-statistics/Linalg"
 * import * as MarkovChain from "@thomasfosterau/effect-statistics/MarkovChain"
 *
 * let seed = 1
 * const source = { nextDouble: () => ((seed = (seed * 16807) % 2147483647) / 2147483647) }
 * MarkovChain.simulate(Linalg.fromRows([[0.9, 0.1], [0.5, 0.5]]), 0, 10, source)
 * ```
 *
 * @category sampling
 * @since 0.3.0
 */
export const simulate = (
  p: Linalg.Matrix,
  start: number,
  steps: number,
  source: Distribution.Source,
): Int32Array => {
  const n = check(p, "simulate");
  const path = new Int32Array(steps + 1);
  path[0] = start;
  Array.from({ length: steps }, (_, t) => {
    const row = p.data.subarray((path[t] ?? 0) * n, ((path[t] ?? 0) + 1) * n);
    const u = source.nextDouble();
    const pick = row.reduce(
      (acc, v, j) =>
        acc.chosen >= 0
          ? acc
          : acc.total + v > u
            ? { total: acc.total + v, chosen: j }
            : { total: acc.total + v, chosen: -1 },
      { total: 0, chosen: -1 },
    ).chosen;
    path[t + 1] = pick >= 0 ? pick : n - 1;
  });
  return path;
};
