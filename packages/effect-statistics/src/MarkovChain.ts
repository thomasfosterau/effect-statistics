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

const check = (matrix: Linalg.Matrix, operation: string) => {
  const rows = matrix.rows;
  const stochastic =
    matrix.cols === rows &&
    Array.from({ length: rows }, (_, index) => {
      const row = matrix.data.subarray(index * rows, (index + 1) * rows);
      return (
        row.every((value) => value >= 0) &&
        Math.abs(row.reduce((total, value) => total + value, 0) - 1) < 1e-9
      );
    }).every(Boolean);
  if (!stochastic)
    throw new RangeError(
      `MarkovChain.${operation}: needs a square matrix of non-negative rows summing to 1`,
    );
  return rows;
};

/**
 * The stationary distribution `π = π·P`, `Σπ = 1`, of an irreducible
 * chain. Fails when it is not unique (the chain is reducible).
 *
 * @category analysis
 * @since 0.3.0
 */
export const stationary = (
  matrix: Linalg.Matrix,
): Result.Result<Float64Array, Linalg.SingularMatrixError> => {
  const count = check(matrix, "stationary");
  // (Pᵀ − I)·π = 0 with the last equation replaced by Σπ = 1.
  const values = Float64Array.from({ length: count * count }, (_, index) => {
    const whole = Math.floor(index / count);
    const remainder = index % count;
    return whole === count - 1
      ? 1
      : Linalg.get(matrix, remainder, whole) - (whole === remainder ? 1 : 0);
  });
  return Linalg.solve(
    Linalg.make(count, count, values),
    Array.from({ length: count }, (_, row) => (row === count - 1 ? 1 : 0)),
  );
};

/**
 * The `steps`-step transition matrix `Pⁿ`, by repeated squaring.
 *
 * @category analysis
 * @since 0.3.0
 */
export const power = (matrix: Linalg.Matrix, steps: number): Linalg.Matrix => {
  const count = check(matrix, "power");
  if (!(Number.isInteger(steps) && steps >= 0))
    throw new RangeError("MarkovChain.power: steps must be a non-negative integer");
  const go = (base: Linalg.Matrix, position: number, acc: Linalg.Matrix): Linalg.Matrix =>
    position === 0
      ? acc
      : go(
          Linalg.multiply(base, base),
          Math.floor(position / 2),
          position % 2 === 1 ? Linalg.multiply(acc, base) : acc,
        );
  return go(matrix, steps, Linalg.identity(count));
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
  matrix: Linalg.Matrix,
): Result.Result<Linalg.Matrix, Linalg.SingularMatrixError> => {
  const count = check(matrix, "meanFirstPassage");
  return Result.flatMap(stationary(matrix), (pi) => {
    const columns = Array.from({ length: count }, (_, innerIndex) => {
      const others = Array.from({ length: count - 1 }, (_, index) =>
        index < innerIndex ? index : index + 1,
      );
      const linalg = Linalg.make(
        count - 1,
        count - 1,
        Float64Array.from({ length: (count - 1) ** 2 }, (_, index) => {
          const whole = Math.floor(index / (count - 1));
          const remainder = index % (count - 1);
          return (
            (whole === remainder ? 1 : 0) -
            Linalg.get(matrix, others[whole] ?? 0, others[remainder] ?? 0)
          );
        }),
      );
      return Result.map(Linalg.solve(linalg, new Float64Array(count - 1).fill(1)), (target) => ({
        j: innerIndex,
        others,
        t: target,
      }));
    });
    return Result.map(Result.all(columns), (solved) => {
      const values = new Float64Array(count * count);
      solved.forEach(({ j: column, others, t: target }) => {
        values[column * count + column] = 1 / (pi[column] ?? Number.NaN);
        others.forEach((other, index) => {
          values[other * count + column] = target[index] ?? Number.NaN;
        });
      });
      return Linalg.make(count, count, values);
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
  matrix: Linalg.Matrix,
): Result.Result<Absorbing, Linalg.SingularMatrixError> => {
  const count = check(matrix, "absorbing");
  const states = Array.from({ length: count }, (_, row) => row);
  const sink = states.filter((state) => Linalg.get(matrix, state, state) === 1);
  const transient = states.filter((state) => Linalg.get(matrix, state, state) !== 1);
  const length = transient.length;
  const pick = (rows: ReadonlyArray<number>, cols: ReadonlyArray<number>) =>
    Float64Array.from({ length: rows.length * cols.length }, (_, index) =>
      Linalg.get(
        matrix,
        rows[Math.floor(index / cols.length)] ?? 0,
        cols[index % cols.length] ?? 0,
      ),
    );
  const pickResult = pick(transient, transient);
  const iMinusQ = Linalg.make(
    length,
    length,
    pickResult.map(
      (value, index) => (Math.floor(index / length) === index % length ? 1 : 0) - value,
    ),
  );
  return Result.map(Linalg.inverse(iMinusQ), (fundamental) => ({
    transient,
    absorbing: sink,
    fundamental,
    absorption: Linalg.multiply(
      fundamental,
      Linalg.make(length, sink.length, pick(transient, sink)),
    ),
    steps: Linalg.multiplyVector(fundamental, new Float64Array(length).fill(1)),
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
  const valid = (value: number) => Number.isInteger(value) && value >= 0 && value < states;
  if (!Array.from(sequence).every(valid))
    throw new RangeError(`MarkovChain.estimate: states must be integers in [0, ${states})`);
  Array.from({ length: Math.max(0, sequence.length - 1) }, (_, index) => {
    const from = sequence[index] ?? 0;
    const to = sequence[index + 1] ?? 0;
    counts[from * states + to] = (counts[from * states + to] ?? 0) + 1;
  });
  const totals = Array.from({ length: states }, (_, row) =>
    counts.subarray(row * states, (row + 1) * states).reduce((total, value) => total + value, 0),
  );
  return Linalg.make(
    states,
    states,
    counts.map((count, index) => {
      const total = totals[Math.floor(index / states)] ?? 0;
      return total > 0 ? count / total : 0;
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
  matrix: Linalg.Matrix,
  start: number,
  steps: number,
  source: Distribution.Source,
): Int32Array => {
  const count = check(matrix, "simulate");
  const path = new Int32Array(steps + 1);
  path[0] = start;
  Array.from({ length: steps }, (_, index) => {
    const row = matrix.data.subarray((path[index] ?? 0) * count, ((path[index] ?? 0) + 1) * count);
    const drawn = source.nextDouble();
    const pick = row.reduce(
      (acc, value, column) =>
        acc.chosen >= 0
          ? acc
          : acc.total + value > drawn
            ? { total: acc.total + value, chosen: column }
            : { total: acc.total + value, chosen: -1 },
      { total: 0, chosen: -1 },
    ).chosen;
    path[index + 1] = pick >= 0 ? pick : count - 1;
  });
  return path;
};
