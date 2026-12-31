/**
 * Non-linear least squares by Levenberg–Marquardt, as R's `nls` and
 * SciPy's `curve_fit`: estimates, standard errors from the Jacobian at the
 * solution, and the residual standard error.
 *
 * @example
 * ```ts
 * import * as Nls from "@thomasfosterau/effect-statistics/Nls"
 *
 * // Michaelis–Menten: rate = Vm·c / (K + c).
 * const conc = [0.02, 0.06, 0.11, 0.22, 0.56, 1.1]
 * const rate = [76, 97, 123, 159, 191, 207]
 * Nls.fit({
 *   model: ([vm = 0, k = 0], i) => (vm * (conc[i] ?? 0)) / (k + (conc[i] ?? 0)),
 *   y: rate,
 *   start: [200, 0.1],
 * })
 * ```
 *
 * @since 0.3.0
 */
import * as Array from "effect/Array";
import * as Result from "effect/Result";
import * as Linalg from "./Linalg.ts";
import { NotConvergedError } from "./Optimise.ts";

/**
 * A non-linear model to fit.
 *
 * @category models
 * @since 0.3.0
 */
export interface Problem {
  /** The model's prediction for observation `i` at `parameters`. */
  readonly model: (parameters: Float64Array, i: number) => number;
  readonly y: ArrayLike<number>;
  readonly start: ArrayLike<number>;
  /** ∂model(θ, i)/∂θⱼ written into `out`; central differences when absent. */
  readonly gradient?: (parameters: Float64Array, i: number, out: Float64Array) => void;
  /** Stop when the relative fall in the residual sum of squares is below this. Default 1e-12. */
  readonly tolerance?: number;
  /** Default 200. */
  readonly maxIterations?: number;
}

/**
 * A non-linear least-squares fit.
 *
 * @category models
 * @since 0.3.0
 */
export interface NlsFit {
  readonly coefficients: Float64Array;
  readonly standardErrors: Float64Array;
  readonly covariance: Linalg.Matrix;
  readonly residualSumOfSquares: number;
  /** The residual standard error √(RSS / df). */
  readonly sigma: number;
  readonly residualDf: number;
  readonly fitted: Float64Array;
  readonly iterations: number;
}

const numericGradient =
  (model: Problem["model"]) =>
  (theta: Float64Array, row: number, out: Float64Array): void =>
    Array.forEach(
      Array.makeBy(theta.length, (innerIndex) => innerIndex),
      (column) => {
        const product = 1e-6 * Math.max(Math.abs(theta[column] ?? 0), 1e-3);
        const up = Float64Array.from(theta);
        const down = Float64Array.from(theta);
        up[column] = (up[column] ?? 0) + product;
        down[column] = (down[column] ?? 0) - product;
        out[column] = (model(up, row) - model(down, row)) / (2 * product);
      },
    );

const jacobian = (problem: Problem, theta: Float64Array): Linalg.Matrix => {
  const count = problem.y.length;
  const length = theta.length;
  const gradient = problem.gradient ?? numericGradient(problem.model);
  const data = new Float64Array(count * length);
  Array.forEach(
    Array.makeBy(count, (row) => row),
    (row) => gradient(theta, row, data.subarray(row * length, (row + 1) * length)),
  );
  return Linalg.make(count, length, data);
};

const residuals = (problem: Problem, theta: Float64Array): Float64Array =>
  Float64Array.from(problem.y, (index, row) => index - problem.model(theta, row));

const sumOfSquares = (values: Float64Array): number =>
  Array.reduce(globalThis.Array.from(values), 0, (total, value) => total + value * value);

/** Solves (JᵀJ + λ·diag(JᵀJ))·δ = Jᵀr. */
const marquardtStep = (
  jtj: Linalg.Matrix,
  jtr: Float64Array,
  lambda: number,
): Result.Result<Float64Array, Linalg.SingularMatrixError> => {
  const cols = jtj.cols;
  const damped = Float64Array.from(jtj.data, (index, count) =>
    count % (cols + 1) === 0 ? index * (1 + lambda) : index,
  );
  return Linalg.solve(Linalg.make(cols, cols, damped), jtr);
};

interface Iterate {
  readonly theta: Float64Array;
  readonly rss: number;
  readonly lambda: number;
  readonly iteration: number;
}

/**
 * Fits by Levenberg–Marquardt from `start`: each step solves the damped
 * normal equations, shrinking the damping after a step that lowers the
 * residual sum of squares and growing it otherwise. Fails with a
 * `NotConvergedError` after `maxIterations`, or a `SingularMatrixError` when
 * the parameters are not identified at the solution.
 *
 * @example
 * ```ts
 * import * as Nls from "@thomasfosterau/effect-statistics/Nls"
 *
 * const t = [0, 1, 2, 3, 4, 5]
 * const y = [3.5, 2.5, 1.85, 1.4, 1.1, 0.9]
 * Nls.fit({
 *   model: ([a = 0, b = 0, c = 0], i) => a * Math.exp(-b * (t[i] ?? 0)) + c,
 *   y,
 *   start: [2, 0.2, 0],
 * })
 * ```
 *
 * @category fitting
 * @since 0.3.0
 */
export const fit = (
  problem: Problem,
): Result.Result<NlsFit, NotConvergedError | Linalg.SingularMatrixError> => {
  const tolerance = problem.tolerance ?? 1e-12;
  const maxIterations = problem.maxIterations ?? 200;
  const loop = (
    state: Iterate,
  ): Result.Result<Iterate, NotConvergedError | Linalg.SingularMatrixError> => {
    if (state.iteration >= maxIterations) {
      return Result.fail(
        new NotConvergedError({
          method: "Nls.fit",
          reason: "maxIterations",
          iterations: state.iteration,
          value: state.rss,
        }),
      );
    }
    const matrix = jacobian(problem, state.theta);
    const jt = Linalg.transpose(matrix);
    const jtj = Linalg.multiply(jt, matrix);
    const jtr = Linalg.multiplyVector(jt, residuals(problem, state.theta));
    const attempt = (
      lambda: number,
      tries: number,
    ): Result.Result<Iterate, NotConvergedError | Linalg.SingularMatrixError> =>
      Result.flatMap(
        marquardtStep(jtj, jtr, lambda),
        (delta): Result.Result<Iterate, NotConvergedError | Linalg.SingularMatrixError> => {
          const theta = Float64Array.from(
            state.theta,
            (index, count) => index + (delta[count] ?? 0),
          );
          const rss = sumOfSquares(residuals(problem, theta));
          if (rss <= state.rss) {
            const next = { theta, rss, lambda: lambda / 10, iteration: state.iteration + 1 };
            return state.rss - rss <= tolerance * (state.rss + 1e-300)
              ? Result.succeed(next)
              : loop(next);
          }
          // No damping lowers the sum: the current point is the minimum to rounding.
          return tries >= 30 ? Result.succeed(state) : attempt(lambda * 10, tries + 1);
        },
      );
    return attempt(state.lambda, 0);
  };
  const theta0 = Float64Array.from(problem.start);
  return Result.flatMap(
    loop({
      theta: theta0,
      rss: sumOfSquares(residuals(problem, theta0)),
      lambda: 1e-3,
      iteration: 0,
    }),
    (state) => {
      const count = problem.y.length;
      const length = state.theta.length;
      const matrix = jacobian(problem, state.theta);
      return Result.map(
        Linalg.inverse(Linalg.multiply(Linalg.transpose(matrix), matrix)),
        (unscaled): NlsFit => {
          const residualDf = count - length;
          const sigma = Math.sqrt(state.rss / residualDf);
          const covariance = Linalg.make(
            length,
            length,
            Float64Array.from(unscaled.data, (index) => index * sigma * sigma),
          );
          return {
            coefficients: state.theta,
            standardErrors: Float64Array.from({ length }, (_, index) =>
              Math.sqrt(Linalg.get(covariance, index, index)),
            ),
            covariance,
            residualSumOfSquares: state.rss,
            sigma,
            residualDf,
            fitted: Float64Array.from({ length: count }, (_, row) =>
              problem.model(state.theta, row),
            ),
            iterations: state.iteration,
          };
        },
      );
    },
  );
};
