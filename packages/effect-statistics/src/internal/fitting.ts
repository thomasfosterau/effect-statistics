/**
 * Likelihood searches with central-difference gradients. Their noise can
 * stall the line search within rounding of the optimum (R's L-BFGS-B reports
 * the same as "abnormal termination"), so a stalled search counts as done.
 *
 * @internal
 */

import * as Result from "effect/Result";
import { type GradientOptions, NotConvergedError } from "../Optimise.ts";
import * as Kernel from "./optimise.ts";

export const minimise = (
  transform: (x: Float64Array) => number,
  start: Float64Array,
  options: GradientOptions,
): Result.Result<Float64Array, NotConvergedError> => {
  const gradient = new Float64Array(start.length);
  const outcome = Kernel.lbfgs(
    (design, values) => {
      values.set(Kernel.centralDifference(transform, design, 6.0554544523933395e-6, gradient));
      return transform(design);
    },
    start,
    {
      gradientTolerance: options.gradientTolerance ?? 1e-7,
      valueTolerance: options.valueTolerance ?? 1e-14,
      maxIterations: options.maxIterations ?? 2000,
    },
    10,
  );
  return outcome.stop === "converged" || outcome.stop === "lineSearch"
    ? Result.succeed(outcome.x)
    : Result.fail(
        new NotConvergedError({
          method: "lbfgs",
          reason: outcome.stop,
          iterations: outcome.iterations,
          value: outcome.value,
        }),
      );
};
