import type * as Optimise from "../../src/Optimise.ts";

/** The Rosenbrock function in any dimension, with its gradient: minimum 0 at (1, …, 1). */
export const rosenbrock: Optimise.Objective = (design, gradient) => {
  gradient.fill(0);
  let value = 0;
  for (let row = 0; row < design.length - 1; row++) {
    const first = design[row] ?? 0;
    const second = design[row + 1] ?? 0;
    value += 100 * (second - first * first) ** 2 + (1 - first) ** 2;
    gradient[row] = (gradient[row] ?? 0) - 400 * first * (second - first * first) - 2 * (1 - first);
    gradient[row + 1] = (gradient[row + 1] ?? 0) + 200 * (second - first * first);
  }
  return value;
};
