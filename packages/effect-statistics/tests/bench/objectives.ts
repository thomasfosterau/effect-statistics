import type * as Optimise from "../../src/Optimise.ts";

/** The Rosenbrock function in any dimension, with its gradient: minimum 0 at (1, …, 1). */
export const rosenbrock: Optimise.Objective = (x, g) => {
  g.fill(0);
  let value = 0;
  for (let i = 0; i < x.length - 1; i++) {
    const a = x[i] ?? 0;
    const b = x[i + 1] ?? 0;
    value += 100 * (b - a * a) ** 2 + (1 - a) ** 2;
    g[i] = (g[i] ?? 0) - 400 * a * (b - a * a) - 2 * (1 - a);
    g[i + 1] = (g[i + 1] ?? 0) + 200 * (b - a * a);
  }
  return value;
};
