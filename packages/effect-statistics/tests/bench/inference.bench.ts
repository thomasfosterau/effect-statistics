import { it } from "@effect/vitest";
import * as Glm from "../../src/Glm.ts";
import * as Linalg from "../../src/Linalg.ts";
import * as Mcmc from "../../src/Mcmc.ts";
import * as Optimise from "../../src/Optimise.ts";
import { seeded } from "../helpers/source.ts";

const source = seeded(3);
const rows = 2000;
const cols = 5;
const design = Linalg.make(
  rows,
  cols,
  Float64Array.from({ length: rows * cols }, (_, k) =>
    k % cols === 0 ? 1 : source.nextDouble() * 2 - 1,
  ),
);
const beta = [0.3, -1, 0.5, 2, -0.25];
const eta = Linalg.multiplyVector(design, beta);
const binary = eta.map((e) => (source.nextDouble() < 1 / (1 + Math.exp(-e)) ? 1 : 0));
const counts = eta.map((e) => Math.round(Math.exp(0.5 * e) * (0.5 + source.nextDouble())));

// The 10-dimensional Rosenbrock function, with its gradient.
const rosenbrock: Optimise.Objective = (x, g) => {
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

// A 5-dimensional normal with unequal scales, for the samplers.
const scales = [1, 2, 0.5, 4, 0.25];
const normal: Mcmc.GradientLogDensity = (x, g) => {
  let value = 0;
  for (let i = 0; i < x.length; i++) {
    const z = (x[i] ?? 0) / (scales[i] ?? 1);
    value -= 0.5 * z * z;
    g[i] = -z / (scales[i] ?? 1);
  }
  return value;
};
const chain = {
  parameters: ["a", "b", "c", "d", "e"],
  chains: 1,
  warmup: 200,
  draws: 200,
  stream: (c: number) => seeded(7_919 * c + 11),
};
// A gradient buffer for the derivative-free methods, which ignore it.
const scratch = new Float64Array(10);
let sink = 0;

it("Inference", async ({ bench }) => {
  await bench.compare(
    bench("Glm.fit logistic (2000 × 5)", () => {
      sink += Number(Glm.fit(design, binary, { family: "binomial" })._tag === "Success");
    }),
    bench("Glm.fit poisson (2000 × 5)", () => {
      sink += Number(Glm.fit(design, counts, { family: "poisson" })._tag === "Success");
    }),
    bench("Optimise.lbfgs Rosenbrock (10)", () => {
      sink += Number(Optimise.lbfgs(rosenbrock, new Float64Array(10))._tag === "Success");
    }),
    bench("Optimise.nelderMead Rosenbrock (4)", () => {
      sink += Number(
        Optimise.nelderMead((x) => rosenbrock(x, scratch), new Float64Array(4))._tag === "Success",
      );
    }),
    bench("Mcmc.nuts normal (5), 400 iterations", () => {
      sink += Mcmc.nuts(normal, [0.1, 0.1, 0.1, 0.1, 0.1], chain).leapfrogs[0] ?? 0;
    }),
    bench("Mcmc.slice normal (5), 400 iterations", () => {
      sink +=
        Mcmc.slice((x) => normal(x, scratch), [0.1, 0.1, 0.1, 0.1, 0.1], chain).acceptance[0] ?? 0;
    }),
  );
  return sink;
});
