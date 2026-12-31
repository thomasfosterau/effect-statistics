import { it } from "@effect/vitest";
import * as Arima from "../../src/Arima.ts";
import * as Glm from "../../src/Glm.ts";
import * as Linalg from "../../src/Linalg.ts";
import * as Mcmc from "../../src/Mcmc.ts";
import * as Optimise from "../../src/Optimise.ts";
import * as Survival from "../../src/Survival.ts";
import { seeded } from "../helpers/source.ts";
import { rosenbrock } from "./objectives.ts";

const source = seeded(3);
const rows = 2000;
const cols = 5;
const design = Linalg.make(
  rows,
  cols,
  Float64Array.from({ length: rows * cols }, (_, index) =>
    index % cols === 0 ? 1 : source.nextDouble() * 2 - 1,
  ),
);
const beta = [0.3, -1, 0.5, 2, -0.25];
const eta = Linalg.multiplyVector(design, beta);
const binary = eta.map((exponent) => (source.nextDouble() < 1 / (1 + Math.exp(-exponent)) ? 1 : 0));
const counts = eta.map((exponent) =>
  Math.round(Math.exp(0.5 * exponent) * (0.5 + source.nextDouble())),
);

// A 5-dimensional normal with unequal scales, for the samplers.
const scales = [1, 2, 0.5, 4, 0.25];
const normal: Mcmc.GradientLogDensity = (values, gradient) => {
  let value = 0;
  for (let row = 0; row < values.length; row++) {
    const quotient = (values[row] ?? 0) / (scales[row] ?? 1);
    value -= 0.5 * quotient * quotient;
    gradient[row] = -quotient / (scales[row] ?? 1);
  }
  return value;
};
const chain = {
  parameters: ["a", "b", "c", "d", "e"],
  chains: 1,
  warmup: 200,
  draws: 200,
  stream: (code: number) => seeded(7_919 * code + 11),
};
// A gradient buffer for the derivative-free methods, which ignore it.
const scratch = new Float64Array(10);

const survivors = 8000;
const times = Float64Array.from({ length: survivors }, () => source.nextDouble() * 100);
const failed = Float64Array.from({ length: survivors }, () => (source.nextDouble() < 0.7 ? 1 : 0));
const arm = Float64Array.from({ length: survivors }, (_, row) => row % 2);

const series = new Float64Array(500);
for (let step = 1; step < series.length; step++) {
  series[step] = 0.6 * (series[step - 1] ?? 0) + source.nextDouble() - 0.5;
}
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
        Optimise.nelderMead((values) => rosenbrock(values, scratch), new Float64Array(4))._tag ===
          "Success",
      );
    }),
    bench("Mcmc.nuts normal (5), 400 iterations", () => {
      sink += Mcmc.nuts(normal, [0.1, 0.1, 0.1, 0.1, 0.1], chain).leapfrogs[0] ?? 0;
    }),
    bench("Mcmc.slice normal (5), 400 iterations", () => {
      sink +=
        Mcmc.slice((values) => normal(values, scratch), [0.1, 0.1, 0.1, 0.1, 0.1], chain)
          .acceptance[0] ?? 0;
    }),
    bench("Survival.logRank (8000)", () => {
      sink += Number(Survival.logRank(times, failed, arm)._tag === "Success");
    }),
    bench("Arima.fit ARMA(1, 1) with mean (500)", () => {
      sink += Number(Arima.fit(series, { order: [1, 0, 1] })._tag === "Success");
    }),
  );
  return sink;
});
