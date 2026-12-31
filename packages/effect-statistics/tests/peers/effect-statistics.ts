/**
 * The effect-statistics side of the cross-language benchmarks: every case in
 * the README, timed as the other harnesses time theirs. Prints one JSON
 * result: `node tests/peers/effect-statistics.ts > results/effect-statistics.json`.
 */
import { performance } from "node:perf_hooks";
import { version } from "node:process";
import * as Array from "effect/Array";
import * as Console from "effect/Console";
import * as Effect from "effect/Effect";
import * as Option from "effect/Option";
import * as Order from "effect/Order";
import type * as Result from "effect/Result";
import * as Schema from "effect/Schema";
import * as Distribution from "../../src/Distribution.ts";
import * as Fft from "../../src/Fft.ts";
import * as Glm from "../../src/Glm.ts";
import * as Linalg from "../../src/Linalg.ts";
import * as Optimise from "../../src/Optimise.ts";
import * as Special from "../../src/Special.ts";
import * as Summary from "../../src/Summary.ts";
import packageJson from "../../package.json" with { type: "json" };
import { rosenbrock } from "../bench/objectives.ts";
import { seeded } from "../helpers/source.ts";
import { Run } from "./run.ts";

// Batches of calls lasting at least `target` seconds; the median batch's time per call.
const target = 0.1;
const batches = 5;
const measure = (transform: () => void): number => {
  let count = 1;
  for (;;) {
    const start = performance.now();
    for (let row = 0; row < count; row++) transform();
    const elapsed = (performance.now() - start) / 1000;
    if (elapsed >= target) break;
    count = Math.max(count * 2, Math.ceil((count * target * 1.2) / Math.max(elapsed, 1e-6)));
  }
  const times: Array<number> = [];
  for (let other = 0; other < batches; other++) {
    const start = performance.now();
    for (let row = 0; row < count; row++) transform();
    times.push((performance.now() - start) / count);
  }
  return Array.sort(times, Order.Number)[Math.floor(batches / 2)] ?? Number.NaN;
};

const sum = (xs: ArrayLike<number>) => {
  let scale = 0;
  for (let row = 0; row < xs.length; row++) scale += xs[row] ?? 0;
  return scale;
};
const frac = (value: number) => value - Math.floor(value);
// A deterministic stand-in for uniform noise on [−0.5, 0.5), the same in every language.
const hash = (count: number) => frac(Math.sin(count) * 43758.5453) - 0.5;

// The inputs, built by the same formulas in every harness (indices from 0).
const points = Float64Array.from({ length: 1000 }, (_, row) => (row + 0.5) / 1000);
// The checksum weights each value by 1 + p, so symmetric outputs don't cancel.
const over = (transform: (p: number) => number) => () => {
  let scale = 0;
  for (const point of points) scale += transform(point) * (1 + point);
  return scale;
};
const matrix = (rows: number, cols: number, transform: (k: number) => number) =>
  Linalg.make(
    rows,
    cols,
    Float64Array.from({ length: rows * cols }, (_, index) => transform(index + 1)),
  );
const a100 = matrix(100, 100, hash);
const b100 = matrix(100, 100, (count) => hash(count + 10_000));
const rhs = Float64Array.from({ length: 100 }, (_, row) => hash(row + 20_001));
const spd = (count: number) => {
  const firstMatrix = matrix(count, count, hash);
  const secondMatrix = Linalg.multiply(Linalg.transpose(firstMatrix), firstMatrix);
  for (let row = 0; row < count; row++)
    secondMatrix.data[row * count + row] = (secondMatrix.data[row * count + row] ?? 0) + count;
  return secondMatrix;
};
const s100 = spd(100);
const s50 = spd(50);
const tall = matrix(1000, 20, hash);
const y1000 = Float64Array.from({ length: 1000 }, (_, row) => Math.cos(row + 1));
const signal = Float64Array.from(
  { length: 4096 },
  (_, row) => Math.sin(row * 0.37) + Math.cos(row * 1.3),
);
const signal4095 = signal.slice(0, 4095);
const zeros4095 = new Float64Array(4095);
const values = Float64Array.from(
  { length: 1_000_000 },
  (_, row) => (hash(row + 1) + 0.5) * 100_000,
);
const keys = Int32Array.from({ length: 1_000_000 }, (_, row) => (row * 7919) % 150);
const rows = 2000;
const design = Linalg.make(
  rows,
  5,
  Float64Array.from({ length: rows * 5 }, (_, index) =>
    index % 5 === 0 ? 1 : 2 * hash(index + 1),
  ),
);
const eta = Linalg.multiplyVector(design, [0.3, -1, 0.5, 2, -0.25]);
const binary = eta.map((exponent, index) =>
  hash(index + 50_001) + 0.5 < 1 / (1 + Math.exp(-exponent)) ? 1 : 0,
);
const counts = eta.map((exponent, index) =>
  Math.floor(Math.exp(0.5 * exponent) * (1 + hash(index + 60_001))),
);

const source = seeded(1);
const draws = new Float64Array(10_000);
const gamma = Distribution.gamma(5);
const univariate = Distribution.studentT(4);
const samplers = {
  normal: Distribution.normal(),
  gammaSmall: Distribution.gamma(0.5),
  gamma,
  beta: Distribution.beta(2, 5),
  poisson: Distribution.poisson(3),
  binomial: Distribution.binomial(1000, 0.3),
};

// A case that fails is a defect in the harness: let it stop the run.
const orThrow = <A, E>(result: Result.Result<A, E>): A => Effect.runSync(Effect.fromResult(result));

interface Case {
  readonly run: () => void;
  /** A checksum of the output, compared with the other languages'. */
  readonly value: () => Option.Option<number>;
}
const checked = (transform: () => number): Case => ({
  run: transform,
  value: () => Option.some(transform()),
});
const sampled = (transform: () => void): Case => ({ run: transform, value: Option.none });

const cases: ReadonlyArray<readonly [string, Case]> = [
  ["special.logGamma", checked(over((parameters) => Special.logGamma(50 * parameters)))],
  ["special.digamma", checked(over((parameters) => Special.digamma(50 * parameters)))],
  ["special.erf", checked(over((parameters) => Special.erf(4 * parameters - 2)))],
  ["special.gammaP", checked(over((parameters) => Special.gammaP(5, 10 * parameters)))],
  ["special.betaI", checked(over((parameters) => Special.betaI(2, 3, parameters)))],
  ["special.normalQuantile", checked(over((parameters) => Special.normalQuantile(parameters)))],
  ["dist.gamma.cdf", checked(over((parameters) => gamma.cdf(20 * parameters)))],
  ["dist.gamma.quantile", checked(over((parameters) => gamma.quantile(parameters)))],
  ["dist.t.cdf", checked(over((parameters) => univariate.cdf(10 * parameters - 5)))],
  ["dist.t.quantile", checked(over((parameters) => univariate.quantile(parameters)))],
  ["sample.normal", sampled(() => samplers.normal.fill(source, draws))],
  ["sample.gamma(0.5)", sampled(() => samplers.gammaSmall.fill(source, draws))],
  ["sample.gamma(5)", sampled(() => samplers.gamma.fill(source, draws))],
  ["sample.beta(2,5)", sampled(() => samplers.beta.fill(source, draws))],
  ["sample.poisson(3)", sampled(() => samplers.poisson.fill(source, draws))],
  ["sample.binomial(1000,0.3)", sampled(() => samplers.binomial.fill(source, draws))],
  ["linalg.multiply", checked(() => sum(Linalg.multiply(a100, b100).data))],
  ["linalg.solve", checked(() => sum(orThrow(Linalg.solve(a100, rhs))))],
  ["linalg.cholesky", checked(() => sum(orThrow(Linalg.cholesky(s100)).lower.data))],
  [
    "linalg.qr",
    checked(() => {
      const result = Linalg.qr(tall).r;
      let scale = 0;
      for (let row = 0; row < result.cols; row++)
        scale += Math.abs(result.data[row * result.cols + row] ?? 0);
      return scale;
    }),
  ],
  ["linalg.leastSquares", checked(() => sum(orThrow(Linalg.leastSquares(tall, y1000)).solution))],
  ["linalg.eigenSymmetric", checked(() => sum(Linalg.eigenSymmetric(s50).values))],
  [
    "fft.real(4096)",
    checked(() => {
      const complex = Fft.realForward(signal);
      return Math.hypot(complex.re[7] ?? 0, complex.im[7] ?? 0);
    }),
  ],
  [
    "fft.complex(4095)",
    checked(() => {
      const complex = Fft.forward(signal4095, zeros4095);
      return Math.hypot(complex.re[7] ?? 0, complex.im[7] ?? 0);
    }),
  ],
  ["summary.mean", checked(() => Summary.mean(values))],
  ["summary.variance", checked(() => Summary.variance(Summary.moments(values)))],
  ["summary.median", checked(() => Summary.median(values))],
  ["summary.quantiles", checked(() => sum(Summary.quantiles(values, [0.1, 0.5, 0.9])))],
  ["summary.groupMean", checked(() => sum(Summary.groupMean(keys, values, 150)))],
  [
    "glm.logistic",
    checked(() => sum(orThrow(Glm.fit(design, binary, { family: "binomial" })).coefficients)),
  ],
  [
    "glm.poisson",
    checked(() => sum(orThrow(Glm.fit(design, counts, { family: "poisson" })).coefficients)),
  ],
  [
    "optimise.lbfgs",
    checked(() => sum(orThrow(Optimise.lbfgs(rosenbrock, new Float64Array(10))).x)),
  ],
];

Effect.runSync(
  Console.log(
    Schema.encodeSync(Run)({
      library: "effect-statistics",
      version: `${packageJson.version} (Node ${version})`,
      results: Array.map(cases, ([name, current]) => ({
        case: name,
        value: current.value(),
        ms: measure(current.run),
      })),
    }),
  ),
);
