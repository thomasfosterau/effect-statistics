/**
 * The effect-statistics side of the cross-language benchmarks: every case in
 * the README, timed as the other harnesses time theirs. Prints one JSON
 * result: `node tests/peers/effect-statistics.ts > results/effect-statistics.json`.
 */
import { performance } from "node:perf_hooks";
import { version } from "node:process";
import * as Arr from "effect/Array";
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
import { seeded } from "../helpers/source.ts";

// Batches of calls lasting at least `target` seconds; the median batch's time per call.
const target = 0.1;
const batches = 5;
const measure = (f: () => void): number => {
  let n = 1;
  for (;;) {
    const start = performance.now();
    for (let i = 0; i < n; i++) f();
    const elapsed = (performance.now() - start) / 1000;
    if (elapsed >= target) break;
    n = Math.max(n * 2, Math.ceil((n * target * 1.2) / Math.max(elapsed, 1e-6)));
  }
  const times: Array<number> = [];
  for (let b = 0; b < batches; b++) {
    const start = performance.now();
    for (let i = 0; i < n; i++) f();
    times.push((performance.now() - start) / n);
  }
  return Arr.sort(times, Order.Number)[Math.floor(batches / 2)] ?? Number.NaN;
};

const sum = (xs: ArrayLike<number>) => {
  let s = 0;
  for (let i = 0; i < xs.length; i++) s += xs[i] ?? 0;
  return s;
};
const frac = (x: number) => x - Math.floor(x);
// A deterministic stand-in for uniform noise on [−0.5, 0.5), the same in every language.
const hash = (k: number) => frac(Math.sin(k) * 43758.5453) - 0.5;

// The inputs, built by the same formulas in every harness (indices from 0).
const points = Float64Array.from({ length: 1000 }, (_, i) => (i + 0.5) / 1000);
// The checksum weights each value by 1 + p, so symmetric outputs don't cancel.
const over = (f: (p: number) => number) => () => {
  let s = 0;
  for (const p of points) s += f(p) * (1 + p);
  return s;
};
const matrix = (rows: number, cols: number, f: (k: number) => number) =>
  Linalg.make(
    rows,
    cols,
    Float64Array.from({ length: rows * cols }, (_, k) => f(k + 1)),
  );
const a100 = matrix(100, 100, hash);
const b100 = matrix(100, 100, (k) => hash(k + 10_000));
const rhs = Float64Array.from({ length: 100 }, (_, i) => hash(i + 20_001));
const spd = (n: number) => {
  const a = matrix(n, n, hash);
  const s = Linalg.multiply(Linalg.transpose(a), a);
  for (let i = 0; i < n; i++) s.data[i * n + i] = (s.data[i * n + i] ?? 0) + n;
  return s;
};
const s100 = spd(100);
const s50 = spd(50);
const tall = matrix(1000, 20, hash);
const y1000 = Float64Array.from({ length: 1000 }, (_, i) => Math.cos(i + 1));
const signal = Float64Array.from(
  { length: 4096 },
  (_, i) => Math.sin(i * 0.37) + Math.cos(i * 1.3),
);
const signal4095 = signal.slice(0, 4095);
const zeros4095 = new Float64Array(4095);
const values = Float64Array.from({ length: 1_000_000 }, (_, i) => (hash(i + 1) + 0.5) * 100_000);
const keys = Int32Array.from({ length: 1_000_000 }, (_, i) => (i * 7919) % 150);
const rows = 2000;
const design = Linalg.make(
  rows,
  5,
  Float64Array.from({ length: rows * 5 }, (_, k) => (k % 5 === 0 ? 1 : 2 * hash(k + 1))),
);
const eta = Linalg.multiplyVector(design, [0.3, -1, 0.5, 2, -0.25]);
const binary = eta.map((e, i) => (hash(i + 50_001) + 0.5 < 1 / (1 + Math.exp(-e)) ? 1 : 0));
const counts = eta.map((e, i) => Math.floor(Math.exp(0.5 * e) * (1 + hash(i + 60_001))));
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

const source = seeded(1);
const draws = new Float64Array(10_000);
const gamma = Distribution.gamma(5);
const t = Distribution.studentT(4);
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
const checked = (f: () => number): Case => ({ run: f, value: () => Option.some(f()) });
const sampled = (f: () => void): Case => ({ run: f, value: Option.none });

const cases: ReadonlyArray<readonly [string, Case]> = [
  ["special.logGamma", checked(over((p) => Special.logGamma(50 * p)))],
  ["special.digamma", checked(over((p) => Special.digamma(50 * p)))],
  ["special.erf", checked(over((p) => Special.erf(4 * p - 2)))],
  ["special.gammaP", checked(over((p) => Special.gammaP(5, 10 * p)))],
  ["special.betaI", checked(over((p) => Special.betaI(2, 3, p)))],
  ["special.normalQuantile", checked(over((p) => Special.normalQuantile(p)))],
  ["dist.gamma.cdf", checked(over((p) => gamma.cdf(20 * p)))],
  ["dist.gamma.quantile", checked(over((p) => gamma.quantile(p)))],
  ["dist.t.cdf", checked(over((p) => t.cdf(10 * p - 5)))],
  ["dist.t.quantile", checked(over((p) => t.quantile(p)))],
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
      const r = Linalg.qr(tall).r;
      let s = 0;
      for (let i = 0; i < r.cols; i++) s += Math.abs(r.data[i * r.cols + i] ?? 0);
      return s;
    }),
  ],
  ["linalg.leastSquares", checked(() => sum(orThrow(Linalg.leastSquares(tall, y1000)).solution))],
  ["linalg.eigenSymmetric", checked(() => sum(Linalg.eigenSymmetric(s50).values))],
  [
    "fft.real(4096)",
    checked(() => {
      const x = Fft.realForward(signal);
      return Math.hypot(x.re[7] ?? 0, x.im[7] ?? 0);
    }),
  ],
  [
    "fft.complex(4095)",
    checked(() => {
      const x = Fft.forward(signal4095, zeros4095);
      return Math.hypot(x.re[7] ?? 0, x.im[7] ?? 0);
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

const Output = Schema.fromJsonString(
  Schema.Struct({
    library: Schema.String,
    version: Schema.String,
    results: Schema.Array(
      Schema.Struct({
        case: Schema.String,
        ms: Schema.Finite,
        value: Schema.OptionFromNullOr(Schema.Finite),
      }),
    ),
  }),
);

Effect.runSync(
  Console.log(
    Schema.encodeSync(Output)({
      library: "effect-statistics",
      version: `${packageJson.version} (Node ${version})`,
      results: Arr.map(cases, ([name, c]) => ({
        case: name,
        value: c.value(),
        ms: measure(c.run),
      })),
    }),
  ),
);
