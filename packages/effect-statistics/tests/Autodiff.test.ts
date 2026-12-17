import { assert, describe, it } from "@effect/vitest";
import * as Array from "effect/Array";
import * as Autodiff from "../src/Autodiff.ts";
import * as Distribution from "../src/Distribution.ts";
import * as Linalg from "../src/Linalg.ts";
import * as Optimise from "../src/Optimise.ts";
import * as Special from "../src/Special.ts";
import { assertSuccess } from "./helpers/result.ts";

type Recorded = (t: Autodiff.Tape, inputs: ReadonlyArray<Autodiff.Var>) => Autodiff.Var;

/** Central differences of `f` at `x`, with steps scaled to each coordinate. */
const finiteDifferences = (f: (x: ReadonlyArray<number>) => number, x: ReadonlyArray<number>) =>
  x.map((xi, i) => {
    const h = 1e-5 * Math.max(1, Math.abs(xi));
    const at = (d: number) => f(x.map((v, j) => (j === i ? v + d : v)));
    return (at(h) - at(-h)) / (2 * h);
  });

/** The recorded function's value equals `reference` and its gradient matches `reference`'s finite differences. */
const assertGradient = (
  label: string,
  recorded: Recorded,
  reference: (x: ReadonlyArray<number>) => number,
  at: ReadonlyArray<number>,
) => {
  const { gradient, value } = Autodiff.gradient(recorded, at);
  const expected = reference(at);
  assert.closeTo(value, expected, 1e-12 * Math.max(1, Math.abs(expected)), `${label} value`);
  Array.forEach(finiteDifferences(reference, at), (d, i) =>
    assert.closeTo(gradient[i] ?? Number.NaN, d, 1e-6 * Math.max(1, Math.abs(d)), `${label} ∂${i}`),
  );
};

const c = (t: Autodiff.Tape, x: number) => t.constant(x);

/** The `i`-th input. */
const at = (t: Autodiff.Tape, inputs: ReadonlyArray<Autodiff.Var>, i: number) =>
  inputs[i] ?? t.constant(Number.NaN);

describe("Autodiff", () => {
  it("differentiates every operation", () => {
    const unary: ReadonlyArray<
      readonly [
        string,
        (t: Autodiff.Tape, a: Autodiff.Var) => Autodiff.Var,
        (x: number) => number,
        number,
      ]
    > = [
      ["neg", (t, a) => t.neg(a), (x) => -x, 0.7],
      ["exp", (t, a) => t.exp(a), Math.exp, 0.7],
      ["log", (t, a) => t.log(a), Math.log, 0.7],
      ["log1p", (t, a) => t.log1p(a), Math.log1p, -0.3],
      ["expm1", (t, a) => t.expm1(a), Math.expm1, 0.4],
      ["sqrt", (t, a) => t.sqrt(a), Math.sqrt, 2.5],
      ["square", (t, a) => t.square(a), (x) => x * x, -1.5],
      ["sin", (t, a) => t.sin(a), Math.sin, 1.1],
      ["cos", (t, a) => t.cos(a), Math.cos, 1.1],
      ["tanh", (t, a) => t.tanh(a), Math.tanh, 0.6],
      ["abs", (t, a) => t.abs(a), Math.abs, -2],
      ["expit", (t, a) => t.expit(a), Special.expit, -1.3],
      ["log1pExp", (t, a) => t.log1pExp(a), Special.log1pExp, 2.2],
      ["logGamma", (t, a) => t.logGamma(a), Special.logGamma, 3.3],
      ["digamma", (t, a) => t.digamma(a), Special.digamma, 0.8],
      ["erf", (t, a) => t.erf(a), Special.erf, 0.5],
      ["normalCdf", (t, a) => t.normalCdf(a), Special.normalCdf, -1.2],
      ["addConstant", (t, a) => t.addConstant(a, 4), (x) => x + 4, 1],
      ["scale", (t, a) => t.scale(a, -3), (x) => -3 * x, 1],
      ["powConstant", (t, a) => t.powConstant(a, 2.5), (x) => x ** 2.5, 1.7],
    ];
    Array.forEach(unary, ([name, op, f, x]) =>
      assertGradient(
        name,
        (t, v) => op(t, at(t, v, 0)),
        ([v = 0]) => f(v),
        [x],
      ),
    );
    const binary: ReadonlyArray<
      readonly [
        string,
        (t: Autodiff.Tape, a: Autodiff.Var, b: Autodiff.Var) => Autodiff.Var,
        (a: number, b: number) => number,
      ]
    > = [
      ["add", (t, a, b) => t.add(a, b), (a, b) => a + b],
      ["sub", (t, a, b) => t.sub(a, b), (a, b) => a - b],
      ["mul", (t, a, b) => t.mul(a, b), (a, b) => a * b],
      ["div", (t, a, b) => t.div(a, b), (a, b) => a / b],
      ["pow", (t, a, b) => t.pow(a, b), (a, b) => a ** b],
      ["logBeta", (t, a, b) => t.logBeta(a, b), Special.logBeta],
    ];
    Array.forEach(binary, ([name, op, f]) =>
      assertGradient(
        name,
        (t, v) => op(t, at(t, v, 0), at(t, v, 1)),
        ([a = 0, b = 0]) => f(a, b),
        [1.7, 2.3],
      ),
    );
    const xs = [0.3, -1.2, 2.5, 0.8];
    assertGradient(
      "sum",
      (t, v) => t.sum(v),
      (v) => v.reduce((s, x) => s + x, 0),
      xs,
    );
    assertGradient(
      "dot",
      (t, v) => t.dot(v.slice(0, 2), v.slice(2)),
      ([a = 0, b = 0, p = 0, q = 0]) => a * p + b * q,
      xs,
    );
    assertGradient("logSumExp", (t, v) => t.logSumExp(v), Special.logSumExp, xs);
  });

  it("matches finite differences on every distribution's log density", () => {
    const families: ReadonlyArray<
      readonly [string, Recorded, (x: ReadonlyArray<number>) => number, ReadonlyArray<number>]
    > = [
      [
        "normal",
        (t, v) => Autodiff.normalLogDensity(t, at(t, v, 0), at(t, v, 1), at(t, v, 2)),
        ([x = 0, m = 0, s = 0]) => Distribution.normal(m, s).logDensity(x),
        [1.3, 0.4, 1.7],
      ],
      [
        "lognormal",
        (t, v) => Autodiff.lognormalLogDensity(t, at(t, v, 0), at(t, v, 1), at(t, v, 2)),
        ([x = 0, m = 0, s = 0]) => Distribution.lognormal(m, s).logDensity(x),
        [2.1, 0.3, 0.8],
      ],
      [
        "exponential",
        (t, v) => Autodiff.exponentialLogDensity(t, at(t, v, 0), at(t, v, 1)),
        ([x = 0, r = 0]) => Distribution.exponential(r).logDensity(x),
        [0.7, 1.8],
      ],
      [
        "uniform",
        (t, v) => Autodiff.uniformLogDensity(t, at(t, v, 0), at(t, v, 1), at(t, v, 2)),
        ([x = 0, a = 0, b = 0]) => Distribution.uniform(a, b).logDensity(x),
        [0.5, -1, 2],
      ],
      [
        "gamma",
        (t, v) => Autodiff.gammaLogDensity(t, at(t, v, 0), at(t, v, 1), at(t, v, 2)),
        ([x = 0, k = 0, s = 0]) => Distribution.gamma(k, s).logDensity(x),
        [2.5, 3.2, 0.9],
      ],
      [
        "beta",
        (t, v) => Autodiff.betaLogDensity(t, at(t, v, 0), at(t, v, 1), at(t, v, 2)),
        ([x = 0, a = 0, b = 0]) => Distribution.beta(a, b).logDensity(x),
        [0.35, 2.4, 3.1],
      ],
      [
        "studentT",
        (t, v) =>
          Autodiff.studentTLogDensity(t, at(t, v, 0), at(t, v, 1), at(t, v, 2), at(t, v, 3)),
        ([x = 0, n = 0, m = 0, s = 0]) => Distribution.studentT(n, m, s).logDensity(x),
        [1.1, 4.5, -0.3, 1.4],
      ],
      [
        "pareto",
        (t, v) => Autodiff.paretoLogDensity(t, at(t, v, 0), at(t, v, 1), at(t, v, 2)),
        ([x = 0, a = 0, s = 0]) => Distribution.pareto(a, s).logDensity(x),
        [3.5, 2.2, 1.3],
      ],
      [
        "poisson",
        (t, v) => Autodiff.poissonLogDensity(t, 4, at(t, v, 0)),
        ([l = 0]) => Distribution.poisson(l).logDensity(4),
        [2.7],
      ],
      [
        "binomial",
        (t, v) => Autodiff.binomialLogDensity(t, 7, 20, at(t, v, 0)),
        ([p = 0]) => Distribution.binomial(20, p).logDensity(7),
        [0.42],
      ],
      [
        "negativeBinomial",
        (t, v) => Autodiff.negativeBinomialLogDensity(t, 5, at(t, v, 0), at(t, v, 1)),
        ([r = 0, p = 0]) => Distribution.negativeBinomial(r, p).logDensity(5),
        [2.5, 0.35],
      ],
      [
        "bernoulliLogit",
        (t, v) => Autodiff.bernoulliLogitLogDensity(t, 1, at(t, v, 0)),
        ([eta = 0]) => Distribution.binomial(1, Special.expit(eta)).logDensity(1),
        [-0.8],
      ],
      [
        "categoricalLogit",
        (t, logits) => Autodiff.categoricalLogitLogDensity(t, 1, logits),
        (logits) => Distribution.categorical(logits.map(Math.exp)).logDensity(1),
        [0.2, 1.1, -0.5],
      ],
    ];
    Array.forEach(families, ([name, recorded, reference, at]) =>
      assertGradient(name, recorded, reference, at),
    );

    const x = [0.2, 0.3, 0.5];
    assertGradient(
      "dirichlet",
      (t, alpha) =>
        Autodiff.dirichletLogDensity(
          t,
          x.map((v) => c(t, v)),
          alpha,
        ),
      (alpha) => Distribution.dirichlet(alpha).logDensity(x),
      [1.5, 2.5, 4],
    );

    // x (2), mean (2) and the factor's lower triangle (3).
    const covariance = ([l00 = 0, l10 = 0, l11 = 0]: ReadonlyArray<number>) =>
      Linalg.fromRows([
        [l00 * l00, l00 * l10],
        [l00 * l10, l10 * l10 + l11 * l11],
      ]);
    assertGradient(
      "multivariateNormalCholesky",
      (t, v) =>
        Autodiff.multivariateNormalCholeskyLogDensity(
          t,
          [at(t, v, 0), at(t, v, 1)],
          [at(t, v, 2), at(t, v, 3)],
          [[at(t, v, 4)], [at(t, v, 5), at(t, v, 6)]],
        ),
      ([x0 = 0, x1 = 0, m0 = 0, m1 = 0, ...l]) =>
        Distribution.multivariateNormal([m0, m1], covariance(l)).logDensity([x0, x1]),
      [0.9, -0.4, 0.1, 0.3, 1.4, 0.6, 0.9],
    );
  });

  it("drives L-BFGS to the maximum-likelihood fit", () => {
    const data = [1.2, 0.4, 2.2, 1.9, 0.8, 1.5, 0.1];
    const nll = Autodiff.objective((t, v) =>
      t.neg(
        t.sum(
          data.map((x) => Autodiff.normalLogDensity(t, c(t, x), at(t, v, 0), t.exp(at(t, v, 1)))),
        ),
      ),
    );
    const fit = assertSuccess(Optimise.lbfgs(nll, [0, 0]));
    const mean = data.reduce((s, x) => s + x, 0) / data.length;
    const variance = data.reduce((s, x) => s + (x - mean) ** 2, 0) / data.length;
    assert.closeTo(fit.x[0] ?? Number.NaN, mean, 1e-7);
    assert.closeTo(Math.exp(2 * (fit.x[1] ?? Number.NaN)), variance, 1e-7);
  });

  it("reuses one tape across evaluations", () => {
    const t = Autodiff.make();
    const run = (v: number) => {
      t.reset();
      const x = t.variable(v);
      const y = t.sum(Array.makeBy(1000, (k) => t.scale(t.sin(x), k)));
      return t.gradient(y, [x])[0];
    };
    const first = run(0.3);
    assert.closeTo(run(0.3) ?? Number.NaN, first ?? Number.NaN, 0);
    assert.closeTo(first ?? Number.NaN, Math.cos(0.3) * 499_500, 1e-8);
  });
});
