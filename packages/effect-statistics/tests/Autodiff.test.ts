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
const finiteDifferences = (
  transform: (x: ReadonlyArray<number>) => number,
  value: ReadonlyArray<number>,
) =>
  value.map((xi, index) => {
    const product = 1e-5 * Math.max(1, Math.abs(xi));
    const at = (dimensions: number) =>
      transform(
        value.map((variance, column) => (column === index ? variance + dimensions : variance)),
      );
    return (at(product) - at(-product)) / (2 * product);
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
  Array.forEach(finiteDifferences(reference, at), (finiteDifference, index) =>
    assert.closeTo(
      gradient[index] ?? Number.NaN,
      finiteDifference,
      1e-6 * Math.max(1, Math.abs(finiteDifference)),
      `${label} ∂${index}`,
    ),
  );
};

const callback = (tape: Autodiff.Tape, value: number) => tape.constant(value);

/** The `i`-th input. */
const at = (tape: Autodiff.Tape, inputs: ReadonlyArray<Autodiff.Var>, row: number) =>
  inputs[row] ?? tape.constant(Number.NaN);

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
      ["neg", (tape, value) => tape.neg(value), (value) => -value, 0.7],
      ["exp", (tape, value) => tape.exp(value), Math.exp, 0.7],
      ["log", (tape, value) => tape.log(value), Math.log, 0.7],
      ["log1p", (tape, value) => tape.log1p(value), Math.log1p, -0.3],
      ["expm1", (tape, value) => tape.expm1(value), Math.expm1, 0.4],
      ["sqrt", (tape, value) => tape.sqrt(value), Math.sqrt, 2.5],
      ["square", (tape, value) => tape.square(value), (value) => value * value, -1.5],
      ["sin", (tape, value) => tape.sin(value), Math.sin, 1.1],
      ["cos", (tape, value) => tape.cos(value), Math.cos, 1.1],
      ["tanh", (tape, value) => tape.tanh(value), Math.tanh, 0.6],
      ["abs", (tape, value) => tape.abs(value), Math.abs, -2],
      ["expit", (tape, value) => tape.expit(value), Special.expit, -1.3],
      ["log1pExp", (tape, value) => tape.log1pExp(value), Special.log1pExp, 2.2],
      ["logGamma", (tape, value) => tape.logGamma(value), Special.logGamma, 3.3],
      ["digamma", (tape, value) => tape.digamma(value), Special.digamma, 0.8],
      ["erf", (tape, value) => tape.erf(value), Special.erf, 0.5],
      ["normalCdf", (tape, value) => tape.normalCdf(value), Special.normalCdf, -1.2],
      ["addConstant", (tape, value) => tape.addConstant(value, 4), (value) => value + 4, 1],
      ["scale", (tape, value) => tape.scale(value, -3), (value) => -3 * value, 1],
      ["powConstant", (tape, value) => tape.powConstant(value, 2.5), (value) => value ** 2.5, 1.7],
    ];
    Array.forEach(unary, ([name, op, transform, value]) =>
      assertGradient(
        name,
        (tape, vars) => op(tape, at(tape, vars, 0)),
        ([variance = 0]) => transform(variance),
        [value],
      ),
    );
    const binary: ReadonlyArray<
      readonly [
        string,
        (t: Autodiff.Tape, a: Autodiff.Var, b: Autodiff.Var) => Autodiff.Var,
        (a: number, b: number) => number,
      ]
    > = [
      [
        "add",
        (tape, firstVar, secondVar) => tape.add(firstVar, secondVar),
        (left, right) => left + right,
      ],
      [
        "sub",
        (tape, firstVar, secondVar) => tape.sub(firstVar, secondVar),
        (left, right) => left - right,
      ],
      [
        "mul",
        (tape, firstVar, secondVar) => tape.mul(firstVar, secondVar),
        (left, right) => left * right,
      ],
      [
        "div",
        (tape, firstVar, secondVar) => tape.div(firstVar, secondVar),
        (left, right) => left / right,
      ],
      [
        "pow",
        (tape, firstVar, secondVar) => tape.pow(firstVar, secondVar),
        (left, right) => left ** right,
      ],
      [
        "logBeta",
        (tape, firstVar, secondVar) => tape.logBeta(firstVar, secondVar),
        Special.logBeta,
      ],
    ];
    Array.forEach(binary, ([name, op, transform]) =>
      assertGradient(
        name,
        (tape, vars) => op(tape, at(tape, vars, 0), at(tape, vars, 1)),
        ([first = 0, second = 0]) => transform(first, second),
        [1.7, 2.3],
      ),
    );
    const xs = [0.3, -1.2, 2.5, 0.8];
    assertGradient(
      "sum",
      (tape, vars) => tape.sum(vars),
      (variance) => variance.reduce((total, value) => total + value, 0),
      xs,
    );
    assertGradient(
      "dot",
      (tape, vars) => tape.dot(vars.slice(0, 2), vars.slice(2)),
      ([first = 0, second = 0, probability = 0, quantile = 0]) =>
        first * probability + second * quantile,
      xs,
    );
    assertGradient("logSumExp", (tape, vars) => tape.logSumExp(vars), Special.logSumExp, xs);
  });

  it("matches finite differences on every distribution's log density", () => {
    const families: ReadonlyArray<
      readonly [string, Recorded, (x: ReadonlyArray<number>) => number, ReadonlyArray<number>]
    > = [
      [
        "normal",
        (tape, vars) =>
          Autodiff.normalLogDensity(tape, at(tape, vars, 0), at(tape, vars, 1), at(tape, vars, 2)),
        ([amount = 0, mean = 0, spread = 0]) =>
          Distribution.normal(mean, spread).logDensity(amount),
        [1.3, 0.4, 1.7],
      ],
      [
        "lognormal",
        (tape, vars) =>
          Autodiff.lognormalLogDensity(
            tape,
            at(tape, vars, 0),
            at(tape, vars, 1),
            at(tape, vars, 2),
          ),
        ([amount = 0, mean = 0, spread = 0]) =>
          Distribution.lognormal(mean, spread).logDensity(amount),
        [2.1, 0.3, 0.8],
      ],
      [
        "exponential",
        (tape, vars) => Autodiff.exponentialLogDensity(tape, at(tape, vars, 0), at(tape, vars, 1)),
        ([amount = 0, correlation = 0]) => Distribution.exponential(correlation).logDensity(amount),
        [0.7, 1.8],
      ],
      [
        "uniform",
        (tape, vars) =>
          Autodiff.uniformLogDensity(tape, at(tape, vars, 0), at(tape, vars, 1), at(tape, vars, 2)),
        ([amount = 0, first = 0, second = 0]) =>
          Distribution.uniform(first, second).logDensity(amount),
        [0.5, -1, 2],
      ],
      [
        "gamma",
        (tape, vars) =>
          Autodiff.gammaLogDensity(tape, at(tape, vars, 0), at(tape, vars, 1), at(tape, vars, 2)),
        ([amount = 0, component = 0, spread = 0]) =>
          Distribution.gamma(component, spread).logDensity(amount),
        [2.5, 3.2, 0.9],
      ],
      [
        "beta",
        (tape, vars) =>
          Autodiff.betaLogDensity(tape, at(tape, vars, 0), at(tape, vars, 1), at(tape, vars, 2)),
        ([amount = 0, first = 0, second = 0]) =>
          Distribution.beta(first, second).logDensity(amount),
        [0.35, 2.4, 3.1],
      ],
      [
        "studentT",
        (tape, vars) =>
          Autodiff.studentTLogDensity(
            tape,
            at(tape, vars, 0),
            at(tape, vars, 1),
            at(tape, vars, 2),
            at(tape, vars, 3),
          ),
        ([amount = 0, count = 0, mean = 0, spread = 0]) =>
          Distribution.studentT(count, mean, spread).logDensity(amount),
        [1.1, 4.5, -0.3, 1.4],
      ],
      [
        "pareto",
        (tape, vars) =>
          Autodiff.paretoLogDensity(tape, at(tape, vars, 0), at(tape, vars, 1), at(tape, vars, 2)),
        ([amount = 0, innerAmount = 0, spread = 0]) =>
          Distribution.pareto(innerAmount, spread).logDensity(amount),
        [3.5, 2.2, 1.3],
      ],
      [
        "poisson",
        (tape, vars) => Autodiff.poissonLogDensity(tape, 4, at(tape, vars, 0)),
        ([level = 0]) => Distribution.poisson(level).logDensity(4),
        [2.7],
      ],
      [
        "binomial",
        (tape, vars) => Autodiff.binomialLogDensity(tape, 7, 20, at(tape, vars, 0)),
        ([probability = 0]) => Distribution.binomial(20, probability).logDensity(7),
        [0.42],
      ],
      [
        "negativeBinomial",
        (tape, vars) =>
          Autodiff.negativeBinomialLogDensity(tape, 5, at(tape, vars, 0), at(tape, vars, 1)),
        ([correlation = 0, probability = 0]) =>
          Distribution.negativeBinomial(correlation, probability).logDensity(5),
        [2.5, 0.35],
      ],
      [
        "bernoulliLogit",
        (tape, vars) => Autodiff.bernoulliLogitLogDensity(tape, 1, at(tape, vars, 0)),
        ([eta = 0]) => Distribution.binomial(1, Special.expit(eta)).logDensity(1),
        [-0.8],
      ],
      [
        "categoricalLogit",
        (tape, logits) => Autodiff.categoricalLogitLogDensity(tape, 1, logits),
        (logits) => Distribution.categorical(logits.map(Math.exp)).logDensity(1),
        [0.2, 1.1, -0.5],
      ],
    ];
    Array.forEach(families, ([name, recorded, reference, point]) =>
      assertGradient(name, recorded, reference, point),
    );

    const value = [0.2, 0.3, 0.5];
    assertGradient(
      "dirichlet",
      (tape, alpha) =>
        Autodiff.dirichletLogDensity(
          tape,
          value.map((variance) => callback(tape, variance)),
          alpha,
        ),
      (alpha) => Distribution.dirichlet(alpha).logDensity(value),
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
      (tape, vars) =>
        Autodiff.multivariateNormalCholeskyLogDensity(
          tape,
          [at(tape, vars, 0), at(tape, vars, 1)],
          [at(tape, vars, 2), at(tape, vars, 3)],
          [[at(tape, vars, 4)], [at(tape, vars, 5), at(tape, vars, 6)]],
        ),
      ([x0 = 0, x1 = 0, m0 = 0, m1 = 0, ...rest]) =>
        Distribution.multivariateNormal([m0, m1], covariance(rest)).logDensity([x0, x1]),
      [0.9, -0.4, 0.1, 0.3, 1.4, 0.6, 0.9],
    );
  });

  it("drives L-BFGS to the maximum-likelihood fit", () => {
    const data = [1.2, 0.4, 2.2, 1.9, 0.8, 1.5, 0.1];
    const nll = Autodiff.objective((tape, vars) =>
      tape.neg(
        tape.sum(
          data.map((datum) =>
            Autodiff.normalLogDensity(
              tape,
              callback(tape, datum),
              at(tape, vars, 0),
              tape.exp(at(tape, vars, 1)),
            ),
          ),
        ),
      ),
    );
    const fit = assertSuccess(Optimise.lbfgs(nll, [0, 0]));
    const mean = data.reduce((total, datum) => total + datum, 0) / data.length;
    const variance = data.reduce((total, datum) => total + (datum - mean) ** 2, 0) / data.length;
    assert.closeTo(fit.x[0] ?? Number.NaN, mean, 1e-7);
    assert.closeTo(Math.exp(2 * (fit.x[1] ?? Number.NaN)), variance, 1e-7);
  });

  it("reuses one tape across evaluations", () => {
    const autodiff = Autodiff.make();
    const run = (variance: number) => {
      autodiff.reset();
      const firstVar = autodiff.variable(variance);
      const secondVar = autodiff.sum(
        Array.makeBy(1000, (index) => autodiff.scale(autodiff.sin(firstVar), index)),
      );
      return autodiff.gradient(secondVar, [firstVar])[0];
    };
    const first = run(0.3);
    assert.closeTo(run(0.3) ?? Number.NaN, first ?? Number.NaN, 0);
    assert.closeTo(first ?? Number.NaN, Math.cos(0.3) * 499_500, 1e-8);
  });
});
