import { assert, describe, it } from "@effect/vitest";
import * as Array from "effect/Array";
import * as Result from "effect/Result";
import * as Linalg from "../src/Linalg.ts";
import * as Optimise from "../src/Optimise.ts";
import * as Special from "../src/Special.ts";
import { assertSuccess } from "./helpers/result.ts";
import { seeded } from "./helpers/source.ts";

const rosenbrockValue = (design: ArrayLike<number>) =>
  Array.reduce(Array.range(0, design.length - 2), 0, (total, row) => {
    const first = design[row] ?? 0;
    const second = design[row + 1] ?? 0;
    return total + 100 * (second - first * first) ** 2 + (1 - first) ** 2;
  });

const rosenbrock: Optimise.Objective = (design, gradient) => {
  gradient.fill(0);
  Array.forEach(Array.range(0, design.length - 2), (row) => {
    const first = design[row] ?? 0;
    const second = design[row + 1] ?? 0;
    gradient[row] = (gradient[row] ?? 0) - 400 * first * (second - first * first) - 2 * (1 - first);
    gradient[row + 1] = (gradient[row + 1] ?? 0) + 200 * (second - first * first);
  });
  return rosenbrockValue(design);
};

const rosenbrock2: Optimise.SecondOrderObjective = (design, gradient, h) => {
  const first = design[0] ?? 0;
  const second = design[1] ?? 0;
  h[0] = 1200 * first * first - 400 * second + 2;
  h[1] = -400 * first;
  h[2] = -400 * first;
  h[3] = 200;
  return rosenbrock(design, gradient);
};

const assertNear = (actual: ArrayLike<number>, expected: ArrayLike<number>, tolerance: number) =>
  Array.forEach(globalThis.Array.from(expected), (exponent, index) =>
    assert.closeTo(actual[index] ?? Number.NaN, exponent, tolerance, `entry ${index}`),
  );

/** A logistic regression's negative log-likelihood, with its gradient and Hessian. */
const logistic = (rows: ReadonlyArray<ReadonlyArray<number>>, ys: ReadonlyArray<number>) => {
  const length = rows[0]?.length ?? 0;
  const objective: Optimise.SecondOrderObjective = (beta, gradient, h) => {
    gradient.fill(0);
    h.fill(0);
    return Array.reduce(Array.zip(rows, ys), 0, (nll, [row, response]) => {
      const eta = Array.reduce(
        row,
        0,
        (total, variance, index) => total + variance * (beta[index] ?? 0),
      );
      const mu = Special.expit(eta);
      Array.forEach(row, (variance, index) => {
        gradient[index] = (gradient[index] ?? 0) + (mu - response) * variance;
        Array.forEach(row, (uniform, component) => {
          h[index * length + component] =
            (h[index * length + component] ?? 0) + mu * (1 - mu) * variance * uniform;
        });
      });
      return nll + Special.log1pExp(eta) - response * eta;
    });
  };
  return objective;
};

describe("Optimise", () => {
  it("Brent's method finds interior and edge minima", () => {
    const pi = assertSuccess(Optimise.brentMinimum(Math.cos, 3, 4));
    assert.closeTo(pi.x, Math.PI, 1e-7);
    assert.closeTo(pi.value, -1, 1e-15);
    const abs = assertSuccess(Optimise.brentMinimum((value) => Math.abs(value - 0.3), -2, 5));
    assert.closeTo(abs.x, 0.3, 1e-7);
    const edge = assertSuccess(Optimise.brentMinimum((value) => value, 0, 1));
    assert.isBelow(edge.x, 1e-7);
  });

  it("L-BFGS solves Rosenbrock in two and ten dimensions", () => {
    const two = assertSuccess(Optimise.lbfgs(rosenbrock, [-1.2, 1]));
    assertNear(two.x, [1, 1], 1e-7);
    const ten = assertSuccess(
      Optimise.lbfgs(
        rosenbrock,
        Array.makeBy(10, (row) => (row % 2 ? 1 : -1.2)),
      ),
    );
    assertNear(
      ten.x,
      Array.makeBy(10, () => 1),
      1e-6,
    );
    assert.isBelow(ten.iterations, 200);
  });

  it("Newton solves Rosenbrock, passing through an indefinite Hessian", () => {
    const newtonMinimum = assertSuccess(Optimise.newton(rosenbrock2, [-1.2, 1]));
    assertNear(newtonMinimum.x, [1, 1], 1e-9);
    assert.closeTo(Linalg.get(newtonMinimum.hessian, 0, 0), 802, 1e-6);
    // At (0, 1) the Hessian has a negative eigenvalue.
    assertNear(assertSuccess(Optimise.newton(rosenbrock2, [0, 1])).x, [1, 1], 1e-9);
  });

  it("Nelder–Mead finds Rosenbrock's minimum without derivatives", () => {
    const minimum = assertSuccess(
      Optimise.nelderMead(rosenbrockValue, [-1.2, 1], { tolerance: 1e-10 }),
    );
    assertNear(minimum.x, [1, 1], 1e-6);
  });

  it("L-BFGS and Newton agree on a logistic likelihood", () => {
    const source = seeded(3);
    const rows = Array.makeBy(400, () => [1, source.nextDouble() * 4 - 2, source.nextDouble()]);
    const ys = Array.map(rows, ([, amount = 0, innerSecond = 0]) =>
      source.nextDouble() < Special.expit(-0.5 + 1.3 * amount - 2 * innerSecond) ? 1 : 0,
    );
    const second = logistic(rows, ys);
    const first: Optimise.Objective = (design, gradient) =>
      second(design, gradient, new Float64Array(9));
    const viaNewton = assertSuccess(Optimise.newton(second, [0, 0, 0]));
    const viaLbfgs = assertSuccess(Optimise.lbfgs(first, [0, 0, 0]));
    assertNear(viaLbfgs.x, viaNewton.x, 1e-6);
    assert.isBelow(viaNewton.iterations, 10);
    // The numerical derivatives agree with the analytic ones there.
    const value = (design: Float64Array) =>
      second(design, new Float64Array(3), new Float64Array(9));
    assertNear(Optimise.numericalGradient(value, viaNewton.x), viaNewton.gradient, 1e-6);
    assertNear(
      Optimise.numericalHessian(value, viaNewton.x).data,
      viaNewton.hessian.data,
      1e-4 * Math.max(...viaNewton.hessian.data),
    );
  });

  it("stopping short is a typed failure", () => {
    const short = Optimise.lbfgs(rosenbrock, [-1.2, 1], { maxIterations: 3 });
    assert.isTrue(Result.isFailure(short));
    if (Result.isFailure(short)) assert.strictEqual(short.failure.reason, "maxIterations");
    const unbounded = Optimise.lbfgs(
      (design, gradient) => {
        gradient[0] = -1;
        return -(design[0] ?? 0);
      },
      [0],
    );
    assert.isTrue(Result.isFailure(unbounded));
    const nan = Optimise.nelderMead(() => Number.NaN, [1, 2]);
    assert.isTrue(Result.isFailure(nan));
  });
});
