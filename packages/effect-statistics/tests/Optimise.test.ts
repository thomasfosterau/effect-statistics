import { assert, describe, it } from "@effect/vitest";
import * as Array from "effect/Array";
import * as Result from "effect/Result";
import * as Linalg from "../src/Linalg.ts";
import * as Optimise from "../src/Optimise.ts";
import * as Special from "../src/Special.ts";
import { assertSuccess } from "./helpers/result.ts";
import { seeded } from "./helpers/source.ts";

const rosenbrockValue = (x: ArrayLike<number>) =>
  Array.reduce(Array.range(0, x.length - 2), 0, (s, i) => {
    const a = x[i] ?? 0;
    const b = x[i + 1] ?? 0;
    return s + 100 * (b - a * a) ** 2 + (1 - a) ** 2;
  });

const rosenbrock: Optimise.Objective = (x, g) => {
  g.fill(0);
  Array.forEach(Array.range(0, x.length - 2), (i) => {
    const a = x[i] ?? 0;
    const b = x[i + 1] ?? 0;
    g[i] = (g[i] ?? 0) - 400 * a * (b - a * a) - 2 * (1 - a);
    g[i + 1] = (g[i + 1] ?? 0) + 200 * (b - a * a);
  });
  return rosenbrockValue(x);
};

const rosenbrock2: Optimise.SecondOrderObjective = (x, g, h) => {
  const a = x[0] ?? 0;
  const b = x[1] ?? 0;
  h[0] = 1200 * a * a - 400 * b + 2;
  h[1] = -400 * a;
  h[2] = -400 * a;
  h[3] = 200;
  return rosenbrock(x, g);
};

const assertNear = (actual: ArrayLike<number>, expected: ArrayLike<number>, tolerance: number) =>
  Array.forEach(globalThis.Array.from(expected), (e, i) =>
    assert.closeTo(actual[i] ?? Number.NaN, e, tolerance, `entry ${i}`),
  );

/** A logistic regression's negative log-likelihood, with its gradient and Hessian. */
const logistic = (rows: ReadonlyArray<ReadonlyArray<number>>, ys: ReadonlyArray<number>) => {
  const p = rows[0]?.length ?? 0;
  const objective: Optimise.SecondOrderObjective = (beta, g, h) => {
    g.fill(0);
    h.fill(0);
    return Array.reduce(Array.zip(rows, ys), 0, (nll, [row, y]) => {
      const eta = Array.reduce(row, 0, (s, v, j) => s + v * (beta[j] ?? 0));
      const mu = Special.expit(eta);
      Array.forEach(row, (v, j) => {
        g[j] = (g[j] ?? 0) + (mu - y) * v;
        Array.forEach(row, (u, k) => {
          h[j * p + k] = (h[j * p + k] ?? 0) + mu * (1 - mu) * v * u;
        });
      });
      return nll + Special.log1pExp(eta) - y * eta;
    });
  };
  return objective;
};

describe("Optimise", () => {
  it("Brent's method finds interior and edge minima", () => {
    const pi = assertSuccess(Optimise.brentMinimum(Math.cos, 3, 4));
    assert.closeTo(pi.x, Math.PI, 1e-7);
    assert.closeTo(pi.value, -1, 1e-15);
    const abs = assertSuccess(Optimise.brentMinimum((x) => Math.abs(x - 0.3), -2, 5));
    assert.closeTo(abs.x, 0.3, 1e-7);
    const edge = assertSuccess(Optimise.brentMinimum((x) => x, 0, 1));
    assert.isBelow(edge.x, 1e-7);
  });

  it("L-BFGS solves Rosenbrock in two and ten dimensions", () => {
    const two = assertSuccess(Optimise.lbfgs(rosenbrock, [-1.2, 1]));
    assertNear(two.x, [1, 1], 1e-7);
    const ten = assertSuccess(
      Optimise.lbfgs(
        rosenbrock,
        Array.makeBy(10, (i) => (i % 2 ? 1 : -1.2)),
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
    const m = assertSuccess(Optimise.newton(rosenbrock2, [-1.2, 1]));
    assertNear(m.x, [1, 1], 1e-9);
    assert.closeTo(Linalg.get(m.hessian, 0, 0), 802, 1e-6);
    // At (0, 1) the Hessian has a negative eigenvalue.
    assertNear(assertSuccess(Optimise.newton(rosenbrock2, [0, 1])).x, [1, 1], 1e-9);
  });

  it("Nelder–Mead finds Rosenbrock's minimum without derivatives", () => {
    const m = assertSuccess(Optimise.nelderMead(rosenbrockValue, [-1.2, 1], { tolerance: 1e-10 }));
    assertNear(m.x, [1, 1], 1e-6);
  });

  it("L-BFGS and Newton agree on a logistic likelihood", () => {
    const source = seeded(3);
    const rows = Array.makeBy(400, () => [1, source.nextDouble() * 4 - 2, source.nextDouble()]);
    const ys = Array.map(rows, ([, a = 0, b = 0]) =>
      source.nextDouble() < Special.expit(-0.5 + 1.3 * a - 2 * b) ? 1 : 0,
    );
    const second = logistic(rows, ys);
    const first: Optimise.Objective = (x, g) => second(x, g, new Float64Array(9));
    const viaNewton = assertSuccess(Optimise.newton(second, [0, 0, 0]));
    const viaLbfgs = assertSuccess(Optimise.lbfgs(first, [0, 0, 0]));
    assertNear(viaLbfgs.x, viaNewton.x, 1e-6);
    assert.isBelow(viaNewton.iterations, 10);
    // The numerical derivatives agree with the analytic ones there.
    const value = (x: Float64Array) => second(x, new Float64Array(3), new Float64Array(9));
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
      (x, g) => {
        g[0] = -1;
        return -(x[0] ?? 0);
      },
      [0],
    );
    assert.isTrue(Result.isFailure(unbounded));
    const nan = Optimise.nelderMead(() => Number.NaN, [1, 2]);
    assert.isTrue(Result.isFailure(nan));
  });
});
