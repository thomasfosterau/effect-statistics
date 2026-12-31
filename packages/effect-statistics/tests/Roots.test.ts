import { assert, describe, it } from "@effect/vitest";
import * as Array from "effect/Array";
import * as Result from "effect/Result";
import * as Roots from "../src/Roots.ts";
import { assertSuccess } from "./helpers/result.ts";

/** The standard hard cases for bracketing solvers (from Brent's and Alefeld–Potra–Shi's test sets). */
const hard: ReadonlyArray<readonly [string, (x: number) => number, number, number, number]> = [
  ["cubic", (value) => value ** 3 - 2 * value - 5, 2, 3, 2.0945514815423265],
  ["flat at the root", (value) => (value - 1) ** 3, 0, 3, 1],
  ["steep exponential", (value) => Math.exp(20 * value) - 1e5, 0, 1, Math.log(1e5) / 20],
  [
    "discontinuous sign",
    (value) => (value < 0.3 ? -1 : 1) * (Math.abs(value - 0.3) + 1e-12),
    0,
    1,
    0.3,
  ],
  ["Kepler", (value) => value - 0.9 * Math.sin(value) - 0.5, 0, 3, 1.384412720202163],
  ["high power", (value) => value ** 19 - 0.5, 0, 1, 0.5 ** (1 / 19)],
];

describe("Roots", () => {
  it("brent converges on the standard hard cases, usually faster than bisection", () =>
    Array.forEach(hard, ([name, transform, lo, hi, expected]) => {
      const brent = assertSuccess(Roots.brent(transform, lo, hi, { tolerance: 1e-14 }));
      const bisection = assertSuccess(Roots.bisection(transform, lo, hi, { tolerance: 1e-14 }));
      // A triple root leaves a flat valley about the cube root of ε wide.
      const tolerance = name === "flat at the root" ? 1e-5 : 1e-12;
      assert.closeTo(brent.root, expected, tolerance, `brent: ${name}`);
      assert.closeTo(bisection.root, expected, tolerance, `bisection: ${name}`);
      // Brent's worst case is a few times bisection's; a triple root is close to it.
      assert.isAtMost(
        brent.iterations,
        name === "flat at the root" ? 4 * bisection.iterations : bisection.iterations,
        name,
      );
    }));

  it("fixed points, and the failures", () => {
    assert.closeTo(assertSuccess(Roots.fixedPoint(Math.cos, 1)).root, 0.7390851332151607, 1e-11);
    const diverging = Roots.fixedPoint((value) => 2 * value + 1, 1, { maxIterations: 10 });
    assert.isTrue(Result.isFailure(diverging));
    const unbracketed = Roots.brent((value) => value * value + 1, -1, 1);
    assert.isTrue(
      Result.isFailure(unbracketed) && unbracketed.failure._tag === "NotBracketedError",
    );
    const short = Roots.bisection(Math.cos, 0, 3, { maxIterations: 3 });
    assert.isTrue(Result.isFailure(short) && short.failure._tag === "NoConvergenceError");
    assert.strictEqual(assertSuccess(Roots.brent((value) => value - 2, 2, 5)).root, 2);
  });
});
