import { assert, describe, it } from "@effect/vitest";
import * as Array from "effect/Array";
import * as Special from "../src/Special.ts";
import fixtures from "./fixtures/special.json" with { type: "json" };

/** Relative error, measured against `max(|expected|, floor)` so values near a root use absolute error. */
const error = (actual: number, expected: number, floor: number) =>
  actual === expected ? 0 : Math.abs(actual - expected) / Math.max(Math.abs(expected), floor);

/**
 * Every row's error is within `tolerance`. Rows whose reference underflows
 * below `1e-290` are skipped: SciPy and mpmath disagree with each other there.
 */
const assertRows = <Row extends object>(
  name: string,
  rows: ReadonlyArray<Row>,
  actual: (row: Row) => number,
  expected: (row: Row) => number,
  tolerance: number,
  floor = 1e-300,
) =>
  Array.forEach(rows, (row) => {
    const want = expected(row);
    if (want !== 0 && Math.abs(want) < 1e-290) return;
    const got = actual(row);
    assert.isAtMost(error(got, want, floor), tolerance, `${name}: got ${got}, expected ${want}`);
  });

const value = (row: { readonly value: number }) => row.value;

describe("Special", () => {
  it("gamma family matches reference values", () => {
    assertRows(
      "logGamma",
      fixtures.logGamma,
      (result) => Special.logGamma(result.x),
      value,
      1e-13,
      1,
    );
    assertRows("digamma", fixtures.digamma, (result) => Special.digamma(result.x), value, 1e-13, 1);
    assertRows("trigamma", fixtures.trigamma, (result) => Special.trigamma(result.x), value, 1e-11);
    assertRows(
      "logBeta",
      fixtures.logBeta,
      (result) => Special.logBeta(result.a, result.b),
      value,
      1e-13,
      1,
    );
    assert.strictEqual(Special.gamma(6), 120);
    assert.closeTo(Special.gamma(0.5), Math.sqrt(Math.PI), 1e-14);
    assert.closeTo(Special.gamma(-0.5), -2 * Math.sqrt(Math.PI), 1e-13);
    assert.closeTo(Math.exp(Special.logChoose(50, 3)), 19600, 1e-8);
  });

  it("error functions and the normal quantile match reference values, tails included", () => {
    assertRows("erf", fixtures.erf, (result) => Special.erf(result.x), value, 1e-15);
    assertRows("erfc", fixtures.erfc, (result) => Special.erfc(result.x), value, 1e-14);
    assertRows(
      "normalQuantile",
      fixtures.normalQuantile,
      (result) => Special.normalQuantile(result.p),
      value,
      1e-14,
    );
    assertRows(
      "erfInverse",
      fixtures.erfInverse,
      (result) => Special.erfInverse(result.x),
      value,
      1e-14,
    );
    assertRows(
      "erfcInverse",
      fixtures.erfcInverse,
      (result) => Special.erfcInverse(result.x),
      value,
      1e-14,
    );
  });

  it("interleaving shapes gives the same incomplete gamma and beta values", () => {
    const xs = [0.05, 0.3, 0.7, 0.95];
    const beta = Array.map(xs, (amount) => Special.betaI(2, 3, amount));
    const gamma = Array.map(xs, (amount) => Special.gammaP(5, 10 * amount));
    // Each call switches shape, so a remembered ln B or ln Γ must never leak between them.
    Array.forEach(xs, (amount, index) => {
      assert.closeTo(
        Special.betaI(3, 2, amount),
        1 - Special.betaI(2, 3, 1 - amount, amount),
        1e-15,
      );
      assert.strictEqual(Special.betaI(2, 3, amount), beta[index]);
      assert.isAbove(Special.betaI(2, 4, amount), Special.betaI(2, 3, amount));
      assert.isAbove(Special.gammaP(0.5, amount), 0);
      assert.strictEqual(Special.gammaP(5, 10 * amount), gamma[index]);
    });
  });

  it("incomplete gamma and beta functions and their inverses match reference values", () => {
    assertRows(
      "gammaP",
      fixtures.gamma,
      (result) => Special.gammaP(result.a, result.x),
      (result) => result.p,
      1e-12,
    );
    assertRows(
      "gammaQ",
      fixtures.gamma,
      (result) => Special.gammaQ(result.a, result.x),
      (result) => result.q,
      1e-12,
    );
    assertRows(
      "gammaPInverse",
      fixtures.gammaInverse,
      (result) => Special.gammaPInverse(result.a, result.p),
      value,
      1e-12,
    );
    assertRows(
      "betaI",
      fixtures.beta,
      (result) => Special.betaI(result.a, result.b, result.x),
      (result) => result.p,
      1e-11,
    );
    // mpmath's complement, at 40 digits, loses everything below about 1e-35.
    assertRows(
      "betaIComplement",
      fixtures.beta.filter((result) => result.q > 1e-35),
      (result) => Special.betaIComplement(result.a, result.b, result.x),
      (result) => result.q,
      1e-11,
    );
    assertRows(
      "betaIInverse",
      fixtures.betaInverse,
      (result) => Special.betaIInverse(result.a, result.b, result.p),
      value,
      1e-12,
    );
  });

  it("inverses round-trip", () => {
    Array.forEach([0.3, 2, 40, 5000], (amount) =>
      Array.forEach([1e-9, 0.2, 0.5, 0.9, 1 - 1e-6], (probability) =>
        assert.closeTo(
          Special.gammaP(amount, Special.gammaPInverse(amount, probability)),
          probability,
          1e-12 * Math.max(probability, 1e-3),
        ),
      ),
    );
    Array.forEach(
      [
        [0.3, 0.4],
        [2, 9],
        [400, 30],
      ] as const,
      ([first, second]) =>
        Array.forEach([1e-9, 0.2, 0.5, 0.9, 1 - 1e-6], (probability) => {
          if (probability <= 0.5)
            assert.closeTo(
              Special.betaI(first, second, Special.betaIInverse(first, second, probability)),
              probability,
              1e-12 * Math.max(probability, 1e-3),
            );
          // The upper tail, through the complement, keeps its relative accuracy
          // wherever 1 − x is itself representable to that accuracy.
          const difference = 1 - probability;
          const amount = Special.betaIInverse(first, second, probability, difference);
          if (1 - amount > 1e-6)
            assert.closeTo(Special.betaIComplement(first, second, amount) / difference, 1, 1e-9);
        }),
    );
  });

  it("numerical helpers neither overflow nor lose small values", () => {
    assert.closeTo(Special.logSumExp([1000, 1000]), 1000 + Math.LN2, 1e-12);
    assert.closeTo(Special.logSumExp([-1000, -1000]), -1000 + Math.LN2, 1e-12);
    assert.strictEqual(Special.logSumExp([]), -Infinity);
    assert.strictEqual(Special.log1pExp(800), 800);
    assert.closeTo(Special.log1pExp(-800), 0, 1e-300);
    assert.closeTo(Special.log1pmx(1e-5) / (-0.5e-10 + 1e-15 / 3 - 2.5e-21), 1, 1e-12);
    assert.strictEqual(Special.expit(-800), 0);
    assert.closeTo(Special.logit(Special.expit(3.2)), 3.2, 1e-12);
  });
});
