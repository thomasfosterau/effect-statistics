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
    assertRows("logGamma", fixtures.logGamma, (r) => Special.logGamma(r.x), value, 1e-13, 1);
    assertRows("digamma", fixtures.digamma, (r) => Special.digamma(r.x), value, 1e-13, 1);
    assertRows("trigamma", fixtures.trigamma, (r) => Special.trigamma(r.x), value, 1e-11);
    assertRows("logBeta", fixtures.logBeta, (r) => Special.logBeta(r.a, r.b), value, 1e-13, 1);
    assert.strictEqual(Special.gamma(6), 120);
    assert.closeTo(Special.gamma(0.5), Math.sqrt(Math.PI), 1e-14);
    assert.closeTo(Special.gamma(-0.5), -2 * Math.sqrt(Math.PI), 1e-13);
    assert.closeTo(Math.exp(Special.logChoose(50, 3)), 19600, 1e-8);
  });

  it("error functions and the normal quantile match reference values, tails included", () => {
    assertRows("erf", fixtures.erf, (r) => Special.erf(r.x), value, 1e-15);
    assertRows("erfc", fixtures.erfc, (r) => Special.erfc(r.x), value, 1e-14);
    assertRows(
      "normalQuantile",
      fixtures.normalQuantile,
      (r) => Special.normalQuantile(r.p),
      value,
      1e-14,
    );
    assertRows("erfInverse", fixtures.erfInverse, (r) => Special.erfInverse(r.x), value, 1e-14);
    assertRows("erfcInverse", fixtures.erfcInverse, (r) => Special.erfcInverse(r.x), value, 1e-14);
  });

  it("interleaving shapes gives the same incomplete gamma and beta values", () => {
    const xs = [0.05, 0.3, 0.7, 0.95];
    const beta = Array.map(xs, (x) => Special.betaI(2, 3, x));
    const gamma = Array.map(xs, (x) => Special.gammaP(5, 10 * x));
    // Each call switches shape, so a remembered ln B or ln Γ must never leak between them.
    Array.forEach(xs, (x, i) => {
      assert.closeTo(Special.betaI(3, 2, x), 1 - Special.betaI(2, 3, 1 - x, x), 1e-15);
      assert.strictEqual(Special.betaI(2, 3, x), beta[i]);
      assert.isAbove(Special.betaI(2, 4, x), Special.betaI(2, 3, x));
      assert.isAbove(Special.gammaP(0.5, x), 0);
      assert.strictEqual(Special.gammaP(5, 10 * x), gamma[i]);
    });
  });

  it("incomplete gamma and beta functions and their inverses match reference values", () => {
    assertRows(
      "gammaP",
      fixtures.gamma,
      (r) => Special.gammaP(r.a, r.x),
      (r) => r.p,
      1e-12,
    );
    assertRows(
      "gammaQ",
      fixtures.gamma,
      (r) => Special.gammaQ(r.a, r.x),
      (r) => r.q,
      1e-12,
    );
    assertRows(
      "gammaPInverse",
      fixtures.gammaInverse,
      (r) => Special.gammaPInverse(r.a, r.p),
      value,
      1e-12,
    );
    assertRows(
      "betaI",
      fixtures.beta,
      (r) => Special.betaI(r.a, r.b, r.x),
      (r) => r.p,
      1e-11,
    );
    // mpmath's complement, at 40 digits, loses everything below about 1e-35.
    assertRows(
      "betaIComplement",
      fixtures.beta.filter((r) => r.q > 1e-35),
      (r) => Special.betaIComplement(r.a, r.b, r.x),
      (r) => r.q,
      1e-11,
    );
    assertRows(
      "betaIInverse",
      fixtures.betaInverse,
      (r) => Special.betaIInverse(r.a, r.b, r.p),
      value,
      1e-12,
    );
  });

  it("inverses round-trip", () => {
    Array.forEach([0.3, 2, 40, 5000], (a) =>
      Array.forEach([1e-9, 0.2, 0.5, 0.9, 1 - 1e-6], (p) =>
        assert.closeTo(
          Special.gammaP(a, Special.gammaPInverse(a, p)),
          p,
          1e-12 * Math.max(p, 1e-3),
        ),
      ),
    );
    Array.forEach(
      [
        [0.3, 0.4],
        [2, 9],
        [400, 30],
      ] as const,
      ([a, b]) =>
        Array.forEach([1e-9, 0.2, 0.5, 0.9, 1 - 1e-6], (p) => {
          if (p <= 0.5)
            assert.closeTo(
              Special.betaI(a, b, Special.betaIInverse(a, b, p)),
              p,
              1e-12 * Math.max(p, 1e-3),
            );
          // The upper tail, through the complement, keeps its relative accuracy
          // wherever 1 − x is itself representable to that accuracy.
          const q = 1 - p;
          const x = Special.betaIInverse(a, b, p, q);
          if (1 - x > 1e-6) assert.closeTo(Special.betaIComplement(a, b, x) / q, 1, 1e-9);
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
