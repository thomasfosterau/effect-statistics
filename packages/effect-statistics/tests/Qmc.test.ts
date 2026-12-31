import { assert, describe, it } from "@effect/vitest";
import * as Array from "effect/Array";
import * as MonteCarlo from "../src/MonteCarlo.ts";
import * as Qmc from "../src/Qmc.ts";
import fx from "./fixtures/qmc.json" with { type: "json" };
import { seeded } from "./helpers/source.ts";

const assertAll = (actual: ArrayLike<number>, expected: ReadonlyArray<number>, label: string) => {
  assert.strictEqual(actual.length, expected.length, `${label} length`);
  Array.forEach(expected, (exponent, index) =>
    assert.closeTo(actual[index] ?? Number.NaN, exponent, 1e-15, `${label} ${index}`),
  );
};

describe("sequences", () => {
  it("Sobol matches SciPy, from any starting point and in high dimensions", () => {
    assertAll(Qmc.sobol(6).points(0, 64), Array.flatten(fx.sobol), "sobol");
    assertAll(Qmc.sobol(6).points(37, 10), Array.flatten(fx.sobol.slice(37, 47)), "from 37");
    const high = Qmc.sobol(1024).points(0, 8);
    assertAll(
      Array.flatMap(Array.range(0, 7), (row) =>
        globalThis.Array.from(high.subarray(row * 1024 + 1019, row * 1024 + 1024)),
      ),
      Array.flatten(fx.sobolHigh),
      "dimensions 1019–1023",
    );
  });

  it("scrambled Sobol keeps one point per elementary interval", () => {
    const points = Qmc.sobol(3, { scramble: seeded(23) }).points(0, 256);
    Array.forEach([0, 1, 2], (dimensions) => {
      const cells = new Int32Array(256);
      Array.forEach(Array.range(0, 255), (row) => {
        const whole = Math.floor((points[row * 3 + dimensions] ?? 0) * 256);
        cells[whole] = (cells[whole] ?? 0) + 1;
      });
      assert.isTrue(
        Array.every(globalThis.Array.from(cells), (code) => code === 1),
        `dimension ${dimensions}`,
      );
    });
    assert.notDeepEqual(globalThis.Array.from(points.subarray(0, 3)), [0, 0, 0]);
  });

  it("Halton matches SciPy", () =>
    assertAll(Qmc.halton(5).points(0, 30), Array.flatten(fx.halton), "halton"));

  it("a Latin hypercube puts one point in each stratum of each dimension", () => {
    const points = Qmc.latinHypercube(20, 4, seeded(1));
    Array.forEach([0, 1, 2, 3], (dimensions) => {
      const strata = Array.sort(
        Array.map(Array.range(0, 19), (row) =>
          Math.floor((points[row * 4 + dimensions] ?? 0) * 20),
        ),
        (left: number, right: number) => (left < right ? -1 : left > right ? 1 : 0),
      );
      assert.deepStrictEqual(strata, Array.range(0, 19));
    });
  });
});

it("discrepancies match SciPy", () => {
  const points = Float64Array.from(Array.flatten(fx.points));
  const methods = { CD: "centered", WD: "wrapAround", MD: "mixture", "L2-star": "l2Star" } as const;
  Array.forEach(["CD", "WD", "MD", "L2-star"] as const, (key) =>
    assert.closeTo(Qmc.discrepancy(points, 3, methods[key]), fx.discrepancy[key], 1e-13, key),
  );
  assert.isBelow(Qmc.discrepancy(Qmc.sobol(3).points(0, 64), 3), Qmc.discrepancy(points, 3));
});

describe("variance reduction on ∫₀¹ eᵘ du = e − 1", () => {
  const truth = Math.E - 1;
  const run = (stream: (draw: number) => { nextDouble(): number }, draws: number) =>
    MonteCarlo.run({
      draws,
      parameters: ["f"],
      stream,
      step: (source, out) => {
        out[0] = Math.exp(source.nextDouble());
      },
    }).data;
  const error = (values: Float64Array) =>
    Math.abs(
      Array.reduce(globalThis.Array.from(values), 0, (total, variance) => total + variance) /
        values.length -
        truth,
    );
  // Plain Monte Carlo's standard error with 4096 draws: √(var eᵁ / n).
  const plainSe = Math.sqrt(((Math.E ** 2 - 1) / 2 - truth ** 2) / 4096);

  it("quasi-Monte Carlo, antithetic and stratified draws beat plain Monte Carlo", () => {
    assert.isBelow(error(run(seeded, 4096)), 4 * plainSe);
    assert.isBelow(
      error(run(Qmc.stream(Qmc.sobol(1, { scramble: seeded(5) })), 4096)),
      plainSe / 100,
    );
    assert.isBelow(error(run(MonteCarlo.antithetic(seeded), 4096)), plainSe / 3);
    assert.isBelow(error(run(MonteCarlo.stratified(seeded, 4096), 4096)), plainSe / 100);
  });

  it("a control variate shrinks the standard error", () => {
    const sources = Array.map(Array.range(0, 4095), (row) => seeded(row).nextDouble());
    const values = Array.map(sources, Math.exp);
    const cv = MonteCarlo.controlVariate(values, sources, 0.5);
    assert.closeTo(cv.estimate, truth, 4 * cv.standardError);
    assert.isBelow(cv.standardError, plainSe / 5);
  });

  it("importance sampling reweights a proposal to the target", () => {
    // Target uniform on [0, 1]; proposal with density 2u, drawn as √U.
    const draws = Array.map(Array.range(0, 9999), (row) => Math.sqrt(seeded(row).nextDouble()));
    const result = MonteCarlo.importance(
      Array.map(draws, Math.exp),
      Array.map(draws, (draw) => -Math.log(2 * draw)),
    );
    assert.closeTo(result.estimate, truth, 4 * result.standardError);
    assert.isBelow(result.effectiveSampleSize, 10_000);
  });
});

it("a stream refuses coordinates its point lacks", () => {
  const source = Qmc.stream(Qmc.sobol(1))(3);
  source.nextDouble();
  assert.throws(() => source.nextDouble(), Qmc.QmcError);
});
