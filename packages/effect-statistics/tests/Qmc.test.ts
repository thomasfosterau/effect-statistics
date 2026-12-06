import { assert, describe, it } from "@effect/vitest";
import * as Arr from "effect/Array";
import * as MonteCarlo from "../src/MonteCarlo.ts";
import * as Qmc from "../src/Qmc.ts";
import fx from "./fixtures/qmc.json" with { type: "json" };
import { seeded } from "./helpers/source.ts";

const assertAll = (actual: ArrayLike<number>, expected: ReadonlyArray<number>, label: string) => {
  assert.strictEqual(actual.length, expected.length, `${label} length`);
  Arr.forEach(expected, (e, i) =>
    assert.closeTo(actual[i] ?? Number.NaN, e, 1e-15, `${label} ${i}`),
  );
};

describe("sequences", () => {
  it("Sobol matches SciPy, from any starting point and in high dimensions", () => {
    assertAll(Qmc.sobol(6).points(0, 64), Arr.flatten(fx.sobol), "sobol");
    assertAll(Qmc.sobol(6).points(37, 10), Arr.flatten(fx.sobol.slice(37, 47)), "from 37");
    const high = Qmc.sobol(1024).points(0, 8);
    assertAll(
      Arr.flatMap(Arr.range(0, 7), (i) =>
        Array.from(high.subarray(i * 1024 + 1019, i * 1024 + 1024)),
      ),
      Arr.flatten(fx.sobolHigh),
      "dimensions 1019–1023",
    );
  });

  it("scrambled Sobol keeps one point per elementary interval", () => {
    const points = Qmc.sobol(3, { scramble: seeded(23) }).points(0, 256);
    Arr.forEach([0, 1, 2], (d) => {
      const cells = new Int32Array(256);
      Arr.forEach(Arr.range(0, 255), (i) => {
        const k = Math.floor((points[i * 3 + d] ?? 0) * 256);
        cells[k] = (cells[k] ?? 0) + 1;
      });
      assert.isTrue(
        Arr.every(Array.from(cells), (c) => c === 1),
        `dimension ${d}`,
      );
    });
    assert.notDeepEqual(Array.from(points.subarray(0, 3)), [0, 0, 0]);
  });

  it("Halton matches SciPy", () =>
    assertAll(Qmc.halton(5).points(0, 30), Arr.flatten(fx.halton), "halton"));

  it("a Latin hypercube puts one point in each stratum of each dimension", () => {
    const points = Qmc.latinHypercube(20, 4, seeded(1));
    Arr.forEach([0, 1, 2, 3], (d) => {
      const strata = Arr.sort(
        Arr.map(Arr.range(0, 19), (i) => Math.floor((points[i * 4 + d] ?? 0) * 20)),
        (a: number, b: number) => (a < b ? -1 : a > b ? 1 : 0),
      );
      assert.deepStrictEqual(strata, Arr.range(0, 19));
    });
  });
});

it("discrepancies match SciPy", () => {
  const points = Float64Array.from(Arr.flatten(fx.points));
  const methods = { CD: "centered", WD: "wrapAround", MD: "mixture", "L2-star": "l2Star" } as const;
  Arr.forEach(["CD", "WD", "MD", "L2-star"] as const, (key) =>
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
    Math.abs(Arr.reduce(Array.from(values), 0, (s, v) => s + v) / values.length - truth);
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
    const sources = Arr.map(Arr.range(0, 4095), (i) => seeded(i).nextDouble());
    const values = Arr.map(sources, Math.exp);
    const cv = MonteCarlo.controlVariate(values, sources, 0.5);
    assert.closeTo(cv.estimate, truth, 4 * cv.standardError);
    assert.isBelow(cv.standardError, plainSe / 5);
  });

  it("importance sampling reweights a proposal to the target", () => {
    // Target uniform on [0, 1]; proposal with density 2u, drawn as √U.
    const draws = Arr.map(Arr.range(0, 9999), (i) => Math.sqrt(seeded(i).nextDouble()));
    const result = MonteCarlo.importance(
      Arr.map(draws, Math.exp),
      Arr.map(draws, (u) => -Math.log(2 * u)),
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
