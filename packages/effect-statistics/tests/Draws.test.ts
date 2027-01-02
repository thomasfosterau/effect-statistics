import { assert, describe, it } from "@effect/vitest";
import * as Array from "effect/Array";
import * as Record from "effect/Record";
import * as Result from "effect/Result";
import * as Distribution from "../src/Distribution.ts";
import * as Draws from "../src/Draws.ts";
import * as MonteCarlo from "../src/MonteCarlo.ts";
import fixtures from "./fixtures/draws.json" with { type: "json" };
import { assertSuccess } from "./helpers/result.ts";
import { seeded } from "./helpers/source.ts";

const assertRelative = (actual: number, expected: number, tolerance: number, label: string) =>
  assert.isAtMost(
    Math.abs(actual - expected),
    tolerance * Math.max(1, Math.abs(expected)),
    `${label}: ${actual} vs ${expected}`,
  );

describe("Draws", () => {
  it("diagnostics match R's posterior::summarise_draws", () =>
    Array.forEach(fixtures, (fixture) => {
      const chains = Draws.fromChains(
        ["x"],
        Array.map(fixture.chains, (chain) => [chain]),
      );
      const [source] = Draws.summarise(chains);
      if (source === undefined) {
        assert.fail("no summary");
        return;
      }
      assertRelative(source.mean, fixture.mean, 1e-12, `${fixture.name} mean`);
      assertRelative(source.standardDeviation, fixture.sd, 1e-12, `${fixture.name} sd`);
      assertRelative(source.q5, fixture.q5, 1e-12, `${fixture.name} q5`);
      assertRelative(source.median, fixture.median, 1e-12, `${fixture.name} median`);
      assertRelative(source.q95, fixture.q95, 1e-12, `${fixture.name} q95`);
      assertRelative(source.rhat, fixture.rhat, 1e-10, `${fixture.name} rhat`);
      assertRelative(source.essBulk, fixture.essBulk, 1e-9, `${fixture.name} essBulk`);
      assertRelative(source.essTail, fixture.essTail, 1e-9, `${fixture.name} essTail`);
      assertRelative(source.mcseMean, fixture.mcseMean, 1e-9, `${fixture.name} mcseMean`);
    }));

  it("summarise agrees exactly with each diagnostic alone, for even and odd chains and for ties", () => {
    const source = seeded(11);
    Array.forEach([40, 41], (length) => {
      const chains = Array.makeBy(3, () => [
        Array.makeBy(length, () => source.nextDouble()),
        Array.makeBy(length, () => Math.floor(source.nextDouble() * 4)),
      ]);
      const draws = Draws.fromChains(["continuous", "tied"], chains);
      Array.forEach(Draws.summarise(draws), (summary) => {
        const { parameter } = summary;
        assert.deepStrictEqual(
          [summary.rhat, summary.essBulk, summary.essTail, summary.mcseMean],
          [
            Draws.rhat(draws, parameter),
            Draws.essBulk(draws, parameter),
            Draws.essTail(draws, parameter),
            Draws.mcseMean(draws, parameter),
          ],
          `${parameter}, ${length} draws`,
        );
      });
    });
  });

  const uniforms = (length: number) => {
    const source = seeded(164);
    return Array.makeBy(2, () => Array.makeBy(length, () => source.nextDouble()));
  };

  /** Two chains of uniforms with one draw replaced. */
  const contaminated = (length: number, chain: number, position: number, value: number) =>
    Draws.fromChains(
      ["x"],
      Array.map(uniforms(length), (draws, index) => [
        Array.map(draws, (draw, row) => (index === chain && row === position ? value : draw)),
      ]),
    );

  // 50 is the middle draw of 101, which splitting the chains drops.
  const positions = Array.cartesian([0, 1], [0, 37, 50, 100]);

  it("a NaN in any position of any chain makes every field of the summary NaN", () =>
    Array.forEach(positions, ([chain, position]) => {
      const draws = contaminated(101, chain, position, Number.NaN);
      const [summary] = Draws.summarise(draws);
      if (summary === undefined) assert.fail("no summary");
      const { parameter, ...fields } = summary;
      assert.strictEqual(parameter, "x");
      Array.forEach(Record.toEntries(fields), ([field, value]) =>
        assert.isNaN(value, `${field}, draw ${position} of chain ${chain}`),
      );
      assert.isNaN(Draws.rhat(draws, "x"));
      assert.isNaN(Draws.essBulk(draws, "x"));
      assert.isNaN(Draws.essTail(draws, "x"));
      assert.deepStrictEqual(Draws.interval(draws, "x"), [Number.NaN, Number.NaN]);
      assert.deepStrictEqual(Draws.interval(draws, "x", 0.9, "hdi"), [Number.NaN, Number.NaN]);
    }));

  it("an infinite draw makes the diagnostics NaN but is ordered by the quantiles", () =>
    Array.forEach(
      Array.cartesian(positions, [Infinity, -Infinity]),
      ([[chain, position], value]) => {
        const draws = contaminated(101, chain, position, value);
        const [summary] = Draws.summarise(draws);
        if (summary === undefined) assert.fail("no summary");
        assert.strictEqual(summary.mean, value);
        assert.deepStrictEqual(
          [summary.rhat, summary.essBulk, summary.essTail, summary.mcseMean],
          Array.replicate(Number.NaN, 4),
        );
        assert.isNaN(Draws.rhat(draws, "x"));
        assert.isNaN(Draws.essBulk(draws, "x"));
        assert.isNaN(Draws.essTail(draws, "x"));
        // So large a finite draw has the same rank as the infinity.
        const [finite] = Draws.summarise(
          contaminated(101, chain, position, Math.sign(value) * 1e9),
        );
        assert.deepStrictEqual(
          [summary.q5, summary.median, summary.q95],
          [finite?.q5, finite?.median, finite?.q95],
        );
      },
    ));

  it("intervals, event probabilities and count distributions", () => {
    const rows = Draws.fromRows(
      ["x"],
      Array.makeBy(101, (row) => [row]),
    );
    assert.deepStrictEqual(Draws.interval(rows, "x", 0.9), [5, 95]);
    // The HDI of a right-skewed sample hugs the mode.
    const skewed = Draws.fromRows(
      ["y"],
      Array.makeBy(1000, (row) => [-Math.log(1 - (row + 0.5) / 1000)]),
    );
    const [lo, hi] = Draws.interval(skewed, "y", 0.9, "hdi");
    assert.isBelow(lo, 0.001);
    assert.closeTo(hi, -Math.log(0.1), 0.01);
    assert.strictEqual(
      Draws.probability(rows, (residuals) => (residuals[0] ?? 0) >= 50),
      51 / 101,
    );
    const seats = Draws.countDistribution(rows, (residuals) =>
      Math.floor((residuals[0] ?? 0) / 25),
    );
    assert.deepStrictEqual(
      globalThis.Array.from(seats, (index) => Math.round(index * 101)),
      [25, 25, 25, 25, 1],
    );
  });

  it("concatenates along draws and chains, and derives quantities", () => {
    const firstRows = Draws.fromRows(
      ["x", "y"],
      [
        [1, 2],
        [3, 4],
      ],
    );
    const secondRows = Draws.fromRows(["x", "y"], [[5, 6]]);
    assert.deepStrictEqual(
      globalThis.Array.from(Draws.concat([firstRows, secondRows]).data),
      [1, 2, 3, 4, 5, 6],
    );
    const chains = Draws.concat([firstRows, firstRows], "chains");
    assert.strictEqual(chains.chains, 2);
    assert.deepStrictEqual(globalThis.Array.from(Draws.values(chains, "y")), [2, 4, 2, 4]);
    const sum = Draws.derive(
      firstRows,
      "sum",
      (residuals) => (residuals[0] ?? 0) + (residuals[1] ?? 0),
    );
    assert.deepStrictEqual(globalThis.Array.from(Draws.values(sum, "sum")), [3, 7]);
    assert.throws(() => Draws.values(firstRows, "z"), Draws.DrawsError);
  });
});

/** A stream keyed by the draw alone. */
const stream = (draw: number) => seeded(1_000_003 * draw + 17);

describe("MonteCarlo", () => {
  const simulation: MonteCarlo.Simulation = {
    parameters: ["seats", "share"],
    stream,
    step: (source, out) => {
      const share = Distribution.normal(0.5, 0.03).sample(source);
      out[0] = Distribution.binomial(150, share).sample(source);
      out[1] = share;
    },
  };

  it("a run split into slices equals the whole run", () => {
    const whole = MonteCarlo.run({ ...simulation, draws: 1000 });
    const slices = Draws.concat(
      Array.map([0, 250, 500, 750], (from) => MonteCarlo.run({ ...simulation, draws: 250, from })),
    );
    assert.deepStrictEqual(slices.data, whole.data);
  });

  it("stops at the requested standard error, on a known integral", () => {
    // E[U²] = 1/3, with sd √(4/45).
    const run = assertSuccess(
      MonteCarlo.runUntil({
        parameters: ["u2"],
        parameter: "u2",
        standardError: 0.002,
        batch: 500,
        stream,
        step: (source, out) => {
          out[0] = source.nextDouble() ** 2;
        },
      }),
    );
    const draws = run.draws;
    assert.isAtLeast(draws, Math.floor(4 / 45 / 0.002 ** 2 / 2));
    assert.strictEqual(draws % 500, 0);
    const [value] = Draws.summarise(run);
    assert.closeTo(value?.mean ?? 0, 1 / 3, 5 * 0.002);
    assert.isAtMost((value?.standardDeviation ?? 0) / Math.sqrt(draws), 0.002);
    // The same simulation stopped by hand at the same size gives the same draws.
    assert.deepStrictEqual(
      MonteCarlo.run({
        parameters: ["u2"],
        draws,
        stream,
        step: (source, out) => {
          out[0] = source.nextDouble() ** 2;
        },
      }).data,
      run.data,
    );
    const never = MonteCarlo.runUntil({
      ...simulation,
      parameter: "seats",
      standardError: 1e-9,
      maxDraws: 2000,
    });
    assert.isTrue(Result.isFailure(never));
  });
});
