import { assert, describe, it } from "@effect/vitest";
import * as Array from "effect/Array";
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
    Array.forEach(fixtures, (c) => {
      const d = Draws.fromChains(
        ["x"],
        Array.map(c.chains, (chain) => [chain]),
      );
      const [s] = Draws.summarise(d);
      if (s === undefined) return assert.fail("no summary");
      assertRelative(s.mean, c.mean, 1e-12, `${c.name} mean`);
      assertRelative(s.standardDeviation, c.sd, 1e-12, `${c.name} sd`);
      assertRelative(s.q5, c.q5, 1e-12, `${c.name} q5`);
      assertRelative(s.median, c.median, 1e-12, `${c.name} median`);
      assertRelative(s.q95, c.q95, 1e-12, `${c.name} q95`);
      assertRelative(s.rhat, c.rhat, 1e-10, `${c.name} rhat`);
      assertRelative(s.essBulk, c.essBulk, 1e-9, `${c.name} essBulk`);
      assertRelative(s.essTail, c.essTail, 1e-9, `${c.name} essTail`);
      assertRelative(s.mcseMean, c.mcseMean, 1e-9, `${c.name} mcseMean`);
    }));

  it("intervals, event probabilities and count distributions", () => {
    const d = Draws.fromRows(
      ["x"],
      Array.makeBy(101, (i) => [i]),
    );
    assert.deepStrictEqual(Draws.interval(d, "x", 0.9), [5, 95]);
    // The HDI of a right-skewed sample hugs the mode.
    const skewed = Draws.fromRows(
      ["y"],
      Array.makeBy(1000, (i) => [-Math.log(1 - (i + 0.5) / 1000)]),
    );
    const [lo, hi] = Draws.interval(skewed, "y", 0.9, "hdi");
    assert.isBelow(lo, 0.001);
    assert.closeTo(hi, -Math.log(0.1), 0.01);
    assert.strictEqual(
      Draws.probability(d, (r) => (r[0] ?? 0) >= 50),
      51 / 101,
    );
    const seats = Draws.countDistribution(d, (r) => Math.floor((r[0] ?? 0) / 25));
    assert.deepStrictEqual(
      globalThis.Array.from(seats, (p) => Math.round(p * 101)),
      [25, 25, 25, 25, 1],
    );
  });

  it("concatenates along draws and chains, and derives quantities", () => {
    const a = Draws.fromRows(
      ["x", "y"],
      [
        [1, 2],
        [3, 4],
      ],
    );
    const b = Draws.fromRows(["x", "y"], [[5, 6]]);
    assert.deepStrictEqual(globalThis.Array.from(Draws.concat([a, b]).data), [1, 2, 3, 4, 5, 6]);
    const chains = Draws.concat([a, a], "chains");
    assert.strictEqual(chains.chains, 2);
    assert.deepStrictEqual(globalThis.Array.from(Draws.values(chains, "y")), [2, 4, 2, 4]);
    const sum = Draws.derive(a, "sum", (r) => (r[0] ?? 0) + (r[1] ?? 0));
    assert.deepStrictEqual(globalThis.Array.from(Draws.values(sum, "sum")), [3, 7]);
    assert.throws(() => Draws.values(a, "z"), Draws.DrawsError);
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
    const n = run.draws;
    assert.isAtLeast(n, Math.floor(4 / 45 / 0.002 ** 2 / 2));
    assert.strictEqual(n % 500, 0);
    const [s] = Draws.summarise(run);
    assert.closeTo(s?.mean ?? 0, 1 / 3, 5 * 0.002);
    assert.isAtMost((s?.standardDeviation ?? 0) / Math.sqrt(n), 0.002);
    // The same simulation stopped by hand at the same size gives the same draws.
    assert.deepStrictEqual(
      MonteCarlo.run({
        parameters: ["u2"],
        draws: n,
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
