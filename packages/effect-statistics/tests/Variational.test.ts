import { assert, describe, it } from "@effect/vitest";
import * as Array from "effect/Array";
import * as Record from "effect/Record";
import * as Autodiff from "../src/Autodiff.ts";
import * as Draws from "../src/Draws.ts";
import * as Linalg from "../src/Linalg.ts";
import * as Variational from "../src/Variational.ts";
import { dogsPosterior, kidScore, type Posterior } from "./helpers/posteriordb.ts";
import fixtures from "./fixtures/posteriordb.json" with { type: "json" };
import { assertSuccess } from "./helpers/result.ts";
import { seeded } from "./helpers/source.ts";

/** A correlated, badly scaled normal: standard deviations 1, 2 and 0.5, correlations 0.8. */
const mean = [1, -2, 3];
const sd = [1, 2, 0.5];
const covariance = Linalg.fromRows(
  Array.makeBy(3, (i) => Array.makeBy(3, (j) => (sd[i] ?? 0) * (sd[j] ?? 0) * (i === j ? 1 : 0.8))),
);
const precision = assertSuccess(Linalg.inverse(covariance));

const gaussian: Variational.GradientLogDensity = (x, g) => {
  const r = Array.makeBy(3, (i) => (x[i] ?? 0) - (mean[i] ?? 0));
  const pr = Linalg.multiplyVector(precision, r);
  Array.forEach(Array.range(0, 2), (i) => {
    g[i] = -(pr[i] ?? 0);
  });
  return -0.5 * Array.reduce(r, 0, (s, ri, i) => s + ri * (pr[i] ?? 0));
};

const parameters = ["a", "b", "c"];

const assertClose = (label: string, actual: number, expected: number, tolerance: number) =>
  assert.closeTo(actual, expected, tolerance, `${label}: ${actual} vs ${expected}`);

/** Each posteriordb parameter's mean within `k` of its sd, and the sd within `relative`. */
const assertNearReference = (
  draws: Draws.Draws,
  posterior: Posterior,
  k: number,
  relative: number,
) => {
  const reference: Readonly<Record<string, { readonly mean: number; readonly sd: number }>> =
    fixtures[posterior.name].reference;
  Array.forEach(Record.toEntries(reference), ([name, expected]) => {
    const f = posterior.constrained[name];
    assert.isDefined(f, name);
    if (f === undefined) return;
    const [s] = Draws.summarise(Draws.derive(draws, name, f));
    assertClose(`${name} mean`, s?.mean ?? Number.NaN, expected.mean, k * expected.sd);
    assertClose(
      `${name} sd`,
      s?.standardDeviation ?? Number.NaN,
      expected.sd,
      relative * expected.sd,
    );
  });
};

describe("Variational", { timeout: 60_000 }, () => {
  it("full-rank ADVI recovers a normal posterior exactly, and mean-field its conditional variances", () => {
    const full = Variational.advi(gaussian, [0, 0, 0], {
      parameters,
      family: "fullRank",
      source: seeded(1),
    });
    const meanField = Variational.advi(gaussian, [0, 0, 0], { parameters, source: seeded(2) });
    Array.forEach(Array.range(0, 2), (i) => {
      assertClose(`full mean ${i}`, full.mean[i] ?? 0, mean[i] ?? 0, 0.05 * (sd[i] ?? 0));
      assertClose(
        `mean-field mean ${i}`,
        meanField.mean[i] ?? 0,
        mean[i] ?? 0,
        0.05 * (sd[i] ?? 0),
      );
      // Mean-field's variances are the precision's reciprocal diagonal, not the marginal variances.
      const conditional = 1 / Linalg.get(precision, i, i);
      assertClose(
        `mean-field var ${i}`,
        Linalg.get(meanField.covariance, i, i),
        conditional,
        0.1 * conditional,
      );
      Array.forEach(Array.range(0, 2), (j) => {
        const expected = Linalg.get(covariance, i, j);
        assertClose(
          `full cov ${i}${j}`,
          Linalg.get(full.covariance, i, j),
          expected,
          0.1 * Math.abs(expected),
        );
      });
    });
    // The full-rank family contains the posterior, so its ELBO is the log evidence and beats mean-field's.
    assert.isAbove(full.elbo, meanField.elbo);
    const [s] = Draws.summarise(full.draws);
    assertClose("draws' mean", s?.mean ?? 0, 1, 0.1);
  });

  it("full-rank ADVI matches posteriordb's dogs posterior", () => {
    const fit = Variational.advi(Autodiff.objective(dogsPosterior.logDensity), [0, 0, 0], {
      parameters: dogsPosterior.parameters,
      family: "fullRank",
      iterations: 3000,
      samples: 16,
      source: seeded(3),
    });
    assertNearReference(fit.draws, dogsPosterior, 0.15, 0.15);
  });

  it("Pathfinder recovers a normal posterior from a distant start", () => {
    const fit = Variational.pathfinder(gaussian, [10, 10, -10], {
      parameters,
      pathElboDraws: 100,
      source: seeded(4),
    });
    Array.forEach(Array.range(0, 2), (i) => {
      assertClose(`mean ${i}`, fit.mean[i] ?? 0, mean[i] ?? 0, 0.1 * (sd[i] ?? 0));
      Array.forEach(Array.range(0, 2), (j) => {
        const expected = Linalg.get(covariance, i, j);
        assertClose(
          `cov ${i}${j}`,
          Linalg.get(fit.covariance, i, j),
          expected,
          0.15 * Math.abs(expected),
        );
      });
    });
    assert.isAbove(fit.approximations, 1);
  });

  it("Pathfinder approximates posteriordb's kid IQ posterior", () => {
    const fit = Variational.pathfinder(Autodiff.objective(kidScore.logDensity), [0, 0, 0], {
      parameters: kidScore.parameters,
      source: seeded(5),
    });
    assertNearReference(fit.draws, kidScore, 0.15, 0.2);
  });

  it("rejects a start of the wrong length", () => {
    assert.throws(() => Variational.advi(gaussian, [0, 0], { parameters, source: seeded(6) }));
  });
});
