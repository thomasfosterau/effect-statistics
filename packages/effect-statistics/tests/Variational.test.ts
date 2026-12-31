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
  Array.makeBy(3, (row) =>
    Array.makeBy(
      3,
      (innerIndex) => (sd[row] ?? 0) * (sd[innerIndex] ?? 0) * (row === innerIndex ? 1 : 0.8),
    ),
  ),
);
const precision = assertSuccess(Linalg.inverse(covariance));

const gaussian: Variational.GradientLogDensity = (position, gradient) => {
  const makeByResult = Array.makeBy(3, (row) => (position[row] ?? 0) - (mean[row] ?? 0));
  const pr = Linalg.multiplyVector(precision, makeByResult);
  Array.forEach(Array.range(0, 2), (row) => {
    gradient[row] = -(pr[row] ?? 0);
  });
  return -0.5 * Array.reduce(makeByResult, 0, (total, ri, index) => total + ri * (pr[index] ?? 0));
};

const parameters = ["a", "b", "c"];

const assertClose = (label: string, actual: number, expected: number, tolerance: number) =>
  assert.closeTo(actual, expected, tolerance, `${label}: ${actual} vs ${expected}`);

/** Each posteriordb parameter's mean within `count` of its sd, and the sd within `relative`. */
const assertNearReference = (
  draws: Draws.Draws,
  posterior: Posterior,
  count: number,
  relative: number,
) => {
  const reference: Readonly<Record<string, { readonly mean: number; readonly sd: number }>> =
    fixtures[posterior.name].reference;
  Array.forEach(Record.toEntries(reference), ([name, expected]) => {
    const constrainedEntry = posterior.constrained[name];
    assert.isDefined(constrainedEntry, name);
    if (constrainedEntry === undefined) return;
    const [source] = Draws.summarise(Draws.derive(draws, name, constrainedEntry));
    assertClose(`${name} mean`, source?.mean ?? Number.NaN, expected.mean, count * expected.sd);
    assertClose(
      `${name} sd`,
      source?.standardDeviation ?? Number.NaN,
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
    Array.forEach(Array.range(0, 2), (row) => {
      assertClose(`full mean ${row}`, full.mean[row] ?? 0, mean[row] ?? 0, 0.05 * (sd[row] ?? 0));
      assertClose(
        `mean-field mean ${row}`,
        meanField.mean[row] ?? 0,
        mean[row] ?? 0,
        0.05 * (sd[row] ?? 0),
      );
      // Mean-field's variances are the precision's reciprocal diagonal, not the marginal variances.
      const conditional = 1 / Linalg.get(precision, row, row);
      assertClose(
        `mean-field var ${row}`,
        Linalg.get(meanField.covariance, row, row),
        conditional,
        0.1 * conditional,
      );
      Array.forEach(Array.range(0, 2), (column) => {
        const expected = Linalg.get(covariance, row, column);
        assertClose(
          `full cov ${row}${column}`,
          Linalg.get(full.covariance, row, column),
          expected,
          0.1 * Math.abs(expected),
        );
      });
    });
    // The full-rank family contains the posterior, so its ELBO is the log evidence and beats mean-field's.
    assert.isAbove(full.elbo, meanField.elbo);
    const [source] = Draws.summarise(full.draws);
    assertClose("draws' mean", source?.mean ?? 0, 1, 0.1);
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
    Array.forEach(Array.range(0, 2), (row) => {
      assertClose(`mean ${row}`, fit.mean[row] ?? 0, mean[row] ?? 0, 0.1 * (sd[row] ?? 0));
      Array.forEach(Array.range(0, 2), (column) => {
        const expected = Linalg.get(covariance, row, column);
        assertClose(
          `cov ${row}${column}`,
          Linalg.get(fit.covariance, row, column),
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
