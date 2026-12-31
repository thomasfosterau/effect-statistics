import { assert, describe, it } from "@effect/vitest";
import * as Array from "effect/Array";
import * as Linalg from "../src/Linalg.ts";
import * as SurveyDesign from "../src/SurveyDesign.ts";
import r from "./fixtures/survey-design.json" with { type: "json" };
import { assertSuccess } from "./helpers/result.ts";
import { seeded } from "./helpers/source.ts";

/** Each entry within `tolerance` of the reference, relative to its scale. */
const assertClose = (
  actual: ArrayLike<number>,
  expected: ReadonlyArray<number>,
  tolerance: number,
  label: string,
) => {
  assert.strictEqual(actual.length, expected.length, `${label} length`);
  expected.forEach((exponent, index) =>
    assert.closeTo(
      actual[index] ?? Number.NaN,
      exponent,
      tolerance * Math.max(1, Math.abs(exponent)),
      `${label}[${index}]`,
    ),
  );
};

interface Reference {
  readonly estimate: number | ReadonlyArray<number>;
  readonly se: number | ReadonlyArray<number>;
}

const assertMatches = (actual: SurveyDesign.Estimate, expected: Reference, label: string) => {
  assertClose(actual.estimate, Array.ensure(expected.estimate), 1e-10, `${label} estimate`);
  assertClose(actual.standardError, Array.ensure(expected.se), 1e-8, `${label} standard error`);
};

const strat = r.apistrat;
const clus = r.apiclus1;
const stratified = SurveyDesign.make({
  weights: strat.pw,
  strata: strat.stype,
  populationSize: strat.fpc,
});
const clustered = SurveyDesign.make({
  weights: clus.pw,
  clusters: clus.dnum,
  populationSize: clus.fpc,
});

describe("SurveyDesign: linearisation", () => {
  it("matches svymean, svytotal and svyratio on a stratified sample", () => {
    assertMatches(SurveyDesign.mean(stratified, [strat.api00, strat.enroll]), strat.mean, "mean");
    assertMatches(SurveyDesign.total(stratified, [strat.enroll]), strat.total, "total");
    assertMatches(SurveyDesign.ratio(stratified, strat.apistu, strat.enroll), strat.ratio, "ratio");
  });

  it("matches a one-stage cluster sample, with and without the finite population correction", () => {
    assertMatches(SurveyDesign.mean(clustered, [clus.api00, clus.enroll]), clus.mean, "mean");
    assertMatches(SurveyDesign.total(clustered, [clus.enroll]), clus.total, "total");
    assertMatches(SurveyDesign.ratio(clustered, clus.apistu, clus.enroll), clus.ratio, "ratio");
    const withReplacement = SurveyDesign.make({ weights: clus.pw, clusters: clus.dnum });
    assertMatches(
      SurveyDesign.mean(withReplacement, [clus.api00, clus.enroll]),
      clus.meanWr,
      "mean (wr)",
    );
  });

  it("matches svyquantile's estimates and Woodruff intervals", () => {
    const quantiles = SurveyDesign.quantile(stratified, strat.api00, [0.25, 0.5, 0.75]);
    assertClose(quantiles.estimate, strat.quantile.estimate, 0, "quantile");
    assertClose(quantiles.lower, strat.quantile.lower, 0, "lower");
    assertClose(quantiles.upper, strat.quantile.upper, 0, "upper");
    assertClose(quantiles.standardError, strat.quantile.se, 1e-8, "standard error");
  });

  it("matches svyglm", () => {
    const rows = Linalg.fromRows(
      strat.ell.map((ellEntry, index) => [
        1,
        ellEntry,
        strat.meals[index] ?? 0,
        strat.mobility[index] ?? 0,
      ]),
    );
    const gaussian = assertSuccess(SurveyDesign.glm(stratified, rows, strat.api00));
    assertClose(gaussian.estimate, strat.gaussian.coefficients, 1e-8, "gaussian");
    assertClose(gaussian.standardError, strat.gaussian.se, 1e-6, "gaussian standard error");
    const x2 = Linalg.fromRows(
      strat.ell.map((ellEntry, index) => [1, ellEntry, strat.meals[index] ?? 0]),
    );
    const binomial = assertSuccess(
      SurveyDesign.glm(stratified, x2, strat.schwide, { family: "binomial" }),
    );
    assertClose(binomial.estimate, strat.quasibinomial.coefficients, 1e-7, "quasibinomial");
    assertClose(
      binomial.standardError,
      strat.quasibinomial.se,
      1e-6,
      "quasibinomial standard error",
    );
    const x3 = Linalg.fromRows(
      clus.ell.map((ellEntry, index) => [1, ellEntry, clus.meals[index] ?? 0]),
    );
    const clusteredFit = assertSuccess(SurveyDesign.glm(clustered, x3, clus.api00));
    assertClose(clusteredFit.standardError, clus.gaussian.se, 1e-6, "clustered standard error");
  });

  it("rejects a stratum with one PSU unless told to remove it", () => {
    assert.throws(() => SurveyDesign.make({ weights: [1, 1, 1], strata: [1, 1, 2] }));
    const removed = SurveyDesign.make({
      weights: [1, 1, 1],
      strata: [1, 1, 2],
      lonelyPsu: "remove",
    });
    assert.isTrue(Number.isFinite(SurveyDesign.mean(removed, [[1, 2, 3]]).standardError[0]));
  });
});

describe("SurveyDesign: replicate weights", () => {
  it("matches R's JK1 on a cluster sample", () => {
    const jk1 = SurveyDesign.replicate(clustered, { type: "jk1" });
    assertMatches(SurveyDesign.mean(jk1, [clus.api00, clus.enroll]), clus.jk1.mean, "mean");
    assertMatches(SurveyDesign.total(jk1, [clus.enroll]), clus.jk1.total, "total");
    assertMatches(SurveyDesign.ratio(jk1, clus.apistu, clus.enroll), clus.jk1.ratio, "ratio");
  });

  it("matches R's JKn on a stratified sample", () => {
    const jkn = SurveyDesign.replicate(stratified, { type: "jkn" });
    assertMatches(SurveyDesign.mean(jkn, [strat.api00, strat.enroll]), strat.jkn.mean, "mean");
    assertMatches(SurveyDesign.ratio(jkn, strat.apistu, strat.enroll), strat.jkn.ratio, "ratio");
  });

  it("matches R's BRR, where balance makes linear estimates exact", () => {
    const scd = r.scd;
    const design = SurveyDesign.make({
      weights: scd.alive.map(() => 1),
      strata: scd.esa,
      clusters: scd.ambulance,
    });
    const brr = SurveyDesign.replicate(design, { type: "brr" });
    assertMatches(SurveyDesign.mean(brr, [scd.alive, scd.arrests]), scd.brr.mean, "mean");
    assertMatches(SurveyDesign.total(brr, [scd.alive]), scd.brr.total, "total");
    // A ratio isn't linear, so another Hadamard matrix gives a slightly different variance.
    const rat = SurveyDesign.ratio(brr, scd.alive, scd.arrests);
    assert.closeTo(rat.estimate[0] ?? 0, scd.brr.ratio.estimate, 1e-12);
    assert.closeTo((rat.standardError[0] ?? 0) / scd.brr.ratio.se, 1, 0.1);
  });

  it("matches R on R's own bootstrap weights", () => {
    const boot = SurveyDesign.fromReplicateWeights(clus.pw, transpose(clus.bootstrap.repweights), {
      scale: clus.bootstrap.scale,
      rscales: clus.bootstrap.rscales,
    });
    assertMatches(SurveyDesign.mean(boot, [clus.api00, clus.enroll]), clus.bootstrap.mean, "mean");
  });

  it("bootstraps close to the with-replacement linearisation variance", () => {
    const design = SurveyDesign.make({ weights: clus.pw, clusters: clus.dnum });
    const boot = SurveyDesign.replicate(design, {
      type: "bootstrap",
      replicates: 2000,
      source: seeded(33),
    });
    const se = SurveyDesign.mean(boot, [clus.api00]).standardError[0] ?? 0;
    // A bootstrap variance from 2000 replicates is within a few percent; allow 10% on the SE.
    assert.closeTo(se / (clus.meanWr.se[0] ?? 1), 1, 0.1);
  });

  it("refits a GLM per replicate", () => {
    const jk1 = SurveyDesign.replicate(clustered, { type: "jk1" });
    const rows = Linalg.fromRows(
      clus.ell.map((ellEntry, index) => [1, ellEntry, clus.meals[index] ?? 0]),
    );
    const fit = assertSuccess(SurveyDesign.glm(jk1, rows, clus.api00));
    assertClose(fit.estimate, clus.gaussian.coefficients, 1e-8, "coefficients");
    // The jackknife and linearisation agree to within the jackknife's own noise.
    fit.standardError.forEach((se, index) =>
      assert.closeTo(se / (clus.gaussian.se[index] ?? 1), 1, 0.25),
    );
  });
});

const transpose = (rows: ReadonlyArray<ReadonlyArray<number>>) =>
  globalThis.Array.from({ length: rows[0]?.length ?? 0 }, (_, innerIndex) =>
    rows.map((row) => row[innerIndex] ?? 0),
  );
