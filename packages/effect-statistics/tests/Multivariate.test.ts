import { assert, describe, it } from "@effect/vitest";
import * as Array from "effect/Array";
import * as Linalg from "../src/Linalg.ts";
import * as Multivariate from "../src/Multivariate.ts";
import fixtures from "./fixtures/multivariate.json" with { type: "json" };
import { assertClose } from "./helpers/close.ts";
import { assertSuccess } from "./helpers/result.ts";

const { r: result, sklearn } = fixtures;

/** Flips each column of `rows` to agree in sign with `reference`, since eigenvectors are fixed only up to sign. */
const aligned = (
  rows: ReadonlyArray<ReadonlyArray<number>>,
  reference: ReadonlyArray<ReadonlyArray<number>>,
): Array<number> => {
  const cols = reference[0]?.length ?? 0;
  const signs = Array.makeBy(cols, (innerIndex) =>
    Array.reduce(
      rows,
      0,
      (total, row, index) => total + (row[innerIndex] ?? 0) * (reference[index]?.[innerIndex] ?? 0),
    ) < 0
      ? -1
      : 1,
  );
  return rows.flatMap((row) => Array.map(row, (variance, index) => variance * (signs[index] ?? 1)));
};

describe("Multivariate.pca", () => {
  it("matches scikit-learn's PCA on iris, signs included", () => {
    const pca = Multivariate.pca(Linalg.fromRows(sklearn.x));
    const expected = sklearn.pca;
    assertClose(pca.components.data, expected.components.flat(), 1e-10, "components");
    assertClose(pca.variances, expected.explainedVariance, 1e-10, "variances");
    assertClose(pca.proportions, expected.explainedVarianceRatio, 1e-10, "proportions");
    assertClose(pca.singularValues, expected.singularValues, 1e-10, "singular values");
    assertClose(pca.mean, expected.mean, 1e-12, "mean");
    assertClose(
      Linalg.toRows(pca.scores).slice(0, 5).flat(),
      expected.scores.flat(),
      1e-10,
      "scores",
    );
  });

  it("matches R's prcomp(scale. = TRUE) on USArrests up to sign", () => {
    const pca = Multivariate.pca(Linalg.fromRows(result.prcomp.x), { scale: true });
    assertClose(
      Array.map(globalThis.Array.from(pca.variances), Math.sqrt),
      result.prcomp.sdev,
      1e-10,
      "sdev",
    );
    const rotation = Linalg.toRows(Linalg.transpose(pca.components));
    assertClose(
      aligned(rotation, result.prcomp.rotation),
      result.prcomp.rotation.flat(),
      1e-10,
      "rotation",
    );
  });

  it("keeps the leading components only", () => {
    const pca = Multivariate.pca(Linalg.fromRows(sklearn.x), { components: 2 });
    assert.strictEqual(pca.components.rows, 2);
    assert.strictEqual(pca.scores.cols, 2);
    assertClose(pca.variances, sklearn.pca.explainedVariance.slice(0, 2), 1e-10, "variances");
  });
});

describe("Multivariate.factorAnalysis", () => {
  const ability = (rotation: "none" | "varimax") =>
    assertSuccess(
      Multivariate.factorAnalysisFromCovariance(
        Linalg.fromRows(result.ability.cov),
        result.ability.n,
        2,
        {
          rotation,
        },
      ),
    );

  it("matches factanal on ability.cov without rotation", () => {
    const fit = ability("none");
    const expected = result.ability.none;
    assertClose(fit.uniquenesses, expected.uniquenesses, 1e-4, "uniquenesses");
    assertClose(fit.loadings.data, expected.loadings.flat(), 1e-4, "loadings");
    assertClose(
      [fit.objective, fit.statistic, fit.pValue],
      [expected.objective, expected.statistic, expected.pValue],
      1e-5,
      "test",
    );
    assert.strictEqual(fit.degreesOfFreedom, expected.dof);
  });

  it("matches factanal's varimax rotation", () => {
    assertClose(
      ability("varimax").loadings.data,
      result.ability.varimax.loadings.flat(),
      1e-4,
      "loadings",
    );
  });

  it("matches factanal on the attitude data", () => {
    const fit = assertSuccess(Multivariate.factorAnalysis(Linalg.fromRows(result.attitude.x), 2));
    assertClose(fit.uniquenesses, result.attitude.uniquenesses, 1e-4, "uniquenesses");
    assertClose(fit.loadings.data, result.attitude.loadings.flat(), 1e-4, "loadings");
    assertClose(
      [fit.statistic, fit.pValue],
      [result.attitude.statistic, result.attitude.pValue],
      1e-4,
      "test",
    );
  });

  it("refuses more factors than the variables identify", () => {
    assert.throws(() =>
      Multivariate.factorAnalysisFromCovariance(
        Linalg.fromRows(result.ability.cov),
        result.ability.n,
        4,
      ),
    );
  });
});
