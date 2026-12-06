import { defineConfig } from "vite-plus";

export default defineConfig({
  pack: {
    // One ESM module and declaration file per public module, so each is
    // importable by its PascalCase subpath and tree-shakes on its own.
    entry: {
      Autodiff: "src/Autodiff.ts",
      Cluster: "src/Cluster.ts",
      Distribution: "src/Distribution.ts",
      Draws: "src/Draws.ts",
      Fft: "src/Fft.ts",
      Fit: "src/Fit.ts",
      Formula: "src/Formula.ts",
      Glm: "src/Glm.ts",
      index: "src/index.ts",
      Integrate: "src/Integrate.ts",
      Interpolate: "src/Interpolate.ts",
      Kde: "src/Kde.ts",
      Linalg: "src/Linalg.ts",
      Mcmc: "src/Mcmc.ts",
      MonteCarlo: "src/MonteCarlo.ts",
      Mrp: "src/Mrp.ts",
      Multilevel: "src/Multilevel.ts",
      Multivariate: "src/Multivariate.ts",
      Optimise: "src/Optimise.ts",
      Resample: "src/Resample.ts",
      Roots: "src/Roots.ts",
      Scoring: "src/Scoring.ts",
      Smc: "src/Smc.ts",
      Special: "src/Special.ts",
      StateSpace: "src/StateSpace.ts",
      Summary: "src/Summary.ts",
      Survey: "src/Survey.ts",
      SurveyDesign: "src/SurveyDesign.ts",
      Survival: "src/Survival.ts",
      Test: "src/Test.ts",
      Validation: "src/Validation.ts",
      Variational: "src/Variational.ts",
    },
    platform: "neutral",
    unbundle: true,
    dts: { generator: "tsgo" },
    sourcemap: true,
  },
  test: {
    include: ["tests/**/*.test.ts"],
  },
});
