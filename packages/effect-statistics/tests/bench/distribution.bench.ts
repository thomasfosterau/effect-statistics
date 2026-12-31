import { it } from "@effect/vitest";
import * as Distribution from "../../src/Distribution.ts";
import * as Linalg from "../../src/Linalg.ts";
import { seeded } from "../helpers/source.ts";

// Samplers fill 10,000 draws or take 1,000 vectors; densities evaluate 1,000
// points. Each benchmark has its own call sites, so none turns megamorphic.
const source = seeded(1);
const draws = new Float64Array(10_000);
const points = Float64Array.from({ length: 1000 }, (_, row) => (row + 0.5) / 1000);
let sink = 0;

const normal = Distribution.normal();
const gammaSmall = Distribution.gamma(0.5);
const gamma = Distribution.gamma(5);
const beta = Distribution.beta(2, 5);
const univariate = Distribution.studentT(4);
const poissonSmall = Distribution.poisson(3);
const poisson = Distribution.poisson(300);
const binomial = Distribution.binomial(1000, 0.3);
const categorical = Distribution.categorical(points.subarray(0, 100));

it("Distribution samplers", async ({ bench }) => {
  await bench.compare(
    bench("normal", () => {
      sink += normal.fill(source, draws)[0] ?? 0;
    }),
    bench("gamma (shape 0.5)", () => {
      sink += gammaSmall.fill(source, draws)[0] ?? 0;
    }),
    bench("gamma (shape 5)", () => {
      sink += gamma.fill(source, draws)[0] ?? 0;
    }),
    bench("beta (2, 5)", () => {
      sink += beta.fill(source, draws)[0] ?? 0;
    }),
    bench("studentT (4)", () => {
      sink += univariate.fill(source, draws)[0] ?? 0;
    }),
    bench("poisson (3)", () => {
      sink += poissonSmall.fill(source, draws)[0] ?? 0;
    }),
    bench("poisson (300)", () => {
      sink += poisson.fill(source, draws)[0] ?? 0;
    }),
    bench("binomial (1000, 0.3)", () => {
      sink += binomial.fill(source, draws)[0] ?? 0;
    }),
    bench("categorical (100)", () => {
      sink += categorical.fill(source, draws)[0] ?? 0;
    }),
  );
  return sink;
});

const shares = Distribution.dirichlet([45, 35, 20, 10, 5, 3, 2, 1]);
const multinomial = Distribution.multinomial(1000, shares.mean);
const mvn = Distribution.multivariateNormal(
  new Float64Array(10),
  Linalg.fromRows(
    Array.from({ length: 10 }, (_, row) =>
      Array.from({ length: 10 }, (_, innerIndex) => (row === innerIndex ? 1 : 0.3)),
    ),
  ),
);
const vector8 = new Float64Array(8);
const vector10 = new Float64Array(10);

it("Distribution multivariate", async ({ bench }) => {
  await bench.compare(
    bench("dirichlet (8) × 1,000", () => {
      for (let row = 0; row < 1000; row++) sink += shares.sampleInto(source, vector8)[0] ?? 0;
    }),
    bench("multinomial (1000, 8) × 1,000", () => {
      for (let row = 0; row < 1000; row++) sink += multinomial.sampleInto(source, vector8)[0] ?? 0;
    }),
    bench("multivariateNormal (10) × 1,000", () => {
      for (let row = 0; row < 1000; row++) sink += mvn.sampleInto(source, vector10)[0] ?? 0;
    }),
  );
  return sink;
});

it("Distribution densities", async ({ bench }) => {
  await bench.compare(
    bench("gamma logDensity", () => {
      for (const point of points) sink += gamma.logDensity(point * 20);
    }),
    bench("gamma cdf", () => {
      for (const point of points) sink += gamma.cdf(point * 20);
    }),
    bench("gamma quantile", () => {
      for (const point of points) sink += gamma.quantile(point);
    }),
    bench("studentT cdf", () => {
      for (const point of points) sink += univariate.cdf(point * 10 - 5);
    }),
    bench("studentT quantile", () => {
      for (const point of points) sink += univariate.quantile(point);
    }),
  );
  return sink;
});
