/**
 * Properties that hold for every input of a shape, checked on generated
 * inputs biased towards the edges. A failure prints the smallest input found
 * and a replay token; the seed is fixed, so runs repeat.
 */
import { assert, describe, it } from "@effect/vitest";
import * as Arbitrary from "effect/Arbitrary";
import * as Array from "effect/Array";
import * as HashSet from "effect/HashSet";
import * as Order from "effect/Order";
import * as Schema from "effect/Schema";
import * as Distribution from "../src/Distribution.ts";
import * as Fft from "../src/Fft.ts";
import * as Linalg from "../src/Linalg.ts";
import * as Test from "../src/Test.ts";
import { between, integer, literal, oneOf, sample } from "./helpers/arbitraries.ts";
import { assertClose } from "./helpers/close.ts";
import { families, invalidParametersOf, parametersOf } from "./helpers/families.ts";
import { assertSuccess } from "./helpers/result.ts";

const options = { arbitrary: { seed: 127, runs: 100 } };

/** Probabilities down to 1e-20, which an upper tail computed as `1 − q` would lose. */
const probability = oneOf([
  literal([1e-20, 1e-12, 1e-6, 1e-3, 0.5, 1 - 1e-3, 1 - 1e-6]),
  between(1e-15, 1 - 1e-15),
]);

/** How far rounding can move a quantile: relative to it, or to the median where a location is added. */
const slackAt = (univariate: Distribution.Univariate, point: number) =>
  1e-12 *
  (univariate.support[0] === 0
    ? Math.abs(point)
    : Math.max(Math.abs(point), Math.abs(univariate.median)));

/**
 * Families whose tails are accurate to about 1e-15 absolutely rather than relatively: the
 * von Mises CDF is a series, the triangular quantile is measured from the far bound, and the
 * beta quantile's search can stop early in a far tail when one shape is large.
 */
const absolutelyAccurate = HashSet.make("VonMises", "Triangular", "Beta", "BetaPrime");

/**
 * `point` is where the increasing `reached` first gets to `target`: it has not
 * just before `point`, and has just after. Comparing either side, rather than
 * `reached(point)` with `target`, allows for a density so steep that neighbouring
 * doubles have quite different CDFs.
 */
const assertCrosses = (
  univariate: Distribution.Univariate,
  reached: (value: number) => number,
  target: number,
  point: number,
  label: string,
) => {
  const tolerance =
    1e-9 * Math.abs(target) + (HashSet.has(absolutelyAccurate, univariate._tag) ? 1e-14 : 0);
  const slack = slackAt(univariate, point);
  const before = reached(univariate.discrete ? point - 1 : point - slack);
  const after = reached(univariate.discrete ? point : point + slack);
  assert.isAtMost(before, target + tolerance, `${label}: before ${point}`);
  assert.isAtLeast(after, target - tolerance, `${label}: after ${point}`);
};

describe.each(families)("Distribution.$name", (family) => {
  it.prop(
    "has a CDF that rises from 0 to 1, complements its survival function, and a non-negative density",
    {
      parameters: parametersOf(family),
      probabilities: Arbitrary.array(probability, { minLength: 5, maxLength: 5 }),
      points: Arbitrary.array(between(-50, 50), { minLength: 5, maxLength: 5 }),
    },
    ({ parameters, points, probabilities }) => {
      const univariate = family.make(...parameters);
      const xs = Array.sort(
        [...points, ...Array.map(probabilities, univariate.quantile)],
        Order.Number,
      );
      const cdf = [0, ...Array.map(xs, univariate.cdf), 1];
      const survival = [1, ...Array.map(xs, univariate.survival), 0];
      Array.forEach(Array.zip(cdf, cdf.slice(1)), ([lower, upper]) =>
        assert.isAtMost(lower, upper + 1e-14),
      );
      Array.forEach(Array.zip(survival, survival.slice(1)), ([upper, lower]) =>
        assert.isAtLeast(upper, lower - 1e-14),
      );
      Array.forEach(Array.zip(cdf, survival), ([below, above]) =>
        assert.closeTo(below + above, 1, 1e-13),
      );
      Array.forEach([...cdf, ...survival], (value) => {
        assert.isAtLeast(value, 0);
        assert.isAtMost(value, 1);
      });
      Array.forEach(xs, (point) => assert.isAtLeast(univariate.density(point), 0));
      Array.forEach([-Infinity, Infinity], (point) =>
        assert.strictEqual(univariate.density(point), 0),
      );
    },
    options,
  );

  it.prop(
    "has quantiles that invert its CDF and survival function, inside its support",
    { parameters: parametersOf(family), probability },
    ({ parameters, probability: target }) => {
      const univariate = family.make(...parameters);
      const [lower, upper] = univariate.support;
      const quantile = univariate.quantile(target);
      const inverseSurvival = univariate.inverseSurvival(target);
      Array.forEach([quantile, inverseSurvival], (point) => {
        assert.isAtLeast(point, lower);
        assert.isAtMost(point, upper);
      });
      assertCrosses(univariate, univariate.cdf, target, quantile, "quantile");
      assertCrosses(
        univariate,
        (point) => -univariate.survival(point),
        -target,
        inverseSurvival,
        "inverseSurvival",
      );
    },
    options,
  );

  it.prop(
    "rejects a parameter outside its domain with a ParameterError",
    { parameters: invalidParametersOf(family) },
    ({ parameters }) => {
      assert.throws(() => family.make(...parameters), Distribution.ParameterError);
    },
    options,
  );
});

interface Samples {
  /** Two samples of one length, for the paired and correlation tests. */
  readonly xs: ReadonlyArray<number>;
  readonly ys: ReadonlyArray<number>;
  /** An independent sample of any length. */
  readonly zs: ReadonlyArray<number>;
}

const isVaried = (xs: ReadonlyArray<number>) => Array.some(xs, (value) => value !== xs[0]);

/** Samples with some spread: a constant one leaves most statistics undefined. */
const samples: Arbitrary.Arbitrary<Samples> = Arbitrary.filter(
  Arbitrary.flatMap(integer(4, 15), (count) =>
    Arbitrary.all({ xs: sample(count, count), ys: sample(count, count), zs: sample(2, 15) }),
  ),
  ({ xs, ys, zs }) => isVaried(xs) && isVaried(ys) && isVaried(zs),
);

const negated = (xs: ReadonlyArray<number>) => Array.map(xs, (value) => -value);

type Alternative = { readonly alternative: Test.Alternative };

/** A test, and the same test with the direction of its effect reversed. */
interface Mirrored {
  readonly name: string;
  readonly test: (samples: Samples, options: Alternative) => { readonly pValue: number };
  readonly mirror: (samples: Samples, options: Alternative) => { readonly pValue: number };
}

const mirrored: ReadonlyArray<Mirrored> = [
  {
    name: "tTest",
    test: ({ xs }, tail) => Test.tTest(xs, tail),
    mirror: ({ xs }, tail) => Test.tTest(negated(xs), tail),
  },
  {
    name: "twoSampleTTest",
    test: ({ xs, zs }, tail) => Test.twoSampleTTest(xs, zs, tail),
    mirror: ({ xs, zs }, tail) => Test.twoSampleTTest(zs, xs, tail),
  },
  {
    name: "twoSampleTTest with equal variances",
    test: ({ xs, zs }, tail) => Test.twoSampleTTest(xs, zs, { ...tail, equalVariance: true }),
    mirror: ({ xs, zs }, tail) => Test.twoSampleTTest(zs, xs, { ...tail, equalVariance: true }),
  },
  {
    name: "mannWhitney",
    test: ({ xs, zs }, tail) => Test.mannWhitney(xs, zs, tail),
    mirror: ({ xs, zs }, tail) => Test.mannWhitney(zs, xs, tail),
  },
  {
    name: "wilcoxonSignedRank",
    test: ({ xs }, tail) => Test.wilcoxonSignedRank(xs, tail),
    mirror: ({ xs }, tail) => Test.wilcoxonSignedRank(negated(xs), tail),
  },
  {
    name: "pearsonTest",
    test: ({ xs, ys }, tail) => Test.pearsonTest(xs, ys, tail),
    mirror: ({ xs, ys }, tail) => Test.pearsonTest(xs, negated(ys), tail),
  },
  {
    name: "spearmanTest",
    test: ({ xs, ys }, tail) => Test.spearmanTest(xs, ys, tail),
    mirror: ({ xs, ys }, tail) => Test.spearmanTest(xs, negated(ys), tail),
  },
  {
    name: "kendallTest",
    test: ({ xs, ys }, tail) => Test.kendallTest(xs, ys, tail),
    mirror: ({ xs, ys }, tail) => Test.kendallTest(xs, negated(ys), tail),
  },
  // These have no direction, so the alternative doesn't apply.
  {
    name: "kolmogorovSmirnovTwoSample",
    test: ({ xs, zs }) => Test.kolmogorovSmirnovTwoSample(xs, zs),
    mirror: ({ xs, zs }) => Test.kolmogorovSmirnovTwoSample(zs, xs),
  },
  {
    name: "kruskalWallis",
    test: ({ xs, zs }) => Test.kruskalWallis([xs, zs]),
    mirror: ({ xs, zs }) => Test.kruskalWallis([zs, xs]),
  },
  {
    name: "shapiroWilk",
    test: ({ xs }) => Test.shapiroWilk(xs),
    mirror: ({ xs }) => Test.shapiroWilk(negated(xs)),
  },
];

const reversed: Record<Test.Alternative, Test.Alternative> = {
  twoSided: "twoSided",
  less: "greater",
  greater: "less",
};

describe.each(mirrored)("Test.$name", ({ mirror, test }) => {
  it.prop(
    "gives a p-value in [0, 1], unchanged when the effect and the alternative are reversed",
    { samples, alternative: Schema.Literals(["twoSided", "less", "greater"]) },
    ({ alternative, samples: drawn }) => {
      const { pValue } = test(drawn, { alternative });
      assert.isAtLeast(pValue, 0);
      assert.isAtMost(pValue, 1);
      assert.closeTo(mirror(drawn, { alternative: reversed[alternative] }).pValue, pValue, 1e-9);
    },
    options,
  );
});

const numbers = (count: number) =>
  Arbitrary.array(between(-1, 1), { minLength: count, maxLength: count });

/** A transform's length: small ones, and ones with prime factors too large for the radix passes. */
const length = oneOf([integer(1, 16), integer(17, 300), literal([64, 97, 128, 243, 251])]);

describe("Fft", () => {
  it.prop(
    "inverts its forward transform, complex and real, at any length",
    {
      signal: Arbitrary.flatMap(length, (count) =>
        Arbitrary.all({ re: numbers(count), im: numbers(count) }),
      ),
    },
    ({ signal: { im, re } }) => {
      const forward = Fft.forward(re, im);
      const inverse = Fft.inverse(forward.re, forward.im);
      assertClose(inverse.re, re, 1e-14, "re");
      assertClose(inverse.im, im, 1e-14, "im");
      const real = Fft.realForward(re);
      assertClose(Fft.realInverse(real.re, real.im, re.length), re, 1e-14, "real");
    },
    options,
  );
});

/** `GᵀG + I/2` for a random `G`, which is symmetric positive definite, and a vector of its size. */
const positiveDefinite = Arbitrary.flatMap(integer(1, 24), (count) =>
  Arbitrary.map(Arbitrary.all([numbers(count * count), numbers(count)]), ([entries, solution]) => {
    const factor = Linalg.make(count, count, Float64Array.from(entries));
    const product = Linalg.multiply(Linalg.transpose(factor), factor);
    const matrix = Linalg.make(
      count,
      count,
      product.data.map((entry, index) => (index % (count + 1) === 0 ? entry + 0.5 : entry)),
    );
    return { matrix, solution };
  }),
);

describe("Linalg", () => {
  it.prop(
    "solves positive definite systems and reproduces them from their factors",
    { system: positiveDefinite },
    ({ system: { matrix, solution } }) => {
      const rightHandSide = Linalg.multiplyVector(matrix, solution);
      const cholesky = assertSuccess(Linalg.cholesky(matrix));
      assertClose(assertSuccess(Linalg.solve(matrix, rightHandSide)), solution, 1e-11, "solve");
      assertClose(cholesky.solve(rightHandSide), solution, 1e-11, "cholesky solve");
      assertClose(
        Linalg.multiply(cholesky.lower, Linalg.transpose(cholesky.lower)).data,
        matrix.data,
        1e-13,
        "cholesky",
      );
      const { q: orthogonal, r: upper } = Linalg.qr(matrix);
      assertClose(Linalg.multiply(orthogonal, upper).data, matrix.data, 1e-13, "qr");
      const { values, vectors } = Linalg.eigenSymmetric(matrix);
      assertClose(
        Linalg.multiply(
          vectors,
          Linalg.multiply(Linalg.diagonal(values), Linalg.transpose(vectors)),
        ).data,
        matrix.data,
        1e-12,
        "eigen",
      );
    },
    options,
  );
});
