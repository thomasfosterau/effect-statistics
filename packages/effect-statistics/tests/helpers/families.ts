import * as Arbitrary from "effect/Arbitrary";
import * as Array from "effect/Array";
import * as Distribution from "../../src/Distribution.ts";
import { between, integer, literal, logBetween, oneOf } from "./arbitraries.ts";

/** A parameter: values inside its domain, and values the constructor must reject. */
interface Parameter {
  readonly valid: Arbitrary.Arbitrary<number>;
  readonly invalid: Array.NonEmptyReadonlyArray<number>;
}

const notFinite = [Number.NaN, Infinity, -Infinity] as const;

const location: Parameter = { valid: oneOf([literal([0]), between(-20, 20)]), invalid: notFinite };

const positiveBetween = (minimum: number, maximum: number): Parameter => ({
  valid: oneOf([literal([0.5, 1, 2]), logBetween(minimum, maximum)]),
  invalid: [...notFinite, 0, -1],
});

// With a shape below this, quantiles at small probabilities overflow or underflow a double.
const positive = positiveBetween(0.1, 200);

/** Degrees of freedom, twice a shape. */
const degreesOfFreedom = positiveBetween(0.2, 200);

const nonNegative: Parameter = {
  valid: oneOf([literal([0]), logBetween(0.5, 200)]),
  invalid: [...notFinite, -1],
};

/** A parameter whose zero is allowed but degenerate, as a standard deviation's is. */
const spread: Parameter = { ...positive, invalid: nonNegative.invalid };

/** A tail shape: often zero or within rounding of it, where the formulas tend to a limit. */
const tail: Parameter = {
  valid: oneOf([literal([0, -1, 1]), logBetween(1e-17, 2), between(-2, 0)]),
  invalid: notFinite,
};

const fraction: Parameter = {
  valid: oneOf([literal([0, 0.5, 1]), between(0, 1)]),
  invalid: [Number.NaN, -0.5, 1.5],
};

/** Close to 1 often, where the binomial's quantile search starts at the top of the support. */
const binomialProbability: Parameter = {
  valid: oneOf([fraction.valid, literal([0.999, 1 - 1e-7])]),
  invalid: fraction.invalid,
};

/** A fraction of a count, rounded down. */
const share: Parameter = { valid: fraction.valid, invalid: [Number.NaN, -1, 2] };

const positiveProbability: Parameter = {
  valid: oneOf([literal([0.5, 1]), between(0.01, 1)]),
  invalid: [...fraction.invalid, 0],
};

/** All the weight on one component, or nearly, puts a mixture's quantile at an end of its bracket. */
const weight: Parameter = {
  valid: oneOf([fraction.valid, literal([1e-17])]),
  invalid: [...notFinite, -1, 2],
};

const count = (minimum: number, maximum: number): Parameter => ({
  valid: oneOf([literal([minimum, minimum + 1]), integer(minimum, maximum)]),
  invalid: [...notFinite, -1, 1.5],
});

/** A family of univariate distributions: its constructor, and each parameter's domain. */
export interface Family {
  readonly name: string;
  readonly parameters: Array.NonEmptyReadonlyArray<Parameter>;
  readonly make: (...parameters: ReadonlyArray<number>) => Distribution.Univariate;
}

/** Every univariate family. Where parameters constrain each other, `make` takes a width or a fraction. */
export const families: Array.NonEmptyReadonlyArray<Family> = [
  {
    name: "normal",
    parameters: [location, spread],
    make: (mean = 0, sd = 1) => Distribution.normal(mean, sd),
  },
  {
    name: "lognormal",
    parameters: [location, positiveBetween(0.1, 3)],
    make: (mu = 0, sigma = 1) => Distribution.lognormal(mu, sigma),
  },
  {
    name: "uniform",
    parameters: [location, positive],
    make: (lower = 0, width = 1) => Distribution.uniform(lower, lower + width),
  },
  {
    name: "exponential",
    parameters: [positive],
    make: (rate = 1) => Distribution.exponential(rate),
  },
  {
    name: "gamma",
    parameters: [positive, positive],
    make: (shape = 1, scale = 1) => Distribution.gamma(shape, scale),
  },
  {
    name: "beta",
    parameters: [positive, positive],
    make: (left = 1, right = 1) => Distribution.beta(left, right),
  },
  {
    name: "studentT",
    parameters: [degreesOfFreedom, location, positive],
    make: (df = 1, centre = 0, scale = 1) => Distribution.studentT(df, centre, scale),
  },
  {
    name: "pareto",
    parameters: [positive, positive],
    make: (shape = 1, scale = 1) => Distribution.pareto(shape, scale),
  },
  {
    name: "weibull",
    parameters: [positive, positive],
    make: (shape = 1, scale = 1) => Distribution.weibull(shape, scale),
  },
  {
    name: "gumbel",
    parameters: [location, positive],
    make: (centre = 0, scale = 1) => Distribution.gumbel(centre, scale),
  },
  {
    name: "generalisedExtremeValue",
    parameters: [tail, location, positive],
    make: (shape = 0, centre = 0, scale = 1) =>
      Distribution.generalisedExtremeValue(shape, centre, scale),
  },
  {
    name: "generalisedPareto",
    parameters: [tail, location, positive],
    make: (shape = 0, centre = 0, scale = 1) =>
      Distribution.generalisedPareto(shape, centre, scale),
  },
  {
    name: "logistic",
    parameters: [location, positive],
    make: (centre = 0, scale = 1) => Distribution.logistic(centre, scale),
  },
  {
    name: "cauchy",
    parameters: [location, positive],
    make: (centre = 0, scale = 1) => Distribution.cauchy(centre, scale),
  },
  {
    name: "laplace",
    parameters: [location, positive],
    make: (centre = 0, scale = 1) => Distribution.laplace(centre, scale),
  },
  {
    name: "chiSquared",
    parameters: [degreesOfFreedom],
    make: (df = 1) => Distribution.chiSquared(df),
  },
  { name: "chi", parameters: [degreesOfFreedom], make: (df = 1) => Distribution.chi(df) },
  {
    name: "inverseGamma",
    parameters: [positive, positive],
    make: (shape = 1, scale = 1) => Distribution.inverseGamma(shape, scale),
  },
  {
    name: "betaPrime",
    parameters: [positive, positive, positive],
    make: (left = 1, right = 1, scale = 1) => Distribution.betaPrime(left, right, scale),
  },
  {
    name: "f",
    parameters: [degreesOfFreedom, degreesOfFreedom],
    make: (d1 = 1, d2 = 1) => Distribution.f(d1, d2),
  },
  {
    name: "vonMises",
    parameters: [location, nonNegative],
    make: (mean = 0, concentration = 0) => Distribution.vonMises(mean, concentration),
  },
  {
    name: "skewNormal",
    parameters: [location, positive, location],
    make: (centre = 0, scale = 1, shape = 0) => Distribution.skewNormal(centre, scale, shape),
  },
  {
    name: "triangular",
    parameters: [location, positive, fraction],
    make: (lower = 0, width = 1, peak = 0) =>
      Distribution.triangular(
        lower,
        peak === 1 ? lower + width : lower + width * peak,
        lower + width,
      ),
  },
  {
    name: "binomial",
    parameters: [count(0, 300), binomialProbability],
    make: (trials = 1, probability = 0) => Distribution.binomial(trials, probability),
  },
  {
    name: "poisson",
    parameters: [nonNegative],
    make: (lambda = 0) => Distribution.poisson(lambda),
  },
  {
    name: "negativeBinomial",
    parameters: [positive, positiveProbability],
    make: (size = 1, probability = 1) => Distribution.negativeBinomial(size, probability),
  },
  {
    name: "geometric",
    parameters: [positiveProbability],
    make: (probability = 1) => Distribution.geometric(probability),
  },
  {
    name: "hypergeometric",
    parameters: [count(1, 300), share, share],
    make: (population = 1, successes = 0, draws = 0) =>
      Distribution.hypergeometric(
        population,
        Math.floor(population * successes),
        Math.floor(population * draws),
      ),
  },
  {
    name: "betaBinomial",
    parameters: [count(0, 100), positive, positive],
    make: (trials = 1, left = 1, right = 1) => Distribution.betaBinomial(trials, left, right),
  },
  {
    name: "categorical",
    parameters: [spread, nonNegative, nonNegative],
    make: (...weights) => Distribution.categorical(weights),
  },
  {
    name: "zeroInflated",
    parameters: [spread, fraction],
    make: (lambda = 1, zero = 0) => Distribution.zeroInflated(Distribution.poisson(lambda), zero),
  },
  {
    name: "hurdle",
    parameters: [positive, fraction],
    make: (lambda = 1, zero = 0) => Distribution.hurdle(Distribution.poisson(lambda), zero),
  },
  {
    name: "truncated",
    parameters: [
      { valid: between(-4, 4), invalid: [Number.NaN] },
      { valid: logBetween(0.1, 4), invalid: [Number.NaN, 0, -1] },
    ],
    make: (lower = 0, width = 1) =>
      Distribution.truncated(Distribution.normal(), lower, lower + width),
  },
  {
    name: "mixture",
    parameters: [location, spread, weight],
    make: (mean = 0, sd = 1, first = 0) =>
      Distribution.mixture(
        [Distribution.normal(mean, sd), Distribution.logistic()],
        [first, 1 - first],
      ),
  },
  {
    name: "affine",
    parameters: [
      positive,
      location,
      { valid: oneOf([logBetween(0.5, 20), between(-20, -0.5)]), invalid: [...notFinite, 0] },
    ],
    make: (shape = 1, shift = 0, scale = 1) =>
      Distribution.affine(Distribution.gamma(shape), shift, scale),
  },
];

/** A family's valid parameters. */
export const parametersOf = (family: Family): Arbitrary.Arbitrary<ReadonlyArray<number>> =>
  Arbitrary.all(Array.map(family.parameters, ({ valid }) => valid));

/** A family's parameters with exactly one of them outside its domain. */
export const invalidParametersOf = (family: Family): Arbitrary.Arbitrary<ReadonlyArray<number>> =>
  oneOf(
    Array.map(family.parameters, ({ invalid }, index) =>
      Arbitrary.map(
        Arbitrary.all([parametersOf(family), literal(invalid)]),
        ([parameters, wrong]): ReadonlyArray<number> =>
          Array.map(parameters, (value, position) => (position === index ? wrong : value)),
      ),
    ),
  );
