import * as Arbitrary from "effect/Arbitrary";
import * as Array from "effect/Array";
import * as Order from "effect/Order";
import * as Schema from "effect/Schema";

/** An integer in `[minimum, maximum]`. */
export const integer = (minimum: number, maximum: number): Arbitrary.Arbitrary<number> =>
  Arbitrary.schema(Schema.Int.check(Schema.isBetween({ minimum, maximum })));

/**
 * A number spread evenly over `[minimum, maximum]`. `Schema.Finite` spreads
 * its values over the floating-point exponents instead, so nearly all of them
 * are close to zero or to a bound.
 */
export const between = (minimum: number, maximum: number): Arbitrary.Arbitrary<number> =>
  Arbitrary.map(integer(0, 2 ** 20), (step) => minimum + ((maximum - minimum) * step) / 2 ** 20);

/** One of `options`, each equally often. */
export const oneOf = <A>(
  options: Array.NonEmptyReadonlyArray<Arbitrary.Arbitrary<A>>,
): Arbitrary.Arbitrary<A> =>
  Arbitrary.flatMap(
    integer(0, options.length - 1),
    (index) => options[index] ?? Array.headNonEmpty(options),
  );

/** One of the literal `values`. */
export const literal = (values: Array.NonEmptyReadonlyArray<number>): Arbitrary.Arbitrary<number> =>
  oneOf(Array.map(values, (value) => Arbitrary.Constant(value)));

/** A number in `[minimum, maximum]` spread evenly over its logarithm. */
export const logBetween = (minimum: number, maximum: number): Arbitrary.Arbitrary<number> =>
  Arbitrary.map(between(Math.log(minimum), Math.log(maximum)), (value) =>
    Math.min(maximum, Math.max(minimum, Math.exp(value))),
  );

/** The kinds of observation that break statistics: ties, signed zeros, an offset, extreme scales. */
const observations: Array.NonEmptyReadonlyArray<Arbitrary.Arbitrary<number>> = [
  integer(-3, 3),
  between(-10, 10),
  literal([0, -0, 1, -1]),
  between(1e6, 1e6 + 1),
];

const scaled = (scale: number) => Arbitrary.map(between(-1, 1), (value) => value * scale);

/** Samples whose observations are all of one kind, so that a kind isn't drowned out by the others. */
const samplesOf = (
  kinds: Array.NonEmptyReadonlyArray<Arbitrary.Arbitrary<number>>,
  minLength: number,
  maxLength: number,
): Arbitrary.Arbitrary<Array<number>> =>
  oneOf(Array.map(kinds, (kind) => Arbitrary.array(kind, { minLength, maxLength })));

/** A sample of moderate size. */
export const sample = (minLength: number, maxLength: number): Arbitrary.Arbitrary<Array<number>> =>
  samplesOf(observations, minLength, maxLength);

/** Infinities of one sign among ties: a value between opposite infinities is undefined. */
const withInfinities = [literal([0, 1, Infinity]), literal([0, 1, -Infinity])] as const;

/** A sample that may also be constant, huge or tiny, or hold infinities of one sign. */
export const extremeSample = (
  minLength: number,
  maxLength: number,
): Arbitrary.Arbitrary<Array<number>> =>
  oneOf([
    samplesOf(
      [...observations, scaled(1e300), scaled(1e-300), ...withInfinities],
      minLength,
      maxLength,
    ),
    Arbitrary.map(
      Arbitrary.all([between(-10, 10), integer(minLength, maxLength)]),
      ([value, count]) => Array.replicate(value, count),
    ),
  ]);

/** A sample with the same observations in another order. */
export const withPermutation = (
  xs: Arbitrary.Arbitrary<Array<number>>,
): Arbitrary.Arbitrary<{ readonly xs: Array<number>; readonly permuted: Array<number> }> =>
  Arbitrary.map(
    Arbitrary.all([xs, Arbitrary.array(between(0, 1), { minLength: 40, maxLength: 40 })]),
    ([values, keys]) => {
      const order = Array.sort(
        Array.map(values, (_, index) => index),
        Order.mapInput(Order.Number, (index: number) => keys[index] ?? 0),
      );
      return { xs: values, permuted: Array.map(order, (index) => values[index] ?? Number.NaN) };
    },
  );
