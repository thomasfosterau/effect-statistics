import { assert, describe, it } from "@effect/vitest";
import * as Arbitrary from "effect/Arbitrary";
import * as Array from "effect/Array";
import * as Order from "effect/Order";
import * as Predicate from "effect/Predicate";
import * as Schema from "effect/Schema";
import * as Linalg from "../src/Linalg.ts";
import * as Summary from "../src/Summary.ts";
import fixtures from "./fixtures/summary.json" with { type: "json" };
import {
  between,
  extremeSample,
  integer,
  literal,
  oneOf,
  sample,
  withPermutation,
} from "./helpers/arbitraries.ts";
import { seeded } from "./helpers/source.ts";

const samples: Record<string, ReadonlyArray<number>> = fixtures.samples;

const rules = ["sturges", "scott", "fd", "auto"] as const;

const isQuantileType = (statistic: number): statistic is Summary.QuantileType =>
  Number.isInteger(statistic) && statistic >= 1 && statistic <= 9;

const assertRelativeClose = (actual: number, expected: number, tolerance: number, label: string) =>
  assert.isAtMost(
    Math.abs(actual - expected),
    tolerance * Math.max(1, Math.abs(expected)),
    `${label}: ${actual} vs ${expected}`,
  );

describe("Summary", () => {
  it("quantiles of all nine Hyndman–Fan types match NumPy's methods", () =>
    Array.forEach(fixtures.quantiles, ({ sample: name, type, values }) => {
      if (!isQuantileType(type)) {
        assert.fail(`bad type ${type}`);
        return;
      }
      const xs = samples[name] ?? [];
      Array.forEach(fixtures.ps, (psEntry, index) => {
        const expected = values[index] ?? Number.NaN;
        assertRelativeClose(
          Summary.quantile(xs, psEntry, type),
          expected,
          1e-14,
          `${name} type ${type} p=${psEntry}`,
        );
      });
      const all = Summary.quantiles(xs, fixtures.ps, type);
      Array.forEach(fixtures.ps, (psEntry, index) =>
        assertRelativeClose(
          all[index] ?? Number.NaN,
          values[index] ?? Number.NaN,
          1e-14,
          `${name} type ${type} p=${psEntry} (sorted)`,
        ),
      );
    }));

  it.prop(
    "a NaN anywhere in the sample propagates to all quantiles and the ECDF",
    {
      before: Schema.Array(Schema.Finite),
      after: Schema.Array(Schema.Finite),
      p: Schema.Literals([0, 0.1, 0.5, 0.9, 1]),
      type: Schema.Literals([1, 2, 3, 4, 5, 6, 7, 8, 9]),
      weight: Schema.Literals([0, 1]),
    },
    ({ before, after, p: probability, type, weight }) => {
      const xs = [...before, Number.NaN, ...after];
      const weights = Array.map(xs, (_, index) => (index === before.length ? weight : 1));
      assert.isNaN(Summary.quantile(xs, probability, type));
      assert.deepStrictEqual(
        globalThis.Array.from(Summary.quantiles(xs, [0, probability, 1], type)),
        [Number.NaN, Number.NaN, Number.NaN],
      );
      assert.isNaN(Summary.median(xs));
      assert.isNaN(Summary.medianAbsoluteDeviation(xs));
      assert.isNaN(Summary.interquartileRange(xs));
      assert.isNaN(Summary.weightedQuantile(xs, weights, probability));
      Array.forEach([Summary.ecdf(xs), Summary.ecdf(xs, weights)], (cdf) => {
        assert.isNaN(cdf(-Infinity));
        assert.isNaN(cdf(0));
        assert.isNaN(cdf(Infinity));
      });
    },
    { arbitrary: { seed: 5 } },
  );

  it.prop(
    "quantiles stay within the sample, rise with p and ignore its order",
    {
      data: withPermutation(extremeSample(1, 40)),
      p: between(0, 1),
      step: between(0, 1),
      type: Schema.Literals([1, 2, 3, 4, 5, 6, 7, 8, 9]),
    },
    ({ data: { permuted, xs }, p: probability, step, type }) => {
      const ps = [0, probability, probability + (1 - probability) * step, 1];
      const quantiles = globalThis.Array.from(Summary.quantiles(xs, ps, type));
      const bounds = [Math.min(...xs), ...quantiles, Math.max(...xs)];
      Array.forEach(Array.zip(bounds, bounds.slice(1)), ([lower, upper]) =>
        assert.isAtMost(lower, upper),
      );
      // Adding 0 turns −0 into 0: the two are tied, so either may come first.
      assert.deepStrictEqual(
        Array.map(ps, (value) => Summary.quantile(permuted, value, type) + 0),
        Array.map(quantiles, (value) => value + 0),
      );
    },
    { arbitrary: { seed: 127, runs: 300 } },
  );

  it.prop(
    "moments ignore the sample's order and add up over its parts",
    { data: withPermutation(sample(2, 40)), at: between(0, 1) },
    ({ at, data: { permuted, xs } }) => {
      const whole = Summary.moments(xs);
      const scale = Math.max(...Array.map(xs, Math.abs));
      const cut = Math.round(at * xs.length);
      assert.isAtLeast(whole.mean, Math.min(...xs) - 1e-15 * scale);
      assert.isAtMost(whole.mean, Math.max(...xs) + 1e-15 * scale);
      assert.isAtLeast(whole.m2, 0);
      Array.forEach(
        [
          Summary.moments(permuted),
          Summary.combine(Summary.moments(xs.slice(0, cut)), Summary.moments(xs.slice(cut))),
        ],
        (other) => {
          assertRelativeClose(other.mean, whole.mean, 1e-14, "mean");
          assertRelativeClose(other.m2, whole.m2, 1e-9, "m2");
        },
      );
    },
    { arbitrary: { seed: 127, runs: 300 } },
  );

  it.prop(
    "a sample that isn't finite has the mean its sum gives, and no variance, whole or in parts",
    {
      xs: sample(1, 40),
      added: Arbitrary.array(literal([Infinity, -Infinity, Number.NaN]), {
        minLength: 1,
        maxLength: 3,
      }),
      at: between(0, 1),
      cut: between(0, 1),
      weight: between(0.5, 3),
    },
    ({ added, at, cut, weight, xs }) => {
      const position = Math.round(at * xs.length);
      const values = [...xs.slice(0, position), ...added, ...xs.slice(position)];
      const split = Math.round(cut * values.length);
      const expected = Array.reduce(values, 0, (total, value) => total + value);
      const weights = Array.replicate(weight, values.length);
      assert.deepStrictEqual(Summary.mean(values), expected);
      assert.deepStrictEqual(Summary.mean(values, weights), expected);
      Array.forEach(
        [
          Summary.moments(values),
          Summary.moments(values, weights),
          Summary.combine(
            Summary.moments(values.slice(0, split)),
            Summary.moments(values.slice(split)),
          ),
          Array.reduce(values, Summary.empty, (total, value) => Summary.add(total, value)),
        ],
        (moments) => {
          assert.deepStrictEqual(moments.mean, expected);
          assert.isNaN(moments.m2);
          assert.isNaN(moments.m3);
          assert.isNaN(moments.m4);
        },
      );
    },
    { arbitrary: { seed: 170, runs: 300 } },
  );

  it.prop(
    "the mean of a finite sample is finite and within it, even where its sum overflows",
    {
      xs: Arbitrary.array(
        oneOf([
          Arbitrary.map(between(-1, 1), (value) => value * Number.MAX_VALUE),
          literal([Number.MAX_VALUE, -Number.MAX_VALUE, 1e308, 1]),
        ]),
        { minLength: 1, maxLength: 40 },
      ),
      cut: between(0, 1),
      weight: literal([0.5, 1, 1e10]),
    },
    ({ cut, weight, xs }) => {
      const scale = Math.max(...Array.map(xs, Math.abs));
      const split = Math.round(cut * xs.length);
      const weights = Array.map(xs, (_, index) => weight * (1 + (index % 3)));
      const check = (actual: number, expected: number) => {
        assert.isTrue(Number.isFinite(actual));
        // The expected mean is of the sample over 1024, so compare there.
        assert.isAtMost(Math.abs(actual / 1024 - expected), (1e-14 * scale) / 1024);
      };
      const small = Array.map(xs, (value) => value / 1024);
      check(Summary.mean(xs), Summary.mean(small));
      check(Summary.moments(xs).mean, Summary.mean(small));
      check(Summary.mean(xs, weights), Summary.mean(small, weights));
      const parts = Summary.combine(
        Summary.moments(xs.slice(0, split)),
        Summary.moments(xs.slice(split)),
      );
      check(parts.mean, Summary.mean(small));
    },
    { arbitrary: { seed: 175, runs: 300 } },
  );

  it.prop(
    "identical huge values have no variance, weighted or not",
    {
      magnitude: between(150, 308),
      sign: literal([1, -1]),
      count: integer(2, 2000),
    },
    ({ count, magnitude, sign }) => {
      const value = sign * 10 ** magnitude;
      const xs = Array.replicate(value, count);
      const weights = Array.map(xs, (_, index) => 1 + (index % 3));
      Array.forEach([Summary.moments(xs), Summary.moments(xs, weights)], (moments) => {
        assert.strictEqual(moments.mean, value);
        assert.strictEqual(Summary.variance(moments), 0);
      });
    },
    { arbitrary: { seed: 191, runs: 200 } },
  );

  it("a variance past the largest double is infinite, and one within it survives a larger power", () => {
    const wide = [-3e200, 1e200, 2e200, 5e200];
    Array.forEach([Summary.moments(wide), Summary.moments(wide, [1, 2, 1, 1])], (moments) => {
      assert.strictEqual(Summary.variance(moments), Infinity);
      assert.strictEqual(moments.m4, Infinity);
    });
    // The fourth powers overflow, and the squares don't.
    assertRelativeClose(
      Summary.variance(Summary.moments([1e100, 2e100, 3e100])) / 1e200,
      1,
      1e-14,
      "1e100",
    );
    // An infinity that carries no weight doesn't count.
    const ignored = Summary.moments([1e300, Infinity, 1e300, 1e300], [0.1, 0, 0.1, 0.1]);
    assert.strictEqual(ignored.m2, 0);
  });

  it.prop(
    "ranks, frequencies and the ECDF account for every observation once",
    { xs: extremeSample(1, 40) },
    ({ xs }) => {
      const count = xs.length;
      const sum = (values: ArrayLike<number>) =>
        Array.reduce(globalThis.Array.from(values), 0, (total, value) => total + value);
      assert.strictEqual(sum(Summary.ranks(xs)), (count * (count + 1)) / 2);
      const { counts, values } = Summary.frequencies(xs);
      assert.strictEqual(sum(counts), count);
      const cdf = Summary.ecdf(xs);
      assert.strictEqual(cdf(Math.max(...xs)), 1);
      Array.forEach(globalThis.Array.from(values), (value, index) =>
        assert.closeTo(cdf(value), sum(counts.slice(0, index + 1)) / count, 1e-15),
      );
    },
    { arbitrary: { seed: 127, runs: 300 } },
  );

  it("a NaN affects only its own group and empty groups still return NaN", () => {
    const keys = [0, 1, 0, 1, 0, 1, -1];
    const xs = new Float64Array([2, -Infinity, Number.NaN, 5, 1, Infinity, Number.NaN]);
    assert.deepStrictEqual(globalThis.Array.from(Summary.groupQuantile(keys, xs, 3, 0.5)), [
      Number.NaN,
      5,
      Number.NaN,
    ]);
  });

  it("invalid probabilities and weights still throw when the sample contains NaN", () => {
    const xs = [1, Number.NaN];
    assert.throws(() => Summary.quantiles(xs, [0.5, 2]), Summary.SummaryError);
    assert.throws(() => Summary.weightedQuantile(xs, [1, -1], 0.5), Summary.SummaryError);
    assert.throws(() => Summary.ecdf(xs, [1]), Summary.SummaryError);
  });

  it("quantiles of a sample with infinities interpolate to an infinity, not to NaN", () => {
    const quantileOf = (
      xs: ReadonlyArray<number>,
      probability: number,
      type: Summary.QuantileType,
    ) => [
      Summary.quantile(xs, probability, type),
      Summary.quantiles(xs, [probability], type)[0],
      Summary.groupQuantile([0, 0, 0], xs, 1, probability)[0],
    ];
    const same = (value: number) => [value, value, value];
    assert.deepStrictEqual(quantileOf([1, Infinity, Infinity], 0.9, 7), same(Infinity));
    assert.deepStrictEqual(quantileOf([-Infinity, -Infinity, 1], 0.1, 7), same(-Infinity));
    assert.deepStrictEqual(quantileOf([-Infinity, 0, 1], 0.25, 7), same(-Infinity));
    assert.deepStrictEqual(quantileOf([0, 1, Infinity], 0.75, 7), same(Infinity));
    assert.strictEqual(Summary.quantile([Infinity], 0, 2), Infinity);
    // Halfway between opposite infinities is undefined; between opposite huge values it isn't.
    assert.deepStrictEqual(quantileOf([-Infinity, Infinity, Infinity], 0.25, 7), same(Number.NaN));
    assert.strictEqual(Summary.median([-Number.MAX_VALUE, Number.MAX_VALUE]), 0);
  });

  it.prop(
    "quantiles of a sample with infinities of one sign stay within it and rise with p",
    {
      finite: Schema.Array(Schema.Finite),
      infinities: Schema.Literals([1, 2, 5]),
      sign: Schema.Literals([-1, 1]),
      type: Schema.Literals([1, 2, 3, 4, 5, 6, 7, 8, 9]),
    },
    ({ finite, infinities, sign, type }) => {
      const xs = [...finite, ...Array.replicate(sign * Infinity, infinities)];
      const ps = Array.makeBy(21, (step) => step / 20);
      const quantiles = globalThis.Array.from(Summary.quantiles(xs, ps, type));
      const bounds = [Math.min(...xs), ...quantiles, Math.max(...xs)];
      Array.forEach(Array.zip(bounds, bounds.slice(1)), ([lower, upper]) =>
        assert.isAtMost(lower, upper),
      );
    },
    { arbitrary: { seed: 162, runs: 300 } },
  );

  it("selection leaves its input alone and agrees with sorting on large samples", () => {
    const source = seeded(1);
    const xs = Float64Array.from({ length: 10_001 }, () => source.nextDouble());
    const copy = xs.slice();
    const sorted = Array.sort(globalThis.Array.from(xs), Order.Number);
    assert.strictEqual(Summary.median(xs), sorted[5000]);
    assert.deepStrictEqual(globalThis.Array.from(xs), globalThis.Array.from(copy));
    assert.strictEqual(Summary.quantile([2, 2, 2, 2], 0.3), 2);
  });

  it("several quantiles by selection equal those of the sorted sample", () => {
    const source = seeded(3);
    // Large enough for Floyd–Rivest's sampling step, with ties and odd lengths.
    Array.forEach([100_003, 50_000], (count) => {
      const xs = Float64Array.from({ length: count }, () => Math.floor(source.nextDouble() * 5000));
      const sorted = Float64Array.from(Array.sort(globalThis.Array.from(xs), Order.Number));
      const ps = [0.9, 0, 0.1, 0.5, 0.50001, 1, 0.1];
      Array.forEach([1, 3, 6, 7, 9] as const, (type) => {
        const expected = Array.map(
          ps,
          (probability) => Summary.quantiles(sorted, [probability], type)[0],
        );
        assert.deepStrictEqual(globalThis.Array.from(Summary.quantiles(xs, ps, type)), expected);
        assert.strictEqual(
          Summary.quantile(xs, 0.37, type),
          Summary.quantiles(sorted, [0.37], type)[0],
        );
      });
    });
  });

  it("unweighted moments keep their digits at a large offset and odd length", () => {
    const source = seeded(4);
    const small = Float64Array.from({ length: 4001 }, () => source.nextDouble() * 10);
    // Adding 1e9 rounds each value; subtracting it again is exact, giving the reference.
    const xs = small.map((value) => 1e9 + value);
    const reference = Summary.moments(xs.map((value) => value - 1e9));
    const plain = Summary.moments(xs);
    assertRelativeClose(plain.mean - 1e9, reference.mean, 1e-6, "mean");
    assertRelativeClose(
      Summary.mean(globalThis.Array.from(xs)),
      plain.mean,
      1e-15,
      "mean of a plain array",
    );
    assertRelativeClose(plain.m2, reference.m2, 1e-12, "m2");
    assertRelativeClose(Summary.skewness(plain), Summary.skewness(reference), 1e-9, "skewness");
    assertRelativeClose(Summary.kurtosis(plain), Summary.kurtosis(reference), 1e-9, "kurtosis");
    assert.isNaN(Summary.mean([]));
  });

  it("weighted quantiles match NumPy's inverted CDF, and the ECDF", () => {
    Array.forEach(fixtures.weighted, ({ quantiles, values, weights }) =>
      Array.forEach(fixtures.ps.slice(1), (probability, index) =>
        assert.strictEqual(
          Summary.weightedQuantile(values, weights, probability),
          quantiles[index + 1],
          `p=${probability}`,
        ),
      ),
    );
    const callback = Summary.ecdf([3, 1, 2, 2]);
    assert.deepStrictEqual(Array.map([0, 1, 1.5, 2, 3, 9], callback), [0, 0.25, 0.25, 0.75, 1, 1]);
    assert.strictEqual(Summary.ecdf([1, 2], [3, 1])(1), 0.75);
  });

  it("moments match NumPy and SciPy, for every weight kind", () => {
    const { values, weights } = fixtures.moments;
    const firstMoments = Summary.moments(values);
    assertRelativeClose(Summary.variance(firstMoments), fixtures.moments.var, 1e-12, "variance");
    assertRelativeClose(Summary.skewness(firstMoments), fixtures.moments.skew, 1e-10, "skewness");
    assertRelativeClose(
      Summary.kurtosis(firstMoments),
      fixtures.moments.kurtosis,
      1e-10,
      "kurtosis",
    );
    const secondMoments = Summary.moments(values, weights);
    assertRelativeClose(secondMoments.mean, fixtures.moments.mean, 1e-13, "weighted mean");
    assertRelativeClose(
      Summary.variance(secondMoments, { kind: "analytic" }),
      fixtures.moments.awVar,
      1e-12,
      "analytic",
    );
    // Integer frequency weights equal repeating the observations.
    const repeated = Summary.moments([1, 2, 2, 3, 3, 3]);
    const frequency = Summary.moments([1, 2, 3], [1, 2, 3]);
    assertRelativeClose(
      Summary.variance(frequency, { kind: "frequency" }),
      Summary.variance(repeated),
      1e-14,
      "frequency",
    );
    assertRelativeClose(
      Summary.skewness(frequency),
      Summary.skewness(repeated),
      1e-13,
      "frequency skewness",
    );
  });

  it("merging summaries equals summarising the concatenation, at a large offset too", () => {
    const source = seeded(2);
    Array.forEach([0, 1e9], (offset) => {
      const xs = Float64Array.from({ length: 3000 }, () => offset + source.nextDouble() * 10);
      const ws = Float64Array.from({ length: 3000 }, () => source.nextDouble() * 2);
      const whole = Summary.moments(xs, ws);
      const chunks = [0, 17, 1000, 1001, 2500, 3000];
      const merged = Array.reduce(
        Array.zip(chunks, chunks.slice(1)),
        Summary.empty,
        (acc, [first, second]) =>
          Summary.combine(
            acc,
            Summary.moments(xs.subarray(first, second), ws.subarray(first, second)),
          ),
      );
      assertRelativeClose(merged.mean, whole.mean, 1e-15, `mean at ${offset}`);
      assertRelativeClose(merged.m2, whole.m2, 1e-9, `m2 at ${offset}`);
      assertRelativeClose(
        Summary.skewness(merged),
        Summary.skewness(whole),
        1e-6,
        `skewness at ${offset}`,
      );
      assertRelativeClose(
        Summary.kurtosis(merged),
        Summary.kurtosis(whole),
        1e-6,
        `kurtosis at ${offset}`,
      );
      // The variance at an offset of 1e9 keeps its digits (a naive Σx² would lose them all).
      assertRelativeClose(
        Summary.variance(whole, { corrected: false }),
        100 / 12,
        0.05,
        `variance at ${offset}`,
      );
    });
    const one = Array.reduce([4, 8, 15, 16, 23, 42], Summary.empty, (accumulated, value) =>
      Summary.add(accumulated, value),
    );
    assertRelativeClose(one.mean, 18, 1e-15, "streamed mean");
    assertRelativeClose(
      Summary.variance(one),
      Summary.variance(Summary.moments([4, 8, 15, 16, 23, 42])),
      1e-14,
      "streamed variance",
    );
  });

  it("histograms match NumPy's bin rules", () => {
    Array.forEach(fixtures.histograms, ({ bins, counts, edges }) => {
      const histogram = Summary.histogram(fixtures.moments.values, {
        bins: Predicate.isNumber(bins) ? bins : (rules.find((rule) => rule === bins) ?? "auto"),
      });
      assert.strictEqual(histogram.counts.length, counts.length, `${bins} bin count`);
      Array.forEach(edges, (edge, index) =>
        assertRelativeClose(
          histogram.edges[index] ?? Number.NaN,
          edge,
          1e-12,
          `${bins} edge ${index}`,
        ),
      );
      assert.deepStrictEqual(globalThis.Array.from(histogram.counts), counts, `${bins} counts`);
    });
    const weighted = Summary.histogram([0, 0.5, 1], { bins: [0, 0.5, 1], weights: [2, 3, 4] });
    assert.deepStrictEqual(globalThis.Array.from(weighted.counts), [2, 7]);
    assert.throws(() => Summary.histogram([1], { bins: [1, 0] }), Summary.SummaryError);
  });

  it("covariance and correlation", () => {
    assert.closeTo(Summary.covariance([1, 2, 3], [1, 2, 4]), 1.5, 1e-15);
    assert.closeTo(Summary.correlation([1, 2, 3], [-2, -4, -6]), -1, 1e-15);
    const matrix = Summary.covarianceMatrix([
      [1, 2, 3, 4],
      [2, 1, 4, 3],
      [0, 0, 1, 1],
    ]);
    assert.strictEqual(Linalg.get(matrix, 0, 1), Linalg.get(matrix, 1, 0));
    assert.closeTo(Linalg.get(matrix, 0, 0), 5 / 3, 1e-15);
    assert.closeTo(Linalg.get(matrix, 2, 1), Summary.covariance([2, 1, 4, 3], [0, 0, 1, 1]), 1e-15);
  });

  it("correlation keeps its digits at any scale", () => {
    const expected = 9 / Math.sqrt(84);
    const pattern = [1, 2, 4];
    Array.forEach([1e-322, 1e-170, 1e-9, 1, 1e200, 4e307], (scale) =>
      assert.closeTo(
        Summary.correlation(
          Array.map(pattern, (value) => value * scale),
          [1, 2, 3],
        ),
        expected,
        1e-15,
        `${scale}`,
      ),
    );
    // The rounding error of the mean is as large as the deviations.
    assert.closeTo(Summary.correlation([1, 1 + Number.EPSILON], [0, 1]), 1, 1e-15);
    assert.isNaN(Summary.correlation([1, 2, Infinity], [1, 2, 3]));
    assert.isNaN(Summary.correlation([0.1, 0.1, 0.1], [1, 2, 4]));
    assert.isNaN(Summary.correlation([], []));
    assert.throws(() => Summary.correlation([1, 2], [1]), Summary.SummaryError);
  });

  it("weighted correlation ignores the weights' scale and observations of weight 0", () => {
    const xs = [1, 2, 4, 7];
    const ys = [2, 1, 5, 4];
    const weights = [1, 2, 3, 4];
    const expected = Summary.correlation(xs, ys, weights);
    // The weights may sum to 1, or to less.
    Array.forEach([0.1, 0.01, 1e-300, 1e300], (scale) =>
      assert.closeTo(
        Summary.correlation(
          xs,
          ys,
          Array.map(weights, (weight) => weight * scale),
        ),
        expected,
        1e-15,
        `${scale}`,
      ),
    );
    assert.strictEqual(
      Summary.correlation([...xs, 1e300], [...ys, -1e300], [...weights, 0]),
      expected,
    );
    assert.isNaN(Summary.correlation([...xs, Number.NaN], [...ys, 1], [...weights, 0]));
  });

  it.prop(
    "a correlation is in [-1, 1] or NaN, and is symmetric",
    { pairs: Schema.Array(Schema.Tuple([Schema.Finite, Schema.Finite])) },
    ({ pairs }) => {
      const xs = Array.map(pairs, ([first]) => first);
      const ys = Array.map(pairs, ([, second]) => second);
      const correlation = Summary.correlation(xs, ys);
      const varies = (values: ReadonlyArray<number>) => values.some((value) => value !== values[0]);
      if (varies(xs) && varies(ys)) assert.isAtMost(Math.abs(correlation), 1);
      else assert.isNaN(correlation);
      assert.deepStrictEqual(Summary.correlation(ys, xs), correlation);
    },
    { arbitrary: { seed: 162, runs: 1000 } },
  );

  it("Gini and Lorenz, plain and grouped", () => {
    assert.strictEqual(Summary.gini([5, 5, 5]), 0);
    assert.closeTo(Summary.gini([0, 0, 0, 1]), 0.75, 1e-15);
    // A grouped table equals the same individuals listed out.
    assert.closeTo(
      Summary.gini([10, 20, 60], [3, 2, 1]),
      Summary.gini([10, 10, 10, 20, 20, 60]),
      1e-15,
    );
    const curve = Summary.lorenz([1, 1, 2]);
    assert.deepStrictEqual(globalThis.Array.from(curve.share), [0, 0.25, 0.5, 1]);
  });

  it("grouped reductions over an integer key column", () => {
    const keys = new Int32Array([2, 0, 1, 1, 0, 2, 2, 5]);
    const values = [9, 1, 4, 6, 3, 7, 8, 100];
    assert.deepStrictEqual(globalThis.Array.from(Summary.groupCount(keys, 3)), [2, 2, 3]);
    assert.deepStrictEqual(globalThis.Array.from(Summary.groupSum(keys, values, 3)), [4, 10, 24]);
    assert.deepStrictEqual(
      globalThis.Array.from(Summary.groupMean(keys, values, 4)).slice(0, 3),
      [2, 5, 8],
    );
    assert.isTrue(Number.isNaN(Summary.groupMean(keys, values, 4)[3] ?? 0));
    assert.deepStrictEqual(
      globalThis.Array.from(Summary.groupQuantile(keys, values, 3, 0.5)),
      [2, 5, 8],
    );
    assert.deepStrictEqual(
      globalThis.Array.from(Summary.groupMean(keys, values, 3, [1, 3, 1, 1, 1, 1, 1, 1])),
      [(1 * 3 + 3) / 4, 5, 8],
    );
  });
});
