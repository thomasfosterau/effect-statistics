/** Heavy tails, tail shapes close to their limit, and very large shapes. Reference values are mpmath's, at 50 digits or more. */
import { assert, describe, it } from "@effect/vitest";
import * as Array from "effect/Array";
import * as Distribution from "../src/Distribution.ts";
import * as Special from "../src/Special.ts";

const assertRelative = (actual: number, expected: number, tolerance: number, label: string) =>
  assert.closeTo(actual, expected, tolerance * Math.abs(expected), label);

/** Shape, mean, variance, skewness and excess kurtosis. */
type Moments = readonly [number, number, number, number, number];

const gevMoments: ReadonlyArray<Moments> = [
  [1e-17, 0.5772156649015329, 1.6449340668482264, 1.1395470994046488, 2.4000000000000004],
  [1e-8, 0.5772156747920929, 1.6449341098789998, 1.139547159070774, 2.400000289176899],
  [-1e-8, 0.577215655010973, 1.6449340238174552, 1.1395470397385257, 2.3999997108231317],
  [1e-5, 0.577225555552235, 1.6449770987923724, 1.1396067667567902, 2.400289192145678],
  [0.001, 0.5782056293586479, 1.6492488890051689, 1.1455260279346362, 2.429070973712183],
  [0.01, 0.5871979644107792, 1.6891637935470623, 1.2004785197625563, 2.7051349783718046],
  [-0.01, 0.5674148808493963, 1.6030491620026113, 1.0810737598072662, 2.1254458865865713],
  [0.07, 0.6512583376861224, 2.014291106435993, 1.6330233967022596, 5.498421218860487],
  [0.2, 0.8211485686265169, 3.3440355622978815, 3.535071604621395, 45.091512125815775],
  [-0.2, 0.40915628800119697, 1.1057494495779332, 0.25410960370674746, -0.1197099362177982],
];

const weibullMoments: ReadonlyArray<Moments> = [
  [100000000, 0.9999999942278435, 1.6449340238174553e-16, -1.1395470397385257, 2.3999997108231317],
  [100000, 0.9999942279422557, 1.6448910372477482e-10, -1.1394874345084645, 2.399710838377529],
  [10000, 0.9999422883231625, 1.6445038762822376e-8, -1.1389505609250348, 2.3971097566600896],
  [1000, 0.9994237724845955, 1.640642681484991e-6, -1.1335927306601352, 2.371234264109682],
  [100, 0.9943258511915061, 0.00016030491620026111, -1.0810737598072662, 2.1254458865865713],
  [15, 0.9656640581309746, 0.006236809688850442, -0.7873654487194687, 0.9973335881277778],
  [2, 0.886226925452758, 0.2146018366025517, 0.6311106578189372, 0.24508930068763807],
  [0.5, 2, 20, 6.618761213399377, 84.72],
];

const chiMoments: ReadonlyArray<Moments> = [
  [1, 0.7978845608028654, 0.3633802276324187, 0.995271746431156, 0.8691773036059741],
  [2, 1.2533141373155003, 0.4292036732051034, 0.6311106578189372, 0.24508930068763807],
  [10, 3.084327759799864, 0.4869222701279531, 0.23742881429010143, 0.008520286211761737],
  [49, 6.96437913268813, 0.49742329617813336, 0.10230284732823428, 0.0003217967226419108],
  [100, 9.975031639551052, 0.4987437899554739, 0.07115252023141572, 7.611758446649681e-5],
  [1e4, 99.9975000312539, 0.49998749937503906, 0.00707150975304685, 7.50112492964883e-9],
  [1e6, 999.9997500000312, 0.4999998749999375, 0.0007071072231282803, 7.500011249992969e-13],
  [1e12, 999999.99999975, 0.499999999999875, 7.071067811869895e-7, 7.50000000001125e-25],
];

/** `a`, `x`, and the tail of Gamma(a) on the side of `x`: `P(a, x)` below `a`, `Q(a, x)` from it. */
const gammaTails: ReadonlyArray<readonly [number, number, number]> = [
  [100000, 93675.44467966324, 3.932625047958639e-93],
  [100000, 98418.8611699158, 2.510055744605881e-7],
  [100000, 99834.17015950078, 0.30026589903936657],
  [100000, 99996.83772233983, 0.4964311060432285],
  [100000, 100000, 0.4995794778896348],
  [100000, 100094.86832980505, 0.3817228057318999],
  [100000, 100948.68329805051, 0.001387513680833018],
  [100000, 106324.55532033676, 8.644924638428654e-86],
  [100000, 90000.01, 1.98045829269264e-235],
  [100000, 109990.00000000001, 6.594734663042182e-206],
  [100000, 89000, 1.9914234652538268e-286],
  [100000, 111000.00000000001, 1.3112853826475942e-247],
  [1000000, 980000, 1.8371857329071327e-90],
  [1000000, 995000, 2.749580359270071e-7],
  [1000000, 999475.6, 0.300084205178797],
  [1000000, 999990, 0.4961436048322731],
  [1000000, 1000000, 0.4998670192391274],
  [1000000, 1000300, 0.38197289661199185],
  [1000000, 1003000, 0.0013617406462175915],
  [1000000, 1020000, 3.8098103227133604e-88],
  [1000000000, 999983417.0159501, 0.3000028354096738],
  [1000000000, 1000009486.8329805, 0.3820849194530736],
  [1000000000, 999841886.1169916, 2.862756601805267e-7],
  [1000000000000, 999999475600, 0.3000002622910991],
  [1000000000000, 999995000000, 2.866396783250204e-7],
  [1000000000000, 1000003000000, 0.0013499098499169014],
  [1000000000000000, 999999983417016, 0.30000018147087076],
  [1000000000000000, 999999841886117, 2.866511961616137e-7],
  [1000000000000000, 1000000094868329.8, 0.0013498984130716981],
];

const assertMoments = (
  make: (shape: number) => Distribution.Univariate,
  rows: ReadonlyArray<Moments>,
) =>
  Array.forEach(rows, ([shape, mean, variance, skewness, kurtosis]) => {
    const univariate = make(shape);
    assertRelative(univariate.mean, mean, 1e-13, `mean at ${shape}`);
    assertRelative(univariate.variance, variance, 1e-12, `variance at ${shape}`);
    assertRelative(univariate.skewness, skewness, 1e-11, `skewness at ${shape}`);
    assertRelative(univariate.kurtosis, kurtosis, 1e-10, `kurtosis at ${shape}`);
  });

describe("a tail shape close to 0", () => {
  it("keeps the GEV's moments", () =>
    assertMoments((shape) => Distribution.generalisedExtremeValue(shape), gevMoments));

  it("keeps the moments of a Weibull with a large shape", () =>
    assertMoments((shape) => Distribution.weibull(shape), weibullMoments));

  it("takes the GEV to the Gumbel", () => {
    const gumbel = Distribution.gumbel(2, 3);
    Array.forEach([1e-9, -1e-9, 1e-15, -1e-15, 1e-17, 1e-200], (shape) => {
      const gev = Distribution.generalisedExtremeValue(shape, 2, 3);
      // The first-order difference in the shape is at most x² / 2 or so here.
      const tolerance = 100 * Math.abs(shape) + 1e-14;
      Array.forEach([-3, 0, 2, 5, 20], (value) => {
        assertRelative(gev.cdf(value), gumbel.cdf(value), tolerance, `cdf(${value})`);
        assertRelative(gev.survival(value), gumbel.survival(value), tolerance, `sf(${value})`);
        assertRelative(gev.density(value), gumbel.density(value), tolerance, `pdf(${value})`);
      });
      assertRelative(gev.variance, gumbel.variance, tolerance, "variance");
      assertRelative(gev.skewness, gumbel.skewness, tolerance, "skewness");
      assertRelative(gev.kurtosis, gumbel.kurtosis, tolerance, "kurtosis");
    });
  });
});

it("the chi keeps its moments with many degrees of freedom", () =>
  assertMoments((df) => Distribution.chi(df), chiMoments));

describe("far tails with few degrees of freedom", () => {
  it("quantiles too small for a double are 0, and too large are Infinity", () => {
    assert.strictEqual(Distribution.beta(0.1, 1).quantile(1e-50), 0);
    assert.strictEqual(Distribution.f(2, 0.2).inverseSurvival(1e-50), Infinity);
    assert.strictEqual(Distribution.f(0.2, 2).quantile(1e-50), 0);
  });

  it("Student-t quantiles and survival invert each other where t² overflows", () =>
    Array.forEach(
      [
        [0.1, 1e-20, 1.6044257056665287e196],
        [0.5, 1e-100, 1.02849115631634e199],
      ] as const,
      ([df, probability, expected]) => {
        const studentT = Distribution.studentT(df);
        const quantile = studentT.inverseSurvival(probability);
        assertRelative(quantile, expected, 1e-12, `quantile at ${df}`);
        assertRelative(studentT.quantile(probability), -expected, 1e-12, `lower at ${df}`);
        assertRelative(studentT.survival(quantile), probability, 1e-12, `survival at ${df}`);
        // P(T > t) is proportional to t^−ν, so the density is ν P / t.
        assertRelative(
          studentT.logDensity(quantile),
          Math.log((df * probability) / quantile),
          1e-12,
          `density at ${df}`,
        );
      },
    ));

  it("an F quantile is right where its beta variable underflows but it doesn't", () =>
    // 1 − I_x(1, b) = (1 − x)^b, so with d1 = 2 the quantile is (q^(−2/d2) − 1) d2 / 2.
    assertRelative(Distribution.f(2, 0.02).inverseSurvival(1e-3) / 1e298, 1, 1e-11, "upper tail"));
});

describe("beta quantiles", () => {
  it("match the closed form p^(1/a) of beta(a, 1) at any shape and probability", () =>
    Array.forEach([0.05, 0.5, 3, 118, 130, 150, 2022, 1e5], (shape) =>
      Array.forEach([0.6, 1e-3, 1e-14, 1e-20, 1e-100, 1e-300], (probability) => {
        const expected = probability ** (1 / shape);
        assertRelative(
          Distribution.beta(shape, 1).quantile(probability),
          expected,
          1e-12,
          `beta(${shape}, 1) at ${probability}`,
        );
      }),
    ));

  it("match the closed form of F(2, d2) in a far tail", () =>
    assertRelative(
      Distribution.f(2, 300).inverseSurvival(1e-20),
      150 * Math.expm1(-Math.log(1e-20) / 150),
      1e-12,
      "F(2, 300)",
    ));

  it("keep a small root at a probability above a half", () =>
    assertRelative(Distribution.beta(0.01, 1).quantile(0.6), 0.6 ** 100, 1e-12, "beta(0.01, 1)"));

  it("settle on the root from a start on either side of it", () =>
    Array.forEach(
      [
        [26898.9901156845, 84.49453844626481, 9.167398282184033e-300],
        [2816.4383688115895, 92.1914717011739, 1.4358783445135991e-299],
        [0.7, 8, 0.6],
      ] as const,
      ([first, second, probability]) =>
        assertRelative(
          Special.betaI(first, second, Special.betaIInverse(first, second, probability)),
          probability,
          1e-9,
          `beta(${first}, ${second})`,
        ),
    ));

  it("are 1 where the root rounds to 1", () =>
    assert.closeTo(Distribution.beta(89_876, 0.0139).quantile(0.42), 1, 1e-15));
});

it("gamma quantiles too small to invert reach the smallest doubles without NaN", () =>
  // P(a, x) tends to x^a / Γ(a + 1).
  Array.forEach([0.0618, 0.05, 0.01], (shape) =>
    assert.approximately(
      Distribution.gamma(shape).quantile(1e-20),
      Math.exp((Math.log(1e-20) + Special.logGamma(shape + 1)) / shape),
      1e-320,
    ),
  ));

describe("gamma with a very large shape", () => {
  it("has the right tails near its mean", () =>
    Array.forEach(gammaTails, ([shape, value, expected]) => {
      const gamma = Distribution.gamma(shape);
      const [near, far] =
        value < shape
          ? [gamma.cdf(value), gamma.survival(value)]
          : [gamma.survival(value), gamma.cdf(value)];
      assertRelative(near, expected, 1e-12, `gamma(${shape}) at ${value}`);
      assertRelative(far, 1 - expected, 1e-12, `gamma(${shape}) at ${value}, other tail`);
    }));

  it("agrees with the series and continued fraction where the expansion takes over", () =>
    // Either side of the shape at which the method changes, and of the range of x.
    Array.forEach([0.9, 0.99, 1, 1.01, 1.1], (ratio) => {
      const tail = (shape: number, value: number) =>
        Math.log(ratio < 1 ? Special.gammaP(shape, value) : Special.gammaQ(shape, value));
      const shape = 1e5;
      const step = 1e-9;
      assertRelative(
        tail(shape * (1 - step), shape * (1 - step) * ratio),
        tail(shape, shape * ratio),
        1e-8,
        `shape at ${ratio}`,
      );
      assertRelative(
        tail(shape, shape * ratio * (1 - step)),
        tail(shape, shape * ratio * (1 + step)),
        1e-6,
        `x at ${ratio}`,
      );
    }));

  it("has quantiles that invert its CDF", () =>
    Array.forEach([1e6, 1e9, 1e12], (shape) =>
      Array.forEach([1e-10, 0.1, 0.5, 0.9], (probability) => {
        // A neighbouring double moves the CDF by up to about √a ulps.
        const tolerance = 1e-14 * Math.sqrt(shape) + 1e-12;
        assertRelative(
          Special.gammaP(shape, Special.gammaPInverse(shape, probability)),
          probability,
          tolerance,
          `gamma(${shape}) at ${probability}`,
        );
      }),
    ));
});

/** Degrees of freedom, `P(T > 2)`, `P(T > 8)`, the quantile at `1 − 2⁻¹⁰`, and the entropy. */
type StudentT = readonly [number, number, number, number, number];

const studentTs: ReadonlyArray<StudentT> = [
  [3e5, 0.02275058187361252, 6.242889216918939e-16, 3.0972964197581176, 1.4189418665407838],
  [1e6, 0.022750266925659603, 6.22753171660126e-16, 3.097277280620164, 1.4189395332049226],
  [1e8, 0.022750133297953376, 6.221026254114769e-16, 3.0972691602228015, 1.4189385432046728],
  [1e10, 0.02275013196167695, 6.220961231067057e-16, 3.0972690790190245, 1.4189385333046727],
  [1e12, 0.022750131948314184, 6.220960580839736e-16, 3.097269078206987, 1.4189385332056728],
  [1e14, 0.022750131948180558, 6.220960574337463e-16, 3.0972690781988663, 1.4189385332046827],
  // From here on it is the normal, to a double's precision.
  [1e18, 0.02275013194817921, 6.220960574271791e-16, 3.0972690781987846, 1.4189385332046727],
  [1e200, 0.02275013194817921, 6.220960574271791e-16, 3.0972690781987846, 1.4189385332046727],
  [1e308, 0.02275013194817921, 6.220960574271791e-16, 3.0972690781987846, 1.4189385332046727],
];

/** Both degrees of freedom, the CDF at 2 and at ⅛, and the entropy. */
type FisherF = readonly [number, number, number, number, number];

const fs: ReadonlyArray<FisherF> = [
  [5, 3e5, 0.9247614481625142, 0.01317010574385695, 0.8136688442503442],
  [1, 1e6, 0.8427004816191653, 0.27632631563600374, 0.7837586104743504],
  [5, 1e10, 0.9247647537543169, 0.013169986819555397, 0.8136571779808993],
  [3, 1e14, 0.8883897749052801, 0.054642915808974075, 0.9555076672673272],
  [5, 1e18, 0.9247647538534878, 0.013169986815987557, 0.8136571776308993],
  [12, 1e12, 0.9796589705820015, 0.00013055446292494717, 0.4651439314019886],
];

describe("very many degrees of freedom", () => {
  it("Student-t approaches the normal", () =>
    Array.forEach(studentTs, ([df, near, far, quantile, entropy]) => {
      const student = Distribution.studentT(df);
      const label = `t(${df})`;
      assertRelative(student.survival(2), near, 1e-13, `${label} at 2`);
      assertRelative(student.cdf(-8), far, 1e-13, `${label} at −8`);
      assertRelative(student.inverseSurvival(2 ** -10), quantile, 1e-14, `${label} quantile`);
      assertRelative(student.entropy, entropy, 1e-14, `${label} entropy`);
    }));

  it("F approaches a chi-squared over its degrees of freedom", () =>
    Array.forEach(fs, ([d1, d2, above, below, entropy]) => {
      const fisher = Distribution.f(d1, d2);
      const reciprocal = Distribution.f(d2, d1);
      const label = `F(${d1}, ${d2})`;
      assertRelative(fisher.cdf(2), above, 1e-13, `${label} at 2`);
      assertRelative(fisher.cdf(0.125), below, 1e-13, `${label} at ⅛`);
      assertRelative(reciprocal.survival(0.5), above, 1e-13, `1 / ${label} at ½`);
      assertRelative(fisher.quantile(below), 0.125, 1e-13, `${label} quantile`);
      assertRelative(reciprocal.quantile(1 - above), 0.5, 1e-13, `1 / ${label} quantile`);
      assertRelative(fisher.entropy, entropy, 1e-13, `${label} entropy`);
    }));

  it("the incomplete beta function is continuous where the gamma form takes over", () =>
    // At the first shape, and at the second shape for a given first.
    Array.forEach([0.5, 1, 1.5], (ratio) =>
      Array.forEach(
        [
          [1e5, 2.5],
          [1e6, Math.cbrt(1e5)],
        ] as const,
        ([large, other]) => {
          const at = (shift: number) => {
            const first = large * (1 + shift);
            return Special.betaI(other, first, (ratio * other) / first);
          };
          assertRelative(at(-1e-9), at(1e-9), 1e-7, `${other} of ${large} at ${ratio}`);
        },
      ),
    ));

  it("beta quantiles invert its CDF", () =>
    Array.forEach([1e5, 1e9, 1e15, 1e200], (large) =>
      Array.forEach([0.5, 1, 9, 400, 2e5], (other) =>
        Array.forEach([1e-10, 0.1, 0.5, 0.9], (probability) => {
          const value = Special.betaIInverse(other, large, probability);
          assertRelative(
            Special.betaI(other, large, value),
            probability,
            1e-11,
            `beta(${other}, ${large}) at ${probability}`,
          );
        }),
      ),
    ));
});

/** Both degrees of freedom, a value below the mode, and the CDF, log density and entropy. */
const largeFs: ReadonlyArray<readonly [number, number, number, number, number, number]> = [
  [3e4, 2e5, 0.9825280081263633, 0.022398879225205573, 1.819241089412579, -3.3191002408428796],
  [1e6, 1e6, 0.9960079840319361, 0.02275005096163173, 3.299665320540204, -4.795669065217519],
  [1e8, 4e6, 0.9985597767201543, 0.022786056984513157, 4.318994392594553, -5.815779656019237],
  [1e12, 3e12, 0.9999967340163429, 0.02275008786374413, 10.406158486878955, -11.906157398254043],
  [1e18, 1e16, 0.99999997157466, 0.022750132838566393, 15.150193525736784, -16.650193455041137],
];

describe("two very large beta shapes", () => {
  it("F has the right CDF, quantiles, density and entropy", () =>
    Array.forEach(largeFs, ([d1, d2, value, probability, logDensity, entropy]) => {
      const fisher = Distribution.f(d1, d2);
      const label = `F(${d1}, ${d2})`;
      // A neighbouring double of `value` moves the CDF by about √d ulps.
      const tolerance = 1e-12 + 1e-15 * Math.sqrt(Math.min(d1, d2));
      assertRelative(fisher.cdf(value), probability, tolerance, `${label} CDF`);
      assertRelative(fisher.survival(value), 1 - probability, tolerance, `${label} survival`);
      assertRelative(fisher.quantile(probability), value, 1e-14, `${label} quantile`);
      assertRelative(fisher.inverseSurvival(1 - probability), value, 1e-14, `${label} inverse`);
      assertRelative(fisher.logDensity(value), logDensity, tolerance, `${label} log density`);
      assertRelative(fisher.entropy, entropy, 1e-13, `${label} entropy`);
    }));

  it("equal shapes keep the symmetry, and the normal's limit", () =>
    Array.forEach([1e4, 1e5, 1e8, 1e14, 1e18, 1e100], (shape) => {
      const beta = Distribution.beta(shape, shape);
      const entropyOfNormal = 0.5 * Math.log((2 * Math.PI * Math.E) / 8 / shape);
      assertRelative(beta.cdf(0.5), 0.5, 1e-13, `beta(${shape}) at ½`);
      assertRelative(Distribution.f(shape, shape).cdf(1), 0.5, 1e-13, `F(${shape}) at 1`);
      assertRelative(beta.entropy, entropyOfNormal, 1 / shape + 1e-13, `beta(${shape}) entropy`);
    }));

  it("the CDF is continuous where the method changes", () =>
    Array.forEach([-3, -0.5, 0, 0.5, 3], (zScore) => {
      const at = (shape: number) =>
        Special.betaI(shape, 1e6, (shape + zScore * Math.sqrt(shape)) / (shape + 1e6));
      assertRelative(at(1e4 * (1 - 1e-9)), at(1e4), 1e-8, `z = ${zScore}`);
    }));

  it("moments don't overflow", () => {
    const fisher = Distribution.f(5, 1e160);
    assertRelative(fisher.variance, 0.4, 1e-14, "F variance");
    assertRelative(fisher.kurtosis, 2.4, 1e-14, "F kurtosis");
    const beta = Distribution.beta(1e120, 3e120);
    assertRelative(beta.variance, 3 / 64 / 1e120, 1e-14, "beta variance");
    assertRelative(beta.kurtosis, (6 * (4 / 3 - 1)) / 4e120, 1e-14, "beta kurtosis");
  });

  it("a beta's density keeps its digits when one shape is much larger", () =>
    // x = 1 − 2⁻⁵³ with a ln x = −1e18 · 2⁻⁵³, and B(a, 5) = 4! / a⁵ to a double.
    assertRelative(
      Distribution.beta(1e18, 5).logDensity(1 - 2 ** -53),
      -1e18 * 2 ** -53 - 4 * 53 * Math.LN2 + 5 * Math.log(1e18) - Math.log(24),
      1e-14,
      "beta(1e18, 5)",
    ));

  it("values at the ends of the doubles give a result", () => {
    const fisher = Distribution.f(1e160, 1e160);
    assert.strictEqual(fisher.cdf(1e308), 1);
    assert.strictEqual(fisher.cdf(1e-300), 0);
    assert.isNaN(fisher.logDensity(Number.NaN));
    assert.strictEqual(Distribution.f(1e160, 20).logDensity(1e308), -Infinity);
  });
});
