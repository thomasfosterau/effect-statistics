import { assert, describe, it } from "@effect/vitest";
import * as Array from "effect/Array";
import * as Result from "effect/Result";
import * as Fft from "../src/Fft.ts";
import * as Integrate from "../src/Integrate.ts";
import * as Interpolate from "../src/Interpolate.ts";
import fx from "./fixtures/numerics.json" with { type: "json" };
import { assertSuccess } from "./helpers/result.ts";

const assertClose = (actual: number, expected: number, tolerance: number, label: string) =>
  assert.closeTo(actual, expected, tolerance * Math.max(1, Math.abs(expected)), label);

const assertAll = (
  actual: ArrayLike<number>,
  expected: ReadonlyArray<number>,
  tolerance: number,
  label: string,
) => {
  assert.strictEqual(actual.length, expected.length, `${label} length`);
  Array.forEach(expected, (exponent, index) =>
    assertClose(actual[index] ?? Number.NaN, exponent, tolerance, `${label} ${index}`),
  );
};

describe("Integrate", () => {
  const tight = { absolute: 1e-13, relative: 1e-13 };
  it("quad matches SciPy, with infinite ranges and end singularities", () => {
    const cases: ReadonlyArray<
      readonly [keyof typeof fx.quad, (x: number) => number, number, number]
    > = [
      ["gauss", (value) => Math.exp((-value * value) / 2), -Infinity, Infinity],
      ["sinlog", (value) => Math.sin(value) * Math.log(value), 0, Math.PI],
      ["sqrt", (value) => 1 / Math.sqrt(value), 0, 1],
      ["tail", (value) => Math.exp(-value) * value * value, 1, Infinity],
      ["lower", (value) => 1 / (1 + value * value), -Infinity, 0],
      ["osc", (value) => Math.cos(20 * value) * Math.exp(-value), 0, 3],
    ];
    Array.forEach(cases, ([key, transform, first, second]) =>
      assertClose(
        assertSuccess(Integrate.quad(transform, first, second, tight)).value,
        fx.quad[key],
        1e-11,
        key,
      ),
    );
  });

  it("quad reverses the sign for reversed limits and fails when it cannot converge", () => {
    assertClose(assertSuccess(Integrate.quad((value) => value, 2, 0)).value, -2, 1e-14, "reversed");
    assert.isTrue(Result.isFailure(Integrate.quad((value) => 1 / value, 0, 1, { limit: 50 })));
  });

  it("Gauss–Legendre and Gauss–Hermite rules match NumPy", () => {
    Array.forEach(["1", "2", "5", "20", "64"] as const, (name) => {
      const rule = Integrate.gaussLegendre(Number(name));
      assertAll(rule.nodes, fx.legendre[name][0] ?? [], 1e-14, `legendre ${name} nodes`);
      assertAll(rule.weights, fx.legendre[name][1] ?? [], 1e-13, `legendre ${name} weights`);
    });
    Array.forEach(["1", "2", "5", "20", "60"] as const, (name) => {
      const rule = Integrate.gaussHermite(Number(name));
      assertAll(rule.nodes, fx.hermite[name][0] ?? [], 1e-13, `hermite ${name} nodes`);
      Array.forEach(fx.hermite[name][1] ?? [], (weight, index) =>
        assert.closeTo(
          rule.weights[index] ?? 0,
          weight,
          1e-12 * weight,
          `hermite ${name} weight ${index}`,
        ),
      );
    });
  });

  it("rules integrate what they should exactly", () => {
    assertClose(
      Integrate.legendre((value) => value ** 7 - value ** 2, -1, 3, 4),
      (3 ** 8 - 1) / 8 - 28 / 3,
      1e-13,
      "degree 7",
    );
    assertClose(
      Integrate.normalExpectation((value) => value ** 4, 1, 2),
      1 + 6 * 4 + 3 * 16,
      1e-13,
      "E[X⁴]",
    );
  });
});

describe("Interpolate", () => {
  const evaluate = (interpolant: Interpolate.Interpolant) => Array.map(fx.xq, interpolant.at);
  it("linear matches np.interp", () =>
    assertAll(evaluate(Interpolate.linear(fx.x, fx.y)), fx.linear, 1e-14, "linear"));

  it("PCHIP matches SciPy, including flat and monotone data", () => {
    assertAll(evaluate(Interpolate.pchip(fx.x, fx.y)), fx.pchip, 1e-12, "pchip");
    assertAll(evaluate(Interpolate.pchip(fx.x, fx.monoY)), fx.pchipMono, 1e-12, "monotone");
  });

  it("the natural cubic spline matches SciPy, with its derivative", () => {
    const spline = Interpolate.naturalCubic(fx.x, fx.y);
    assertAll(evaluate(spline), fx.natural, 1e-11, "values");
    assertAll(Array.map(fx.xq, spline.derivative), fx.naturalD1, 1e-10, "derivative");
  });

  it("the smoothing spline matches make_smoothing_spline", () =>
    Array.forEach(["0.01", "1.0", "100.0"] as const, (lambda) =>
      assertAll(
        evaluate(Interpolate.smoothingSpline(fx.x, fx.ys, { lambda: Number(lambda) })),
        fx.smooth[lambda],
        1e-10,
        `λ = ${lambda}`,
      ),
    ));

  it("rejects knots that are not increasing", () =>
    assert.throws(() => Interpolate.pchip([0, 2, 1], [0, 1, 2]), Interpolate.KnotError));
});

describe("Fft", () => {
  it("matches NumPy for powers of two and other lengths", () =>
    Array.forEach(["fft1", "fft8", "fft12", "fft17", "fft64"] as const, (key) => {
      const current = fx[key];
      const complex = Fft.forward(current.re, current.im);
      assertAll(complex.re, current.Fre, 1e-12, `${key} re`);
      assertAll(complex.im, current.Fim, 1e-12, `${key} im`);
      const back = Fft.inverse(complex.re, complex.im);
      assertAll(back.re, current.re, 1e-13, `${key} round trip re`);
      assertAll(back.im, current.im, 1e-13, `${key} round trip im`);
    }));

  it("real transforms match rfft and round-trip", () =>
    Array.forEach(["rfft10", "rfft16", "rfft7"] as const, (key) => {
      const current = fx[key];
      const complex = Fft.realForward(current.x);
      assertAll(complex.re, current.re, 1e-12, `${key} re`);
      assertAll(complex.im, current.im, 1e-12, `${key} im`);
      assertAll(
        Fft.realInverse(complex.re, complex.im, current.x.length),
        current.x,
        1e-13,
        `${key} round trip`,
      );
    }));

  it("convolve matches np.convolve", () =>
    assertAll(Fft.convolve(fx.conv.a, fx.conv.b), fx.conv.full, 1e-12, "convolve"));
});
