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
  Array.forEach(expected, (e, i) =>
    assertClose(actual[i] ?? Number.NaN, e, tolerance, `${label} ${i}`),
  );
};

describe("Integrate", () => {
  const tight = { absolute: 1e-13, relative: 1e-13 };
  it("quad matches SciPy, with infinite ranges and end singularities", () => {
    const cases: ReadonlyArray<
      readonly [keyof typeof fx.quad, (x: number) => number, number, number]
    > = [
      ["gauss", (x) => Math.exp((-x * x) / 2), -Infinity, Infinity],
      ["sinlog", (x) => Math.sin(x) * Math.log(x), 0, Math.PI],
      ["sqrt", (x) => 1 / Math.sqrt(x), 0, 1],
      ["tail", (x) => Math.exp(-x) * x * x, 1, Infinity],
      ["lower", (x) => 1 / (1 + x * x), -Infinity, 0],
      ["osc", (x) => Math.cos(20 * x) * Math.exp(-x), 0, 3],
    ];
    Array.forEach(cases, ([key, f, a, b]) =>
      assertClose(assertSuccess(Integrate.quad(f, a, b, tight)).value, fx.quad[key], 1e-11, key),
    );
  });

  it("quad reverses the sign for reversed limits and fails when it cannot converge", () => {
    assertClose(assertSuccess(Integrate.quad((x) => x, 2, 0)).value, -2, 1e-14, "reversed");
    assert.isTrue(Result.isFailure(Integrate.quad((x) => 1 / x, 0, 1, { limit: 50 })));
  });

  it("Gauss–Legendre and Gauss–Hermite rules match NumPy", () => {
    Array.forEach(["1", "2", "5", "20", "64"] as const, (n) => {
      const rule = Integrate.gaussLegendre(Number(n));
      assertAll(rule.nodes, fx.legendre[n][0] ?? [], 1e-14, `legendre ${n} nodes`);
      assertAll(rule.weights, fx.legendre[n][1] ?? [], 1e-13, `legendre ${n} weights`);
    });
    Array.forEach(["1", "2", "5", "20", "60"] as const, (n) => {
      const rule = Integrate.gaussHermite(Number(n));
      assertAll(rule.nodes, fx.hermite[n][0] ?? [], 1e-13, `hermite ${n} nodes`);
      Array.forEach(fx.hermite[n][1] ?? [], (w, i) =>
        assert.closeTo(rule.weights[i] ?? 0, w, 1e-12 * w, `hermite ${n} weight ${i}`),
      );
    });
  });

  it("rules integrate what they should exactly", () => {
    assertClose(
      Integrate.legendre((x) => x ** 7 - x ** 2, -1, 3, 4),
      (3 ** 8 - 1) / 8 - 28 / 3,
      1e-13,
      "degree 7",
    );
    assertClose(
      Integrate.normalExpectation((x) => x ** 4, 1, 2),
      1 + 6 * 4 + 3 * 16,
      1e-13,
      "E[X⁴]",
    );
  });
});

describe("Interpolate", () => {
  const evaluate = (f: Interpolate.Interpolant) => Array.map(fx.xq, f.at);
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
      const c = fx[key];
      const f = Fft.forward(c.re, c.im);
      assertAll(f.re, c.Fre, 1e-12, `${key} re`);
      assertAll(f.im, c.Fim, 1e-12, `${key} im`);
      const back = Fft.inverse(f.re, f.im);
      assertAll(back.re, c.re, 1e-13, `${key} round trip re`);
      assertAll(back.im, c.im, 1e-13, `${key} round trip im`);
    }));

  it("real transforms match rfft and round-trip", () =>
    Array.forEach(["rfft10", "rfft16", "rfft7"] as const, (key) => {
      const c = fx[key];
      const f = Fft.realForward(c.x);
      assertAll(f.re, c.re, 1e-12, `${key} re`);
      assertAll(f.im, c.im, 1e-12, `${key} im`);
      assertAll(Fft.realInverse(f.re, f.im, c.x.length), c.x, 1e-13, `${key} round trip`);
    }));

  it("convolve matches np.convolve", () =>
    assertAll(Fft.convolve(fx.conv.a, fx.conv.b), fx.conv.full, 1e-12, "convolve"));
});
