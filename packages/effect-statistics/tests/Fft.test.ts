import { assert, describe, it } from "@effect/vitest";
import * as Array from "effect/Array";
import * as Fft from "../src/Fft.ts";
import { seeded } from "./helpers/source.ts";

// The O(n²) definition, each term's angle reduced mod n so it stays exact.
const direct = (re: ReadonlyArray<number>, im: ReadonlyArray<number>, sign: number) => {
  const n = re.length;
  const at = (k: number, part: (c: number, s: number, j: number) => number) =>
    Array.reduce(Array.range(0, n - 1), 0, (sum, j) => {
      const angle = (sign * 2 * Math.PI * ((j * k) % n)) / n;
      return sum + part(Math.cos(angle), Math.sin(angle), j);
    });
  return {
    re: Array.makeBy(n, (k) => at(k, (c, s, j) => (re[j] ?? 0) * c - (im[j] ?? 0) * s)),
    im: Array.makeBy(n, (k) => at(k, (c, s, j) => (re[j] ?? 0) * s + (im[j] ?? 0) * c)),
  };
};

const source = seeded(7);
const signal = (n: number) => Array.makeBy(n, () => source.nextDouble() - 0.5);

// Relative to the transform's scale, √n for unit-variance input.
const assertNear = (
  actual: ArrayLike<number>,
  expected: ReadonlyArray<number>,
  scale: number,
  label: string,
) => {
  assert.strictEqual(actual.length, expected.length, `${label} length`);
  Array.forEach(expected, (e, i) =>
    assert.closeTo(actual[i] ?? Number.NaN, e, 1e-13 * scale, `${label} ${i}`),
  );
};

// Every unrolled radix (2, 3, 4, 5, 7, 8, 11, 13), the generic one (17), radix-8
// passes for odd and even powers of two, Bluestein (prime 509, and 1018 for a
// real transform over it), and real transforms whose half is or isn't smooth.
const sizes = [
  2, 3, 4, 5, 6, 7, 8, 9, 11, 13, 14, 16, 17, 22, 26, 30, 32, 49, 64, 77, 100, 121, 128, 169, 254,
  256, 289, 509, 512, 1001, 1018, 1024, 1088,
] as const;

describe("Fft against the definition", () => {
  it("forward and inverse", () =>
    Array.forEach(sizes, (n) => {
      const re = signal(n);
      const im = signal(n);
      const want = direct(re, im, -1);
      // Twice, so a cached plan gives the same answer as a fresh one.
      Array.forEach([0, 1], () => {
        const got = Fft.forward(re, im);
        assertNear(got.re, want.re, Math.sqrt(n), `fft ${n} re`);
        assertNear(got.im, want.im, Math.sqrt(n), `fft ${n} im`);
      });
      const back = Fft.inverse(want.re, want.im);
      assertNear(back.re, re, 1, `ifft ${n} re`);
      assertNear(back.im, im, 1, `ifft ${n} im`);
    }));

  it("realForward and realInverse", () =>
    Array.forEach(sizes, (n) => {
      const x = signal(n);
      const want = direct(
        x,
        Array.makeBy(n, () => 0),
        -1,
      );
      const half = Math.floor(n / 2) + 1;
      const got = Fft.realForward(x);
      assertNear(got.re, want.re.slice(0, half), Math.sqrt(n), `rfft ${n} re`);
      assertNear(got.im, want.im.slice(0, half), Math.sqrt(n), `rfft ${n} im`);
      assertNear(Fft.realInverse(got.re, got.im, n), x, 1, `irfft ${n}`);
    }));

  it("realInverse ignores the imaginary parts at 0 and n/2, and pads or truncates", () => {
    const re = signal(9);
    const im = signal(9);
    // NumPy's irfft builds the Hermitian spectrum of length n from the first n/2 + 1 values.
    Array.forEach([16, 12, 20, 2], (n) => {
      const half = n / 2;
      const spectrum = (k: number) =>
        k <= half
          ? { re: re[k] ?? 0, im: k === 0 || k === half ? 0 : (im[k] ?? 0) }
          : { re: re[n - k] ?? 0, im: -(im[n - k] ?? 0) };
      const full = Array.makeBy(n, spectrum);
      const want = direct(
        Array.map(full, (c) => c.re),
        Array.map(full, (c) => c.im),
        1,
      );
      assertNear(
        Fft.realInverse(re, im, n),
        Array.map(want.re, (v) => v / n),
        1,
        `irfft ${n}`,
      );
    });
  });

  // Short kernels go by the direct sum, longer ones through the FFT.
  it("convolve matches the direct sum", () =>
    Array.forEach(
      [
        [1, 1],
        [1, 6],
        [5, 3],
        [100, 9],
        [64, 65],
        [300, 200],
        [999, 101],
      ] as const,
      ([p, q]) => {
        const a = signal(p);
        const b = signal(q);
        const want = Array.makeBy(p + q - 1, (k) =>
          Array.reduce(Array.range(0, p - 1), 0, (sum, i) => sum + (a[i] ?? 0) * (b[k - i] ?? 0)),
        );
        assertNear(Fft.convolve(a, b), want, Math.sqrt(p + q), `convolve ${p}×${q}`);
      },
    ));
});

describe("Fft inputs", () => {
  it("leaves typed-array inputs unchanged", () =>
    Array.forEach([8, 16, 30, 509], (n) => {
      const re = Float64Array.from(signal(n));
      const im = Float64Array.from(signal(n));
      const before = [globalThis.Array.from(re), globalThis.Array.from(im)];
      Fft.forward(re, im);
      Fft.inverse(re, im);
      assert.deepStrictEqual([globalThis.Array.from(re), globalThis.Array.from(im)], before);
    }));

  it("zero-pads or truncates the imaginary part to the real part's length", () => {
    const re = signal(12);
    const im = signal(20);
    const full = Fft.forward(re, im.slice(0, 12));
    assertNear(Fft.forward(re, im).re, globalThis.Array.from(full.re), Math.sqrt(12), "truncated");
    const padded = Fft.forward(re, [...im.slice(0, 5), ...Array.makeBy(7, () => 0)]);
    assertNear(
      Fft.forward(re, im.slice(0, 5)).im,
      globalThis.Array.from(padded.im),
      Math.sqrt(12),
      "padded",
    );
  });
});
