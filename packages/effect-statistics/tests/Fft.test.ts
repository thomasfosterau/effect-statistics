import { assert, describe, it } from "@effect/vitest";
import * as Array from "effect/Array";
import * as Fft from "../src/Fft.ts";
import { seeded } from "./helpers/source.ts";

// The O(n²) definition, each term's angle reduced mod n so it stays exact.
const direct = (re: ReadonlyArray<number>, im: ReadonlyArray<number>, sign: number) => {
  const count = re.length;
  const at = (frequency: number, part: (c: number, s: number, j: number) => number) =>
    Array.reduce(Array.range(0, count - 1), 0, (sum, column) => {
      const angle = (sign * 2 * Math.PI * ((column * frequency) % count)) / count;
      return sum + part(Math.cos(angle), Math.sin(angle), column);
    });
  return {
    re: Array.makeBy(count, (index) =>
      at(index, (code, stride, column) => (re[column] ?? 0) * code - (im[column] ?? 0) * stride),
    ),
    im: Array.makeBy(count, (index) =>
      at(index, (code, stride, column) => (re[column] ?? 0) * stride + (im[column] ?? 0) * code),
    ),
  };
};

const source = seeded(7);
const signal = (size: number) => Array.makeBy(size, () => source.nextDouble() - 0.5);

// Relative to the transform's scale, √n for unit-variance input.
const assertNear = (
  actual: ArrayLike<number>,
  expected: ReadonlyArray<number>,
  scale: number,
  label: string,
) => {
  assert.strictEqual(actual.length, expected.length, `${label} length`);
  Array.forEach(expected, (exponent, index) =>
    assert.closeTo(actual[index] ?? Number.NaN, exponent, 1e-13 * scale, `${label} ${index}`),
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
    Array.forEach(sizes, (size) => {
      const re = signal(size);
      const im = signal(size);
      const want = direct(re, im, -1);
      // Twice, so a cached plan gives the same answer as a fresh one.
      Array.forEach([0, 1], () => {
        const got = Fft.forward(re, im);
        assertNear(got.re, want.re, Math.sqrt(size), `fft ${size} re`);
        assertNear(got.im, want.im, Math.sqrt(size), `fft ${size} im`);
      });
      const back = Fft.inverse(want.re, want.im);
      assertNear(back.re, re, 1, `ifft ${size} re`);
      assertNear(back.im, im, 1, `ifft ${size} im`);
    }));

  it("realForward and realInverse", () =>
    Array.forEach(sizes, (size) => {
      const signalResult = signal(size);
      const want = direct(
        signalResult,
        Array.makeBy(size, () => 0),
        -1,
      );
      const half = Math.floor(size / 2) + 1;
      const got = Fft.realForward(signalResult);
      assertNear(got.re, want.re.slice(0, half), Math.sqrt(size), `rfft ${size} re`);
      assertNear(got.im, want.im.slice(0, half), Math.sqrt(size), `rfft ${size} im`);
      assertNear(Fft.realInverse(got.re, got.im, size), signalResult, 1, `irfft ${size}`);
    }));

  it("realInverse ignores the imaginary parts at 0 and n/2, and pads or truncates", () => {
    const re = signal(9);
    const im = signal(9);
    // NumPy's irfft builds the Hermitian spectrum of length n from the first n/2 + 1 values.
    Array.forEach([16, 12, 20, 2], (size) => {
      const half = size / 2;
      const spectrum = (frequency: number) =>
        frequency <= half
          ? {
              re: re[frequency] ?? 0,
              im: frequency === 0 || frequency === half ? 0 : (im[frequency] ?? 0),
            }
          : { re: re[size - frequency] ?? 0, im: -(im[size - frequency] ?? 0) };
      const full = Array.makeBy(size, spectrum);
      const want = direct(
        Array.map(full, (current) => current.re),
        Array.map(full, (current) => current.im),
        1,
      );
      assertNear(
        Fft.realInverse(re, im, size),
        Array.map(want.re, (reEntry) => reEntry / size),
        1,
        `irfft ${size}`,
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
      ([radix, quotient]) => {
        const firstSignalResult = signal(radix);
        const secondSignalResult = signal(quotient);
        const want = Array.makeBy(radix + quotient - 1, (index) =>
          Array.reduce(
            Array.range(0, radix - 1),
            0,
            (sum, row) =>
              sum + (firstSignalResult[row] ?? 0) * (secondSignalResult[index - row] ?? 0),
          ),
        );
        assertNear(
          Fft.convolve(firstSignalResult, secondSignalResult),
          want,
          Math.sqrt(radix + quotient),
          `convolve ${radix}×${quotient}`,
        );
      },
    ));
});

describe("Fft inputs", () => {
  it("leaves typed-array inputs unchanged", () =>
    Array.forEach([8, 16, 30, 509], (size) => {
      const re = Float64Array.from(signal(size));
      const im = Float64Array.from(signal(size));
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
