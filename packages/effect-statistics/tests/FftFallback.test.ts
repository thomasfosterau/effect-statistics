import { assert, describe, it, vi } from "@effect/vitest";
import * as Array from "effect/Array";
import * as Fft from "../src/Fft.ts";

describe("Fft without WebAssembly", () => {
  // As on Cloudflare Workers, where WebAssembly can't compile at runtime. The
  // SIMD passes load on first use, and nothing in this file has used them yet.
  vi.stubGlobal("WebAssembly", undefined);

  it("transforms 2ᵃ3ᵇ5ᶜ lengths with the JS passes", () =>
    Array.forEach([8, 60, 1000, 1024], (size) => {
      const makeByResult = Array.makeBy(size, (innerIndex) => Math.sin(1.3 * innerIndex));
      const { im, re } = Fft.forward(
        makeByResult,
        Array.makeBy(size, () => 0),
      );
      Array.forEach([0, 1, size >> 1, size - 1], (frequency) => {
        const angle = (column: number) => (-2 * Math.PI * ((column * frequency) % size)) / size;
        const sr = Array.reduce(
          makeByResult,
          0,
          (sum, variance, index) => sum + variance * Math.cos(angle(index)),
        );
        const si = Array.reduce(
          makeByResult,
          0,
          (sum, variance, index) => sum + variance * Math.sin(angle(index)),
        );
        assert.isBelow(
          Math.abs((re[frequency] ?? Number.NaN) - sr) +
            Math.abs((im[frequency] ?? Number.NaN) - si),
          1e-12 * size,
          `${size}[${frequency}]`,
        );
      });
    }));

  it("scales the inverse with the JS passes", () =>
    Array.forEach([60, 1000, 1009], (size) => {
      const firstMakeByResult = Array.makeBy(size, (innerIndex) => Math.sin(0.3 * innerIndex));
      const secondMakeByResult = Array.makeBy(size, (innerIndex) => Math.cos(0.2 * innerIndex));
      const complex = Fft.forward(firstMakeByResult, secondMakeByResult);
      const back = Fft.inverse(complex.re, complex.im);
      Array.forEach(firstMakeByResult, (variance, index) => {
        assert.isBelow(
          Math.abs((back.re[index] ?? Number.NaN) - variance),
          1e-12,
          `${size}[${index}]`,
        );
        assert.isBelow(
          Math.abs((back.im[index] ?? Number.NaN) - (secondMakeByResult[index] ?? Number.NaN)),
          1e-12,
        );
      });
    }));

  it("round-trips real signals through the JS packing", () =>
    Array.forEach([400, 1000, 1024], (size) => {
      const makeByResult = Array.makeBy(
        size,
        (innerIndex) => Math.cos(0.7 * innerIndex) + innerIndex / size,
      );
      const { im, re } = Fft.realForward(makeByResult);
      const back = Fft.realInverse(re, im, size);
      Array.forEach(makeByResult, (variance, index) =>
        assert.isBelow(
          Math.abs((back[index] ?? Number.NaN) - variance),
          1e-12,
          `${size}[${index}]`,
        ),
      );
    }));
});
