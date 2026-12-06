import { assert, describe, it, vi } from "@effect/vitest";
import * as Arr from "effect/Array";
import * as Fft from "../src/Fft.ts";

describe("Fft without WebAssembly", () => {
  // As on Cloudflare Workers, where WebAssembly can't compile at runtime. The
  // SIMD passes load on first use, and nothing in this file has used them yet.
  vi.stubGlobal("WebAssembly", undefined);

  it("transforms 2ᵃ3ᵇ5ᶜ lengths with the JS passes", () =>
    Arr.forEach([8, 60, 1000, 1024], (n) => {
      const x = Arr.makeBy(n, (j) => Math.sin(1.3 * j));
      const { im, re } = Fft.forward(
        x,
        Arr.makeBy(n, () => 0),
      );
      Arr.forEach([0, 1, n >> 1, n - 1], (k) => {
        const angle = (j: number) => (-2 * Math.PI * ((j * k) % n)) / n;
        const sr = Arr.reduce(x, 0, (sum, v, j) => sum + v * Math.cos(angle(j)));
        const si = Arr.reduce(x, 0, (sum, v, j) => sum + v * Math.sin(angle(j)));
        assert.isBelow(
          Math.abs((re[k] ?? Number.NaN) - sr) + Math.abs((im[k] ?? Number.NaN) - si),
          1e-12 * n,
          `${n}[${k}]`,
        );
      });
    }));

  it("scales the inverse with the JS passes", () =>
    Arr.forEach([60, 1000, 1009], (n) => {
      const x = Arr.makeBy(n, (j) => Math.sin(0.3 * j));
      const y = Arr.makeBy(n, (j) => Math.cos(0.2 * j));
      const f = Fft.forward(x, y);
      const back = Fft.inverse(f.re, f.im);
      Arr.forEach(x, (v, j) => {
        assert.isBelow(Math.abs((back.re[j] ?? Number.NaN) - v), 1e-12, `${n}[${j}]`);
        assert.isBelow(Math.abs((back.im[j] ?? Number.NaN) - (y[j] ?? Number.NaN)), 1e-12);
      });
    }));

  it("round-trips real signals through the JS packing", () =>
    Arr.forEach([400, 1000, 1024], (n) => {
      const x = Arr.makeBy(n, (j) => Math.cos(0.7 * j) + j / n);
      const { im, re } = Fft.realForward(x);
      const back = Fft.realInverse(re, im, n);
      Arr.forEach(x, (v, j) =>
        assert.isBelow(Math.abs((back[j] ?? Number.NaN) - v), 1e-12, `${n}[${j}]`),
      );
    }));
});
