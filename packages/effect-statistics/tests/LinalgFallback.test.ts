import { assert, describe, it, vi } from "@effect/vitest";
import * as Array from "effect/Array";
import * as Linalg from "../src/Linalg.ts";
import {
  assertExactCholesky,
  assertExactEigen,
  assertExactLu,
  assertExactQr,
} from "./helpers/exact.ts";

describe("Linalg without WebAssembly", () => {
  // As on Cloudflare Workers, where WebAssembly can't compile at runtime. The
  // kernels load on first use, and nothing in this file has used them yet.
  vi.stubGlobal("WebAssembly", undefined);

  it("multiplies with the JS kernels, summing in order as the SIMD ones do", () =>
    Array.forEach(
      [
        [4, 4, 4],
        [5, 3, 7],
        [13, 11, 10],
        [40, 40, 40],
      ] as const,
      ([m, k, n]) => {
        const entries = (rows: number, cols: number, seed: number) =>
          Linalg.make(
            rows,
            cols,
            Float64Array.from({ length: rows * cols }, (_, i) => Math.sin(seed + i * 1.7)),
          );
        const a = entries(m, k, m);
        const b = entries(k, n, n);
        const expected = Float64Array.from({ length: m * n }, (_, ij) =>
          Array.reduce(
            Array.range(0, k - 1),
            0,
            (s, p) =>
              s + (a.data[Math.floor(ij / n) * k + p] ?? 0) * (b.data[p * n + (ij % n)] ?? 0),
          ),
        );
        assert.deepStrictEqual(Linalg.multiply(a, b).data, expected, `${m} × ${k} by ${k} × ${n}`);
      },
    ));

  it("factors LU to the same bits as the unblocked algorithm", () => assertExactLu());

  it("factors Cholesky to the same bits as the unblocked algorithm", () => assertExactCholesky());

  it("factors QR to the same bits as the JS reflections", () => assertExactQr());

  it("finds symmetric eigenpairs to the same bits as row-by-row rotations", () =>
    assertExactEigen());
});
