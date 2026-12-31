import type { Source } from "../../src/Distribution.ts";

/** A seeded sfc32 source, so the statistical tests are reproducible. */
export const seeded = (seed: number): Source => {
  let first = 0x9e3779b9;
  let second = 0x243f6a88;
  let third = 0xb7e15162;
  let shifted = seed >>> 0;
  const next = () => {
    const combined = (((first + second) | 0) + shifted) | 0;
    shifted = (shifted + 1) | 0;
    first = second ^ (second >>> 9);
    second = (third + (third << 3)) | 0;
    third = (third << 21) | (third >>> 11);
    third = (third + combined) | 0;
    return combined >>> 0;
  };
  Array.from({ length: 12 }, next);
  return { nextDouble: () => ((next() >>> 5) * 67108864 + (next() >>> 6)) / 9007199254740992 };
};

/** The sample mean and variance of a typed array. */
export const moments = (xs: ArrayLike<number>) => {
  const values = Array.from(xs);
  const mean = values.reduce((sum, value) => sum + value, 0) / values.length;
  const variance =
    values.reduce((sum, value) => sum + (value - mean) ** 2, 0) / (values.length - 1);
  return { mean, variance };
};
