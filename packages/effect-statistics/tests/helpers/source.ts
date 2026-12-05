import type { Source } from "../../src/Distribution.ts";

/** A seeded sfc32 source, so the statistical tests are reproducible. */
export const seeded = (seed: number): Source => {
  let a = 0x9e3779b9;
  let b = 0x243f6a88;
  let c = 0xb7e15162;
  let d = seed >>> 0;
  const next = () => {
    const t = (((a + b) | 0) + d) | 0;
    d = (d + 1) | 0;
    a = b ^ (b >>> 9);
    b = (c + (c << 3)) | 0;
    c = (c << 21) | (c >>> 11);
    c = (c + t) | 0;
    return t >>> 0;
  };
  Array.from({ length: 12 }, next);
  return { nextDouble: () => ((next() >>> 5) * 67108864 + (next() >>> 6)) / 9007199254740992 };
};

/** The sample mean and variance of a typed array. */
export const moments = (xs: ArrayLike<number>) => {
  const values = Array.from(xs);
  const mean = values.reduce((sum, x) => sum + x, 0) / values.length;
  const variance = values.reduce((sum, x) => sum + (x - mean) ** 2, 0) / (values.length - 1);
  return { mean, variance };
};
