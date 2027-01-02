/**
 * Integer codes for categories and groups. Check the values a caller passed,
 * before an `Int32Array` turns `NaN` and fractions into valid codes.
 *
 * @internal
 */
import { extent } from "./summary.ts";

/** How many codes there are, counting from 0: one more than the largest (`-Infinity` when empty). */
export const countOf = (codes: ArrayLike<number>): number => extent(codes)[1] + 1;

/** Whether every code is an integer from 0 and below `count`. */
export const within = (codes: ArrayLike<number>, count: number): boolean => {
  for (let row = 0; row < codes.length; row++) {
    const code = codes[row]!;
    if (!Number.isInteger(code) || code < 0 || code >= count) return false;
  }
  return true;
};
