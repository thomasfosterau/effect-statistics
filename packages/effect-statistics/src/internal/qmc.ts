/** Kernels for low-discrepancy sequences and discrepancy measures. */
import type { Source } from "../Distribution.ts";
import { INITIAL, POLYNOMIALS } from "./sobolTable.ts";

const SOBOL_BITS = 30;
export const SOBOL_DIMENSIONS = 1024;

/** One dimension's direction numbers from its initial values, by the primitive polynomial's recurrence. */
const extend = (row: Uint32Array, poly: number, initial: string): void => {
  const whole = Math.floor(Math.log2(poly));
  const init = initial.split(",");
  for (let column = 0; column < whole; column++) row[column] = Number.parseInt(init[column]!, 36);
  for (let column = whole; column < row.length; column++) {
    let next = row[column - whole]!;
    for (let inner = 0; inner < whole; inner++) {
      if ((poly >> (whole - 1 - inner)) & 1) next ^= 2 ** (inner + 1) * row[column - inner - 1]!;
    }
    row[column] = next;
  }
};

/** Sobol direction numbers `v[d · bits + j]`, scaled to `bits` bits, as SciPy builds them. */
export const directions = (dimension: number): Uint32Array => {
  const bits = SOBOL_BITS;
  const polys = POLYNOMIALS.split(",");
  const initial = INITIAL.split(";");
  const vector = new Uint32Array(dimension * bits);
  for (let column = 0; column < bits; column++) vector[column] = 1;
  for (let depth = 1; depth < dimension; depth++) {
    extend(
      vector.subarray(depth * bits, (depth + 1) * bits),
      Number.parseInt(polys[depth]!, 36),
      initial[depth]!,
    );
  }
  for (let depth = 0; depth < dimension; depth++) {
    for (let column = 0; column < bits; column++)
      vector[depth * bits + column] = vector[depth * bits + column]! * 2 ** (bits - 1 - column);
  }
  return vector;
};

/** The parity of the set bits of `value`. */
const parity = (value: number): number => {
  let parameters = value;
  parameters ^= parameters >>> 16;
  parameters ^= parameters >>> 8;
  parameters ^= parameters >>> 4;
  parameters ^= parameters >>> 2;
  parameters ^= parameters >>> 1;
  return parameters & 1;
};

/** A binary matrix (as rows of bits, top row the highest bit) times the bit vector `value`. */
const binaryTimes = (rows: Uint32Array, value: number): number => {
  let out = 0;
  for (let row = 0; row < rows.length; row++)
    if (parity(rows[row]! & value)) out += 2 ** (rows.length - 1 - row);
  return out;
};

/** Owen-style linear matrix scrambling plus a digital shift, applied to direction numbers in place; returns the shift. */
export const scramble = (vector: Uint32Array, dimension: number, source: Source): Uint32Array => {
  const bits = SOBOL_BITS;
  const shift = new Uint32Array(dimension);
  for (let depth = 0; depth < dimension; depth++) {
    shift[depth] = Math.floor(source.nextDouble() * 2 ** bits);
    // A random lower-triangular binary matrix with a unit diagonal, as rows (bit `bits − 1 − r` is row r's diagonal).
    const rows = new Uint32Array(bits);
    for (let ratio = 0; ratio < bits; ratio++) {
      let row = 2 ** (bits - 1 - ratio);
      for (let column = 0; column < ratio; column++)
        if (source.nextDouble() < 0.5) row += 2 ** (bits - 1 - column);
      rows[ratio] = row;
    }
    for (let column = 0; column < bits; column++)
      vector[depth * bits + column] = binaryTimes(rows, vector[depth * bits + column]!);
  }
  return shift;
};

/** The position (from 0) of the lowest zero bit of `n`. */
const lowestZeroBit = (count: number): number => {
  let position = 0;
  while (Math.floor(count / 2 ** position) % 2 === 1) position++;
  return position;
};

/** Writes Sobol points `from … from + count − 1` into `out` (row-major), by Gray code from point 0. */
export const sobolPoints = (
  vector: Uint32Array,
  shift: Uint32Array,
  dimension: number,
  from: number,
  count: number,
  out: Float64Array,
): Float64Array => {
  const bits = SOBOL_BITS;
  const scale = 2 ** -bits;
  const quasi = Uint32Array.from(shift);
  // Point `from` directly: the directions of the set bits of its Gray code.
  const gray = from ^ Math.floor(from / 2);
  for (let inner = 0; inner < bits && 2 ** inner <= gray; inner++) {
    if (Math.floor(gray / 2 ** inner) % 2 === 1) {
      for (let depth = 0; depth < dimension; depth++)
        quasi[depth] = (quasi[depth]! ^ vector[depth * bits + inner]!) >>> 0;
    }
  }
  for (let row = 0; row < count; row++) {
    const lowestZeroBitValue = lowestZeroBit(from + row);
    for (let depth = 0; depth < dimension; depth++) {
      out[row * dimension + depth] = quasi[depth]! * scale;
      quasi[depth] = (quasi[depth]! ^ vector[depth * bits + lowestZeroBitValue]!) >>> 0;
    }
  }
  return out;
};

/** The first `count` primes. */
export const primes = (count: number): Array<number> => {
  const found: Array<number> = [];
  for (let inner = 2; found.length < count; inner++) {
    let prime = true;
    for (const parameters of found) {
      if (parameters * parameters > inner) break;
      if (inner % parameters === 0) {
        prime = false;
        break;
      }
    }
    if (prime) found.push(inner);
  }
  return found;
};

/** The radical inverse of `i` in `base`: its digits reflected about the point. */
export const radicalInverse = (row: number, base: number): number => {
  let result = 0;
  let quotient = 1 / base;
  let count = row;
  while (count > 0) {
    result += (count % base) * quotient;
    count = Math.floor(count / base);
    quotient /= base;
  }
  return result;
};

export type Discrepancy = "centered" | "wrapAround" | "mixture" | "l2Star";

/** SciPy's `qmc.discrepancy`: the squared L2 discrepancies (L2-star's square root). */
// fallow-ignore-next-line complexity -- four closed forms over the same double sum
export const discrepancy = (
  design: Float64Array,
  count: number,
  dimensions: number,
  method: Discrepancy,
): number => {
  let single = 0;
  let pairs = 0;
  for (let row = 0; row < count; row++) {
    let parameters = 1;
    for (let inner = 0; inner < dimensions; inner++) {
      const uniform = design[row * dimensions + inner]!;
      const magnitude = Math.abs(uniform - 0.5);
      parameters *=
        method === "centered"
          ? 1 + 0.5 * magnitude - 0.5 * magnitude * magnitude
          : method === "mixture"
            ? 5 / 3 - 0.25 * magnitude - 0.25 * magnitude * magnitude
            : 1 - uniform * uniform;
    }
    single += parameters;
    for (let column = 0; column < count; column++) {
      let position = 1;
      for (let inner = 0; inner < dimensions; inner++) {
        const uniform = design[row * dimensions + inner]!;
        const weight = design[column * dimensions + inner]!;
        const diff = Math.abs(uniform - weight);
        const firstMagnitude = Math.abs(uniform - 0.5);
        const secondMagnitude = Math.abs(weight - 0.5);
        position *=
          method === "centered"
            ? 1 + 0.5 * firstMagnitude + 0.5 * secondMagnitude - 0.5 * diff
            : method === "wrapAround"
              ? 1.5 - diff * (1 - diff)
              : method === "mixture"
                ? 15 / 8 -
                  0.25 * firstMagnitude -
                  0.25 * secondMagnitude -
                  0.75 * diff +
                  0.5 * diff * diff
                : 1 - Math.max(uniform, weight);
      }
      pairs += position;
    }
  }
  if (method === "centered")
    return (13 / 12) ** dimensions - (2 / count) * single + pairs / (count * count);
  if (method === "wrapAround") return -((4 / 3) ** dimensions) + pairs / (count * count);
  if (method === "mixture")
    return (19 / 12) ** dimensions - (2 / count) * single + pairs / (count * count);
  return Math.sqrt(
    3 ** -dimensions - (2 ** (1 - dimensions) / count) * single + pairs / (count * count),
  );
};
