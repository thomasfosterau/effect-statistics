/** Solves `L·y = b` in place, for lower-triangular `L`. */
export const forwardSubstitute = (
  lower: Float64Array,
  columns: number,
  rightHandSide: Float64Array,
): Float64Array => {
  for (let row = 0; row < columns; row++) {
    let accumulated = rightHandSide[row]!;
    for (let inner = 0; inner < row; inner++)
      accumulated -= lower[row * columns + inner]! * rightHandSide[inner]!;
    rightHandSide[row] = accumulated / lower[row * columns + row]!;
  }
  return rightHandSide;
};

/** Solves `Lᵀ·x = y` in place, for lower-triangular `L`. */
export const backSubstituteTransposed = (
  lower: Float64Array,
  columns: number,
  responses: Float64Array,
): Float64Array => {
  for (let row = columns - 1; row >= 0; row--) {
    let accumulated = responses[row]!;
    for (let inner = row + 1; inner < columns; inner++)
      accumulated -= lower[inner * columns + row]! * responses[inner]!;
    responses[row] = accumulated / lower[row * columns + row]!;
  }
  return responses;
};

/** `out = L·z` for lower-triangular `L`. */
export const lowerTimes = (
  lower: Float64Array,
  columns: number,
  rotation: ArrayLike<number>,
  out: { [i: number]: number },
): void => {
  for (let row = columns - 1; row >= 0; row--) {
    let accumulated = 0;
    for (let inner = 0; inner <= row; inner++)
      accumulated += lower[row * columns + inner]! * rotation[inner]!;
    out[row] = accumulated;
  }
};

/** Solves `R·x = y` for upper-triangular `R` (`n × n`), in place. */
export const upperSolve = (
  upper: Float64Array,
  columns: number,
  responses: Float64Array,
): Float64Array => {
  for (let row = columns - 1; row >= 0; row--) {
    let accumulated = responses[row]!;
    for (let inner = row + 1; inner < columns; inner++)
      accumulated -= upper[row * columns + inner]! * responses[inner]!;
    responses[row] = accumulated / upper[row * columns + row]!;
  }
  return responses;
};
