/**
 * Post-stratified category shares from draws of a multinomial logit, cell by
 * cell, so a run never holds every cell's shares in every draw.
 *
 * @internal
 */

/** A population frame, and where each cell's parameters sit in a draw of `Mcmc.multinomialLogit`. */
export interface Frame {
  readonly cells: number;
  readonly categories: number;
  /** `cells × p`, row-major. */
  readonly x: Float64Array;
  readonly p: number;
  /** `cells × factors`: each cell's intercepts within one category's. */
  readonly intercepts: Int32Array;
  readonly factors: number;
  /** Every level of every factor: the intercepts each category has. */
  readonly levels: number;
  readonly counts: Float64Array;
  readonly area: Int32Array;
  readonly areas: number;
}

/** Writes a cell's shares into `shares`, given one draw of the parameters. */
const cellShares = (frame: Frame, draw: Float64Array, cell: number, shares: Float64Array): void => {
  const { categories, factors, intercepts, levels, p: columns, x: design } = frame;
  const firstIntercept = (categories - 1) * (columns + factors);
  let largest = 0;
  shares[0] = 0;
  for (let category = 1; category < categories; category++) {
    let eta = 0;
    for (let column = 0; column < columns; column++)
      eta += design[cell * columns + column]! * draw[(category - 1) * columns + column]!;
    for (let factor = 0; factor < factors; factor++)
      eta += draw[firstIntercept + (category - 1) * levels + intercepts[cell * factors + factor]!]!;
    shares[category] = eta;
    largest = Math.max(largest, eta);
  }
  let total = 0;
  for (let category = 0; category < categories; category++)
    total += shares[category] = Math.exp(shares[category]! - largest);
  for (let category = 0; category < categories; category++) shares[category]! /= total;
};

/** Divides each row of `sums` by its entry in `population`. */
const toShares = (sums: Float64Array, population: Float64Array, categories: number): void => {
  for (let index = 0; index < sums.length; index++)
    sums[index]! /= population[Math.floor(index / categories)]!;
};

/**
 * Writes one draw's shares into `areas` (`areas × categories`) and `overall`
 * (one per category), both zero on entry. An area without population is `NaN`.
 */
export const poststratify = (
  frame: Frame,
  draw: Float64Array,
  areas: Float64Array,
  overall: Float64Array,
): void => {
  const { categories, counts } = frame;
  const shares = new Float64Array(categories);
  const population = new Float64Array(frame.areas);
  let everyone = 0;
  for (let cell = 0; cell < frame.cells; cell++) {
    cellShares(frame, draw, cell, shares);
    const count = counts[cell]!;
    const area = frame.area[cell]!;
    population[area]! += count;
    everyone += count;
    for (let category = 0; category < categories; category++) {
      areas[area * categories + category]! += count * shares[category]!;
      overall[category]! += count * shares[category]!;
    }
  }
  toShares(areas, population, categories);
  toShares(overall, Float64Array.of(everyone), categories);
};
