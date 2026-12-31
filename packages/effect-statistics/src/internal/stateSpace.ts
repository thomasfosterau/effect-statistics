/**
 * Kalman filter and smoother kernels with univariate treatment of the
 * observations (Durbin and Koopman, ch. 6.4): each observation updates the
 * state on its own, so several or none at a step cost nothing extra and no
 * matrix is inverted.
 */

export interface Model {
  readonly m: number;
  /** T, row-major m × m. */
  readonly transition: Float64Array;
  readonly intercept: Float64Array;
  /** Q, row-major m × m. */
  readonly covariance: Float64Array;
  readonly initialMean: Float64Array;
  readonly initialCovariance: Float64Array;
}

/** Observations sorted by step. */
export interface Observations {
  readonly count: number;
  readonly step: Int32Array;
  /** Row-major count × m. */
  readonly loading: Float64Array;
  readonly value: Float64Array;
  readonly variance: Float64Array;
  readonly offset: Float64Array;
}

export interface Filtered {
  readonly steps: number;
  readonly m: number;
  /** Before each step's observations: steps + 1 states, the last a forecast. */
  readonly predictedMean: Float64Array;
  readonly predictedCovariance: Float64Array;
  readonly filteredMean: Float64Array;
  readonly filteredCovariance: Float64Array;
  readonly logLikelihood: number;
  /** Per observation: innovation, its variance (0 when skipped) and gain. */
  readonly innovation: Float64Array;
  readonly innovationVariance: Float64Array;
  readonly gain: Float64Array;
}

const LOG_2PI = Math.log(2 * Math.PI);

/** out = T x + c */
const propagateMean = (model: Model, values: Float64Array, out: Float64Array): void => {
  const { intercept, m: rows, transition } = model;
  for (let row = 0; row < rows; row++) {
    let interceptEntry = intercept[row]!;
    for (let column = 0; column < rows; column++)
      interceptEntry += transition[row * rows + column]! * values[column]!;
    out[row] = interceptEntry;
  }
};

/** out = T P T' + Q */
const propagateCovariance = (
  model: Model,
  pivots: Float64Array,
  scratch: Float64Array,
  out: Float64Array,
): void => {
  const { covariance, m: rows, transition } = model;
  for (let row = 0; row < rows; row++) {
    for (let column = 0; column < rows; column++) {
      let accumulated = 0;
      for (let inner = 0; inner < rows; inner++)
        accumulated += transition[row * rows + inner]! * pivots[inner * rows + column]!;
      scratch[row * rows + column] = accumulated;
    }
  }
  for (let row = 0; row < rows; row++) {
    for (let column = 0; column < rows; column++) {
      let covarianceEntry = covariance[row * rows + column]!;
      for (let inner = 0; inner < rows; inner++)
        covarianceEntry += scratch[row * rows + inner]! * transition[column * rows + inner]!;
      out[row * rows + column] = covarianceEntry;
    }
  }
};

/** One observation's update of (a, P) in place; returns its log-likelihood term. */
// fallow-ignore-next-line complexity -- the univariate update, step for step as Durbin and Koopman write it
const update = (
  rows: number,
  obs: Observations,
  offset: number,
  matrix: Float64Array,
  pivots: Float64Array,
  out: { innovation: Float64Array; innovationVariance: Float64Array; gain: Float64Array },
): number => {
  const valueEntry = obs.value[offset]!;
  const varianceEntry = obs.variance[offset]!;
  const firstSubarrayResult = obs.loading.subarray(offset * rows, (offset + 1) * rows);
  const secondSubarrayResult = out.gain.subarray(offset * rows, (offset + 1) * rows);
  for (let row = 0; row < rows; row++) {
    let accumulated = 0;
    for (let column = 0; column < rows; column++)
      accumulated += pivots[row * rows + column]! * firstSubarrayResult[column]!;
    secondSubarrayResult[row] = accumulated;
  }
  let projection = varianceEntry;
  let difference = valueEntry - obs.offset[offset]!;
  for (let row = 0; row < rows; row++) {
    projection += firstSubarrayResult[row]! * secondSubarrayResult[row]!;
    difference -= firstSubarrayResult[row]! * matrix[row]!;
  }
  if (Number.isNaN(valueEntry) || !(projection > 0)) {
    secondSubarrayResult.fill(0);
    out.innovationVariance[offset] = 0;
    return 0;
  }
  out.innovation[offset] = difference;
  out.innovationVariance[offset] = projection;
  for (let row = 0; row < rows; row++)
    matrix[row] = matrix[row]! + (secondSubarrayResult[row]! * difference) / projection;
  for (let row = 0; row < rows; row++) {
    for (let column = 0; column < rows; column++)
      pivots[row * rows + column] =
        pivots[row * rows + column]! -
        (secondSubarrayResult[row]! * secondSubarrayResult[column]!) / projection;
  }
  for (let row = 0; row < rows; row++)
    secondSubarrayResult[row] = secondSubarrayResult[row]! / projection;
  return -0.5 * (LOG_2PI + Math.log(projection) + (difference * difference) / projection);
};

export const filter = (model: Model, steps: number, obs: Observations): Filtered => {
  const { m: rows } = model;
  const mm = rows * rows;
  const predictedMean = new Float64Array((steps + 1) * rows);
  const predictedCovariance = new Float64Array((steps + 1) * mm);
  const filteredMean = new Float64Array(steps * rows);
  const filteredCovariance = new Float64Array(steps * mm);
  const sink = {
    innovation: new Float64Array(obs.count),
    innovationVariance: new Float64Array(obs.count),
    gain: new Float64Array(obs.count * rows),
  };
  const scratch = new Float64Array(mm);
  predictedMean.set(model.initialMean);
  predictedCovariance.set(model.initialCovariance);
  let logLikelihood = 0;
  let offset = 0;
  for (let step = 0; step < steps; step++) {
    const firstSubarrayResult = filteredMean.subarray(step * rows, (step + 1) * rows);
    const secondSubarrayResult = filteredCovariance.subarray(step * mm, (step + 1) * mm);
    firstSubarrayResult.set(predictedMean.subarray(step * rows, (step + 1) * rows));
    secondSubarrayResult.set(predictedCovariance.subarray(step * mm, (step + 1) * mm));
    for (; offset < obs.count && obs.step[offset] === step; offset++)
      logLikelihood += update(rows, obs, offset, firstSubarrayResult, secondSubarrayResult, sink);
    propagateMean(
      model,
      firstSubarrayResult,
      predictedMean.subarray((step + 1) * rows, (step + 2) * rows),
    );
    propagateCovariance(
      model,
      secondSubarrayResult,
      scratch,
      predictedCovariance.subarray((step + 1) * mm, (step + 2) * mm),
    );
  }
  return {
    steps,
    m: rows,
    predictedMean,
    predictedCovariance,
    filteredMean,
    filteredCovariance,
    logLikelihood,
    ...sink,
  };
};

export interface Smoothed {
  readonly mean: Float64Array;
  readonly covariance: Float64Array;
}

/** r ← z v / F + L' r and N ← z z' / F + L' N L, with L = I − k z' (k = P z / F). */
// fallow-ignore-next-line complexity -- the univariate backward step, as Durbin and Koopman write it
const backward = (
  rows: number,
  rotation: Float64Array,
  keys: Float64Array,
  vectorStart: number,
  projection: number,
  upper: Float64Array,
  counts: Float64Array,
  scratch: Float64Array,
): void => {
  // L' r = r − z (k · r)
  let kr = 0;
  for (let row = 0; row < rows; row++) kr += keys[row]! * upper[row]!;
  for (let row = 0; row < rows; row++)
    upper[row] = upper[row]! + rotation[row]! * (vectorStart / projection - kr);
  // N L = N − (N k) z'; L' (N L) = N L − z (k' N L)
  const nk = scratch.subarray(0, rows);
  for (let row = 0; row < rows; row++) {
    let accumulated = 0;
    for (let column = 0; column < rows; column++)
      accumulated += counts[row * rows + column]! * keys[column]!;
    nk[row] = accumulated;
  }
  for (let row = 0; row < rows; row++) {
    for (let column = 0; column < rows; column++)
      counts[row * rows + column] = counts[row * rows + column]! - nk[row]! * rotation[column]!;
  }
  const knl = scratch.subarray(rows, 2 * rows);
  for (let column = 0; column < rows; column++) {
    let accumulated = 0;
    for (let row = 0; row < rows; row++) accumulated += keys[row]! * counts[row * rows + column]!;
    knl[column] = accumulated;
  }
  for (let row = 0; row < rows; row++) {
    for (let column = 0; column < rows; column++) {
      counts[row * rows + column] =
        counts[row * rows + column]! -
        rotation[row]! * knl[column]! +
        (rotation[row]! * rotation[column]!) / projection;
    }
  }
};

/** r ← T' r, N ← T' N T */
const backThroughTransition = (
  model: Model,
  upper: Float64Array,
  counts: Float64Array,
  scratch: Float64Array,
): void => {
  const { m: rows, transition } = model;
  const rr = scratch.subarray(0, rows);
  for (let column = 0; column < rows; column++) {
    let accumulated = 0;
    for (let row = 0; row < rows; row++)
      accumulated += transition[row * rows + column]! * upper[row]!;
    rr[column] = accumulated;
  }
  upper.set(rr);
  const nt = scratch.subarray(rows, rows + rows * rows);
  for (let row = 0; row < rows; row++) {
    for (let column = 0; column < rows; column++) {
      let accumulated = 0;
      for (let inner = 0; inner < rows; inner++)
        accumulated += counts[row * rows + inner]! * transition[inner * rows + column]!;
      nt[row * rows + column] = accumulated;
    }
  }
  for (let row = 0; row < rows; row++) {
    for (let column = 0; column < rows; column++) {
      let accumulated = 0;
      for (let inner = 0; inner < rows; inner++)
        accumulated += transition[inner * rows + row]! * nt[inner * rows + column]!;
      counts[row * rows + column] = accumulated;
    }
  }
};

/** α̂ = a + P r and V = P − P N P, from the predicted state at step t. */
const combine = (
  filtered: Filtered,
  scaled: number,
  upper: Float64Array,
  counts: Float64Array,
  out: Smoothed,
): void => {
  const { m: rows } = filtered;
  const mm = rows * rows;
  const firstSubarrayResult = filtered.predictedMean.subarray(scaled * rows, (scaled + 1) * rows);
  const secondSubarrayResult = filtered.predictedCovariance.subarray(
    scaled * mm,
    (scaled + 1) * mm,
  );
  const pn = new Float64Array(mm);
  for (let row = 0; row < rows; row++) {
    let accumulated = firstSubarrayResult[row]!;
    for (let column = 0; column < rows; column++) {
      accumulated += secondSubarrayResult[row * rows + column]! * upper[column]!;
      let basisStart = 0;
      for (let inner = 0; inner < rows; inner++)
        basisStart += secondSubarrayResult[row * rows + inner]! * counts[inner * rows + column]!;
      pn[row * rows + column] = basisStart;
    }
    out.mean[scaled * rows + row] = accumulated;
  }
  for (let row = 0; row < rows; row++) {
    for (let column = 0; column < rows; column++) {
      let accumulated = secondSubarrayResult[row * rows + column]!;
      for (let inner = 0; inner < rows; inner++)
        accumulated -= pn[row * rows + inner]! * secondSubarrayResult[inner * rows + column]!;
      out.covariance[scaled * mm + row * rows + column] = accumulated;
    }
  }
};

export const smooth = (model: Model, obs: Observations, filtered: Filtered): Smoothed => {
  const { m: rows, steps } = filtered;
  const out = {
    mean: new Float64Array(steps * rows),
    covariance: new Float64Array(steps * rows * rows),
  };
  const upper = new Float64Array(rows);
  const counts = new Float64Array(rows * rows);
  const scratch = new Float64Array(rows + rows * rows);
  let difference = obs.count - 1;
  for (let step = steps - 1; step >= 0; step--) {
    if (step < steps - 1) backThroughTransition(model, upper, counts, scratch);
    for (; difference >= 0 && obs.step[difference] === step; difference--) {
      const fo = filtered.innovationVariance[difference]!;
      if (fo > 0) {
        backward(
          rows,
          obs.loading.subarray(difference * rows, (difference + 1) * rows),
          filtered.gain.subarray(difference * rows, (difference + 1) * rows),
          filtered.innovation[difference]!,
          fo,
          upper,
          counts,
          scratch,
        );
      }
    }
    combine(filtered, step, upper, counts, out);
  }
  return out;
};
