/**
 * Dense linear algebra kernels over row-major `Float64Array`s. Each assumes
 * its shapes were checked by the public module.
 *
 * @internal
 */

export { matmul, transpose, maxAbs, sumSquaredDifferences } from "./linalg/products.ts";
export { lu, luSolve, luInverse, luFactors, luDeterminant, determinant } from "./linalg/lu.ts";
export { cholesky } from "./linalg/cholesky.ts";
export {
  forwardSubstitute,
  backSubstituteTransposed,
  lowerTimes,
  upperSolve,
} from "./linalg/triangular.ts";
export { qr, qrUpper, qrSolve } from "./linalg/qr.ts";
export { symmetricEigen, symmetricEigenvalues } from "./linalg/eigen.ts";
