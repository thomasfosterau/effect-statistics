import { assert } from "@effect/vitest";
import * as Result from "effect/Result";

/** The success of `result`, failing the test with its error otherwise. */
export const assertSuccess = <A, E>(result: Result.Result<A, E>): A => {
  if (Result.isFailure(result))
    return assert.fail(`expected a success, got ${String(result.failure)}`);
  return result.success;
};
