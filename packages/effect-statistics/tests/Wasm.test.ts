import { assert, describe, it } from "@effect/vitest";
import * as Effect from "effect/Effect";
import { assemble, committed, render } from "./wasm/assemble.ts";

describe("WebAssembly kernels", () => {
  it.effect("kernels.ts is kernels.wat assembled (run `vp run wasm` after editing it)", () =>
    Effect.map(Effect.tryPromise(assemble), (bytes) =>
      assert.strictEqual(committed(), render(bytes)),
    ),
  );
});
