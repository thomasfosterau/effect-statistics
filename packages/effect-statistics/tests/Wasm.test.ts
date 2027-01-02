import { assert, describe, it } from "@effect/vitest";
import * as Array from "effect/Array";
import * as Data from "effect/Data";
import * as Effect from "effect/Effect";
import { assemble, committed, modules, render } from "./wasm/assemble.ts";
import * as FftWat from "./wasm/fftWat.ts";

class AssembleError extends Data.TaggedError("AssembleError")<{
  readonly module: string;
  readonly cause: unknown;
}> {}

describe("WebAssembly kernels", () => {
  it.effect("each <name>.ts is <name>.wat assembled (run `vp run wasm` after editing one)", () =>
    Effect.forEach(
      modules(),
      (name) =>
        Effect.map(
          Effect.tryPromise({
            try: () => assemble(name),
            catch: (cause) => new AssembleError({ module: name, cause }),
          }),
          (bytes) => assert.strictEqual(committed(name), render(name, bytes), name),
        ),
      { concurrency: 1 },
    ),
  );

  it("fft.wat is what tests/wasm/fftWat.ts generates", () => {
    assert.strictEqual(FftWat.committed(), FftWat.render());
    assert.isTrue(Array.contains(modules(), "fft"));
  });
});
