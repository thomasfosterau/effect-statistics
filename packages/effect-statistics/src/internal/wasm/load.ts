/**
 * Compiles a WebAssembly module from hex on first use. Where WebAssembly
 * can't compile at runtime (Cloudflare Workers, a strict CSP) the result is
 * `None`, and callers run their JS kernels.
 *
 * @internal
 */
import * as Option from "effect/Option";
import * as Predicate from "effect/Predicate";

/** A module's linear memory. */
export interface Memory {
  readonly buffer: ArrayBuffer;
  grow(pages: number): number;
}

/** A compiled `WebAssembly.Module`, opaque here. */
interface CompiledModule {
  readonly brand?: "WebAssembly.Module";
}

/** An instantiated module; `instantiate` checks its exports. */
interface Instance {
  readonly exports: unknown;
}

/** The modules import nothing. */
interface Imports {}

/** The parts of the `WebAssembly` global used here: the package compiles without DOM types. */
interface WebAssemblyApi {
  readonly Module: new (bytes: Uint8Array) => CompiledModule;
  readonly Instance: new (module: CompiledModule, imports: Imports) => Instance;
}

const bytes = (hex: string): Uint8Array => {
  const out = new Uint8Array(hex.length / 2);
  for (let row = 0; row < out.length; row++)
    out[row] = Number.parseInt(hex.slice(2 * row, 2 * row + 2), 16);
  return out;
};

/** Whether `input` looks like the `WebAssembly` global; `compile` catches the rest. */
const isWebAssembly = (input: unknown): input is WebAssemblyApi =>
  Predicate.isObject(input) &&
  Predicate.hasProperty(input, "Module") &&
  Predicate.hasProperty(input, "Instance");

/** Throws where the embedder forbids compiling WebAssembly from bytes. */
const compile = Option.liftThrowable(
  (api: WebAssemblyApi, hex: string): Instance => new api.Instance(new api.Module(bytes(hex)), {}),
);

/** The exports of the module in `hex`, which imports nothing, if they pass `is`. */
export const instantiate = <Exports extends object>(
  hex: string,
  is: (exports: unknown) => exports is Exports,
): Option.Option<Exports> => {
  const api: unknown = Object.getOwnPropertyDescriptor(globalThis, "WebAssembly")?.value;
  return isWebAssembly(api)
    ? Option.flatMap(compile(api, hex), (instance) => Option.liftPredicate(instance.exports, is))
    : Option.none();
};

/** Throws a `RangeError` when the memory can't grow that far. */
const growBy = Option.liftThrowable((memory: Memory, pages: number) => memory.grow(pages));

/** Whether `memory` holds at least `size` bytes, growing it if need be. */
export const reserve = (memory: Memory, size: number): boolean => {
  const missing = size - memory.buffer.byteLength;
  return missing <= 0 || Option.isSome(growBy(memory, Math.ceil(missing / 65536)));
};
