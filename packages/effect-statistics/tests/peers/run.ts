import * as Schema from "effect/Schema";

/** What each harness prints: one library's time per call and checksum for every case. */
export const Run = Schema.fromJsonString(
  Schema.Struct({
    library: Schema.String,
    version: Schema.String,
    results: Schema.Array(
      Schema.Struct({
        case: Schema.String,
        ms: Schema.Finite,
        value: Schema.OptionFromNullOr(Schema.Finite),
      }),
    ),
  }),
);
export type Run = typeof Run.Type;
