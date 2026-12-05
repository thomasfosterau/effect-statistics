import { recommended } from "@effect/tsgo/oxlint-presets";
import effect from "@enfect/oxlint";
import { defineConfig } from "vite-plus";

const ignorePatterns = ["**/dist/**", "**/coverage/**", "**/node_modules/**", ".changeset/*.md"];

// Each package's type-check projects: its `src` first, then its tests.
const typeChecks = [
  "packages/effect-statistics/tsconfig.json",
  "packages/effect-statistics/tests/tsconfig.json",
] as const;

export default defineConfig({
  // Staged-file checks run by `vp staged` (pre-commit).
  staged: {
    "*.{js,ts,json,md,yaml,yml}": "vp check --fix",
  },
  fmt: {
    ignorePatterns,
  },
  lint: {
    ignorePatterns,
    // Type-aware linting through the tsrs that vite-plus bundles, patched by
    // `effect-tsgo patch --oxlint` (the `prepare` script) so that
    // `@effect/tsgo`'s `effecttsgo/*` rules run too.
    extends: [recommended, effect.configs.recommended],
    plugins: ["typescript", "unicorn", "oxc", "import", "vitest"],
    options: { typeAware: true, typeCheck: true },
    overrides: [
      {
        // The sampling kernels: rejection loops and per-element fills that run
        // once per draw, where a combinator's closure would cost more than the
        // draw. Their typed-array reads are within bounds the loop establishes.
        files: ["packages/*/src/internal/**"],
        rules: {
          "effect/imperative-loops": "off",
          "effect/avoid-non-null-assertion": "off",
        },
      },
      {
        // `shape` is the gamma and beta distributions' own parameter name in
        // every textbook and library (NumPy, SciPy, R); renaming it would
        // obscure what it is.
        files: ["packages/effect-statistics/**"],
        rules: { "effect/no-shape-in-symbol-names": "off" },
      },
      {
        files: ["**/tests/**"],
        rules: {
          // Count the `assert*` helpers tests share as assertions.
          "vitest/expect-expect": [
            "warn",
            { assertFunctionNames: ["assert", "assert.*", "assert*"] },
          ],
        },
      },
    ],
  },
  run: {
    cache: true,
    tasks: {
      // The type gate of record: the Effect-patched tsc over each package's
      // source (without Node or DOM types) and then its tests.
      check: {
        command: typeChecks.map((project) => `tsc -p ${project}`),
      },
      build: {
        command: "vp run -r build",
      },
      "test:unit": {
        command: "vp run -r test run",
      },
      fallow: {
        command: "vp exec fallow",
        cache: false,
      },
      "fallow:audit": {
        command: "vp exec fallow audit --base origin/main --quiet",
        cache: false,
      },
      // The single CI command.
      ci: {
        command: ["vp check", "vp run check", "vp run test:unit", "vp run build"],
        cache: false,
      },
    },
  },
});
