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
    // Julia's package manager writes the manifest in its own layout.
    ignorePatterns: [...ignorePatterns, "**/Manifest.toml"],
  },
  lint: {
    ignorePatterns,
    // Type-aware linting through the tsrs that vite-plus bundles, patched by
    // `effect-tsgo patch --oxlint` (the `prepare` script) so that
    // `@effect/tsgo`'s `effecttsgo/*` rules run too.
    extends: [recommended, effect.configs.recommended],
    plugins: ["eslint", "typescript", "unicorn", "oxc", "import", "promise", "vitest", "jsdoc"],
    categories: { correctness: "error", suspicious: "error", perf: "error" },
    options: { typeAware: true, typeCheck: true, denyWarnings: true },
    rules: {
      "jsdoc/check-tag-names": ["error", { definedTags: ["since", "category"] }],
      // `_` is the conventional name for an ignored parameter, nested or not.
      "eslint/no-shadow": ["error", { allow: ["_"] }],
      // `_tag` is Effect's discriminant.
      "eslint/no-underscore-dangle": ["error", { allow: ["_tag"] }],
    },
    overrides: [
      {
        // `Linalg.make`, `Draws.make` and the tape's `make` allocate plain
        // values; none is a service.
        files: ["packages/*/src/**", "packages/*/tests/**"],
        rules: { "effect/no-service-constructor-imports": "off" },
      },
      {
        // Benchmark scripts are entry points, so they run their own Effect;
        // their bodies are the hot loops they time, so a combinator's closure
        // would be measured with them.
        files: ["packages/*/tests/bench/**", "packages/*/tests/peers/**"],
        rules: {
          "effect/effect-run-in-body": "off",
          "effect/imperative-loops": "off",
        },
      },
      {
        // Scripts run by plain Node (benchmarks, peers, the wasm assembler):
        // effect ships no Node FileSystem, and @effect/platform-node isn't a
        // dependency.
        files: [
          "packages/*/tests/bench/compare.ts",
          "packages/*/tests/peers/**",
          "packages/*/tests/wasm/*.ts",
        ],
        rules: {
          "effect/avoid-node-imports": "off",
          "effect/avoid-sync-fs": "off",
          "effect/use-filesystem-service": "off",
          "effect/use-path-service": "off",
          "effect/use-temp-file-scoped": "off",
        },
      },
      {
        // The wasm generator and assembler build text and bytes by index, once,
        // at development time.
        files: ["packages/*/tests/wasm/*.ts"],
        rules: { "effect/imperative-loops": "off" },
      },
      {
        // The sampling kernels: rejection loops and per-element fills that run
        // once per draw, where a combinator's closure would cost more than the
        // draw. Their typed-array reads are within bounds the loop establishes.
        files: ["packages/*/src/internal/**"],
        rules: {
          "effect/imperative-loops": "off",
          "effect/avoid-non-null-assertion": "off",
          // Typed arrays sort natively in place, several times faster than a
          // copying `Array.sort` with a comparator.
          "effect/prefer-array-sort": "off",
          // Every sort here is of a copy its function has just made, so
          // `toSorted` would only copy it again.
          "unicorn/no-array-sort": "off",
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
          // A helper only one test uses reads best inside that test.
          "unicorn/consistent-function-scoping": "off",
          // Count the `assert*` helpers tests share as assertions.
          "vitest/expect-expect": [
            "error",
            { assertFunctionNames: ["assert", "assert.*", "assert*", "expect"] },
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
      // Every package's `tests/bench`; CI compares a PR against trunk with
      // .github/workflows/bench.yml.
      bench: {
        command: "vp run -r bench",
        cache: false,
      },
      fallow: {
        command: "vp exec fallow",
        cache: false,
      },
      "fallow:audit": {
        command: "vp exec fallow audit --base origin/trunk --quiet",
        cache: false,
      },
      // The Release workflow's version step: bumps versions, writes the
      // changelogs and refreshes the lockfile.
      "changeset:version": {
        command: "changeset version && vp fmt && vp install --lockfile-only",
        cache: false,
      },
      // The release job's publish script (.github/workflows/release.yml): pnpm
      // publishes each package whose version npm doesn't have yet (`-r` is what
      // checks the registry, so a re-run with nothing new is a no-op), under
      // OIDC trusted publishing; then `changeset git-tag` tags it and reports
      // the tag to `changesets/action`, which pushes it and creates the GitHub
      // release. A failed publish stops before tagging.
      release: {
        command: [
          "vp pm publish -r --access public --no-git-checks -- --ignore-scripts",
          "changeset git-tag",
        ],
        dependsOn: ["build"],
        cache: false,
      },
      // What `release` would publish, without publishing or tagging.
      "release:dry-run": {
        command: "vp pm publish -r --access public --dry-run --no-git-checks -- --ignore-scripts",
        dependsOn: ["build"],
        cache: false,
      },
      // The single CI command, in order, stopping at the first failure.
      ci: {
        command: [
          "vp check",
          "vp run check",
          "vp run test:unit",
          "vp run build",
          "pnpm audit --audit-level high",
        ],
        cache: false,
      },
      // The `latest` CI leg: only what depends on Node, so the Node-independent
      // gates run once.
      "ci:node": {
        command: ["vp run test:unit", "vp run build"],
        cache: false,
      },
    },
  },
});
