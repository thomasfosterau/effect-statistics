# Contributing

Read the [README](../README.md) first. Agents should also read [AGENTS.md](../AGENTS.md).

## Workflow

- Branch off the default branch (`trunk`) and open a pull request into it; never commit to it directly. Open a draft PR as soon as you start, so others can see the work.
- It is your job to get the PR green, reviewed and free of conflicts. Rebase rather than merging the default branch in; PRs are squash-merged with a conventional prefix (`feat:`, `fix:`, `docs:`, `chore:`, `refactor:`).
- Found something out of scope? File an issue and carry on. Keep issue bodies evergreen: update the body with context, rationale and the proposed fix rather than appending comments.
- Dependabot keeps dependencies current; update one by hand only when your change needs it.

## Toolchain

[Vite+](https://viteplus.dev) (`vp`) manages Node and pnpm; use it rather than calling them directly (`vp exec <bin>`, not `npx`). The repository is a pnpm workspace with one package so far, `packages/effect-statistics`. Workspace packages resolve each other's TypeScript source through the `effect-statistics-source` export condition, so nothing needs building before it is type-checked or tested.

| Command            | What it does                                                                             |
| ------------------ | ---------------------------------------------------------------------------------------- |
| `vp install`       | Dependencies, git hooks, and the Effect-patched `tsc`, Oxlint and tsrs (`prepare`)       |
| `vp check`         | Format, and type-aware lint with the Oxlint, `@effect/tsgo` and `@enfect/oxlint` rules   |
| `vp run check`     | The type gate: each package's `src` (no Node types), then its tests                      |
| `vp run test:unit` | Unit and property tests (Vitest through `@effect/vitest`)                                |
| `vp run build`     | `vp pack`: one ESM module and declaration file per public module                         |
| `vp run ci`        | All of the above, in order: the single CI command                                        |
| `vp run bench`     | Benchmarks (`tests/bench/*.bench.ts`); on a pull request, CI compares them with `trunk`  |
| `vp run fallow`    | [Fallow](https://docs.fallow.tools): dead code, dependencies, duplication and complexity |

Benchmarks are Vitest benchmark files, `tests/bench/*.bench.ts`, run natively rather than through Vite's module runner so its export getters aren't timed. Give each benchmark its own loop rather than a shared helper, so its call sites stay monomorphic, and consume each result. The [Benchmarks workflow](../.github/workflows/bench.yml) runs the PR's benchmark files on the PR and on `trunk` in alternating rounds on one runner, and posts one comment comparing them; a change is flagged only beyond 15% (editing one module can shift an unchanged function's compiled code by around 10%) and the spread between rounds (the middle round against the fastest).

[`tests/peers`](../packages/effect-statistics/tests/peers/README.md) times the same cases in effect-statistics, NumPy / SciPy / statsmodels, R and Julia, weekly and on demand ([workflow](../.github/workflows/bench-peers.yml)).

The pre-commit hook ([.vite-hooks/pre-commit](../.vite-hooks/pre-commit)) runs `vp staged` and then `vp run fallow:audit`, which fails only on findings the change introduces against `origin/trunk`. Fallow's findings are guidance; trace "unused" code before deleting it (`vp exec fallow dead-code --trace <file>:<export>`).

### Dependencies

Dependabot ([dependabot.yml](../.github/dependabot.yml)) opens every update weekly, on Wednesday morning Melbourne time: the named runtime sets (`effect` and the like) each in one PR, and every other development dependency in the single `toolchain` group. Security updates skip the schedule and open as soon as an advisory lands, one PR each. Vite+ selects Node.js from `.node-version` and pnpm from `packageManager`; pnpm's own switching is off (`runtimeOnFail` / `pmOnFail`), so one version of each is installed and used.

Every external version lives in the catalog in [pnpm-workspace.yaml](../pnpm-workspace.yaml) (`catalogMode: strict`); `package.json` files reference only `catalog:` (or `catalog:peers` for peer ranges). `effect-tsgo patch` supports only specific TypeScript, Oxlint and tsrs versions, so move `vite-plus`, `typescript` and `@effect/tsgo` together.

CI ([ci.yml](../.github/workflows/ci.yml)) runs `vp run ci`, which ends with `pnpm audit --audit-level high`, on Node `lts`, and `vp run ci:node` (the suites and builds) on `latest`. Workflows pin each action to a full commit SHA with its version in a comment (`uses: actions/checkout@<sha> # v7.0.1`); Dependabot updates both. `uvx zizmor --offline .github` audits the workflows.

Every package must run on every runtime (Node, Bun, Deno, browsers, Cloudflare Workers): no Node built-ins and no DOM types in `src`.

### Numerics

- **Hot loops are plain code, in `src/internal/`.** Samplers and fills run once per draw, so they are loops over typed arrays with no per-element closure or allocation; `imperative-loops` and `avoid-non-null-assertion` are off there only (`vite.config.ts`). Public modules validate parameters and call the kernels. The distribution families are the exception: each group is a module in `src/internal/distribution/`, constructors and their checks included, and `Distribution.ts` re-exports them.
- **Randomness comes from a `Source`** (`{ nextDouble(): number }`): effect-ext's `Random` generators, or Effect's `Random` service through `Distribution.fromRandom`. Nothing here reads `Math.random`.
- **Each sampler names its algorithm** in its doc comment, and its tests check moments (or frequencies) against the distribution's over many draws from a seeded source, plus the parameter edges where the algorithm changes.
- **A parameter outside the domain throws a `ParameterError`** from the constructor: it is a defect in the caller, as a Rust panic is.

### Changesets

Every change to a published package's behaviour or its emitted `.d.ts` (doc comments included, as a `patch`) carries a changeset: `pnpm changeset`. README, guides, CI and tooling need none. While pre-1.0, a breaking change is a `minor`. Never version or publish by hand: the Release workflow opens the `chore: version packages` PR, and merging it publishes ([PUBLISHING.md](PUBLISHING.md)).

## Coding guidelines

- Use Effect v4 idioms throughout, and prefer Effect's own modules (`Option`, `Result`, `Array`, `Match`, `Schema`, `Stream`, …) to re-inventing them. Exceptions: non-Effect APIs, adapted at the edge, and hot paths (the sampling kernels) where a measurement shows plain code is needed. Read the installed `effect` package (`node_modules/effect/`) rather than guessing at its API.
- Exports follow Effect v4's layout: `index.ts` re-exports each module as a PascalCase namespace (`export * as Foo from "./Foo.ts"`), and each module is also importable through its own PascalCase subpath (`./Foo`).
- Fix lint findings rather than disabling rules; a rule is turned off only in config, scoped and with its reason.

### Comments

- A file-level comment only when it adds non-obvious context (under 50 words).
- Doc comments on exports where they help someone reading IntelliSense: what it's for, not a restatement of the signature.
- Inline comments only where the code can't explain itself: workarounds, performance, non-obvious decisions.
- Never reference GitHub issues, PRs or CI runs in code or docs; stable links to external documentation are fine.

### Tests

- Test logic, edge cases and regressions; don't test what the type system already enforces, or trivial code.
- State what holds for every input as a property: `it.prop` with the arbitraries in `tests/helpers/arbitraries.ts`, which lean towards the edges, and a fixed seed. Add a new univariate family to `tests/helpers/families.ts` and it is checked with the rest. Where a family's accuracy is limited, narrow that family's parameters and say why; don't loosen the shared tolerance.
