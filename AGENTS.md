# mlx-serve — project context for AI

Native Zig server running MLX-format LMs on Apple Silicon; OpenAI/Anthropic/Ollama-compatible HTTP APIs + native media generation. No Python. This file is the map, the global rules and the inner loop; an area's own rules load with its folder.

## Where the rules live

| Working in | Read |
|---|---|
| `src/host/`, `src/host/chat/` | `AGENTS.md` there: API surfaces, parsing, streams, LAN; templates, tool calls, reasoning |
| `src/engines/mlx/` | `AGENTS.md`: loading, memory bills, batching, KV, sampling; `cache/AGENTS.md` prefix cache; `spec/AGENTS.md` speculative decoding |
| any kernel (`src/kernels/`, `src/sdk/`, a plugin's `kernels/`) | `src/sdk/AGENTS.md`: kernels and numerics |
| `src/plugins/` | `AGENTS.md`: configs, tokenizers, weights, vision, media, parity; then `<name>/AGENTS.md`, the model's own rules, packs and oracles |
| `app/`, `app-web/`, `tests/` | `CLAUDE.md` there: Swift app, console source, integration-test matrix |

- `docs/gotchas/{tool-calling,server-http,engine-mlx,models-media,app}.md`: the story behind each rule. `docs/reference.md`: subsystem detail; read its section before deep work (a folder's `AGENTS.md` wins where they disagree). `docs/known-issues.md`: what is broken now.
- `docs/recipes/`: add or extend a model, a media backend, a kernel, an engine, an API field. `docs/plugins.md`: the plugin guide. `docs/CUDA.md`: everything NVIDIA.
- Skills: `/release` (checklist, CalVer, CHANGELOG), `/bench` (methodology and traps), `/plugin` (outside dylibs), `/verify` (which builds and tests a diff needs).
- `containers/{agent-shell-mlxserve,guest-kernel}/` are the Agent Sandbox's guest image and kernel, two pinned artifacts that BUMP TOGETHER. `website/` is the GitHub Pages site (`tests/test_website_pages.sh`).
- **Growth policy** (`scripts/lint.py`): every `AGENTS.md` / `CLAUDE.md` stays under 30k bytes, a rule under 360 characters, a folder's rules in its own file.
- **A rule earns its line only for a real bug or strong gotcha someone would repeat**, and goes when its code goes. No dates, measurements, history or restated code. `docs/gotchas/*.md`: one short story per gotcha; `docs/reference.md`: one section per subsystem. When in doubt, leave it out.

## Stack

Zig 0.17.1 (`scripts/fetch-zig.sh`); mlx + mlx-c as PINNED SUBMODULES (`lib/mlx-src`, `lib/mlxc-src`, patched from `patches/`), self-built NAX-enabled by `scripts/build-mlx.sh` into `lib/mlx/`; a pure-Zig Jinja engine (`src/host/chat/template/`); stb_image and a pure-Zig WebP decoder; safetensors; BPE. Embedded engines: libllama (`lib/llama`, GGUF), the Neural Engine runtime (`lib/ane`), Sushi's prebuilt dylib for STQ packs (`lib/sushi`).

## Layout (`src/`)

Two seams: the ENGINE interface (`abi/engine.zig`, host ↔ an engine, per request) and the PLUGIN tables (`abi/plugin.zig` model, `abi/media.zig` media, `abi/quant.zig` quant; per load and per forward, never per layer).

| Area | Role |
|---|---|
| `main.zig`, `env.zig` | Entry and CLI flags (`printUsage` is their source of truth); every environment variable, registered |
| `host/` | Everything model-agnostic: `http/`, `api/`, `chat/`, `registry/` (discovery, settings), `gpu_thread/` (what connections hand the inference thread), `engines/` (`mlx.zig` = the ONE way into the MLX engine), `media_jobs/`, `lan/`, `launch/`, `plugins/`, `sandbox/` |
| `abi/` | Extern tables only, no globals; `contract_test.zig` + `exactness_test.zig` run every engine |
| `engines/mlx/` | Our engine, reached only through `api.zig`: `runtime/` (the inference thread), `scheduler.zig` + `step.zig`, `admission/`, `batching/`, `generate/`, `spec/`, `kv/`, `cache/`, `cluster/` (Thunderbolt RDMA), `plugin/` (the driver that serves a plugin table), `transformer.zig` (legacy archs) |
| `engines/{llama,ane}/` | One adapter each over its runtime |
| `sdk/` | Everything a plugin imports: `bases/` (model skeletons), `blocks/`, `quant/`, `weights/`, `spec/`, `vision/`, `media/`, `mesh/`, `tokenizer/`, `testing/`, `util/` |
| `plugins/<name>/` | One model family or media backend: `plugin.zig` (the table), `config.zig` (MLX-free claim, parse, bill), its blocks, `kernels/`, `fixtures/`, proofs |
| `mlx/` | `ffi.zig` (mlx-c), `ops.zig` (a `Graph` owns what it makes), `scope.zig`, `kernels.zig` |
| `kernels/<area>/` | Metal/CUDA kernels two or more plugins use, each with its sha256 in `kernels/digests.txt` |
| `html/index.html` | The console, BUILT from `app-web/`, never hand-edited |

`build.zig` lists the steps and `build/` holds each graph; `build/plugins.zig` scans `src/plugins/*/plugin.zig` into the registry and refuses a `config.zig` that reaches MLX. `*_unit.zig` / `exe.zig` are the `-Dunits` roots.

**Which plugin serves a model**: `config.json`'s `model_type` goes to the first plugin whose `config.zig` claims it; each plugin's `AGENTS.md` opens with what it owns. A `*.gguf` goes to llama.cpp (a Muse-Glimmer 1.5 or NemoChonk Nano with its draft to Splash, `served.splashPick`) and wins over a stray config.json; with `--mlx-gguf` (experimental) one that `sdk/quant/gguf/claim.zig` accepts runs on the matching plugin. Media packs are claimed the same way (`MediaTable.claims`; configless ones in `sdk/media/pack_claims.zig`).

Generation defaults for omitted fields: body > model `generation_defaults` > `~/.mlx-serve/generation-settings.json` > launch flags > model `generation_config.json` > hardcoded (1.0/1.0/off); a rule with `ignore_client` outranks the body. A missing generation_config shows as wild sampling.

## Building

- First time: `./scripts/fetch-zig.sh` stages the pinned Zig at `.zig-toolchain/`. After a toolchain or SDK change `rm -rf .zig-cache`: Zig caches configure-time output and the link names a ghost path.
- **ALWAYS `zig build -Doptimize=ReleaseFast`, never bare `zig build`** (Debug is 2-4x slower and reads as a regression). `zig build test` does NOT refresh `zig-out/bin/mlx-serve`: rebuild before any live A/B.
- **Edit loop**: `zig build check` (Sema only) → `zig build test` (`-Dtest-filter=`, `-Dtest-shards=N`) → ReleaseFast to run or measure.
- **`-Dunits=true`** (macOS default) builds the host, engine, modules and plugin groups in parallel, so keep imports local to their unit, tests included. A unit copies every global it reaches: host state is `Shared` / `SharedThreadLocal` (`sdk/util/shared.zig`), checked by `zig build units-check -Dunits=true`.
- Lint: `python3 scripts/lint.py --strict` (`zig build lint`) stays at 0.
- Swift app: `bash app/build.sh`. The two bundle binaries move together.
- Min macOS 26.2 (NAX kernels; `tests/test_mlx_staged_nax.sh` asserts them). An MLX bump = check out the tag → rebuild → re-diff `src/mlx/ffi.zig`.
- **An MLX bump must not turn every proof tape red**: the tape header carries the MLX build, and on another MLX a tape is a tolerance check against an f32 reference that asks for a re-record (`MLX_SERVE_TAPE_RECORD`).

## Testing — TDD is mandatory

Order: (1) failing test FIRST, for the right reason; (2) minimum code to green; (3) full suite (`zig build test`, 0 fail + `bash app/test.sh` + the relevant `tests/*.sh`); (4) refactor. A live curl is a sanity check, NOT a test.

Feature = unit test that fails without it (+ integration script if HTTP-observable). Bug fix = regression test, red on revert. Cross-arch = cover every touched arch. Refactor = characterization test first. UI and build scripts = factor a pure helper and test that.

- **Class bugs get class guards**: the instance's regression test, a corpus entry or universal invariant in `src/host/chat/format_corpus_test.zig`, a rule in its folder and a story in `docs/gotchas/`.
- **The tool-traffic replay runs only under `-Dslow-tests`**: the bare filter compiles and reports success without running it. PR runs omit it unless the diff touches its paths, so a green PR can hide a failure on main. Full suite: `zig build test -Dslow-tests`.
- **A test that dispatches a kernel or runs a Neural Engine program skips on a virtual GPU**, or CI's `zig` job goes red: start it with `if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;`.
- **Green CI therefore runs no kernel and no proof of a plugin that owns one**: before merging a change to a kernel, a quant path or a model plugin, run its tests on a real Mac (`zig build test -Dtest-filter=<plugin>`).
- **No source-scan tests** (`@embedFile` + "this string appears in that function"): test the behaviour. A class guard that can only be text is one line in `scripts/lint_pins.txt`. A test comment is one line saying what the bar is.

## Releases and benchmarks

- Process, CalVer, CHANGELOG: `/release`. The perf gate is `./tests/bench.sh` on the FINAL tree against the previous column of `benchmarks.md`, one new column per release.
- Methodology: `/bench`. Benchmark with `--warmup-full`, or a build's first pass carries its kernel compiles. Compare only same-methodology cells, spec cells only as same-session ratios; name the engine in every win; prove an A/B arm by its ENGAGEMENT lines.

## Conventions

- KISS, DRY, YAGNI; simple is not easy: the elegant solution, minimal and fast code, no speculative abstractions or knobs.
- Tests at the bottom of each source file; integration scripts in `tests/`. An env lever is only for a path with two arms worth comparing, never for an obvious win or fix, and is registered in `src/env.zig` (kind, owner, since).
- Commit messages and PR bodies carry no `Co-Authored-By` or generated-by line.
- **The inference thread is the SOLE mlx caller, frees included**: media generation posts to `gen_queue`, never a GPU mutex. Chat runs between generation steps (`Progress.boundary`), CPU-only stages on a worker (`gen_sse.offload`), and the job's peak is billed to admission (`gen_reserve_bytes`, `GenRequest.peak_bytes`).
- **Diffs are read by a human. Keep them small.** A comment says what the code cannot (a non-obvious WHY, a contract, a unit), in one to three lines. Never bug history, measurements, dates, PR numbers, or a restatement of the code: that is the commit message or, if it is a rule, `docs/gotchas/*.md`.
- **One story per gotcha, one line per rule**: the defect, the cause, the fix and the guard in under 20 lines, written once after the work lands. CHANGELOG: one user-facing sentence per change, no provisional numbers.
- **A dependency bump moves the pin and nothing else**: docs never name a submodule commit, and get a line only for a user-facing change.
- **New model support starts from mlx-lm's layout**: read its model file (merged or open PR) and the MLX packs on Hugging Face first, and match their weight names, config keys and quant layout. Invent only what mlx-lm has no answer for.
- **A kernel or model port covers every quant layout, GPU family and load its arch ships in, when it is written** (list: `src/sdk/AGENTS.md`); a layout left out is refused by name, never silently slower.
- **Code two plugins need belongs in the SDK**: promote it to `sdk/blocks/` or `sdk/bases/blocks/` with both plugins' tests, and land a speed-up there first. A deliberate one-model copy is marked `//! copied_from: <sdk path>`: a debt to fold back.
- **Core changes serve the tree**: a new ABI field, hook or kit API lands with its test and a user in the tree or in [CommunityServe/plugins](https://github.com/CommunityServe/plugins) (linked in the PR), and leaves every in-tree model's path and output unchanged.
- **A changed default lands with main-vs-branch numbers** on an in-tree pack, on an M5 and a non-NAX Mac. No env lever on a byte-identical path or to keep an old default alive.
- **A model outside both trees stays in its plugin**; owning scheduling, memory or an MLX runtime is an engine plugin ([docs/plugin-engine.md](docs/plugin-engine.md)), never a change to the MLX engine.
- **One feature, one PR**: UI + Zig in the same PR; split only genuinely unrelated features.
- **The app always emits memory-critical launch flags**: `ServerOptions` defaults mirror the Zig defaults, so change both together. Agent budgets derive from the advertised `context_length`.

## Debugging

- `~/.mlx-serve/logs/mlx-serve-<port>.log` is THE post-mortem file (`--log-level debug`). Grep: `jinja error:`, `[cache]`, `<- N+M tokens`, `tool_msgs=`, `[spec-stats]`, `spec-gate:`, `[loop-stop]`, `[lan] proxy`, `[disk-cache]`, `[hot-cache]`, `[admission]`, `[providers]`.
- Capture a model's raw output with `MLX_SERVE_RAW_DUMP_FILE=<abs>` → `tests/harvest_tool_traffic.py`. Reproduce tool bugs with `stream:false` first.
- Restart YOUR server between KV-poison tests; never `pkill -f mlx-serve`.
- Product skills are `~/.mlx-serve/skills/*.md` (a frontmatter trigger puts the body in the system prompt).

## Licensing

Ported kernels and vendored code are listed in `NOTICE` (the ONE place); `LICENSE`, `LICENSE-APACHE-2.0` and `NOTICE` ride every packaging path (`tests/test_release_workflow_gates.sh`). To enumerate ports, grep comments for `mlxfast|oMLX|MTPLX|mlx-lm|port`. Full story: `docs/reference.md` "Licensing".
