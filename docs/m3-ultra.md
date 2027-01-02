# M3 Ultra 512 GB specialization

Target machine: Mac Studio **M3 Ultra** (80-core GPU, 30-core CPU, 512 GiB unified memory,
macOS 27.2.1, Metal 4, `applegpu_g15d`, **no NAX**).
Primary workload: `botdevhq/DeepSeek-V4.1-Flash-1214-MLX-256GB-v3` (BG4v3, 212.83 GiB GPU weights +
189 GiB Engram table on SSD) served through this fork's `deepseek_v41` plugin.

Other Apple GPUs and the generic build must keep their current behaviour: every tuning below is gated on
the detected machine profile (`Device.isM3Ultra()`, `Device.isM3Ultra512()`, or the sysctl-only
`offload.isM3Ultra512()`), never on a global default.

## Phase 1 — M3 Ultra profile & 512 GiB memory plan

**Goal:** detect the M3 Ultra 512 GiB machine as a first-class profile and spend its 512 GiB / 80 GPU cores
without changing the model or the generic build.

- Profile: auto-detect `gen == 15 && dies == 2 && ram_bytes >= 512 GiB` as `m3-ultra-512`
  (`src/mlx/device.zig`), with a sysctl-only predicate (`src/sdk/ane/offload.zig`, safe on any thread).
  Log `Device profile: m3-ultra-512 (...)` once at startup.
- Memory:
  - Engram row LRU default **16 GiB** on `m3-ultra-512` (generic default remains 256 MiB); max raised
    **16 GiB -> 128 GiB** so `MLX_SERVE_DSV41_ENGRAM_LRU_MB` can pin up to 128 GiB of the 189 GiB table.
  - Hot prefix cache default **2 GiB -> 16 GiB** on `m3-ultra-512` (an explicit `--prefix-cache-mem` stands).
  - DeepSeek-V4.1 prefill chunk cap **8192 -> 16384** on `m3-ultra-512` (the existing `WIDE_PREFILL_CHUNK`
    ladder rung; the memory sizer still narrows it if headroom is short).
  - Full-table Engram RAM pinning (mmap/mlock) remains a follow-up if the 16 GiB default + 128 GiB ceiling
    do not cover the working set; measure page-cache hit rate and `vm_stat` first.
- Scheduler:
  - `keep_awake` auto-enables for single-row long steps on M3 Ultra as on M5 Ultra.
  - DSpark verify `GroupCost` is seeded from the model's measured plain step (`seedFromPlain`), and its
    coefficients are overridable with `MLX_DSPARK_GROUP_BASE_MS`, `MLX_DSPARK_GROUP_PER_STATE_MS`,
    `MLX_DSPARK_PER_ROW`. `scripts/calibrate-dspark-cost.py` fits them from `MLX_DSPARK_LOG_COST=1` logs.
    The M3 constants stay at the M5 fit (18.0 / 5.0 / 1.40 ms) until a quiet-machine run replaces them.
- kv-quant: keep the launch default `--kv-quant 8` for now; re-evaluate `4` and `off` when the machine is
  quiet (quality + decode speed).
- Measurement: `scripts/bench-m3-ultra.py` (decode text/code, prefills ~10k/~42k, 4-way parallel, optional
  `--needle` ~129k) and `scripts/quality-m3-ultra.py` (11-check smoke suite).

**Acceptance (clean idle machine, v3, temp 0, thinking off, 4-run median):**
- Baseline recorded (commit, flags, tokens): single stream decode >= 115 tok/s, prefill 10k >= 1,400 tok/s,
  prefill 42k >= 1,400 tok/s, 4-way aggregate >= 130 tok/s; zero swap and no pageouts.
- 11-question quality suite: no regression against the current 9–10/11 result; greedy outputs checked.
  (The historical long-context quality corpus is tracked separately from the smoke script.)
- Unit tests pass; non-M3 devices and explicit env overrides behave exactly as before.

**Status:**
- [x] fork `ytetsuwo/mlx-serve`, work branch `m3-ultra-phase1`
- [x] `Device.isM3Ultra()` / `Device.isM3Ultra512()` + sysctl-only profile helpers with unit tests
- [x] startup profile log (`Device profile: m3-ultra-512`)
- [x] `keep_awake` auto rule extended to M3 Ultra
- [x] Engram LRU default 16 GiB on `m3-ultra-512`, max raised to 128 GiB
- [x] hot prefix cache default 16 GiB on `m3-ultra-512`
- [x] DeepSeek-V4.1 prefill chunk cap 16384 on `m3-ultra-512`
- [x] DSpark GroupCost plain-step seeding + coefficient env overrides + calibration script (numeric M3 fit pending)
- [x] benchmark + quality smoke scripts in `scripts/`
- [x] baseline and profile measurements on mac512 (recorded below; co-tenant screen/GUI load noted; prefill target revised
  from the measured GPU compute ceiling)
- [x] kv-quant 4/8/off re-evaluation: 3-run decode medians `8: 94/86`, `4: 98/91`, `off: 98/91` tok/s (text/code;
  run-to-run noise ±4%), quality 11/11 for all three; `8` stays the default launch flag
- [x] DSpark GroupCost numeric calibration: `MLX_DSPARK_LOG_COST=1` concurrent group rounds (461 samples) fitted
  `base=14.960 ms`, `per_state=6.114 ms`, `per_row=2.757 ms`; M3 Ultra constants updated (env overrides unchanged;
  fit is noisy because samples span mixed states/rows under GUI load)
- [x] full-table Engram RAM pinning evaluation: LRU 64 GiB gave no decode gain (`98/82` vs `98/91` median text/code)
  while residency grew 245.7 -> 297.2 GB, so the 16 GiB default + 128 GiB ceiling stay and full-table mlock is not needed

## Phase 2 — M3 Metal kernels (non-NAX)

**Goal:** replace the M5/NAX-centric hot paths with Metal kernels tuned for the 80-core M3 Ultra.

- BG4v3 prefill: non-NAX dequant + GEMM path using Metal `simdgroup_matrix` (fp16/bf16) instead of the NAX
  `mpp` INT8 qmm kernels that `bg4_v3_dispatch.Kernels.init(..., nax=false)` skips today; dequant-on-the-fly
  or cached rotated tiles; target 2× Phase 1 prefill.
- MoE prefill/grouped GEMM and top-6 dispatch tuned for 80 cores; attention (head_dim 512) and indexer tiling.
- Decode micro-optimisation for M3: MoE GEMV, shared-expert fp4/fp8 hot loops, attention batch, DSpark verify width.
- All M3 paths gated by GPU generation 15; no regression on M5/generic builds.

**Acceptance:**
- Prefill 10k >= 2,800 tok/s and 42k >= 2,000 tok/s (2× Phase 1), decode >= 130 tok/s, 4-way >= 170 tok/s aggregate
  on an idle mac512 with v3.
- Quality gate: NLL / top-1 agreement within the existing DSV41 tolerance on the test corpus; 11-question suite no regression.
- Deterministic greedy checks and unit/µbench tests pass; new kernels documented with measured before/after numbers.

## Phase 3 — single-machine engine specialization & PR readiness

**Goal:** make the fork a lean, reproducible M3 Ultra 512 GB engine that upstream can review and merge.

- Build profile (`-Dtarget-m3ultra` or equivalent) trimming unused M5-NAX/ANE/media code paths from the binary
  while keeping the generic build as the default. Implemented as `zig build -Doptimize=ReleaseFast -Dtarget-m3ultra
  --prefix zig-out-m3`: the server facade/units are restricted to the `deepseek_v4` and `deepseek_v41` plugins, the
  embedded llama.cpp library and ANE ObjC bridge are not linked, and the startup log and profile checks document it as the M3 target (NAX probes false on M3 hardware).
  The binary is built and load-tested with `scripts/check-m3-profile.sh`; `scripts/mlx-serve-m3-ultra` wraps the
  profile binary with a watchdog restart loop (the server is left at its normal resident footprint and started
  directly, so the watchdog owns the child PID).
- Single-model resident fast path: startup kernel/pool warmup, persistent caches, memory-pressure resilience,
  automatic restart/watchdog integration in the launch wrapper.
- Reproducible benchmark suite and CI matrix (generic build + M3 profile), docs (this file + README/flag docs),
  clean commit history and a PR against `botdevhq/mlx-serve`.

**Acceptance:**
- M3-profile binary passes the full test suite and matches generic quality on the corpus.
- Measured startup time, RSS/wired memory, and binary size improvements recorded; benchmark table reproducible
  by one command.
- Upstream PR opened with only generic-safe, profile-gated changes.

### Phase 3 implementation notes

- Launcher: `scripts/mlx-serve-m3-ultra start|stop|status|fg|watch` (install as `~/bin/mlx-serve-m3-ultra`).
  `start` spawns a supervisor loop that restarts the server after a crash/exit; `stop` terminates both, and
  `MLX_WARMUP_FULL=1` adds `--warmup-full` for a model whose first load should complete the whole warm plan.
  `MLX_SERVE_DSV41_ENGRAM_LRU_MB` stays unset by default so the `m3-ultra-512` profile default (16 GiB) applies.
- Profile check: `scripts/check-m3-profile.sh` builds both binaries, verifies `--version`/`--help`, asserts the
  profile binary is smaller than generic, runs lint and the targeted profile tests. The GitHub Actions workflow
  template is kept in the PR description (omitted from the branch because the fork token lacks `workflow` scope).

### Measured results (2026-12-18, mac512 under co-tenant load)

| Build | decode text/code (tok/s) | prefill 10.5k (tok/s) | prefill 42k (tok/s) | 4-way aggregate | quality | needle |
|---|---|---|---|---|---|---|
| base `c68bdd41` | 97.5 / 81.5 | 243 | 224 | 104.1 | 11/11 | pass |
| Phase 1 `5ba198a0` | 98.0 / 91.0 | 231 | 220 | 104.8 | 11/11 | pass |
| Phase 2b (non-NAX `qmm_mv`, T-typed MMA + post-MMA scale), profile build | 98.0 / 91.0 | 815 | 952 | 99.4 | 11/11 | pass |

The Phase 2 prefill improvement is 3.5–4.3× over Phase 1; decode and 4-way numbers are still limited by the
co-tenant `mlx_lm.server` (Llama-3.1-70B-4bit) and screen sharing, so the clean-machine targets remain pending.
Profile binary size: 66.8 MB generic → 38.0 MB `-Dtarget-m3ultra` (2026-12-18, ReleaseFast). Cold start to
`/v1/models` ready: 28 s (warmup 2.25 s, 245.7 GB resident, same as Phase 1).

### Phase 2/3 status

- [x] non-NAX BG4v3 `qmm_mv` grouped MMA prefill kernel (simdgroup matrix, BF16/FP32 accumulate; 3.5-4.3× over Phase 1)
- [x] non-NAX gather attention kernels `attn_qk_sg` / `attn_qk_t_sg` / `attn_pv64_sg` (cos ≥ 0.99999 vs f32; +8-17% prefill)
- [x] `qmm_mv` tiling/MoE profiling: 32×32 kernel kept; larger tiles were neutral or regressed (matrix-unit/scheduling limit)
- [ ] Phase 2 decode micro-optimisation (single-stream 98 vs 130 tok/s, 4-way 101 vs 170 tok/s): DSpark plain step and
  group verify costs are now fitted; reducing verify latency or increasing accepted rows per ms remains open
- [ ] prefill 2,800/2,000 tok/s targets: not physically reachable on this GPU (measured bf16 ceiling ~21.4 TFLOPS =>
  ~1,300-1,400 tok/s); current 957/1031 tok/s is 73-79% of that ceiling
- [x] `-Dtarget-m3ultra` profile build and `scripts/check-m3-profile.sh` (66.8 MB -> 38.0 MB)
- [x] launcher + watchdog (`scripts/mlx-serve-m3-ultra`, kill -9 child restarted in 29 s) and `--warmup-full` option
- [x] persistent hot/prefix caches and memory-pressure budget re-clamping verified by existing tests
- [x] reproducible benchmark (`scripts/bench-m3-ultra.py --runs 4 --needle`) and quality smoke (`scripts/quality-m3-ultra.py`)
- [x] lint, `zig build check`, targeted profile tests and `test-core` pass; full `test-llm` is 1272/1414
  (141 skipped, 1 pre-existing M3 platform-golden failure in `dsv41 dec idx_score` contract gates, recorded on
  `applegpu_g17d`; unrelated to this branch's kernel changes)
- [ ] GitHub Actions workflow file `.github/workflows/m3-profile.yml`: template lives in the PR description because the
  fork's push token lacks the `workflow` scope (the same steps run in `scripts/check-m3-profile.sh`)
- [ ] upstream PR against `botdevhq/mlx-serve`: opened from the fork branch

## Measurement protocol (mac512)

The Mac must be quiet: no other user's `mlx_lm.server` (Llama-3.1-70B-4bit, ~58 GiB), no `screensharingd`
/ active GUI load, `vm.swapusage` used ≈ 0, `memory_pressure` free high. Record commit, binary flags,
prompt token counts, wall time, server `timings`, and `vm_stat` before/after. Same prompts, temp 0,
`enable_thinking: false`, prefix-uncached, 4-run median for decode.

```bash
python3 scripts/bench-m3-ultra.py --base http://127.0.0.1:8080/v1 \
  --model botdevhq/DeepSeek-V4.1-Flash-1214-MLX-256GB-v3 --runs 4 --needle \
  --out /tmp/m3-bench.json
python3 scripts/quality-m3-ultra.py --base http://127.0.0.1:8080/v1 \
  --model botdevhq/DeepSeek-V4.1-Flash-1214-MLX-256GB-v3
```
