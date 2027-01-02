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
- [ ] clean baseline measurement on mac512 (blocked by co-tenant 70B model + screen sharing)
- [ ] kv-quant 4/8/off re-evaluation on quiet machine
- [ ] DSpark GroupCost numeric calibration on quiet machine
- [ ] full-table Engram RAM pinning evaluation (if LRU 16-128 GiB is insufficient)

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
  while keeping the generic build as the default.
- Single-model resident fast path: startup kernel/pool warmup, persistent caches, memory-pressure resilience,
  automatic restart/watchdog integration in the launch wrapper.
- Reproducible benchmark suite and CI matrix (generic build + M3 profile), docs (this file + README/flag docs),
  clean commit history and a PR against `botdevhq/mlx-serve`.

**Acceptance:**
- M3-profile binary passes the full test suite and matches generic quality on the corpus.
- Measured startup time, RSS/wired memory, and binary size improvements recorded; benchmark table reproducible
  by one command.
- Upstream PR opened with only generic-safe, profile-gated changes.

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
