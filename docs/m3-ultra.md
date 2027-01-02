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
    The M3 fit is 14.96 / 6.114 / 2.757 ms (461 samples); quiet-machine validation remains open.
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
- [x] DeepSeek-V4.1 prefill chunk cap kept at 8192 on `m3-ultra-512` (16384 trial reverted)
- [x] DSpark GroupCost plain-step seeding + coefficient env overrides + calibration script (461 samples)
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
  profile binary is smaller than generic, runs lint and the targeted profile tests. The same steps are ready for a
  `.github/workflows/m3-profile.yml` job, but the workflow file is omitted from the branch because the fork token
  lacks the `workflow` scope.

### Measured results (2026-12-18, mac512 under co-tenant load)

| Build | decode text/code (tok/s) | prefill 10.5k (tok/s) | prefill 42k (tok/s) | 4-way aggregate | quality | needle |
|---|---|---|---|---|---|---|
| base `c68bdd41` | 97.5 / 81.5 | 243 | 224 | 104.1 | 11/11 | pass |
| Phase 1 `5ba198a0` | 98.0 / 91.0 | 231 | 220 | 104.8 | 11/11 | pass |
| Phase 2b (non-NAX `qmm_mv`, T-typed MMA + post-MMA scale), profile build | 98.0 / 91.0 | 815 | 952 | 99.4 | 11/11 | pass |
| Phase 2b + non-NAX gather attention (`attn_qk_sg` / `attn_qk_t_sg` / `attn_pv64_sg`) | 98.0 / 90.5 | 957 | 1031 | 101.1 | 11/11 | pass |
| Same branch rebased onto upstream `152389f2` (v26.12.4-botdev.5) | 98.0 / 91.5 | 969 | 1034 | 104.1 | 11/11 | pass |

The Phase 2 prefill improvement is 3.5–4.3× over Phase 1 under the same co-tenant load; decode and 4-way numbers
are still limited by the co-tenant GPU load, so the clean-machine targets remain pending.

**Stage profile and hardware ceiling (2026-12-18, `DSV41_WIDE_PROF=1`, 8192-token chunk, 20 CED encoder layers):**
engram 4%, qkv 10%, attention+wo_a 22%, wo_b 7%, hc 0.5%, MoE 56% (wall 8.5 s; `qmm_mv` is ~47% of total wall).
Isolating `qmm_mv` by returning zeros cuts 10.5k prefill from 14.5 s to 7.65 s (1425 tok/s), so the rest of the
model is already ~1.35× faster than the full path. Measured MLX dense GEMM on this M3 Ultra 80-core GPU:
bf16 21.4 TFLOPS, fp16 23.2 TFLOPS, fp32 21.8 TFLOPS (4096³). With the CED split (20 encoder layers over the
prompt, 20 decoder layers over the 128-row replay) the model needs ~16 GFLOP/token, so the *compute ceiling* is
~1,300–1,400 tok/s prefill; 2,800 tok/s would require >40 TFLOPS, i.e. roughly 2× this GPU's bf16 matrix units.
The 2,800/2,000 targets were set without this measurement and should be revised for M3 Ultra (decode/4-way targets
remain reachable). Enabling the gather attention pipeline on non-NAX with simdgroup-matrix QK / QK-tail / PV64 kernels
(`attn_qk_sg.metal`, `attn_qk_t_sg.metal`, `attn_pv64_sg.metal`, bfloat16 probabilities from `attn_sm`) removed the
inefficient `attnWide` gather of selected compressed rows and raised prefill by 8-17% with the same 11/11 quality
(gather cos vs f32 chain >= 0.99999, grouped layout verified). Tiling experiments on `qmm_mv` (64-token blocks, 64-column tiles with 8 accumulators, 4×8
accumulators at 64 threads) changed nothing or regressed, confirming the kernel is already near matrix-unit
throughput rather than weight-decode/occupancy bound; the generic 32×32 version is kept.
Profile binary size: 66.8 MB generic → 38.0 MB `-Dtarget-m3ultra` (2026-12-18, ReleaseFast). Cold start to
`/v1/models` ready: 28 s (warmup 2.25 s, 245.7 GB resident, same as Phase 1).

### Decode verify experiments (2026-12-18, not adopted)

The DSpark verify round is ~59 ms (verify ~54 ms, draft ~4.8 ms) for ~5.9 committed tokens per round on
`m3-ultra-512`, so 130 tok/s needs the round under ~46 ms. These alternatives were measured and reverted:

- Verify rows 6/5/4/3 at block 5: 6 rows stays best; fewer rows cut the round only ~3 ms while losing ~0.9
  accepted tokens (98/90 -> 87/81 tok/s at 5 rows).
- DSpark block size 8/10/12: draft acceptance decays past position 5 (position 6/7 ~0.60/0.33) and policy
  truncation dropped decode to 84/77/79 tok/s; block 5 stays.
- `MLX_SERVE_DSV41_EXACT=1|solo`: inconclusive: neither the active binary nor activation was verified.
- Routing verify rows through the non-NAX gather attention (`blockTail` -> `attnGather`) gave 93 tok/s and
  verify 58-60 ms vs 54 ms; reverted, so verify keeps `attnDecodeSplit`.
- Verify attention split counts 2/6/8 vs adaptive default (4 at 640 keys): 97-98 tok/s and verify 55.3-56.2 ms vs 54.7 ms; default stays.
- `wq_b` threadgroup counts 80/320/640 vs default 160 (under co-tenant load): no improvement (verify
  62.5-66.3 ms); default stays.
- Eager stage profile of a 40-layer verify (includes sync overhead): ffn ~24-29 ms, attn ~15-17 ms,
  in_proj ~10-13 ms, wq_b ~12-14 ms, index ~4-5 ms. The 20.37 GB spine includes 8.05 GB of MTP and
  0.97 GB of vision/aligner weights, with 8.71 GB in main layers. File size is not bytes read per verify.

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
  (141 skipped, one `dsv41 dec idx_score` failure on the original base). The cross-GPU golden notice is informational.
- [x] GitHub Actions equivalent steps are in `scripts/check-m3-profile.sh`; the `.github/workflows/m3-profile.yml`
  file is not pushed because the fork's push token lacks the `workflow` scope
- [x] upstream PR: closed and fork branch deleted (no PR kept; changes remain in this local branch)

The branch is rebased onto upstream `152389f2` (v26.12.4-botdev.5); `check-m3-profile.sh`, `zig build check`,
the upstream lossless filtered tests (37 pass / 1 skip) and the gather-attention tests (35/35) pass there, with the
benchmark above re-run on that base.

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

### Phase 4: Lossless vs 256GB-v3 (2026-12-18)

M3 Ultra 512 GiB, upstream `ebb2ddd4` plus local changes, same profile binary
`bfcfd34eb64139f35096c6acc6f1055e19300091c25aaedb2f91380aefd6f6e0`.
Lossless revision `24eafd8016104064c8fd9941bf22a9a8b6531186` (99 checksums verified).
Lossless first, then v3; DSpark, PLD 5/3, KV 8, concurrency 4, disk prefix cache off.
Medians of two runs in tok/s; resident GB at ready is decimal and is not peak memory.

| Model | Text | Code | 10K prefill | 42K prefill | Four streams total | Resident GB |
|---|---:|---:|---:|---:|---:|---:|
| Lossless | 93 | 88.5 | 1073.5 | 1158 | 114.9 | 326.3 |
| 256GB-v3 | 98 | 89.5 | 953 | 1030 | 103.4 | 245.7 |

Both passed 11/11 smoke checks and every 10K/42K needle. Swap snapshots stayed at
716.81 MiB. This short, fixed-order trial does not establish quality equivalence
or sustained throughput. Raw results: `zig-out-m3/phase4/lossless/*-bench.json`.

### Phase 4: M3 grouped MXFP4/MXFP8 decode MoE (2026-12-18)

The Lossless pack's decode MoE ran the portable two-launch kernels on M3 Ultra (no NAX); their routed slots decoded
the same expert once per verify row and the down kernel decoded the MXFP8 shared expert once per row. The M3-only path
now groups routed pairs by expert and decodes an expert's weights once for up to four rows sharing it, and decodes the
MXFP8 shared expert once for all rows in the block. Slot accumulation order and rounding are preserved.

- Gated by `device.device().isM3Ultra()` at build/init; `MLX_SERVE_DSV41_MOE_M3=0` falls back to the portable launches.
  NAX GPUs and other targets keep the existing kernels. Source: `src/plugins/deepseek_v41/kernels/dec_moe_fp4_{up,down,m3_header}_m3.metal`,
  host dispatch in `decode/moe_fp4.zig` (`buildWith`), toggle in `src/env.zig`.
- Bit-exact against the portable launches for rows 1..8 and disjoint/random/all-shared routing
  (`dsv41 dec moe_fp4 m3 grouped: rows 1 to 8 match the portable launches bit for bit`).
- A/B on one binary `eab050230c2e33a673f6d2e916ababf12cd33c01a62f98181d6c6577617af351` (DSpark, PLD 5/3,
  KV 8, concurrency 4, disk prefix cache off, 4 runs; raw JSON in `zig-out-m3/lossless-opt/g4-*`):

| Metric (tok/s) | Portable (`M3=0`) | Grouped M3 (`M3=1`) | Change |
|---|---:|---:|---:|
| Text decode median (runs) | 93.0 (93/93/93/93) | 107.0 (107/88/107/107) | +15.1% |
| Code decode median (runs) | 89.0 (89/89/90/89) | 97.5 (57/98/98/97) | +9.6% |
| 10K prefill | 1082.5 | 1079.5 | unchanged |
| 42K prefill | 1160 | 1160 | unchanged |
| Four-stream aggregate | 114.0 | 114.0 | unchanged |

Single-run outliers (88 text, 57 code) occurred under host load; the candidate's three other runs were 107 text and
98/98/97 code. Both arms passed 11/11 smoke checks, matched all 8 fixed-prompt answer hashes, and passed 10K/42K
needles; swap stayed at 716.81 MiB. Resident memory at ready was 326.3 GB for both. Prefill and four-stream
throughput were not improved by this change. `scripts/check-m3-profile.sh` passed after the change (generic 67,762,696
bytes, M3 profile 39,440,232 bytes; M3 contracts 9/9; the pre-existing off-NAX idx_score nonfinite-class diagnostics
remain and are unrelated to this kernel). Production was restored to 256GB-v3 and verified ready.

Also evaluated and rejected: an 8-row chunk path for multi-stream verify blocks wider than 8 rows (rows 12-24 in the
four-stream benchmark). With the chunked lossless launches, the 2-run medians were text 108.0, code 98.5 (single-stream
improvement retained) but four-stream aggregate 110.85 vs 114.6 portable, so the path was reverted; rows > 8 stay on the
existing MLX gather chain. Raw data: `zig-out-m3/lossless-opt/chunk-*`.

### Lossless: parallel expert lookup in the M3 down projection (2026-12-18)

Two SIMD ballots replace the serial scan over up to 64 routed slots. The lowest matching slot still owns the expert;
set bits are consumed in ascending order, four at a time. The slot reduction order is unchanged. The portable and M3
launches matched bit for bit for all 1–8 rows × three routing patterns (including the previously untested 5 and 7).
At six rows the down-only median fell from 236.56 to 215.75 µs for random routes and 199.19 to 189.69 µs for fully shared routes.

Lossless, DSpark + PLD, KV8, disk prefix cache off. ABBA: A `084661e451dc2158`, B `f108660922c0be78`.
Each start used the same ten prompt pairs after one warmup pair. Pooled medians (20 per arm, no outliers removed):
text 107.5 → 110 tok/s (+2.3%), code 98 → 100 (+2.0%). All 40 paired full responses and token counts matched.
First A/B only (two trials per arm): 10K prefill 1086.5 → 1084.5, 42K 1162.5 → 1162, four streams 125.1 → 122.65 tok/s.
No demonstrated prefill or parallel gain. Both passed 11/11 smoke checks and all needles; ready resident 326,329,885,944 bytes.

Full-answer hashes include token count. The historical benchmark retained only the first 80 characters; this run kept
full content. Fixed prompts matched 6/8 after benchmarking, 22/24 on standalone repeats (8/8 on the first pass), and
8/8 with DSpark and PLD off. The two initially differing responses hit the 160-token limit. One prompt varied even on
the same binary. Deterministic speculative output is not established. Raw results: `zig-out-m3/lossless-opt/{vote-*,repeat-*,plain-vote-*,down.log}`.

### Lossless follow-up experiments (2026-12-18, after 110/100 tok/s)

Real-model DSpark group rounds (34 logged rounds) showed 4 states × 20–24 rows verifying in 118–135 ms, draft ≈10 ms,
and 14–20 kept tokens; 2 states × 10 rows ≈89 ms. The existing scaled M3 cost model follows the saturated rows closely;
no policy change produced a demonstrated gain.

Tested and reverted (all in `zig-out-m3/lossless-opt/`):
- Sorted-slot M3 MXFP4 up/down kernels for 18–24 rows grouped expert runs of up to four slots; numerical test passed
  (routed-down relative RMS <0.005), but four-stream fell 115.7 → 108.65 tok/s (verify ~125 → 145 ms). Scalar grouped
  dots lost to MLX's matrix-unit gather path at 24 rows.
- Wide `qmv_fast` batch row limit for LM head: 24-row head 115.7 → 112.25 tok/s; 6-row head 110/100 → 101/92 tok/s.
- `rowQmv` for Lossless `wo_a`/`wo_b` at six verify rows: 110/100 → 94.5/87 tok/s.
- Bypassing the Lossless wide-sort prefill path: 10K unchanged (1082), 42K 1160 → 1153 tok/s.
- MoE sort threshold 9 vs 18: 115.7 → 116.75 tok/s (noise); threshold 0 regressed to 93.65 tok/s, so the sorted path stays.
- `downCols` NC=8 and `up_threads`=128 gave no ubench gain; reverted. Decode MoE remains bandwidth-bound near 65% of
  the measured floor at R=1 (up 116 µs, down 57 µs per layer).

### Experimental Lossless MXFP4 prefill on M3 Ultra (2026-12-18)

`MLX_SERVE_DSV41_PREFILL_M3=1` opts into `kernels/m3_fp4_mma.metal` in the wide Lossless MoE path.
Default off. The kernel reads packed MXFP4 and one E8M0 scale per 32 values, uses BF16 `simdgroup_matrix`
with FP32 accumulators and writes BF16. Gate/up reads the sorted token map; down reads activation rows directly.
The existing clipped SwiGLU, routing weight, inverse permutation and HC reduction are unchanged. Unsupported
layouts use `sortedBank`. No model conversion is needed.

A tile key is `floor(slot / 32) + expert`. A lower bound finds the first matching slot, then the start of that
expert determines the 32-row alignment. Duplicate work at the end of an unaligned run exits before the K loop.
Four SIMD groups share a 32 x 64 activation tile and a 64 x 64 weight tile, each with 8 extra elements of stride.

Lossless server measurements (median tok/s, three prompts each; `zig-out-m3/lossless-opt/`):

| run | 10K | 42K |
| --- | ---: | ---: |
| mma-a1, existing MLX | 1083 | 1160 |
| mma-b1, 32 x 32 fixed boundaries | 958 | 1033 |
| mma-c1, 32 x 32 expert aligned | 978 | 1054 |
| mma-d1, 32 x 64 expert aligned | 985 | 1057 |

Only a1/b1 used the same binary. All runs passed 11/11 short checks and 6/6 long retrievals; ready resident
326,329,885,944 bytes. The first trial logged both projections at 30,720 slots (5120 -> 4608, 2304 -> 5120).
The reserved E8M0 0xff NaN fix followed d1. These timings are exploratory, not evidence of a speedup.


### Phase 4: non-NAX decode attention, batched attention, indexer gather, MoE GroupCost & DraftAhead (2026-12-18)

Implemented the full M3 Ultra (non-NAX) decode specialization stack gated by `isM3Ultra()` with per-feature toggles
(`MLX_SERVE_DSV41_ATTN_M3`, `MLX_SERVE_DSV41_IDX_M3`, `MLX_SERVE_DSV41_DRAFT_AHEAD`, `MLX_DSPARK_GROUP_MOE_MS`):

1. **non-NAX `dec_attn_sg` (`kernels/dec_attn_sg.metal`, `decode/attn.zig`)**:
   - 16 heads/TG (`TG=256`, 8 simdgroups), `KT=32` chunks, Q register-cached across chunks, double-buffered 8-key PV tiles,
     runtime `K` in `meta[4]` (zero per-step Metal PSO JIT recompilation), minimal split counts at `R >= 4`.
   - At `R <= 2` fuses through `dec_wo_a` + `dec_ffn_in`; at `R >= 3` routes through `dec_attn_sg -> attnMerge -> compiled .attn_out`
     (ubench showed non-NAX scalar `dec_ffn_in` regresses +60 us at `R=6`: `192.6` vs `132.9 us`).
   - Microbenchmark (`DSV41_DEC_UBENCH=1`, `K=512, R=6`): `94.2 -> 56.4 us` (1K), `99.8 -> 59.7 us` (32K), `103.7 -> 64.5 us` (128K), **1.61–1.67× faster**.
2. **non-NAX `dec_attn_batched_sg` (`kernels/dec_attn_batched_sg.metal`) + MoE concave `GroupCost` (`spec/dflash/policy.zig`)**:
   - Enables `can_batch_attn` on M3 Ultra (up to 8 states in one dispatch, runtime `k_max` in `slot_meta[32]`), eliminating per-slot
     attention loops and concat overhead. Verified across unequal lengths, ring wrap, and `K=0` (`relRms 1.46e-3..2.13e-3`).
   - Added concave MoE unique-expert saturation term `moe_ms * (1 - (250/256)^R)` to `GroupCost` on M3 Ultra.
3. **non-NAX `dec_idx_score_sg` (`kernels/dec_idx_score_sg.metal`, `decode/idx_score.zig`) + `dec_topk` fusion + short-context bypass**:
   - Restores `indexerFused` (`dec_idx_score_sg` FULL/GATHER -> `dec_topk` fused selection) on M3 Ultra, plus short-context
     bypass when `nb <= index_topk` (skipping indexer GEMM + topk when all visible keys are selected).
   - Microbenchmark (`DSV41_DEC_UBENCH=1`, `R=6`): 4K full `57.1 -> 19.1 us` (**2.99×**), 32K full `212.1 -> 88.9 us` (**2.39×**),
     128K full `768.8 -> 317.2 us` (**2.42×**), 128K candidate-block gather `782.5 -> 54.7 us` (**14.31×**).
   - 20-layer decode ubench (`layers 20..40`, `ctx=4096`): `R=1: 557.7 -> 549.5 us/layer`, `R=6: 1287.7 -> 1244.4 us/layer`; layer equivalence 38/38 passed.
4. **DSpark `DraftAhead` async overlap & hybrid PLD tail extension (`spec/dspark.zig`, `generate/generator.zig`)**:
   - Launches next-round greedy DSpark draft asynchronously via `dsparkDraftLaunch` right after `commitMain` to overlap with host
     commit/streaming, and fills truncated DSpark verify slots with high-confidence (`suffix >= 3`) PLD continuations.

**Verification & same-binary A/B (`--kv-quant off`, `zig-out-m3/lossless-opt/ab_long_summary.json`):**
- `scripts/check-m3-profile.sh`: passed (generic `67.9 MB`, M3 profile `39.5 MB`, lint clean, M3 contracts **15/15** gates 1–4, 0 problems).
- Both Lossless and 256GB-v3 passed **11/11** quality checks and **42K** needle retrieval.

| Model / Arm (same binary, `kv-quant off`) | Text | Code | 4-stream agg | 42K prefill | 42K decode (180 tok) | Quality |
|---|---:|---:|---:|---:|---:|---|
| Lossless (new M3 opts OFF) | 110.0 | 97.5 | 115.05 | 1162.0 | 84.0 | 11/11 |
| Lossless (new M3 opts ON) | 109.5 | **98.5** | **117.0** | 1162.0 | **87.0 (+3.6%)** | 11/11 |
| 256GB-v3 (new M3 opts OFF) | 97.5 | 91.0 | 91.65 | 1015.0 | 76.5 | — |
| 256GB-v3 (new M3 opts ON) | **99.0** | 91.0 | **102.1 (+11.4%)** | **1025.5** | **80.0 (+4.6%)** | **11/11** |
