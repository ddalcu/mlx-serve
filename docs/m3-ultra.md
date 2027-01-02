# M3 Ultra 512 GB profile

Target: Mac with an M3 Ultra (GPU generation 15, 2 dies) and at least 512 GiB unified memory.
The profile is opt-in at runtime (device detection) and at build time (`-Dtarget-m3ultra`); other GPUs keep
their existing paths.

## Device profile and defaults

`src/mlx/device.zig` detects `gen == 15 && dies == 2 && ram_bytes >= 512 GiB` as `m3-ultra-512`
(with the sysctl-only predicate in `src/sdk/ane/offload.zig`). Startup logs
`Device profile: m3-ultra-512 (...)`. Generic builds and machines are unchanged.

On `m3-ultra-512`:

- DeepSeek-V4.1 Engram LRU defaults to **16 GiB** (generic 256 MiB); the maximum is **128 GiB**
  (`MLX_SERVE_DSV41_ENGRAM_LRU_MB`).
- Hot prefix cache defaults to **16 GiB** (`--prefix-cache-mem` overrides it).
- The DeepSeek-V4.1 prefill chunk cap stays at **8192** (the 16384 trial was reverted; 8192 was faster and
  avoided wide-reserve misses).
- `keep_awake` enables the single-row long-step rule as on M5 Ultra.
- DSpark `GroupCost` is seeded from the measured plain step and starts from the M3 coefficients
  `base=14.96 ms`, `per_state=3.50 ms`, `per_row=1.20 ms`, and the concave MoE term
  `115.0 ms * (1 - (250/256)^rows)`. Overrides:
  `MLX_DSPARK_GROUP_BASE_MS`, `MLX_DSPARK_GROUP_PER_STATE_MS`, `MLX_DSPARK_PER_ROW`,
  `MLX_DSPARK_GROUP_MOE_MS`.

## Build profile

```sh
zig build -Doptimize=ReleaseFast -Dtarget-m3ultra --prefix zig-out-m3
```

`-Dtarget-m3ultra` requires `-Dunits` (the macOS default). It restores the server facade to the
`deepseek_v4` and `deepseek_v41` plugins, omits the embedded llama.cpp library and ANE bridge, and records
`Build profile: m3-ultra` in the startup log. The generic build remains the default.

Helpers:

- `scripts/check-m3-profile.sh` builds both binaries, checks the size reduction, runs lint and targeted tests.
- `scripts/mlx-serve-m3-ultra start|stop|status|fg|watch` runs the profile binary under a watchdog.
  Environment overrides: `MLX_REPO`, `MLX_BIN`, `MLX_MODEL`, `MLX_MODEL_DIR`, `MLX_LOG`, `MLX_PIDFILE`,
  `MLX_KV_QUANT`, `MLX_MAX_CONCURRENT`, `MLX_EXTRA_ARGS`. `MLX_SERVE_DSV41_CPU_SHARED` defaults to `1`
  in this launcher.

## M3 DeepSeek-V4.1 paths

- **Non-NAX gather attention**: `attn_qk_sg.metal`, `attn_qk_t_sg.metal`, `attn_pv64_sg.metal` give the
  NAX gather-attention shape simdgroup-matrix QK/QK-tail/PV64 kernels on non-NAX GPUs (enabled for M3 Ultra).
- **Grouped decode MoE**: `dec_moe_fp4_up_m3.metal` / `dec_moe_fp4_down_m3.metal` (with
  `dec_moe_fp4_m3_header.metal`) group routed experts by expert for rows 1..8. Controlled by
  `MLX_SERVE_DSV41_MOE_M3` (default on; M3 only).
- **Non-NAX indexer**: `dec_idx_score_sg.metal` supplies simdgroup-matrix decode indexer kernels, and the
  indexer has a short-context bypass when every key fits behind the index top-k. Controlled by
  `MLX_SERVE_DSV41_IDX_M3` (default on; M3 only).
- **Lossless wide prefill** (ported from `botdevhq/mlx-serve`, MIT; see `NOTICE`):
  `lossless_dispatch.zig` and `lossless_mlx_serve.metal` provide `topkFast`, the fused routed-combine +
  shared-add + HC-expand kernel (`wideReduce1Hc`), and the sorted wide MXFP4 MoE path
  (`moeWideRouted` / `moeWideNativeHc`). It applies to BF16-activation Lossless geometry
  (`hidden_size >= 2048`, 64 heads, head_dim 512, >= 64 experts, non-streamed, non-TP, in-memory
  MXFP4 routed experts). The indexer top-k uses `topkFast` for wide rows.
- **CPU/Accelerate shared expert**: when `MLX_SERVE_DSV41_CPU_SHARED=1`, wide rows run the routed MXFP4
  MoE on the GPU while the dense shared expert (`shared_gu` + `shared[2]`, MXFP8) is computed in f32 via
  `cblas_sgemm` on the CPU, then the fused tail joins both. `MLX_SERVE_DSV41_CPU_SHARED_MIN_ROWS` sets the
  minimum row count (default 1024; maximum 8192). This is bit-exact arithmetic but a separate execution
  order; leave the variable unset to keep the GPU-only path.

Not included: the experimental M3 MXFP4 prefill MMA kernel, BG4v3/SWAR formats, and NAX-only lossless
helpers (the parent tree already has its own NAX paths).

## Benchmarks and quality

- `scripts/bench-m3-ultra.py --base http://127.0.0.1:8080/v1 --model <model-id> [--runs N] [--needle]`
  measures decode (text/code), ~10K/~42K prefill, 4-way parallel throughput and optional ~129K needle.
- `scripts/quality-m3-ultra.py --base http://127.0.0.1:8080/v1 --model <model-id>` runs the 11-check
  deterministic smoke suite.
- `scripts/calibrate-dspark-cost.py <server.log>` fits GroupCost coefficients from
  `MLX_DSPARK_LOG_COST=1` log lines.

Default model IDs in the scripts point at `ddalcu/DeepSeek-V4.1-Flash-1214-MLX-Serve-Lossless`; pass
`--model` / `MLX_MODEL` for another Lossless model.

## Validation notes

On the M3 Ultra 512 GB machine with the profile build and CPU shared enabled:

- `zig build check`: passed.
- quality smoke suite: 11/11.
- 33,784-token prompt with a planted passphrase: correct answer, prefill 1258.6 tok/s.

These are smoke checks; run the benchmark scripts on an idle machine for tuned comparisons.

## Attribution

The Lossless dispatch/kernels and the M3 profile direction derive from the `botdevhq/mlx-serve` fork
(MIT). See `NOTICE`.
