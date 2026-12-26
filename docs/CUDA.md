# CUDA

mlx-serve on NVIDIA GPUs: MLX's CUDA backend on Linux (x86_64 and aarch64) and Windows. This page holds the CUDA rules and the traps behind them. AGENTS.md points here.

## Building

- **Linux**: `./scripts/build-linux.sh` from a fresh checkout. It checks prerequisites, submodules and Zig, and detects the GPU arch (`CUDA_ARCH="75;86;120"` for RTX 20-50; aarch64 too: GH200, Thor, DGX Spark). Then it runs `build-mlx-linux.sh` (applies `patches/mlx-cuda-*.patch`), `fetch-llama.sh` and `zig build -Doptimize=ReleaseFast`.
- **Windows**: `powershell -File scripts\build-windows.ps1`. MLX + mlx-c are built by MSVC with CUDA 13.0 + cuDNN (`build-mlx-windows.ps1`), llama.cpp comes from its release, then `zig build -Dtarget=x86_64-windows-gnu` (also cross from Linux with `lib/mlx-win` staged). Users install CUDA 13 + cuDNN 9 (`CUDA_PATH`, `CUDNN_PATH`); no CUDA DLL ships. No LAN there.
- **Parallel builds** use `-Dunits=true -Dstrip=true` to compile the host, engine, and plugin groups as separate objects without debug info on Linux and Windows. Both build scripts accept those flags through `ZIG_BUILD_ARGS`. Use `ZIG_OPTIMIZE` to override the ReleaseFast default. Windows PRs use four plugin groups. Pushes to `main` and manual runs build a single ReleaseFast unit and package the release archive.
- **MLX's kernel JIT needs the toolkit headers** through `CUDA_HOME`. `mlx.exportCudaHome` fills in `/opt/cuda` for the server; tests need it exported by hand.
- **`build-linux.sh` snaps clean submodules back to their pins** (`check-submodules.sh --fix`): a submodule checked out at another commit on purpose comes back at the pin.
- **The MLX stage is keyed on its inputs**: `lib/mlx/.version` hashes the patches and the build script, so a changed patch rebuilds MLX (about 5 minutes on 16 cores with the cmake directory kept in `.work-mlx-linux`).

## Kernels

- **Custom MSL kernels run on Metal only** (`mlx.metalKernelsAvailable`; `mlx.streamIsGpu` is false on CUDA, so every Metal helper declines). mlx-omarchy's Vulkan backend translates a subset of MSL and refuses the rest at EVAL, which fails the request. Vulkan and CUDA run MLX ops.
- **A CUDA kernel of our own goes through `mlx_fast_cuda_kernel`**, not an MLX patch (`sdk/blocks/qmm/qmv_cuda.zig`, the GDN recurrence in `engines/mlx/transformer.zig`):
  - The source is the kernel BODY. MLX writes the signature from the input and output names: typed pointers (`__nv_bfloat16*`, `uint32_t*`); helpers go in the header.
  - `<input>_shape` / `_strides` / `_ndim` are passed only when the body names them, so shapes cost nothing. Read them instead of compiling one variant per shape.
  - Template arguments become `constexpr` / `using` lines at the top of the body; each distinct set is one NVRTC compile.
  - The grid is in THREADS (`set_grid(32, SK, tiles)` with `set_thread_group(32, SK, 1)` gives `blockIdx.z = tile`).
  - Inline PTX (`mma.sync`) compiles. Gate tensor-core code on the device, not the build.
  - A new file's tests run only once `src/tests.zig` imports it.
- **GeGLU and GELU round differently in bf16.** Tabulate MLX's compiled GeGLU closure with an identity multiplier (`up = 1`), as in `plugins/embedding_gemma2/encoder_cuda.zig`.
- **Decode mat-vecs run `row_dot`** (`patches/mlx-cuda-row-dot-matvec.patch`): bf16 gemv, mxfp8/mxfp4/nvfp4 `quantized_matmul` and the fp expert gather read 16 bytes per load, split short-N rows over up to 256 threads, and share each weight load across up to 8 rows of x. On GB10 the fp modes take it through 8 rows (affine stays at the rows kernel's 6, `MLX_CUDA_QMV_MAX_ROWS` decides when set): with 8 batched slots the tiled `qmm_sm80` was 9% slower per token, and a row's bits are then the same alone or batched. A gather with fewer than 8 rows per expert takes it: rows on different experts share no weights, so `qmm_sm80`'s tile bought nothing at top-10 decode.
- **A sorted fp expert gather runs CTAs per (N tile, expert)** (`patches/mlx-cuda-sorted-gather-experts.patch`): a 64-row tile over sorted rows spanned 2-3 experts at Flash Next's ~40 rows each, one serial K-loop per expert run. A popular expert's M tiles split over up to 8 CTAs, the grid kept near 16k CTAs (more empty CTAs made the down GEMM slower).
- **qwen4 decode glue runs as `cuda_kernel`s**: the hyper-connection read (`sdk/blocks/hc/hc_cuda.zig`, `hc_decode2`'s two launches: norm + down, up + mix, with the deferred write folded in) and the fp-bank MoE (`sdk/blocks/moe/moe_cuda.zig`: gate+up+SwiGLU, then down with the routing-weighted sum). The MoE kernels include `row_dot`'s arithmetic (`device/row_dot_ops.cuh`, a JIT header the `row_dot` patch installs) and use MLX's own functors, so a decode row is bit-identical to the composed chain; the hc read sums in its own order, no further from an f32 truth than the chain. A multi-row read (MTP verify) loops its rows inside each block, so the hyper-connection weights load once per read, not once per row.
- **Prefill experts over fp banks run `sdk/blocks/moe/moe_prefill_cuda.zig`**: gate+up+SwiGLU in one launch (x rows read through the routing map), the down GEMM, and the weighted top-k sum. Outputs are bit-identical to the chain: the same `mma.m16n8k16` in `qmm_sm80`'s K order on exact bf16 weights, MLX's functors, MLX's sequential bf16 sum.
- **Below 4 rows per expert a sorted fp gather runs `row_dot_sorted_kernel`** (`patches/mlx-cuda-sorted-gather-matvec.patch`): a block takes 8 sorted rows and loads a weight row once per run on the same expert, with `row_dot`'s per-row arithmetic at the same threads per row, so the bits are the per-row mat-vec's.
- **On an integrated GPU prefill runs without CUDA graphs** (`mlx.setCudaGraphs`, `patches/mlx-cuda-graphs-switch.patch`); decode, and the decode ticks interleaved into a prefill, keep them. An MTP round runs without them on every GPU (`nextMtp`): its verify forward is a new graph each round. FLUX.2's text encoder, steps and VAE decode drop them on an integrated GPU too (`ops.evalWide`).
- **FLUX.2 runs its DiT blocks in bf16 with fused glue** (`plugins/flux2/flux.zig`): each f32 LayerNorm is rounded to bf16, because MLX's tensor-core `quantized_matmul` and fused SDPA take no f32. The q/k/v heads and the single block's attention + SwiGLU row (`sdk/blocks/dit/dit_kernels.zig`) are one kernel each, and the VAE's GroupNorm + SiLU, idol's encoder included, is two passes (`sdk/blocks/norms/group_norm.zig`).
- **A dense router and a quantized weight take 2..8 rows of a verify forward through one weight read** (`patches/mlx-cuda-row-dot-rows.patch`): bf16 `gemv_rows`, and `qmv_rows` through 8 rows on sm_120, where `qmm_sm80`'s tile read the weights again per tile.
- **On Linux the qwen4 n-gram PLE gather runs on the GPU from a pinned copy of the table** (`plugins/qwen4_exp/ple_gpu.zig` `loadCuda`, `kernels/ple_gather.cu`): the IQ4_NL table is read once into page-locked host memory (10.7 GB for Qwen4-35B-A3B, NOT reclaimable: `MemAvailable` falls by that much) and the kernel hashes and reads rows over PCIe, so a forward needs no host read of its token. Auto takes the Metal arm's room test (weights + table + 16 GB + a 256k-token context fit in RAM, `chooseCudaArm`): native Linux bills weights and prompts against host RAM too (`memoryPool`), so the pinned copy is room every gate loses. `--ple-gpu` forces it, `--no-ple-gpu` keeps the host gather.
- **The GDN short conv runs `depthwiseConvCuda` at prefill widths**: MLX's grouped conv1d is cuDNN's direct kernel there, ~7 ms per 2048-row chunk. Its own summation order, no further from an f64 truth than cuDNN's.
- **The GDN recurrence (`gdnRecurCuda`) gives a warp 16 Dv rows of one head at prefill lengths**: the rows share each step's k/q/g/beta loads, issued a step ahead; a row's arithmetic is the one-row kernel's, so the outputs are bit-identical to one row per warp (4.6 to 2.7 ms per 2048-token call on Flash Next). Against the op chain it sums in its own order: over 8 seeds its error to an f64 truth is 0.96x the chain's in `y` and 0.88x in the state.
- **The qwen4 hyper-connection read runs `sdk/blocks/hc/hc_prefill_cuda.zig` at prefill widths**: the deferred stream write, each stream's RMS norm and weight in one launch, the sigmoid-gated mean in another, in place of the compiled closures, `rms_norm_small` and `col_reduce_small`. Bit-identical to the compiled chain.
- **One QSA decode token, and each row of a solo verify block, attends through `plugins/qwen4_exp/qsa_decode_cuda.zig`** (the CUDA twin of `plugins/qwen4_exp/qsa_decode.zig`): the indexer's picks and the tail go straight to a split pass and a merge pass in f32, replacing the index arithmetic, gathers and the masked SDPA's matmul fallback (~11 ms a token at 5k context). Not MLX's summation order: 2.6x less RMS error than the gathered SDPA against an f64 truth. Verify rows (2..16) ride a third grid axis, each with its own picks and causal tail; before, they took the dense mask arm over the whole cache, and MTP at 32k context decoded slower than plain decode (20.5 vs 21.4 tok/s, now 34.3).
- **MTP drafts shortlist on the coarse head on CUDA too**: `draftTop32`'s Metal kernels decline there, and every draft read the full bf16 `lm_head` (1.27 GB on Flash Next); `draftTop32Partition` takes the same 32 ids through MLX's argpartition (proposal side only, so outputs never depend on its tie order).
- **QSA's mask arm hands MLX's SDPA an additive mask on CUDA** (`qsaMaskArm`): MLX broadcasts a bool mask over the heads, then fills two `[B, H, S, kv]` arrays to select 0 / -inf into a third (~7 ms per layer against a 5 ms attention at 7k tokens); the same values over one head reach cuDNN as a view.
- **The compute capability is `mlx.cudaComputeCapability(.major / .minor)`** (MLX's `device_info`): sm_120 is `12.0`, GB10 is `12.1`.

## Per-device defaults

- **A fast path is on by default only where it was MEASURED**; one whose verdict differs per device keeps an env switch to measure the next device.
  - Mac-tuned paths are re-measured on CUDA: `prefillDqGemm` ran 13% slower there and stacked ~5 GB into the prefill peak (default off on CUDA), and a prefill chunk past 2048 bought no speed for GBs of peak (`autoPrefillChunkCap`).
  - A path tuned on one CUDA device loses on another: GB10 (128 GB unified memory) and a discrete RTX 5060 Ti flip on the same kernel.
- **Dense BF16 MoE prefill on Blackwell (sm_120 and GB10 sm_121)** uses MLX's grouped GEMM for sorted rows and packed banks at ten or more assignments per expert on average. Its reduction order can change generated text. `MLX_ENABLE_TF32=0` keeps the original gather because MLX also disables its BF16 tensor-core tile.
- **Quantized matmul at 2..8 rows** (speculative verify, batched decode):
  - sm_120 runs `sdk/blocks/qmm/qmv_cuda.zig` (`MLX_SERVE_CUDA_QMV_TC=0|1`).
  - GB10 runs 2..6 rows through `patches/mlx-cuda-qmv-rows.patch` (`MLX_CUDA_QMV_MAX_ROWS`).
  - Other devices stay on MLX's `qmm_sm80`.
  - `qmv_cuda` declines unless the weight is 4- or 8-bit affine, group 32/64/128, bf16/f16, and `k % 128 == 0`.
- **Music DiT linears (ACE-Step, the YuE2 NAR, HeartMuLa's codec) run MXFP8 on sm_100 and later** (LOSSY, on by default, `--no-w8a8` off): `sdk/blocks/linear/mxfp8_cuda.zig` requantizes them at load, replacing the packed weights, and runs MLX's cuBLASLt `qqmm`.
- **The block linears of FLUX.2, Krea, Qwen-Image, MOSS-Image and MiniMax-H3-Image run MXFP8 there too** (same switch), on sm_120 and sm_121 through a GEMM of our own (`sdk/blocks/linear/gemm_mxfp8_cuda.zig`): the norm hands it FP8 rows, and it writes the heads, the gated activation's rows or the residual sum itself, so no bf16 copy of a stream is made. The FP8 copy is about twice a 4-bit pack's bytes, so `config.fp8` keeps the pack where the copy leaves less than a quarter of the GPU's memory.

## Memory

- **Where CUDA has no concurrent managed access (Windows, WSL), a CPU-stream buffer is pinned HOST memory that the GPU reads over PCIe** (decode ran 4.6x slower). Every weight loader takes `mlx.weightLoadStream()`, and `status.get{Available,Total}MemBytes` report VRAM there.
- **On an integrated GPU (DGX Spark) CUDA managed memory reads at about two thirds of the GPU pool's bandwidth** (162 against 236 GB/s on GB10; `cudaMemAdvise` and prefetch do not help): weights load on the GPU stream there (`mlx.weightsInGpuPool`), and an array built from host bytes moves with `mlx.toGpuPool`. A host read of a weight (`mlx_array_data_*`) migrates it back to managed memory, and so does a CPU-stream op that reads a GPU load (MLX's cross-stream fence): load-time passes run on `mlx.weightLoadStream()`.
- **One process loads ONE CUDA runtime**: a second cuBLAS copy left llama.cpp silently on its CPU backend. Story: `docs/gotchas/engine-mlx.md`.
- **`MLX_SERVE_GGUF_INT8_ACT=1` is the LOSSY opt-in that matches llama.cpp's decode numerics**:
  activations to q8_1 (`quant_q8_1.cu`, byte-for-byte their `quantize_q8_1` — d = amax/127, ds =
  (d, d * sum of the QUANTIZED values)) and the dot through `__dp4a`, as their `vec_dot_*_q8_1` do.
  Default OFF because it changes generated text. IQ2/IQ3 expert banks have dp4a gathers behind the same
  lever (`gather_dp4a.cu`, `dp4a_iq.cuh`). Measured on sm_120: q6_k 209 -> 296 GB/s at one row,
  and the 2-8 row width (spec verify) q4_k 7 -> 135, q6_k 18 -> 125; q8_0 unchanged, being already at
  the memory ceiling. Agreement against the exact kernels is cos 0.99999, relative rms 0.45%
  (`int8-activation kernels agree with the exact ones`) — that test is also the only correctness
  check these kernels get, since they cannot meet the exact path's bit bar.
- **A MoE GGUF's decode gather is the matvec body with two different macros** (`GG_W` offset by the
  pair's expert, `GG_X` by its row), exactly as Metal's `.gather` is, so a new decoder lands once for
  both kinds and both backends. Without it every MoE GGUF CRASHED at load on CUDA — not in a forward,
  in `weights.warmKernels`, which warms each (type, shape) through `gatherLinear` before the first
  request. The gather must run the PER-TYPE body, not the generic one: it took LFM2-8B-A1B from 77.7
  to 165.5 tok/s (+113%).
- **No dp4a GEMM can beat cuBLAS's bf16 here — measure the ceiling before building one.** Probes in
  the prefill ubench: dp4a issues **21.6 T MAC/s** on sm_120 (about its FP32 rate, not 4x it) while
  the materialize + bf16 GEMM it would replace already achieves 23.7 on the same work. int8 mma
  issues **258.5**, so tensor cores are the only int8 prefill lever, and a dp4a GEMM is a dead end
  however well blocked. A 128x64 dp4a GEMM with an 8x4 register tile was written, reached 45% of
  that ceiling, and was deleted once the mma one dominated it at every width.
- **Stage BOTH mma operands in shared memory — that is the kernel, not an optimization.** Read from
  global, a warp's fragment load scatters over the 8 rows its lane mapping asks for, so one load
  becomes 8 transactions and the kernel runs at the dp4a kernel's speed with 12x the arithmetic
  available. The fp16 SCALES are worst: every lane group wants the same 8 rows' 2 bytes, 16 times per
  k-step, ~5.4 GB per GEMM against a 23 MB weight. Staged, both global reads are contiguous runs.
- **The weight type belongs in the GEMM's STAGING loop, as macros, one body for all of them.** The
  int8 mma GEMM stages both operands anyway, so unpacking there is free — which is exactly what
  llama.cpp's `load_tiles_*` are. A prelude defines `GG_BWORD` (a group's 4-weight int) and
  `GG_BSCALE` (its scale and offset); q8_0/q4_k/q5_k/iq4_nl/iq4_xs are served, all correct first try.
  A kernel body is concatenated INSIDE the kernel function, so a prelude can only `#define` — no
  function definitions; `headerFor(ty)` is the file-scope part, which is where a codebook comes from.
- **A k-quant's offset term needs the activation SUM, and q8_1 already carries it.** A weight is
  `sc*q - mn`, so the dot is `sc*dx*<mma> - mn*sum(x)`, and `sum(x)` over the group is the q8_1
  block's `s` field (`d * sum of the quantized values`) — that is what that field is for, and what
  llama.cpp's D4/DS4 layout distinction selects. `GG_HAS_MIN 0` compiles the term out for q8_0.
- **q6_k cannot use `m16n8k32`**: its scales are per 16 weights, so one mma of K=32 spans two scale
  groups. It needs a 16-wide dot, as llama.cpp's own `vec_dot_q6_K_q8_1_mma` has; it is unserved.
- **A bigger GEMM tile is not free.** 128x128 halves the bytes a GEMM moves in total and measured
  WORSE at every width than 64x64: it drops to 1-2 blocks per SM and the staging barrier then has
  nothing to overlap with. Past ~128 rows the kernel is memory-bound and loses; closing that needs
  double buffering, not a bigger tile. `MMQ_MAX_ROWS` is where it stops winning, measured.
- **One large ubench shape overstates a GEMM.** The int8 mma GEMM wins 2-4x at 16-128 rows on a
  2048x10752 gate and only 1.1-1.4x on the 1024x3072 layer a 1B model actually dispatches, where the
  extra q8_1 quantize pass eats it. Keep a small shape in the ubench and judge end-to-end too.
- **The gather needs a CUDA-tuned shape, not Metal's `GATHER_RPT`/`GATHER_SIMDGROUPS`.** 16 rows per
  warp over 4 warps (`cuda.gatherShape`, swept: best at every pair count >= 2) against Metal's 4 over
  8 took one token through 4 of 32 experts from 62 to 157 GB/s, and LFM2-8B-A1B from 165.5 to 212.0
  tok/s. Count the `n_out` instances in the block-count floor — they supply the blocks it guards.
  What is left is occupancy: 4 pairs is ~112 blocks, and 8 pairs reaches 258 GB/s on the same kernel.
- **A Metal-only kernel must DECLINE on CUDA, not be reached.** `gatherSwiGLU` returned a Metal
  kernel unconditionally and `gatherLinear`'s tile arm had no backend test, so both would abort a
  load with `[metal_kernel] No Metal back-end`. A decline falls back to a path both backends serve.
- **The lossy lever is checked BEFORE the exact kernels (`cuda.pick`), and that order is the
  contract.** An exact kernel checked first makes the lever DEAD for its type: iq4_nl and iq4_xs each
  had a dp4a kernel nothing ever dispatched to, worth 8x at 8 rows and +21% end-to-end decode on an
  IQ4_NL pack (92.7 -> 116.8 tok/s). q8_0 is the one exception the lever declines, being at the
  memory ceiling already. Guarded by its own test, since every arm returns the same answer.
- **The exact k-quant matvecs are ONE row by design.** The multi-row transformation that paid for
  q8_0/iq4_nl/iq4_xs was tried on q4_k/q5_k/q6_k and REFUSED: at 8 rows q4_k stayed at 7 GB/s, q5_k
  at 8, q6_k FELL 18 -> 9. They are load-issue bound, not weight-bandwidth bound — the dot re-reads x
  as 2-byte scalar loads, so M rows cost M times the loads to save one weight read. Past one row they
  belong on the dp4a arm; an exact version needs vectorized x loads first.
- **The tiled int8 GEMM (`mmq_q8.cu`) serves 9-32 rows, NOT prefill.** MEASURED on sm_120: 16 rows
  54 -> 116 and 32 rows 62 -> 95 GB/s against materialize + MLX's GEMM, but 48 rows 62 -> 47 and
  2048 rows 10 -> 2, because a block re-reads its weight tile per m-tile. Hence `MMQ_MAX_ROWS = 32`.
  Prefill parity needs llama.cpp's real mmq (mma tensor cores, double-buffered tiles), not this.
- **A GGUF type's decode kernel is per type on CUDA, and the k-quants are ALU-bound.** q8_0 (a scale
  multiply) reaches ~95% of the memory ceiling with 16-byte loads, activations staged per unit and
  `matvecShape` rows per warp; q4_k/q5_k/q6_k/iq4_xs/iq4_nl reach only ~50% with the same shape, and
  dropping q4_k's register staging changed nothing (226 vs 243 GB/s). The cost is unpacking, not
  loads, so the lever is llama.cpp's mmvq (q8_1 activations, four int8 MACs per `__dp4a`), not more
  tuning. Plan: `~/plans/gguf-cuda-kernel-plan.md`.
- **Qwen4-35B-A3B IQ2_S on the 5060 Ti decodes at ~68 tok/s (was ~37-50).** Two fixes, found by an nsys node trace
  (the IQ2/IQ3 gathers were 18% of a token, the K-quant matvecs with small K the rest): (1) a K-quant body with
  `K/unit < 32` leaves lanes idle (K=256 q6_k ran 2 of 32), so `gg_row_groups` splits the warp into lane groups that own
  different rows; (2) the IQ codebook stages in shared memory (`stagedGrid` in `cuda.zig`) instead of `__constant__`.
  Both are bit-compatible with the old arms. The int8 mma prefill is capped at 128 tokens by design, so a 20k prompt
  still prefills through materialize + GEMM (~780 tok/s).
  Decode there is CPU-bound on op count (~3.5 us of host time per launch), so launches per token matter more than kernel
  GB/s. Unsloth mixes Q8_0/Q6_K/Q4_K across Qwen4's hyper-connection halves and the fused read needs one width, so
  `Arch.hcAffine8` loads every HC projection as 8-bit affine (2,889 -> 2,170 launches/token, IQ2_S 68 -> 75 tok/s).
  The GDN prework (conv+SiLU, q/k norm, g/beta) and norm-gate are one launch each on CUDA too (`kernels/gdn/gdn_prework.cu`,
  `gdn_normgate.cu`; within one rounding step of MLX's op chain, not bit-identical): 2,170 -> 1,776 launches, IQ2_S ~79, IQ2_XXS ~82 tok/s.
  PLE's CPU gather does not show in a `perf` profile of decode, so it is not worth a CUDA kernel.
  The MoE decode tail is three more fusions: the softmax router + shared-gate dot (`kernels/moe/router_softmax.cu`), gate+up+SwiGLU
  over the generic IQ gathers (`cuda/gather_swiglu.cu`, `gatherShape` floor 256 blocks: 64 was SLOWER than two gathers),
  and the score-weighted K-sum + gated shared add (`sdk/blocks/moe/expert_sum.zig`, each add rounds to bf16 like MLX's reduce).
  1,776 -> 1,091 launches/token, IQ2_S ~84, IQ2_XXS ~88 tok/s. The router matches the chain within one bf16 step, not bit for bit.
  Sorted MoE prefill reads the compressed bank in place (`cuda/gather_mma.cu`: decode a [64, 64] weight tile into shared memory, bf16
  `mma.sync`, fp32 accumulate, 16/32/64 token rows per tile by pairs per expert). The old arm dequantized a whole bank to bf16 per layer and chunk, which pushed a 12.9 GB model on a 16 GB card into
  managed-memory paging (12 GB each way and 540k GPU page faults per 4k prompt; the dequant ran at 9 GB/s). Cold 4k prefill: ~550 -> ~1,900 tok/s.
- **Prefill on the MLX GGUF path is the GEMM, not the materialize**: at one 2048-token chunk the
  dequantize is 0.19-0.41 ms, the transpose 0.00-0.02 (MLX keeps it lazy) and MLX's bf16 matmul
  1.90-1.95 ms at 47.5 TFLOP/s. Avoiding the materialize at all (a `matmat` port) is worth ~+10%;
  the 2x is an int8 tensor-core GEMM (mmq). nvrtc inside `mlx_fast_cuda_kernel` compiles both
  `__dp4a` and `mma.m16n8k32.s8`, so MMQ's tile loaders can be vendored over our raw blocks.
- **`dequant` stages a block in shared memory before writing.** A thread owns a whole unit, so
  writing straight out puts the warp's stores UNIT*sizeof(T) apart: 23.4 MB of q8_0 cost 1.01 ms
  that way (~66 GB/s of traffic) against 0.20-0.25 ms streamed out with consecutive lanes on
  consecutive addresses. It feeds every prefill through `dequantMatmul`, so it is not a side path.
- **`--mlx-gguf` serves a DENSE GGUF on CUDA; the MoE and fused arms are Metal-only still.** Every raw-block decoder is ported (`sdk/quant/gguf/cuda.zig`, all 20 ggml types, gated by the fixture oracle), so `dequant` works and `kernels.linear` takes `dequantMatmul` (materialize + MLX GEMM) at every width. A file holding a type with no decoder here is declined BY NAME (`meta.unsupportedReason` takes the backend's predicate), never served wrong. `matvec`/`matmat`/`gatherLinear` and a plugin's own fused kernels (`dsv41_moe_gu_gguf`) have no CUDA arm, so a MoE GGUF still goes to llama.cpp.
- **The CUDA decoders are the Metal ones**: `cuda/common_header.cu` shims MSL's address spaces, component-wise vector arithmetic, `as_type`, `select` and `popcount`, so `metal/blocks/*.h` and `metal/tables/*.h` compile for both backends from one source. A new type or codebook lands once; only the shim, the kernel bodies and the dispatch are per-backend.
- **Correct is not fast yet**: on gemma-4-E4B Q4_K_M the MLX path matched llama.cpp's output byte for byte at 21.5 against 97.3 tok/s decode and 204 against 5420 tok/s prefill, in half the VRAM (3.65 vs 7.19 GB) since the weights stay quantized. Port `matmat` before quoting the MLX path for prompt-heavy work.
- **A kernel microbench must rotate its weights past L2.** The 5060 Ti's L2 held a 28 MB matrix and read it at 760 GB/s on a 448 GB/s card. Rotate copies that total more than ~5x L2.
- **The forward ladder is the in-situ meter**: `MLX_SERVE_DIAG=decode-fwd-ubench-s=<rows>,decode-fwd-ubench-kv=2048 tests/fwd_ubench.sh <model> 30`. `MLX_CUDA_QMV_MAX_ROWS=1` plus `MLX_SERVE_CUDA_QMV_TC=0` is MLX's stock path.
- **A `gguf-q8-ubench` row under ~50 us times the host, not the kernel** (a `matvec` call costs ~35 us of host work): run the test binary under `nsys profile --cuda-graph-trace=node` and read `cuda_gpu_kern_sum`.
- **Judge a decode fusion by the UNION of kernel time in a token, not the sum**: kernels on parallel streams overlap, so fusing launches that already ran concurrently (the row-joined projections) shrinks the sum and leaves the token as long as it was.
- **Tok/s comes from llmprobe** (`tests/bench.sh --url`, `/bench`), with each arm proven by its own log: `[spec-stats] mode=` and `[qmv-cuda] tensor-core rows kernel engaged`.

## Tests

- **A Metal-kernel test skips on CUDA** (`!mlx.metalKernelsAvailable()` in its guard). Judge a change by its failure LIST against main's on the same box, never by the count.

## Gotchas

### A rows kernel on CUDA cores grew with every row (PR #791)

Defect: MLX's tiled `qmm_sm80` made a 2..8-row verify cost ~1.45 decode steps on an RTX 5060 Ti. A CUDA-core rows kernel (one weight read, one FMA per weight per row) won on GB10, but on the 5060 it cost ~10 ms more per row (91 ms at 8 rows against 24).
Cause: the arithmetic, not memory traffic. Staging x in shared memory did not help; both shapes grew linearly with the rows.
Fix: `sdk/blocks/qmm/qmv_cuda.zig` puts 16 weight rows x 8 x rows into one `mma.m16n8k16`, so 8 rows cost about one decode step. A lane owns 32 consecutive k of each 128-k block, so its packed words and its x slice load as 16-byte vectors. A and B take the same k permutation, which leaves the dot product unchanged. 16 warps split K over each 16-row tile.
Guard: `qmv_cuda: no worse than stock quantized_matmul against f32 truth` (rows 2..8, bf16 + f16, groups 32/64/128).

### Flash Next's 8192-row prefill failed in MLX's expert gather on a DGX Spark

Defect: NVIDIA's Flash Next FP4 pack chose an 8192-row chunk on a GB10 and every prompt past it failed with `cuGraphAddKernelNode ... invalid argument`.
Cause: MLX's `GatherQMM` runs `qmm_sm80` with one block per (token, expert) pair on grid z, capped at 65,535; 8192 rows x top-10 is 81,920. The 2048-row CUDA cap (`autoPrefillChunkCap`) bound only the load-time pin, and Flash Next picks its width per request and widens per chunk.
Fix: upstream #4554 (`gather_qmm_rhs_sm80`) runs sorted fp4/fp8 gathers one group per expert, ~10x faster at a 2048-row chunk; `generate.machine_prefill_chunk_cap` bounds every auto width in `effectivePrefillChunk`. Affine banks and expert widths not a multiple of 128 keep the old gather and its limit.
Guard: `gatherExpertMm: a sorted nvfp4 gather past 65,535 rows…`, `effectivePrefillChunk: the machine cap bounds every auto width…`, `chooseRequestPrefillChunk: the machine's chunk cap bounds…`.

### `bf16 + bf16` in a JIT kernel is not MLX's add

Defect: the fused MoE down launch summed the ten weighted experts as `sum = sum + w` in `__nv_bfloat16`, like MLX's col reduce, and half the outputs came out one bf16 ulp off the composed chain.
Cause: under NVRTC that `+` did not resolve to the correctly rounded bf16 add the precompiled reduce uses.
Fix: write the rounding out, `T(float(sum) + float(w))`; MLX's `Multiply`/`Sigmoid` functors (from `device/*.cuh`) are fine.
The converse bit the hyper-connection read: an `mlx_compile`d closure is itself NVRTC code, so its bf16 `Add` is that same `+`. The fused write rounded in float, matched the op-by-op chain in its test, and moved the logits in the server; it now calls `Add{}` like the closure, and the test compares against the closure.
Guard: `moe_cuda: decode rows are bit-identical to the composed gather chain`, `hc prefill on CUDA: ... bit-identical to the compiled chain`.

### Expert weights streamed at half the DRAM bandwidth

Defect: Flash Next's prefill expert GEMMs ran at 13-16 TFLOPs on a DGX Spark, about 5 ms per projection per 2048-token chunk; the MMAs alone took a third of it.
Cause: `qmm_sm80` reads each weight row 32 bytes per K tile, so a warp load touches one sector of 16 rows; a probe streams the same bank at 91 GB/s in 32-byte pieces and 175 GB/s in 64-byte ones.
Fix: `moe_prefill_cuda` reads 64+ contiguous bytes of a row per warp load, four 128-wide K stages ahead in registers, and dequantizes each stage once through a code table. It must also decline wherever MLX leaves `qmm_sm80`: below 16 rows or 4 rows per expert the sorted gather runs a mat-vec that sums in another order, and short prefill chunks changed the logits until it did (`mlxTakesExpertPath`).
Guard: the `moe_prefill_cuda:` bit-identity tests against `gather_qmm` and the chain, and `below 4 rows per expert ... the kernels decline`.

### A 173-token prompt spent 870 of its 1055 ms in the expert mat-vec

Defect: Flash Next answered a 178-token prompt later than a 331-token one (1.1 s against 0.4 s to the first token on a GB10).
Cause: below 4 routed rows per expert (prompts under ~200 tokens at 512 experts, top-10) MLX's sorted gather runs the mat-vec, one block per routed row, so each expert's weights were read once per row: 1,720 rows x 0.8 MB per projection per layer.
Fix: `row_dot_sorted_kernel` loads a weight row once per run of sorted rows on the same expert; each output keeps `row_dot`'s per-row arithmetic at the threads per row the per-row launch picks, so it is bit-identical.
Guard: `below 4 rows per expert MLX's sorted mat-vec is bit-identical to its per-row one`.

### A fixed kernel kept running its racy build from MLX's PTX cache

Defect: on a DGX Spark the same greedy request drifted from run to run (logprobs ~0.1 apart, another token after 15-150), and one 64-token prefill forward repeated in a process moved logits by up to 5. The first output to differ was a `qmm_sm80` quantized matmul whose inputs were bit-identical.
Cause: `qmm_sm80`'s epilogue writes C into the shared memory of the A/B pipeline while its last prefetches can still land. the gather-qmm-rhs backport (#899, now upstream as #4554) waits for them, but MLX caches compiled kernels by module name under `<tmp>/mlx/<version>/ptx`, so a box that compiled the kernel before the patch kept running the racy build.
Fix: `mlx.exportPtxCacheDir` points `MLX_PTX_CACHE_DIR` (unless set) at `<root>/mlx-serve-ptx/<id>` (root `~/.mlx-serve/cache` on Linux, where `/tmp` is usually tmpfs and a reboot recompiled every kernel; the temp dir on Windows), the id hashing `lib/mlx/.version` (MLX commits, patch inputs, CUDA arch), so each patch set compiles its own kernels. The stamp reaches the binary through the build graph (module `mlx_stamp`): read at configure time, it was cached and an incremental build after an MLX update kept the old id. A hand edit to `lib/mlx-src` keeps the id: delete that directory.
Guard: `ptxCacheDir: each staged MLX build compiles into its own kernel cache`, `stampId: a rebuilt MLX gets a cache of its own`; `QWEN4_TEST_MODEL=<pack> zig build test -Dtest-filter="one lazy 64-token forward"` (4 of 4 repeats differ on the pre-#899 kernel).

### Start-up took 100 s: every custom kernel compiled again in each process

Defect: on a GB10 the Flash Next server took 100 s to report healthy against 64 s before (warmup 12 s, MTP verify warmup 31 s), and a request that brought a new verify width or batch size stalled for seconds.
Cause: MLX writes its own JIT kernels to the disk kernel cache but never a `cuda_kernel` (`use_disk_cache = false`), so NVRTC compiled each of ours again in every process, about a second apiece; the hc read also took its row count as a template, one more compile per width.
Fix: `mlx-cuda-custom-kernel-disk-cache.patch` writes them to the cache (the module name hashes the generated source; the directory is keyed by the MLX stamp), and the hc read takes its row count from the input's shape. A second start: warmup 1.3 s, verify warmup 1.6 s, healthy after 58 s.
Guard: `a custom CUDA kernel is written to MLX's kernel cache, so the next process loads it instead of compiling it`.

### Every new prompt length compiled another SwiGLU kernel

Defect: on a GB10 the first request of each prompt length took 0.7 s (a 530-token decision) to 1.5 s (a 35B chat model) longer than the next one.
Cause: `swiglu.cu` took its element count as a template argument, so NVRTC compiled one module per token count.
Fix: the last block reads the count from the input's shape, as `swiglu_joined.cu` does.
Guard: `tests/test_cuda_swiglu.sh` (many counts, one module per dtype).

### Every weight on a DGX Spark read at two thirds of the bandwidth

Defect: Flash Next FP4 decoded at 14 tok/s on a GB10; its `lm_head` gemv took 7.8 ms in the model and 5.3 ms in a microbench of the same shape.
Cause: native Linux loads weights on the CPU stream, into CUDA managed memory, which on an integrated GPU stays on host page tables (`pageableMemoryAccessUsesHostPageTables`); the ModelOpt expert banks were built from host bytes the same way. The bench's weights came from GPU kernels, so from the pool.
Fix: on an integrated GPU weights load on the GPU stream and host-built banks go through `mlx.toGpuPool` (MLX's `device_info` reports `integrated`). With the `row_dot` patch and the one-token MoE gather, decode went from 14.4 to about 21 tok/s.
Guard: `weight loads go to the GPU's pool on CUDA where managed memory reads slow or never migrates`.

### Prefill kernels ran up to 2.3x slower inside CUDA graphs

Defect: on a GB10 Flash Next's prefill GEMMs took 4.2 ms in the server against 1.8 ms alone (same kernel, same shapes, same buffer kinds); with `MLX_USE_CUDA_GRAPHS=0` prefill ran 1.3x faster at 7k tokens and 1.6x at 14k, decode 11% slower.
Cause: not found. MLX on the GB10 commits a graph per 20 ops or 25 MB of inputs, so prefill launched a small graph per op; clocks, power, carveout, page size, buffer kind and graph shape all checked out, and no isolated graph reproduced it.
Fix: `mlx_cuda_set_graphs` (`patches/mlx-cuda-graphs-switch.patch`) turns graphs off at runtime, committing pending nodes first; `runPrefill` drops them on an integrated GPU (`mlx.prefillKeepsCudaGraphs`) and `interleaveDecodeTickCb` restores them for its ticks. Outputs are unchanged: the same kernels launch either way.
Guard: `setCudaGraphs: work evaluated with the graphs off, on and off again is bit-identical`.

### A media job ran slower with a second model loaded

Defect: on a GB10 a Krea image took 8.7 s instead of 7.2 s once an 8B embedding model was loaded beside it.
Cause: MLX counts the whole process against its memory limit, and a media job set that to its own model's estimate. With more than that already active, MLX keeps almost no freed buffers for reuse and waits for running work.
Fix: the limit adds what the other loaded models and paused chats really hold. It stays within MLX's own limit, less what the process cannot get of the device and the headroom a load wants, since a failed CUDA allocation throws without freeing the buffer pool (`JobRoom`). A card without that room keeps the estimate.
Guard: `a media job's memory limit is its estimate plus what the others really hold, within reach`.

### ModelOpt's FP8 linears read from managed memory

Defect: on a GB10, 2.8 GB of Flash Next's dense FP8 weights sat in CUDA managed memory although they loaded on the GPU stream.
Cause: `modelopt_pack.adapt` reinterpreted each e4m3 tensor as u32 words with `mlx_view` on a CPU stream; evaluating that view moved the GPU load's buffer to unified memory (`Fence::update`, MLX's cross-device fence).
Fix: `adapt` runs on `mlx.weightLoadStream()`. Decode +1.5%.
Guard: `ModelOpt: an FP8 linear loaded into the GPU's pool stays there` (reads the device address with a kernel: asking MLX for the pointer migrates the buffer).

### A tiny pack's prefill ended some test runs with CUDA error 700

Defect: on a GB10 a shard of the suite failed about one run in three with `illegal address` at a 700-token prefill of the 128-wide proof pack, then at every test after it.
Cause: MLX's `qmm_sm80` mainloop prefetches K tiles ahead without checking K, so a K of one or two tiles loads a tile past x and past the packed weights (32 bytes past a 4-bit 128x128 weight). The values are never multiplied; the read faults when the buffer ends a mapped region.
Fix: `patches/mlx-cuda-qmm-short-k-prefetch.patch` keeps the prefetch on the last tile. Outputs are unchanged. Models with K of 192 and up never took the path.
Guard: `tests/test_cuda_qmm_short_k.sh` (memcheck on short-K matmuls; a suite replay cannot show it).

## MLX patches and what could move into mlx-serve

| Patch | What it changes | Could be a kernel we pass in? |
|---|---|---|
| `mlx-cuda-qmv-rows.patch` | rows kernel inside `quantized_matmul` | Done on sm_120 (`sdk/blocks/qmm/qmv_cuda.zig`); GB10 keeps the patch until it is measured there |
| `mlx-cuda-qmm-read-weights-once.patch` | folds `[B, M, K]` batches into rows | Yes: `qmv_cuda` flattens leading dims; the stock path could reshape before the call |
| `mlx-cuda-sdpa-head-dim-256-512.patch` | fused attention at head dims 256 and 512 | Possible, as a custom attention kernel (as `msv_attn_p256` is on Metal) |
| `mlx-cuda-row-dot-matvec.patch` | 16-byte mat-vecs for bf16/fp8/fp4 rows and few-row fp gathers; `device_info` reports `integrated` | Partly: a `cuda_kernel` could take the expert gather, but gemv and `quantized_matmul` dispatch inside MLX |
| `mlx-cuda-sorted-gather-experts.patch` | the sorted fp expert gather's grid: CTAs per (N tile, expert), heavy experts split | No: it reuses `qmm_sm80`'s mainloop |
| `mlx-cuda-row-dot-rows.patch` | bf16 `gemv_rows` for 2..8 rows of x, and `qmv_rows` through 8 rows on sm_120 | Partly: `gemv_rows` is a `row_dot` launch, but the dispatch is inside MLX's matmul |
| `mlx-cuda-graphs-switch.patch` | `mlx_cuda_set_graphs`: CUDA graphs on or off at runtime | No: the encoder's mode |
| `mlx-cuda-sorted-gather-matvec.patch` | below 4 rows per expert, the sorted fp gather's mat-vec loads each expert once per run of rows | Yes: a `cuda_kernel` could take it, if it reproduced `row_dot`'s arithmetic |
| `mlx-cuda-qmm-short-k-prefetch.patch` | `qmm_sm80` prefetches no tile past a K of one or two tiles | No: MLX's own kernel; a fix to send upstream |
| `mlx-cuda-custom-kernel-disk-cache.patch` | `cuda_kernel` modules go to the disk kernel cache like MLX's own | No: MLX's JIT cache |
| `mlx-cuda-windows-toolkit-dirs.patch` | DLL search folders on Windows | No: not a kernel |
| `mlx-io-read-batches.patch` | Linux `ParallelFileReader` reads of 2 MiB and up split into parallel pread batches (was 32 MiB) | No: host file I/O, not a kernel |
