# sdk/ and kernels/ — kernels and numerics

What a Metal or CUDA kernel, or anything that stands in for an MLX op, owes. One bullet is one rule, at most 360 characters. Stories: `docs/gotchas/engine-mlx.md`; CUDA: `docs/CUDA.md`; the contract every kernel registers with: `testing/kernel_contract/REGISTERING.md`.

## What a kernel covers

- **Every quant layout its arch ships in, when it is written**: affine 2-8 bits at g32/64/128, nvfp4/mxfp8, bf16, GGUF (transcoded and raw ggml), one contract case per width. A gate asks the kernel's own width check (`affineQmvUnitOk`), never a hand list; a layout left out is refused by name.
- **Every GPU family, KV layout and load**: a portable M1-M4 path, the NAX tile behind `device()`, crossovers per family, bf16 and 8-bit KV. Measured at 1 row, few-row verify and prefill chunks, one user and a batch, greedy and sampled, short and long context, none slower, on a non-NAX Mac too.
- **Every kernel registers with the kernel contract** (one `contract.zig` per area or plugin: gates against a float64 reference, planted controls that must fail), and its file is listed in `src/kernels/digests.txt`.
- **A test that dispatches a kernel skips on a virtual GPU** (guard line: root `AGENTS.md`), or it turns CI red and fails on CUDA; with a path off Metal, guard only its Metal checks. NAX-only tests skip off NAX.

## Proving a kernel

- **A change is checked beyond its speed**: parity against the old path (never a text diff: greedy text drifts at near ties), spec off and with each drafter, the admission bill and peak, and a CUDA build (Metal-only falls back).
- **Parity means no worse than fp32 truth**, never kernel against kernel, never cosine for a verify lane (`VerifyQmmParity`: RMS ratio to stock). Assert FINITENESS before diffing.
- **Speed is measured in situ**: same boot, interleaved arms, per-cell medians, a nonce per rep where content forks. A bench smaller than a real step measures the cache, and "duplicate and read the marginal" is unsound for anything that mutates state.
- **An ablation that leaves an output unwritten measures NaN routing, not cost**: ablate with sane values.
- **A/B prefill kernels per arch before default-on**; a default belongs to the engine that measured it. A diagnostic is a token of `MLX_SERVE_DIAG`, never its own variable.
- **A kernel test drops its own latched MLX error**: under test it is invisible and poisons the next tests.

## Threadgroups and dispatches

- **No threadgroup spins on another's writes inside one launch**: it hangs the GPU on small chips. Split the phases into two launches.
- **Partials that cross threadgroups in one dispatch go by atomic store and load**: plain loads read a stale L1 even after a fence. An arrival counter belongs to ONE dispatch (`sc.zeros`): MLX runs dispatches with no data edge together.
- **A Metal tensor over a whole matrix indexes in `int`**: past 2^31 elements its stores wrap. Base each tile's tensor at its own rows with a 64-bit offset.
- **Threads per threadgroup are capped PER COMPILED KERNEL, by register use** (M1/M2 can be under 1024): above 256 threads, probe on the first eval and shrink in the same summation order (`mma_sg`). Threadgroup memory and rows per simdgroup are occupancy decisions.
- **A grid narrower than the rows it commits leaves the rest unwritten**: test the 1- and 2-row shapes.
- **MLX puts a GLOBAL barrier before any kernel that reads an outstanding write**: judge a chained kernel by its stage, not its time alone.
- **A host read inside a graph build or layer loop is a GPU barrier**: batch such reads into one eval. Every array of one `async_eval` carries that batch's end event, so waiting on any of them waits for the whole forward.
- **A cache row no op in this forward reads is never computed**: tie it to the output (`mlx_depends`).

## When a fusion pays

- **Only when it shortens the DEPENDENCY chain, or replaces several dispatches and is no slower itself**: a chain the GPU already overlaps is not a dispatch to fuse, and a kernel that replaces one loses to MLX's.
- **A fused path carries EVERY term of the chain it replaces** (`add_norm.zig` folds the K-sum and the shared expert) and is bit-equal to it, or says that it is not.
- **Gate on the kernel's arithmetic, never on one model's shape or one pack's quant layout**: anything else drops silently to the composed chain. A new pack layout runs `tests/qwen4_engagement.sh` first; re-sweep planners after an mlx bump.
- **A gate on `batch * seq == 1` declines verify rows and batched slots**: the grid carries the rows (`HC_FUSED_MAX_ROWS`, `GDN_FUSED_MAX_ROWS`). A prefill-tiled kernel at decode width is one threadgroup's work, so gate it by rows.
- **Prefill fusions take the chunk width as a scalar INPUT, never a template**: a value that varies per token is a fresh JIT each time. Every `metal_kernel` helper owes a `streamIsGpu` guard.
- **A per-block temporary of GBs is a fresh allocation in the server** (`applyMlxCacheLimit` caps the pool; the test binary has none): price media-DiT changes by the server's step log.

## Matching MLX's bits

- **Reproducing an MLX op means its reduction tree AND its accumulator**. `mlx_compile` and a changed weight layout do not preserve output, and JIT and metallib transcendentals disagree: sweep the 16-bit domain.
- **A table that stands in for an MLX op is cached PER DEVICE** (`swigluSigTable`): CPU and GPU round apart.
- **An f32 SCALAR promotes every bf16 operand**: scalars through `scalarOf(v, dtype)`, tables through `constTableAs`; a chain that returns f32 by design makes the CALLER cast back. Tell: `[dtype-trace] residual widened`, which every forward path carries.
- **A kernel's dtype and threadgroup block size are ONE decision** (`gdnBlockTFor`), and its signature comes from each input's ACTUAL dtype; arrays under 8 elements land in `constant`. 1-D f16 tables are narrowed at load (`narrowsLoadedF16`).
- **On NAX, MLX's f32 matmul past one row is TF32** (about 1e-3 relative) and slow; its one-row `gemv` is exact. A few-row f32 product (a router, a gate) wants its own kernel or the one-row path.
- **A one-row dense matmul wants the checkpoint's `[out, in]` weight** (`x @ W.T`): over a transposed one it is several times slower.
- **A norm's epsilon sits where the reference puts it** (on the sum or on the mean: `gdnQkNormEps`); per-head against per-channel gating is an indexing contract.

## Quantized weights

- **`mx.quantize` packs DENSELY** (element i at bit `i*bits`, straddling words at 3, 5 and 6 bits): test every hand-written unpack at every shipped width.
- **Slices fed to `gather_qmm` / `quantized_matmul` are materialized at load** (`mlx_contiguous`). MLX's `Copy` and `contiguous` are VIEW ops: a slice that outlives its parent goes through `materializedOwnedCopy` + eval, and a raw data read PROVES row-major contiguity.
- **A weight tiled in place is read ONLY through `lane_qmm`** (`tileInPlace`), and the caller passes bits and group size: 8-bit g32 has 4-bit g64's shapes.
- **A no-copy wrap COPIES silently when Metal refuses it** (base not page-aligned, length past `maxBufferLength`): gate BEFORE wrapping (`ple_gpu.chooseArm`). `mlx_array_new_data` always copies.
- **The verify lane is chosen by tile, width, shape and rows** (`vqmmLaneForTile`, `mixedPlainShapeEnabled`, `mixedNaxShapeEnabled`, `simdQmmDecodeMinRows`) and is never byte-identical to stock.
- **MoE decode fuses gate+up by the kernel's own conditions** (`useGatherQmvDecode`) and down+reduce in one dispatch (`gatherQmvDownReduce`); prefill sorts. A streamed bank feeds the same block through `Moe.Weights.streamed`, and an arm that reads one bank is refused by name.
- **Kernels bind a one-expert VIEW of a bank**: MLX bills a command buffer by each bound array's `data_size`.
- **A single routing group is the ungrouped fused router** (`groupLimitedRouting`): the grouped kernel declines `n_group` 1.

## Kernel caches and CUDA

- **A `metal_kernel` config cache is keyed by FULL shape** (`ShapeKey`); a cache of borrowed handles evicts LRU.
- **MLX keys a compiled `cuda_kernel` by name and template arguments, not dtypes**: launch through `sdk/blocks/cuda_launch.zig`, which passes them.
- **A CUDA prefill never materializes a whole expert bank** (managed-memory paging): `cuda/gather_mma.cu` decodes tiles in place, and `runStarts` is built with the SAME `cuda.mmaTileRows` value, or it reads another expert's rows with no error.
- **A GGUF CUDA K-quant body indexes lanes by `gg_row_groups`**, and an IQ type stages its codebook in shared memory; a new body keeps both.

## Code traps

- **A default-on kill switch is read with `env.notOff`**: `env.on` is false when the variable is unset.
- **A struct in a generic function captures its comptime parameters.** `iterator_next` hands over a +1. A weights MAP that outlives its model pins every buffer.
- **Special tokens are split only in `Tokenizer.encode`**, and a per-position loop over a vocabulary-sized collection needs an index.
