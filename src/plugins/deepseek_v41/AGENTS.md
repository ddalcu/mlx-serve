# deepseek_v41

DeepSeek-V4.1-Flash (`model_type: deepseek_v41`, 1M context, MLX packs) with its vision tower, as a native,
module-owned arch. Unpaired captures transfer to the engine's prefix cache, keyed on image rows. Packs:
`ddalcu/DeepSeek-V4.1-Flash-1017-MLX-Serve-iQ-MLX-3.0bpw`, `mlx-community/DeepSeek-V4.1-Flash-1017-oQ2.5e-mtp`, and
OpensourceWTF's EXL3 streaming repacks through the `turboexl3_ds41` quant plugin (its trunk and its `experts.bin` bank).

## Files
- `plugin.zig`: the table; `CacheHooks.aux` / live `state_bytes`; streamed/paired legacy `resume_prompt`;
  a streamed pack's bank (`openBank`) and its prompt calls (`runPrompt`).
- `config.zig`: claims + V4.1 fields on top of `../deepseek_v4/config.zig`; `bill.zig`: compressed caches per
  token, attended keys, `dsv41_mod.prefillBytes`; a streamed bank's budget (`streamBudget`).
- `media.zig`: decode, the release's processor (`vision.preprocess`), tower, placeholder run.
- `deepseek_v41.zig` (model), `engram.zig`, `vision.zig`. The legacy seam is deleted: a pack the plugin declines is
  refused by name (`load/init.zig`).
- `streamed_test.zig`: the trunk with its experts streamed from the pack (`stream_experts`) bit-equal to the in-memory banks.
- `ablation.zig`: per-slot directional ablation (`Caps.ablation`, `Forward.ablation`) armed on the slot's `State` so
  every pass that writes the residual stream ablates, DSpark rounds and batched passes included; `MLX_SERVE_DIAG=dsv41-tap-dir=<dir>`
  arms the calibration tap (f32 `[layers + 1, rows, dim]` npy plus a `.json` sidecar apiece, dir 0700, files 0600).
- `fixtures/`: proof tapes recorded from the legacy forward (`fixtures/MANIFEST.md`).
- `contract.zig`: kernel contract registrations of `kernels/*.metal`.
- `decode/`: the fused decode kernels (`kernels/dec_*.metal`, one file a stage) a step or verify of up to `max_rows`
  rows runs through `blockFused`; `decode/fixture.zig` builds release-shape layers on random weights for their
  equivalence tests and the `DSV41_DEC_UBENCH` meters.
- `prompt/`: the wide prompt layers' exact rewrites (each file's header names its change and gain): the gather's
  kernels (`attn_core`, `q_tail`, `scratch_attn` regions and ring), the hc and router fusions (`hc_fuse`, `gate_gemm`),
  span grouping (`idx_group`), a chunk's lead and half cut (`chunk_plan`), buffers kept or reused (`transient_keep`,
  `scratch_x1` on `scratch`), Engram's direct read (`engram_direct`), the embedding pread and a plugin bank's own
  pieces (`wide_early`, `woa_rows`, `flash_attn`: the lossy flash kernel, default on beside a plugin bank only).
- `spec/markov.zig`: DSpark's Markov chain in B + 1 launches; `decode/engram_decode.zig` the Engram LRU,
  `decode/gemv_twin.zig` the batched GEMV twin of MLX's M=1 words.
- `decode/moe_fp4.zig`: the MoE's two launches over mxfp4 routed experts (the Lossless pack), rows 1..6, on a tensor
  rank up to rank 0's cap (`tpMoeRowsWanted`, one cap a group); `moe_up` / `moe_down` (NAX only) serve the affine
  2/3-bit packs at group 64 or 128 (the expert-pruned packs are 2-bit g128). Otherwise `routed` runs.
- Under `tp` each `tpSum` is a CPU-stream JACCL all_sum, two a layer. With `MLX_METAL_FAST_SYNCH` (on in a group) MLX
  hands off through its fences (`mlx/backend/metal/fence.cpp`): the GPU dispatches `input_coherent` and `fence_update`
  before the sum and spins in the one-thread `fence_wait` kernel until the CPU finishes it, so the collective's wait
  counts as GPU busy time. `DSV41_DEC_UBENCH` also times that hand-off without the network (decode.zig).
- A collective takes its rows in its own evaluation (`seqGatherStart`, `seqSumCross`, `halfHop`), so the CPU stream
  waits for them in MLX's fence. Rows an earlier evaluation committed make it wait on that evaluation's shared event,
  and MLX orders a `fence_wait` spin behind earlier passes, not behind an event's signal: the GPU can then spin for
  the stream that waits for it. Guard: `dsv41 fence race: no collective of a split prompt chunk takes rows an
  evaluation had committed` (fixture.zig, `Loop`).
- GGUF expert banks (`--mlx-gguf`, ISTA's GSQ-RCO sets) decode up to `region_rows` through `ffnDecodeGguf`
  (`moe_gu_gguf` + `moe_dn_gguf`, built per ggml type by `gguf.pluginKernel`) and prefill on the matrix units
  (`gguf.gatherNaxSwiGLU`), a K-quant bank a 32-weight slice at a time (`deq_<type>_s`); Q3_K decodes `routed`.
- Outside the routed experts a GGUF tensor must be in an MLX layout (the forward has no raw-block read there): Q6_K
  is requantized to 8-bit g32 at load (`gguf.Arch.loadsMlx`); the in-set Engram table is read as IQ4_NL only and
  another type is declined at the claim (`Arch.readsInPlace`), never at the load.

## Facts the table declares
- `owns_decode_state`, `slot_state` + `batches_decode` (streamed: single-flight): active state in `dec_state`, other
  live slots in `parked`; decode and DSpark rounds batch through `extendBatched` (rows a state, projections shared,
  attention per state) and `dsparkDraftBatched`. Each State owns its pending capture.
- `ablation`: a request's `Forward.ablation` is armed on the slot's state (`stateArm`) and freed with it; embedding,
  attention, FFN/MoE, Engram value and rewind replays ablate, DSpark rounds included. Pair/tensor splits refuse it;
  a snapshot keeps its ablation and key and resumes that variant; an unkeyed ablation never continues rows.
- `prefix_cache` for unpaired instances whose bank holds every expert; a streaming bank (fewer prompt or decode slot
  rows than `num_experts`, `bankStreams`) and a Thunderbolt pair keep legacy resume.
  Snapshots retain every buffer and restore whole only at their own position; the engine owns finished history. Pairs
  keep legacy resume.
- A prompt abandoned mid-prefill hands over the state where its last forwarded chunk ended (`snapshotStateAtChunk`
  through `AuxHooks.snapshot`: any chunk end restores whole; not with an image past it, not under a tensor pair).
- A snapshot is cut to a shorter prefix (`sliceSnap`: global rows and index keys kept, where every pooling group is
  closed) and restored by the tech report's SWA bounded replay (`rewind`, `Want.replay`: the last window run again,
  its band stopped at its first row, no compressor). Text only, no pair or tensor split; a slice is never exported.
- No spec rollback (DSpark rewinds inside the module); DSpark stages from `native_stages`;
  `spec.trunk_weight` lends the embedding and head; a pair's load re-reads `distributed.planFor` (idempotent).
- A tensor pair (`InitOpts.tp`, `--dist tensor`) halves the experts and attention heads at load (the sliced `cfg` says so);
  both ranks run every layer and `tpSum` each attention and MoE output. Every rank must build the same sums in the same
  order: `blockFused` and `batchedLayer` sum between their stages (`tpFfn`).
- DSpark under `tp` (rank 0's plan decides whether the stages load): every rank drafts on its slice of the stages and rows
  of both heads, after rank 0's `tp_draft`; each Markov step gathers every rank's best `[value, id]`. A worker's verify
  follow commits the kept main rows to its windows (`finishVerify`), or its next draft reads stale rows.
- Under `tp` a plain decode step whose token is still on the GPU goes by bell alone: every rank gathers
  rank 0's token in its graph (`tpToken`). Rank 0 pipes only the state the workers last stepped, where they left it
  (distributed.zig `TpLive`, cleared by any other message), never a step a header carries (snapshot, verify, all rows).
- Under `tp` the worker knows a state by the gen rank 0 gave it: every state rank 0 drops must reach `tpFree`, or the
  worker keeps it; a step on another state (`st != &dec_state`) is refused.
- Under `tp` every aux snapshot rank 0 takes, restores, clones or frees reaches the worker by id (`tpSnap`); one taken
  outside a step (`armPrompt`) goes as `.capture` with rank 0's position, closing the worker's open verify first. The
  ranks' caches are equal (`tpStream`), so the SSD tier writes rank 0's and a disk import sends its tensors (`tpLoad`).
- Under `tp` rank 0 alone holds the vision tower: a chunk's image rows ride with its step (`tp_step` `images`), the
  worker splices them at offset 0, so a rank's splice must depend only on the chunk's own rows (`chunkImageRows`).
- Under `tp` a switch that changes which collectives a rank issues, or their shapes, is rank 0's alone (`TpPlan`: the
  sum mode, `idx_split`, `out_run`): the load plan's word carries it and a worker never reads its own environment for
  it, or the ranks pair different collectives and wait on each other for good.
- Under `tp` rank 0 alone decides a prompt chunk's passes (`canEncodeChunk`, `leadRows`, `cedTail`): its step header
  carries `Want.encode`, whether the chunk replays its decoder tail (flag bit 6) and the width its read-ahead expects
  next; the worker runs exactly those whatever its own CED settings, or the ranks' sums part.
- A chunk reads the next one's Engram rows ahead from its state's armed prompt (`Armed`, by gen, freed in `tpFree`;
  no other state's step takes or drops it) and adopts a grid only if it holds the chunk's own ids (`Prefetch.matches`).
  Under `tp` rank 0 sends it with the gen before the state's step (`tpPrompt`); a worker hashes with rank 0's `vision`.
- Thinking default ON; effort vocabulary `dsv41`; DSML tools on OUR byte-pinned template.
- Metal only: a CPU host stream loads on this thread's GPU stream; no GPU = refused by name.

## P8 debt (`engines/mlx/plugin/intree.zig`, section deepseek)
- Weights from the driver's map (`intree.takeWeights`; the tower stays in the engine's map, whose encoder hands the
  rows to `Forward.media`).
- DSpark rounds, the policy's confidence (`ds_want_conf`) and `ds_block` reach the module through `intree.dsv41`
  (rounds proven equal to the legacy shell's, greedy and seeded: `../deepseek_v4/served_test.zig`); a group round's
  slot states through `intree.dsv41States`. ABI needed: V4's list plus the copy-step drafts, the policy's per-round
  confidence, and a round over several slots.

## Rules (moved from root AGENTS.md)
- V4.1 images: every span position carries `image_token_id` (without the request's rows that id is TEXT, as in the
  reference); the module splices the rows itself; image rows route by `gate.bias_vl` and get no Engram write
  (`Hash.DEAD`).
- The resume key includes the image rows: a different image at the same tokens is a cold prompt.
- DSpark = DFlash + Markov head: `block_size` at ROOT; `rope_is_neox_style:false` = MLX `traditional=true`; `w1`
  DENSE; sampled requests via one-hot acceptance. Per-model `mtp:false` keeps the
  stages off (`mtpSetting`).
- The confidence head is calibrated: a draft is accepted at about the sigmoid of its logit, at every block position.
  The policy's bins start from it (`Calibration.head`); the GLM-fitted prior read 0.93 as 0.65 and starved rows.
- Engine code that drives the module directly (a DSpark round) activates its slot first (`activate_slot`); a
  resume names its slot, so it never touches another live slot's state.
- A row in a batch depends on its own state only, but two rows take the MoE's gather kernels where one row takes
  the one-expert kernels: batched logits match a solo step to kernel numerics, not bits. Past one row they match bit
  for bit on the fixture, so a slot's greedy group rounds never depend on who shares them.
- The V4.1 template, like V4's, is byte-pinned (`tests/dsv41_template_ab.py`).
- A pack an outside quant plugin claims (`sdk/quant/outside.zig`, exllamav3's EXL3 trunk) loads its weights through it:
  `Lin.ext` and `Experts.ext` hold no MLX arrays, so a path that reads a linear's `w`/`s` checks `ext` first; the
  head counts through `hasHead`, not `head.w` (a head of `ext` alone was skipped as a tensor rank's).
- The model runs in three `-Dunits` units (plugin, engine, modules): a setting or per-prompt region the load sets is
  a `Shared` (`ps()`), never a plain `var`, or the rounds and the streamer run on another unit's defaults.
- A plugin-streamed bank's greedy DSpark round verifies the whole block (`DflashPol.pin_rows`): its 6-row verify costs
  about a plain tick, and the adaptive policy's prior ladder cut novel text from 54 to 40 tok/s.
- A streamed bank's phase follows its decode capacity (`promptPhase`): a call past the decode regions OR past
  `Routed.decode_ids` routed ids runs the prompt phase; a 9-16 token prompt on the EXL3 bank failed `NotPrefill`.
- Engram tables are read whole and past the page cache only beside a streamed bank (`Table.readDirect`): on a resident
  MLX pack the direct whole-grid read slowed warm prompts (the cache served their rows), and the bank needs that memory.
- A resident pack reads its Engram CODES past the page cache while memory is tight (`Table.openCodes`, `pastCache`,
  `engram.cacheTight`: under an eighth of RAM free, asked at each prompt chunk), its scales always through it: with
  no room the cache evicted the scales to hold codes read once and every row cost two reads; with room the cache wins.
- A fused decode stage is judged against an f32 model (`decode.expectNoWorse`), not against the chain's bits: greedy
  texts diverge from the chain's at bf16 near-ties. Stacked layers judge the median over seeds: one seed lands 1.6x
  either side of the chain (TF32 moves the f32 model itself 8% at the verify step on M5). Two dependent stages merged into one ticket-ordered dispatch
  measured slower than the pair (their threadgroup shapes differ): keep one dispatch a stage.
- A cut restore is as far from a cold prompt as another prefill chunk width is, never bit-equal past one window: its
  proof is the state (`proof_test`: a whole-prefix replay is the cold state bit for bit, the global rows are the
  snapshot's own), its quality a live pair of answers with logprobs.
- On a tensor pair a prompt's chunk width is re-asked at every boundary (`Caps.prefill_width_follows_company`,
  `companyWidth`): the decode share's width only while another stream decodes, the billed width once none does. Under
  `tp` the worker runs rank 0's chunks.
- A tensor pair's prompt levers default on: rank 0's plan (`TpPlan.forLeader(pair)`), each rank's load
  (`InitOpts.pair_line`, `Dsv41Model.pair_line`), the Engram reads (`edec.ps().pair_line`) and the chunk loop
  (`dsv41TensorPair`) read each with `env.onOr`, so `0` turns it off. A single Mac keeps main's paths and numerics key.
- A tensor pair's load raises MLX's pool cap to 16 GiB (`mlx_state.pair_pool_bytes`) unless `MLX_SERVE_CACHE_LIMIT` is
  set, and puts it back when it unloads; several cables split messages from 4 MB up (`MLX_JACCL_MULTI_WIRE_MIN_BYTES`,
  alike on both Macs).
- A prompt chunk of 4096 rows or more that nothing read ahead runs as its first half, then the rest (`extendCold`,
  `leadRows`; the lead is `Want.encode`: no decoder replay, which the rest makes): the drive reads the rest's Engram
  rows behind the lead. The log's `waited ... ms` is the meter.
- A chunk's cut moves only where the chunk and its parts run the wide expert tiles (`planWhole`, `promptHalfCut`): a
  MoE call under 3072 rows takes other tiles, which round apart.
- Construct each MPP cooperative tensor from its owning op; copying one invokes incompatible Metal layout
  interfaces on some SDKs. Fill each operand's independent storage before running the matmul.
- Joining spans for one linear is exact only for an mxfp8 weight (`piece_join`): its quantized matmul and the dense
  GEMM sum a row alike at any row count (`dsv41 out run`, `dsv41 out piece`), while MLX runs an affine 4, 6 or 8-bit
  weight on int8 activations from some row counts (`use_qmm_int_nax`).

## Streamed packs (`experts.bin`)
- An `experts.bin` bank is an outside quant plugin's (`openBank`: `outside.Format.openBank`, the `abi.Bank` as the
  trunk's `Routed` `source` arm); no plugin claiming the pack refuses it by name (`StreamedBankUnclaimed`). The
  trunk's own MoE never runs for its experts (the DSpark stages stay resident). The plugin owns the bank's rows,
  reads, phases, kernels and its own bill terms; the trunk owns the forward and the budget (`streamBudget`).
- The prompt runs in calls of up to `bill.stream_call_rows`, each one MoE call a layer over all its rows
  (`wideLayer`), its routes predicted before the attention (`readAhead`) so the reads overlap it.
- Slot rows per phase (`Routed.phase`): a call wider than `region_rows` is a prompt, else decode; the phase change
  grows the rows into what the prompt's working set held.
- The bank bills its rows at the load (`streamBudget`: the host's GPU ceiling `LoadCtx.gpuCeiling`, never the device's,
  less the wired margin, `stream_host_bytes`, the memory in use settled from the load's start (`inUseAt`) and the
  phase's working set at the context); the context is the host's ask (`bankAsk`), else the largest
  `stream_context_rungs` rung under its bound keeping `stream_min_rows` (`bank_rows`), reported as the load's grant
  (`reportGrant`). The engine's prefill guard leaves the pack to it; a longer prompt is a 400 before any prefill.
- A plain MLX pack streams with the per-model `stream_experts` (`openPackBank`, the `trunk` arm): one fetch serves
  `Routed.decode_ids` experts, so a wider prompt call runs its experts in groups (`slotWide`). Decode is read-bound
  (nine scattered reads an affine expert, six an MXFP4 one, vs one EXL3 record): the repack stays the fast way to stream.
- A tensor pair refuses streamed experts by name (`Dsv41TpStreamedExperts`): a bank reads whole experts, only rank 0
  would open one, and each rank holds half of every expert.
- A layer split refuses `stream_experts` by name (`Dsv41PairStreamedExperts`): each Mac is billed its share of the
  layers, while the stream opens slot rows for every one.
- A run takes a heads region only when every span's gather serves (`runGathers`, decided at its first span): a span
  that wrote the region hands back no heads, so a run cannot fall back to the join halfway (unaligned second turns).
- A tensor rank's 32 heads take the matrix-unit gather (`gatherServes`), whose words per head are a single Mac's
  64-head launch's, so a pair's logprobs differ from main's pair, which ran them on the f16 core.
  `MLX_SERVE_DSV41_GATHER32=0` (rank 0's plan, bit 27 set when off, in the numerics key) puts the f16 core back. A
  prompt that ends under 512 rows past a multiple of 8192 still differs: the cold lead (`leadRows`) puts those rows in a
  wide expert call, as on a single Mac.

## Known issues
- Auxiliary snapshots persist through the disk tensor hooks as exact v10 module records; one-shot serialization
  still returns a named unsupported verdict. SSD-only module retention is unsupported.
- Serial decode near the memory wall: 720 GB/s of ~1.1 TB/s, so kernel work buys 15-25%, not 2x.
- Without NAX (M4 and older) `attn`, `idx_score` and the `wo_a` / `ffn_in` fusion behind them stay off: decode runs the
  pre-NAX split kernel and the compiled regions. The affine `moe_up` / `moe_down` stay off too (they lose to the
  compiled MoE there); `moe_fp4` is the non-NAX one.
- The prefill ladder stops at 8192. A tensor pair under the sequence split takes an explicit `--prefill-chunk` up to
  65536 (`prefillChunkAskMax`, halves of up to 32768 rows, `halfMax`), 16384 with `MLX_SERVE_DSV41_HALF_WIDE=0`; its
  wide chunks need `--prefill-chunk 32768` on rank 0. The plain split joins MoE groups of at most 8192 rows.
- Past 0.95 x Metal's working set MLX's allocator evicts its buffer cache on every miss (two residency commits per
  allocation): DSpark at 8192 crosses it on a 256 GB Mac at the default `iogpu.wired_limit_mb`; raise it to bench.
- DSpark on prose falls back to plain (acceptance 1.04/round): correct, prose runs ~54 tok/s.
- Kernel contract (`contract.zig`; kernels unchanged): `idx_score` / `idx_tile` score a NaN q.k dot as 0 (relu
  via Metal's max); `rope_tail` fp4 arms and `kv_row` write a NaN in a quantized block as a finite code (max drops
  it, the fp8 encoder saturates it); `moe_gu` / `moe_act` turn a NaN gate sum into the clip limit (Metal's min);
  `engram` launches 1024 threads at 5120-wide rows where M1/M2 compile it for 928, unprobed: decode-width Engram
  writes fail on M1/M2.

## Fixtures
- `conformanceFixture`: `fixture.v41Files` (the `tests/dump_dsv41_fixtures.py` pipe layout, 8 layers, no Engram or
  DSpark). Parse fixtures: `src/fixtures/model-configs/deepseek_v41-*.json` (configs of the two packs above).

## The row from the root architecture table

DeepSeek-V4/V4.1 Flash, 1M ctx. Spec off but DSpark; V4 single-flight, V4.1 batches decode and DSpark rounds across slots; DSML tools, OUR byte-pinned templates. V4:
prefix cache OFF, 0731+, our layout. V4.1: MLX packs, DSpark ON, unpaired auxiliary snapshots keyed on
image rows; the EXL3 repack's experts streamed from its bank. V4.1 images: every span position carries `image_token_id` (without the
request's rows that id is TEXT, as in the reference), the module splices the rows itself, image rows route by
`gate.bias_vl` and get no Engram write (`Hash.DEAD`)
