# qwen4_exp plugin (Qwen3.8-Flash-Next, Qwen4, Qwen4-MoE)

Owns `qwen4_exp`, `qwen4_exp_text` and Qwen4's `qwen4`, `qwen4_text`, `qwen4_moe`, `qwen4_moe_text` (the same trunk:
dense Qwen4 has no PLE and a dense MLP, both take transformers' QSA defaults per type): a qwen3_5 GDN+MoE trunk in 4
hyper-connection streams, n-gram PLE (`ngram_table.bin` or the n-gram rows embedded in the pack's shards), QSA sparse
attention past `indexer_budget`, an in-checkpoint MTP layer, a Qwen3-VL tower. Pack layouts: `docs/reference.md`
"Qwen4 packs"; fixtures and oracle: `fixtures/MANIFEST.md`.

- Table: `config.zig` (MLX-free claims + parse; a pack that shipped an unscaled rope also answers `Parsed.scaling` — the `config_overrides` document that YaRNs it and the window it resolves to, so a client offers the extension without knowing this arch)
   `Config` carries `ModelConfig`'s names, `model_config.zig` maps them
  one to one, pinned against `parseConfigLegacy` on both shipped packs), `bill.zig`, `plugin.zig` (load + forward),
  `contract.zig` (kernel contract).
- SERVED by the driver. The plugin owns its `Trunk` (`trunk.zig`, `trunk/`, `trunk_load.zig`: weights, config, module
  state, MTP head), copied from the SDK/engine code it used with `copied_from` headers and cut to qwen4's arms; a layout
  an arm it dropped would read is refused at load (`trunk_load.unservedLayout`). It adopts the driver's map
  (`Resident.take`, no second load). Hooks: `forward_settle` (deferred PLE), `release_slot` (`ssmGroupDrop`, QSA marks),
  `meters` (`[qsa-arms]`); `lm_head_mxfp8` arrives through `LoadCtx.settings_json`. Proofs: `proof_test.zig` and
  `served_test.zig` replay frozen tapes (`fixtures/*.tape`), `oracle_test.zig`; ModelOpt/combined-GDN/ternary arms have
  their own tests (fixture layouts the tapes lack).
- `--qwen4-w8a8` and `--qwen4-w8a8=experts` keep the original weights for decode. Bill the copies, honor a declined accelerator and
  keep the two lossy prompt modes in separate SSD and peer-cache namespaces.
- `--lora` serves an `lm_head` adapter unfused (`trunk.lm_head_lora`): the delta applies at every head
  site (`lmHeadProject`, the joined vocabulary verify, the draft's row projection), so the MTP draft
  reads the same adjusted logits. Trunk projections are not targets — an adapter naming one is refused
  at load (`UnknownAdapterModule`); `--lora-module` is refused as on `qwen3_5`.
- ABI DEBT, `engines/mlx/plugin/intree.zig` (in-tree only, delete when the ABI carries these): the MTP head, group
  lanes and the grouped verify run on the plugin's `Trunk` through `MtpHeadRef.qwen4`; the cluster worker runs a
  bare `Trunk` and the plugin reads the Thunderbolt plan (`distributed.planFor`). An ABI-clean head needs:
  (1) `ForwardOut.next`, the chained hidden apart from the projected one; (2) a fact that the trunk's hidden is the
  pre-mixer stream; (3) a placed head forward (dead history rows); (4) `HeadHooks.mark` with a length; (5) head
  snapshot / bytes / serialize for the prefix cache and SSD; (6) group lanes and the grouped verify on the plugin arm;
  (7) the rerank on the head's mixer output; (8) the slot's whole M-RoPE table (`intree.enter` hands the engine's ctx,
  `plugin.engineCtx`, a `SharedThreadLocal`).
- A pack an outside quant plugin claims (`outside.zig`): its non-MLX `.weight`s run on the table through `qmatmul`, its
  banks keyed by the bound array; an `exl3_ngram_trellis` table (`ngram_table.file`) decodes on the
  host; the rerank head is built from the head's identity matmul. Unclaimed or unserved layouts are refused by name.
- An oQh v2 pack (`omlx_oqh`) runs the same way on the built-in table `sdk/quant/oqh`, under the names `load.nameOqh` gives.
- Unserved hooks: `cache.aux` (QSA history + PLE prev in checkpoints/SSD ride the engine's SSM entries),
  `capture_stream_all` (no caller on this arch).
- QSA's generic half is the SDK's block-sparse attention (`sdk/blocks/attention/sparse_block/`: `Blocks`/`Params`,
  score sheet, exact select, masks, decode kernel, float64 reference, its own contract); the indexer (YaRN/M-RoPE,
  pooled keys, hc reads), the key history and checkpoints, the gather and verify arms stay here.
- Kernel contract: every Metal kernel registered (`contract*.zig` here and in `sparse_block/`, including `sym8gs16`
  `qsa_nax_sym8`/`attn_qsa256_sym8`, `qsa_decode_parts_sym8`, `qsa_attn_sym8_*`); the multi-launch ones
  (qsa_decode, qsa_decode_parts_sym8, qsa_select's split pair, qsa_attn) chained against their wrappers. Unregistered: qsa_decode's CUDA pair.

## Rules

- NOT a qwen3_5 pack: hyper-connections, n-gram PLE, QSA around the trunk; HF `hidden_states[i]` is the INPUT of layer
  i. Vision rows splice BEFORE the hc tile. `isLinearLayer` reads only `full_attention_interval`, which a
  `layer_types`-only config (transformers' Qwen4: `indexed_attention`) yields at parse; a non-periodic list is refused.
- An mlx-vlm pack is unmarked and zero-centered (`1 + w` at runtime): with no external n-gram table (embedded shards, or
  dense Qwen4 with none) the norm convention is read off the indexer norms (`infersQwen4Norms`), never assumed folded.
- Module state READ-ONLY: text and MTP slots batch-decode (`mtp_group_solo = false`).
- The spec "hidden" IS the pre-mixer stream (`[B,L,hc*hidden]`); head row r = (stream r, token r+1) at r+1.
- A GLP vector (`glp.zig`, `Caps.glp`) steers that same stream: `direction.N` leaves layer N's `[hc*hidden]` output
  stream-major, no layer offset, after the layer's deferred write is folded in (one compiled node). Alpha 0 arms
  nothing; the MTP head and a Thunderbolt pair run unsteered (the load refuses a pair). Only a `+glp` forward steers
  (`Forward.steered` sets `glp_on`): the engine's direct trunk calls (batched prefill, row-axis verify) carry plain rows.
- Per-request state outside conv/ssm rides `SSMCacheEntry.aux_state` + `ple_prev`; every reset/free via
  `ssmFreeQsaState`; restore-parity bar = the chunking class (~0.3 nats top-5).
- QSA GATHERS selected blocks, never a dense `[S, kv]` mask; exact select `msv_qsa_select` (16-way split at decode);
  the score sheet stays ONE NAX kernel at every width (`msv_qsa_score`): decode, verify, prefill pick the same blocks.
- QSA's visible tail is PER QUERY; scores in f32; `torch.topk` keeps the LOWER index on ties; n-gram eos is the TEXT
  config's (`ngram_eos`). One YaRN mscale on every indexer arm; pooled keys rope with attention's M-RoPE table.
- Past the budget a solo decode row skips mask, gather and SDPA: dense KV via `sparse_block/decode.zig` `attend`, `sym8gs16`
  KV via `qsaDecodeSym8` (`qsa_decode_parts_sym8.metal`, `PLACED=0/1` for `--mtp-head-kv-quant`, reusing `qsa_decode.MERGE_SOURCE`):
  reduce BEFORE the select (a shuffle in divergent code returns garbage).
- `sym8gs16` QSA (`bits=8, gs=16`, 4 buffers `k/v/ks/vs` with fp16 scales, zero biases, `size_t` indexing): verify uses
  `qsa_attn_sym8_*` (`msv_attn_qsa256_sym8_split`) and batched `S=1..15` packs up to 6 slots (`msv_attn_qsa256_sym8_slots`,
  30 Metal bufs <= 31), both reusing `qsa_attn_merge.metal`; prefill routes via `qsaPackedGatherServesView` (`kv > 64k`,
  reuse `<= 4x`, or M5+ NAX `gqa in 9..16`) to `qsa_nax_sym8` (`msv_qsa_nax_sym8`, 8192 B TG SRAM) or non-NAX
  `attn_qsa256_sym8` (`msv_attn_qsa256_sym8`). The `sym_i8` NAX runtime probe (`QSA_NAX_SYM_I8_PROBE_FLOOR = 2.0e-3`,
  `Hq=16,24`) latches independently in bits `2..3` of `qsa_nax_probe_shared` without disturbing dense NAX.
- On CUDA an IQ4_NL table is pinned host memory read by `ple_gather.cu` (`loadCuda`), RAM no gate gets back: auto takes
  the Metal arm's room test (`chooseCudaArm`), since Linux bills weights and prompts against host RAM; table + 8 GB alone
  left prompts refused. Guard: `ple gpu CUDA arm gate`.
- A host read inside the layer loop is a GPU barrier: PLE defers (`ple_defer` + `flushDeferredPle`) and claims its
  spec slot at build time; the GPU arm settles its n-gram history at the NEXT forward.
- PLE read path is calibrated on the inference thread before and after warming, median of 5 (`calibrateArm`); a cold
  32 GB mmap is a serial SSD fault (`PrefetchPool`, `startWarm`); the arm choice (`--ple-gpu` / `--no-ple-gpu` / auto) gates the no-copy wrap BEFORE wrapping.
- Residual stream is bf16; the f32 fixture is the MATH oracle (`MLX_SERVE_DIAG=qwen4-stream-f32`); `qwen4 fixture bf16` pins
  streams at 0.999. GDN state + gate in f32 (`MLX_SERVE_GDN_STATE_F32=0` = bf16), its own SSD namespace.
- Tiny MoE oracles tie everywhere: fixtures dump the reference's own margins; `Qwen4Ties` acquits by those.
- MTP head state is a `Qwen4MtpState` swapped onto the module (`qwen4MtpActivate` before EVERY head touch); the head
  projects only the consumed row, and concurrent MTP slots share one batched head + verify pass (`runBatchedMtpHeadTick`).
- Check tensor splits on whole expert widths, and bind collectives with `dist_shard.size` after `applyShard`: splitting
  the local widths again leaves rank 0 running alone, silently.
- A fast path keyed on one pack's quant layout is silent on another's: new pack layout => `tests/qwen4_engagement.sh`.
- A GGUF (`--mlx-gguf`, arch `qwen4exp`) loads affine-coded blocks as affine g32 (`sdk/quant/gguf/affine.zig`), so these
  kernels serve it (the grouped-verify arms keyed on 4-bit g64 still decline it); the table reads in place; its
  `mtp-*.gguf` head loads in our packs' head layout (experts 4-bit g64, the rest 8-bit g64: `requantHead`).
  Qwen4-35B-A3B's set (unsloth, 2 shards): the PLE table is the whole second shard, read in place from the page cache
  (never VRAM; same bytes in every quant, so a second quant's dir can symlink it); llama.cpp's fused `hc_*_down_inject`,
  `attn_qkv_gate` and `ssm_beta_alpha` split by rows at load (`qwen4exp.fused`); its own MTP block (`blk.<n_layers>`)
  is skipped. Fits a 16 GB card at 16k context: UD-IQ2_XXS and UD-IQ2_S (trunk 11 / 14 GB).
- Decode is kernel-time and dispatch bound: a kernel that replaces ONE dispatch loses to MLX's qmv; rows per simdgroup
  is an occupancy decision (sweep in situ). Meters: `tests/fwd_ubench.sh`, `MLX_SERVE_DIAG=step-trace`.

- MTP specifics: the head projects only the consumed row (`Qwen4MtpProject`) and rides the slot's M-RoPE table on image turns; the grouped-expert NAX tile is a LOSS; solo greedy rounds pad the head history and pre-draft lazily, lagging one round at auto depth BY DESIGN.

## Nulls (measured, reverted)

One-expert gather kernels for the shared expert, tail ops folded into down+reduce, the uv hc kernel at one row,
`mlx_depends` ordering of the q projection, top-k inside gate+up.
