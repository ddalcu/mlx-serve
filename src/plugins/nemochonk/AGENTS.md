# nemochonk plugin

Owns Mistral 5 / NemoChonk (`mistral_large5`, `pixtral` wrapper carrying `mistral_large5` text config, and
raw Mistral consolidated `params.json` checkpoints with `hybrid_layer_pattern` + `gdp`), covering Nano 95B-A7B and
Flash 422B-A24B (text-only and multimodal Pixtral Vision). Also mlx-lm's `nemochonk` layout (ml-explore/mlx-lm#2203):
`model.layers.<block>.*` names, wide-residual factors stored resolved, MTP as `mtp.layer.*`, vision under Mistral's names.
And oMLX's oQ export: `language_model.*` names, GDP/DSA projections fused (`wqkv_gate`, `w_decay_beta`, `qkv_proj`), affine
at the top level over MXFP4 `switch_mlp` banks, the head as `language_model.mtp.*`.

- **An mlx-lm pack stores GDP k/v/beta rows (and their conv rows) householder-major**: `gdpRowsFromMlxLm` /
  `convFromMlxLm` put them back head-major before fusion; loaded as stored, the recurrence reads the wrong heads.
- **Tensor ranks** cut GDP rows in head order before fusion and sum the shared and routed partials before the latent norm.
  Divide head counts only in the loaded model. The host checks the whole `Parsed` again to keep the ranks in lockstep.
  Rank zero alone loads the vision tower; every rank splices the image rows the host sends (`Caps.tensor_media`).
- **A tensor group copies drafts from the prompt only where layer 0 is GDP** (`tensor_follows_verify`): prompt lookup rolls
  back from that layer's `.state_seq`; without it it replays from before the verify, which a worker cannot follow.
- **The MTP head is cut like a trunk layer** (`tensor_drafts`, `config.rankHead`): it loads from the whole model's config, and
  its sums run in the trunk's order. Rank 0 also keeps the whole output layer (`draft_head`), which picks the drafts.
- **CUDA reads BF16 head weights directly for one row only**. Keep the F32 copy at load so cache planning budgets for multi-row verification.
- **An affine head's scales load as f32** (`f32HeadScales`): MLX's quantized matmul rounds through the scales' dtype,
  so bf16 scales give bf16 logits whatever `unemb_logits_in_fp32` says.

- **Config (`config.zig`, MLX-free)**: parses both raw Mistral `params.json` and adapted HF/MLX `config.json`, including
  optional `vision_encoder` / `multimodal.vision_encoder_args` / `vision_config` (setting `caps.images = true` and
  `placeholder_ids.image = 10` when present). Enforces `layer_naming_convention == "megatron"`, `ffn_type == "squared_relu"`,
  `nope == "nope"`, `gdp.n_qk_heads == gdp.n_v_heads`, `gdp.output_gate == "mamba2"`, `gdp.decay.activation == "softplus"`,
  `moe.shortcut_moe_pos1 == true`, and `moe.expert_latent_rms_norm == true`. Defaults Tekken v15 `bos = 1` / `eos = [2]`,
  `Parsed.chat` Mistral reasoning (`[THINK]...[/THINK]`), effort (`low`/`high`/`max`), tool (`[TOOL_CALLS]<name>[ARGS]{...}`),
  and sampling (`temperature = 1.0`, `top_p = 1.0`, `min_p = 0.005`).
- **Pixtral Vision (`vision.zig`)**: implements `abi.MediaHooks` (`prepare`, `tower`, `placeholder_rows`). Resizes RGB8 images
  aspect-preserving up to `max_image_size` (1540) rounded to `stride = patch_size * spatial_merge_size` (28) with Pillow bicubic
  (`qwen_vision.resizeInterleavedPil`) + CLIP normalization; emits `[IMG]` (10) / `[IMG_BREAK]` (12) / `[IMG_END]` (13) grids;
  runs `patch_conv` (OIHW->OHWI at load) -> `ln_pre` -> 2D interleaved RoPE bidirectional SwiGLU ViT -> `pre_mm_projector_norm` ->
  channel-major 2x2 `patch_merger` (`[nrows, ncols, D, m, m]`) -> `vision_language_adapter` (`GELU(tanh)`). `forwardSlot` splices
  projected embeddings at `image_token_id` positions via `sdk/vision/splice.zig` before wide-residual stream init.
- **Wide Residual (`wide_residual.zig`)**: `S = 3` streams; FP32 `sigmoid(read_logit)` readout before RMSNorm (`kernels.wideReadRms`);
  `2*sigmoid(write_logit)` write and `1 - max_forget * sigmoid(-retention_logit)` retention (`kernels.wideWrite`); optional `residual_in_fp32` (Flash).
- **CUDA GDP (`cuda.zig`)** keeps raw BF16 QKV history and post-update F32 checkpoints for rollback. Check every slot before writing any state.
- **GDP (`gdp.zig`)**: 6-in-1 fused dense input projection (`in_proj`) + precomputed `exp(A_log)` at load time, fused zero-copy
  strided FP32 depthwise causal Conv1d (`W = 4`) + SiLU + L2-norm (`kernels.gdpConvSiluL2`), pre-normalized Householder recurrence
  (`kernels.gdpHouseholderPrefill`, blocked-SRAM prefill for `T >= 16` + fast decode for `T < 16`; `kernels.gdpHouseholderPrenormSeq`
  on `Mode.verify` with `state_seq` capture), and fused strided multi-simdgroup gate-first `RMSNormGated(norm_before_gate=false, silu)`
  (`kernels.rmsNormGatedPostStrided`).
- **DSA (`dsa.zig`)**: NoPE Sparse MQA (`1` KV head, `head_dim = 256`) + Lightning Indexer (`q_input_norm` / `k_norm` LayerNorm with bias),
  5-in-1 fused dense input projection (`[wq|wk|wv|ix.wk|ix.weights_proj]`) at load time.
  Packs `[K, k_idx]` into `CacheOps.append` (`k_dim = head_dim + index_head_dim` on `.full` layers, `head_dim` on `.shared`/`.off`).
  Runs `sdk/blocks/attention/attn256.zig:fusedSdpa256Prefill` (or fused causal SDPA) when `T_all <= index_topk` or `sharing == .off`,
  and zero-materialization tiled `kernels.dsaIndexerScores` + `kernels.dsaSparseMqaPrefill` past `index_topk` (keeping `t == 1`
  `take_axis` + SDPA decode fast path).
- **FFN & Shortcut Latent MoE (`moe.zig`)**: non-gated `clamped_relu2(z, 16.0) = relu(16 * tanh(z / 16))^2` (`kernels.clampedRelu2`).
  Shortcut router reads pre-mixer `shortcut_in` in FP32 with `score` (Nano) or `logit` (Flash) bias space; weights always use unbiased `sigmoid(logits)`.
- **MXFP4 decode keeps MLX's one-row sum order** in both picks and runs. A lane reads 16 columns when K is a multiple of
  512 and 8 otherwise (`qmv_fast_k_alignment`). Random BF16 outputs rarely expose the wrong order. Guard with the cancellation test.
- **Dead-neuron compaction (`compact.zig`)**: where the dense banks leave the served context memory-bound (`LoadCtx.memoryBound`), an
  MXFP4 g32 routed layer with ≥10% dead channels (a W2 column all ±0) keeps only its live W1 rows and W2 columns
  (`weights.compactBanks`; an E8M0 NaN scale keeps it dense); elsewhere they stay dense, as compact costs a many-chat decode a
  third. A call reads them in place only where a dense layer does (`readsInPlace`); a wider one runs the dense layer's own path
  (expert runs up to 32 rows, 64 off NAX, then the sorted one; a quantized bank sorts even under 4 rows/expert, where the per-row fallback
  still walks an expert's duplicates adjacently for L2) over the routed experts, rebuilt dense per call: an in-place sum over 9-32
  rows moves the final embedding 3%.
- **Fused Metal Kernels (`kernels.zig`)**: `dsaSparseMqaPrefill`, `dsaIndexerScores`, `gdpConvSiluL2`, `gdpHouseholderPrefill`,
  `gdpHouseholderPrenormSeq`,
  `gdpHouseholder`, `wideReadRms`, `wideWrite`, `clampedRelu2`, `rmsNormGatedPostStrided` / `rmsNormGatedPost`, and
  `lmHeadBf16F32` (reads `[V, K]` BF16 weights directly into FP32 logits without a 3.22 GB FP32 head copy), all with exact MLX-ops fallbacks.
- **MTP (`mtp.zig`)**: implements `SpecHooks.head` (`abi.HeadHooks`) for in-checkpoint `mtp_*` speculative drafting
  (`depth = 3` sequential chaining on post-`mtp_norm` hidden state). Supports `megatron` (`mtp_norm_e`/`mtp_norm_h`) and
  `eagle` strategies, `mtp_linear(concat([e, h]))`, single-residual `mtp_layers.0` reusing `dsa.zig` (full indexer) +
  `moe.zig` (Shortcut Latent MoE with MXFP4 experts or dense FFN), and shared target `tok_embeddings` / `lm_head`.
  On target `Mode.verify`, `gdp.zig` captures `.conv_input` and `.state_seq` for zero-reforward partial-accept rollback.
- **Weights (`weights.zig`)**: `WeightHooks.keep_key` keeps vision tensors when `caps.images` is set and `mtp_*` tensors
  when `spec.mtp_layout != .none`, while always dropping fake-quantizer and `qscale_act` tensors and preserving
  `tok_embeddings.weight` and `mm_embeddings.tok_embeddings.weight`. Stacks per-expert packed OCP MXFP4 (`uint8 [N, K/2]`
  + `uint8 [N, K/32]` E8M0) via zero-copy `view(uint32)` into MLX `mxfp4` g32 `gatherExpertMm` banks; loads BF16, raw
  FP8+`qscale_weight` MXFP8, and MLX quantized packs.
- **Eval boundaries release scope pins**: a kept `mlx_array` handle pins its buffer past eval; `forwardSlot`
  calls `Scope.releaseExcept` (only the live wide stream survives a boundary) at every `eval_every` point, and
  results crossing the slot loop own out-of-scope handles. Guard: `nemochonk forward: an eval boundary releases earlier blocks' activations`.
- **DSA indexer tiles use child scopes**: escape only each tile's top-k result. Evaluate groups after child release past 128 MiB of score/fallback storage (including `H_idx` intermediates), and evaluate an oversized single tile immediately; otherwise the last group uses the block eval.
  Guards: `nemochonk dsa: tiled indexer parity matches independent 512-row passes on CPU`,
  `nemochonk dsa: fused tiled indexer parity matches independent 512-row passes`, and `nemochonk dsa: tiled indexer peak memory stays bounded`.
- **Proof (`proof_test.zig`)**: hermetic prefill==decode, batched==serial, Pixtral grid/placeholder, and GDP verify
  capture-rollback checks, plus parity against PyTorch vLLM goldens from `tests/dump_nemochonk_fixtures.py` (Nano, Flash,
  multi-image Vision, and MTP depth=3 + end-to-end speculative vs greedy decode).
