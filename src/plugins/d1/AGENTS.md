# d1

LiquidAI d1 typed decisions on `POST /v1/decisions`: the answer is a softmax over each option's token group at its
answer slot; no new weights. D1-3B (bf16 in the card's own layout, fp16 and 8-bit MLX packs; an LFM2-VL trunk) and
d1-2B / d1-Omni-2B (MLX packs in mlx-vlm's layout, an LFM3 trunk, `d1_attention: set`). Oracles: `tests/dump_d1_fixtures.py` (D1-3B),
`tests/dump_d1_set_fixtures.py` (set attention on lfm3's tiny pack), mlx-vlm's `d1_lfm3_vl` (d1-2B's prompt).

## Files
- `plugin.zig`: the media table (through `sdk/decision/job.Single`, one request at a time) and the tiny pack.
- `config.zig`: claims by marker (root `config.json` `auto_map` names one of the cards' `D1Model`s; app twin
  `DownloadManager.markerModelType`), bills.
- `d1.zig`: the questions, the prompt (state block, question text, option codes), the readout groups, the answers,
  the engine (both variants).
- `pictures.zig`: D1-3B's pictures (cap, tiles, markup) and its tower, `../lfm2/vision.zig`.
- `set.zig`: d1-2B's set mask and row forward, calibration, number grids, `plain` escaping, slot markers.

## Request contract
`{"state", "questions": {id: {"type", "instructions", "criteria"}}}` (`sdk/decision/job.zig`); noul, choice, score on
both; d1-2B adds `"multiple": true` on a choice and `number` with a `range` (estimate). `text`, `date`, `box(es)`, a
number read without a range and `audio`/`video(s)` are refused by name. Both take up to 16 `images` (base64 or data
URIs); a pack whose weights hold no tower refuses them. Their headers are checked before any pixel is decoded
(200:1, 64 MP each, 128 MP a request); LiquidAI's reference has no such bound.

## Rules
- D1-3B: the state runs once (`dtrunk.scoreBranches`); each question from its snapshot, read at the LM head.
- D1-3B's pictures head the user turn, in the prefix every question shares. Their processor resamples BICUBIC
  (`processor_config.json` `resample: 3`) after a 1024x1024-pixel cap; LFM2-VL chat stays bilinear, so its
  `appendLfm2Tiles` is not reused. A null state beside pictures writes no `QUESTION:` header.
- d1-2B: the state and up to `d1_set_size` questions share ONE row. `mask_add` reaches the full layers only
  (`Forward.mask_add_global_only`): sliding layers keep their causal band, conv layers stay causal. A lone question
  gets no mask (bidirectional), as the reference does. The state reads the questions, so nothing is cached across rows.
- d1-2B reads through `calibration.json`: a temperature per bucket on noul/choice/score, tables on typed answers.
- A caller's special-token text is broken with U+200B (`plain`), as the reference does; never tokenized as a special.
- Option codes need single tokens (a letter and its spaced form, digits, yes/no): a tokenizer without them is refused
  by name (`D1NoSingleToken`), never answered from a multi-token readout.
- A torchao int8 pack (`quantization_config` without MLX's `quantization`) is refused by name.
- d1-2B's pictures run through lfm3's own `MediaHooks` (prepare at `d1_vision_max_pixels`, tower) once per request;
  their `<|vision_start|>` + rows + `<|vision_end|>` head the user turn, before the state (`media.Reader`). The trunk
  parses as `lfm3_vl` (tower, never Omni's speech stack) and loads the tower's weights, which the trunk's load skips.

## Fixtures
- `conformanceFixture`: two LFM2 layers (gated conv, attention) at 128 under an LFM2-VL config with D1-3B's
  `auto_map`, byte tokenizer; choice and score questions (bytes hold no single-token "yes").
- `visionFixture`: the same trunk with a one-layer f16 tower, the projector and the picture markers.
- `fixtures/set/`: a packed and a lone row's hidden states from mlx-vlm's set masks over lfm3's tiny pack.
