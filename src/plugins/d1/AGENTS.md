# d1

LiquidAI d1 typed decisions on `POST /v1/decisions`: the answer is a softmax over each option's token group at its
answer slot; no new weights. D1-3B (bf16, the card's own layout, an LFM2-VL trunk) and d1-2B / d1-Omni-2B (MLX packs
in mlx-vlm's layout, an LFM3 trunk, `d1_attention: set`). Oracles: `tests/dump_d1_fixtures.py` (D1-3B),
`tests/dump_d1_set_fixtures.py` (set attention on lfm3's tiny pack), mlx-vlm's `d1_lfm3_vl` (d1-2B's prompt).

## Files
- `plugin.zig`: the media table (through `sdk/decision/job.Single`, one request at a time) and the tiny pack.
- `config.zig`: claims by marker (root `config.json` `auto_map` names one of the cards' `D1Model`s; app twin
  `DownloadManager.markerModelType`), bills.
- `d1.zig`: the questions, the prompt (state block, question text, option codes), the readout groups, the answers,
  the engine (both variants).
- `set.zig`: d1-2B's set mask and row forward, calibration, number grids, `plain` escaping, slot markers.

## Request contract
`{"state", "questions": {id: {"type", "instructions", "criteria"}}}` (`sdk/decision/job.zig`); noul, choice, score on
both; d1-2B adds `"multiple": true` on a choice and `number` with a `range` (estimate). `text`, `date`, `box(es)`, a
number read without a range, and `images`/`audio`/`video` are refused by name.

## Rules
- D1-3B: the state runs once (`dtrunk.scoreBranches`); each question from its snapshot, read at the LM head.
- d1-2B: the state and up to `d1_set_size` questions share ONE row. `mask_add` reaches the full layers only
  (`Forward.mask_add_global_only`): sliding layers keep their causal band, conv layers stay causal. A lone question
  gets no mask (bidirectional), as the reference does. The state reads the questions, so nothing is cached across rows.
- d1-2B reads through `calibration.json`: a temperature per bucket on noul/choice/score, tables on typed answers.
- A caller's special-token text is broken with U+200B (`plain`), as the reference does; never tokenized as a special.
- Option codes need single tokens (a letter and its spaced form, digits, yes/no): a tokenizer without them is refused
  by name (`D1NoSingleToken`), never answered from a multi-token readout.
- A torchao int8 pack (`quantization_config` without MLX's `quantization`) is refused by name.

## Fixtures
- `conformanceFixture`: two LFM2 layers (gated conv, attention) at 128 under an LFM2-VL config with D1-3B's
  `auto_map`, byte tokenizer; choice and score questions (bytes hold no single-token "yes").
- `fixtures/set/`: a packed and a lone row's hidden states from mlx-vlm's set masks over lfm3's tiny pack.
