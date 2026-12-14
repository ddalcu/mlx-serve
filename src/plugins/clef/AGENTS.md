# clef

Cloudflare Clef decides all fields jointly on `POST /v1/decisions`. Clef-1 uses dense Qwen3.5 and Clef-2 uses
Qwen4-MoE. Both bind the registered trunk and use its optional Qwen3-VL tower and `joint_head.safetensors`.

## Files
- `plugin.zig`: the media table (through `sdk/decision/job.Single`, one request at a time) and the tiny pack.
- `config.zig`: claims by marker (`joint_head_config.json`), bills.
- `clef.zig`: the rendering (sorted-key JSON, the system/suffix prompt), images, the trunk readout, the joint head.
- `http_test.zig`: the live HTTP suite (`CLEF_HTTP_URL`).

## Request contract
`{"state", "questions": {id: {"type": choice|score|noul, "instructions", "criteria"}}}` (`sdk/decision/job.zig`) plus `truncate` (bool, default true; checked before the rest) and `images` (up to 16
base64 images or data URLs; remote URLs, `videos` and `media_kwargs` are refused by name). The context is
`min(16384, max_input_tokens)`; past it the refusal names the limit.

## Rules
- Clef-2 gathers mapped n-grams on the host and declines extra int8 banks on its own binding. The media bill excludes both copies.
- Clef-2 defaults instructions to the field ID only for null and empty strings. Clef-1 defaults all falsy values.
- The head runs bf16 (cast at load); its geometry is checked against `joint_head_config.json` before any allocation.

## Fixtures
- `conformanceFixture`: `sdk/testing/tiny_qwen35` (no tower) and a joint head at 32, one routing + one decoder layer.
- The Clef-2 test binds `qwen4_exp/fixture.zig` with a byte-level tiktoken vocabulary and the same tiny head geometry.
- Reference: `clef: live joint head agrees with the published MLX loader` (env-gated in `clef.zig`).
- `tests/test_clef2_decisions.sh` checks the BF16 Cloudflare reference on a ready model. Only a dedicated server should use `CLEF_MANAGE_MODEL=1`.
