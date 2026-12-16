# clef

Cloudflare Clef joint schema decisions on `POST /v1/decisions`, matching the mlx-community MLX packs: a dense qwen3_5
trunk (+ its Qwen3-VL tower when the pack ships one) and the joint head (`joint_head.safetensors`), every field of a
schema decided jointly.

## Files
- `plugin.zig`: the media table (through `sdk/decision/job.Single`, one request at a time) and the tiny pack.
- `config.zig`: claims by marker (`joint_head_config.json`), bills.
- `clef.zig`: the rendering (sorted-key JSON, the system/suffix prompt), images, the trunk readout, the joint head.
- `http_test.zig`: the live HTTP suite (`CLEF_HTTP_URL`).

## Request contract
`{"state", "questions": {id: {"type": choice|score|noul, "instructions", "criteria"}}}` (`sdk/decision/job.zig`) plus `truncate` (bool, default true; checked before the rest) and `images` (up to 16
base64 images or data URLs; remote URLs, `videos` and `media_kwargs` are refused by name).
`max_length` covers the full input. Its default and ceiling are the joint head's 16,384 tokens, reduced by a lower
server limit or a shorter `max_position_embeddings`.
Only the state tail may be dropped. A cut adds `usage.truncated_tokens` and one warning. Refusals name the effective limit.

## Rules
- Only a dense qwen3_5 trunk (no MoE, no Hadamard pack) is served; anything else is refused by name.
- The head runs bf16 (cast at load); its geometry is checked against `joint_head_config.json` before any allocation.

## Fixtures
- `conformanceFixture`: `sdk/testing/tiny_qwen35` (no tower) and a joint head at 32, one routing + one decoder layer.
- Reference: `clef: live joint head agrees with the published MLX loader` (env-gated in `clef.zig`).
