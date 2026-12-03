# Accelerator plugins

An accelerator (`abi/accel.zig`, manifest kind `accel`) serves a model's inexact paths beside the built-in plugin that
serves the model: lossy ones (int8 math, a quantized trunk) and order-class ones (the same math in another order). The
model stays exact. It calls the accelerator only at its own sites, only on the device class it names, and runs its own
code wherever a site is null, the call is declined (`unsupported`), or no accelerator is loaded.

- **Claim.** `claims(model_type, config_json)`: the highest claim serves; two equal claims serve neither (logged).
- **Bill.** `bill(geometry, config_json, settings_json)` joins the model's resident bill. When the load does not fit,
  the host declines it (`"accel":false` in the load settings): the accelerator opens with `LoadCtx.declined` set and
  serves only the sites that hold no memory.
- **Load.** `open` runs before the model's weights (so `dense` can answer while they load), `attach` after them
  (`LoadCtx.lend` lends each weight of the geometry, borrowed), `close` at unload.
- **Schedules.** `schedules(config_json)`, read at parse: order-class schedules the model runs on the accelerator's ask.
  The host applies them to the parse's caps (`engines/mlx/plugin/config.zig` `parseWithAccel`); a model's
  `config.zig` declares none of them.
- **Sites.** Each takes the load's state and the caller's stream; a site answers with new arrays or declines.

## Inkling 2 (`src/plugins/inkling2/accel.zig`)

Every site runs only on NAX (`kernels.takes(.accel_*)`) and only on a prompt's rows: past 32 rows for `attn_read`, past 64
for the sites that read rows (`gates`, `project`, `experts`). Decode, verify and batched
slots reach no row site; `dense` changes the weights every forward reads, and `markov` the drafts.

| Site | Where | What the accelerator returns |
|---|---|---|
| `attn_read` | `kernels.relativeWith`, a prompt's read | the read `[1, S, H, 128]`, ungated |
| `gates` | `kernels.gateAt`, a looped layer's message gates | `[n, S, D]` f32 |
| `project` | `kernels.preAt` (q, k, v, the conv taps), `oRows` (o) | each slot's rows `[..., N]` |
| `experts` | `kernels.expertsWithConsts` | the down rows `[n, 1, D]` of the sorted pairs |
| `dense` | `plugin.At.denseOf`, a dense trunk tensor at load | MLX's affine layout, or the tensor stays dense |
| `markov` | `draft.Drafter.markov`, a greedy block | the block's tokens and confidences |
| `Schedules.prompt_tail` | the host's parse (`Caps.folds_prompt_tail`), `plugin.promptHead` | the tail rides the last chunk |

Slots (`Shape.slot`, per layer unless noted): 0-6 the trunk projections in `layers.TrunkSlot` order (`q4`, `kv`, `k`, `v`,
`k_dyn`, `v_dyn`, `o`; `n` the unpadded rows); 7 the gate_up bank (`n` = 2 x intermediate, `k` = hidden, `experts`); 8
the down bank (`n` = hidden, `k` = intermediate); 9 the bundled drafter's Markov fold (layer 0, `n` = vocab, `k` = rank)
and 10 its Markov RNN weight (layer 0, `n` = 3 x rank, `k` = 2 x rank + 2 x hidden). Slots 9 and 10 are billed, not
lent: the `markov` site carries those arrays. A biased, rotated, ternary, outside or GGUF projection is never lent.
