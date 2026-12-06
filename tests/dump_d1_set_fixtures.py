#!/usr/bin/env python3
"""Reference rows for d1-2B's set attention (mlx-vlm's `d1_lfm3_vl.d1.set_masks` and `D1.d1_hidden_batch`), f32 on
the CPU over the lfm3 plugin's tiny pack (`src/plugins/lfm3/fixtures/tiny`, sliding window 4):

- `packed`: a state of 6 tokens and two questions of 4: full layers let the state and each question see each other
  (not the other question), sliding layers stay causal within the window, conv layers causal.
- `lone`: the state and one question: full layers attend every token (no mask).

Writes each row's final-normed hidden states as raw little-endian f32 and `rows.json` (ids, state length, groups),
for `src/plugins/d1/set.zig`'s set attention test.

  <venv with mlx-vlm>/bin/python -I tests/dump_d1_set_fixtures.py src/plugins/lfm3/fixtures/tiny src/plugins/d1/fixtures/set
"""
import json
import sys
from pathlib import Path

import mlx.core as mx
from mlx_vlm.models.d1_lfm3_vl.d1 import set_masks
from mlx_vlm.models.lfm3 import lfm3 as ref_lfm3
from mlx_vlm.models.lfm3.config import ModelConfig

ROWS = {
    "packed": {"ids": [1, 17, 42, 125, 3, 99, 7, 80, 64, 5, 122, 31, 77, 40], "state_len": 6, "groups": [-1] * 6 + [1] * 4 + [2] * 4},
    "lone": {"ids": [1, 17, 42, 125, 3, 99, 7, 80, 64, 5], "state_len": 6, "groups": [-1] * 6 + [1] * 4},
}


def hidden(model, window, row):
    backbone = model.language_model.model
    ids = row["ids"]
    h = backbone.embed_tokens(mx.array([ids]))
    masks = set_masks(len(ids), row["state_len"], row["groups"], window)
    for layer in backbone.layers:
        mask = masks[layer.layer_type]
        sliding = window if layer.layer_type == "sliding_attention" and mask is None else None
        h = layer(h, mask, sliding_window=sliding)
    return backbone.embedding_norm(h)[0]


def main():
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    mx.set_default_device(mx.cpu)
    config = json.loads((src / "config.json").read_text())
    model = ref_lfm3.Model(ModelConfig(**{k: v for k, v in config.items() if k in ModelConfig.__dataclass_fields__}))
    model.load_weights(str(src / "model.safetensors"))
    for name, row in ROWS.items():
        rows = hidden(model, int(config["sliding_window"]), row).astype(mx.float32)
        mx.eval(rows)
        (out / f"{name}_hidden.f32").write_bytes(bytes(memoryview(rows)))
        print(f"{name}: {tuple(rows.shape)}")
    (out / "rows.json").write_text(json.dumps(ROWS))


if __name__ == "__main__":
    main()
