#!/usr/bin/env python3
"""Engine oracle for Ministral 3 (`model_type: mistral3` around a `ministral3` language model) on a TINY random model.

Builds a random Ministral 3 in the release's layout (mistralai/Ministral-3-8B-Instruct-2512-BF16: the language model
under `language_model.model.`, its head at `language_model.lm_head`, a vision tower and projector beside it), runs mlx-lm's
`mistral3` model in f32 on the CPU, and writes the bf16 pack plus its logits. The rope window is 8 tokens, so 40
tokens cross YaRN's window and four steps of the query temperature (`llama_4_scaling_beta`). `logits_no_temp` is the
same model with beta 0 (0.5 in the fixture, to make the step visible): the served model must sit closer to
`logits_full` than to it.

  ~/claude-tmp/mlxlm-venv/bin/python tests/dump_ministral3_fixtures.py --out ~/claude-tmp/ministral3-tiny
  MINISTRAL3_MODEL=~/claude-tmp/ministral3-tiny/pack-bf16 MINISTRAL3_FIXTURE=~/claude-tmp/ministral3-tiny/fixture-bf16.safetensors \\
      zig build test -Dtest-filter="ministral3 fixture"
"""

import argparse
import copy
import json
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm.models import mistral3

TEXT = {
    "model_type": "ministral3",
    "hidden_size": 128,
    "intermediate_size": 256,
    "num_hidden_layers": 3,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 32,
    "vocab_size": 256,
    "rms_norm_eps": 1e-5,
    "hidden_act": "silu",
    "max_position_embeddings": 512,
    "rope_parameters": {
        "rope_type": "yarn",
        "type": "yarn",
        "factor": 4.0,
        "original_max_position_embeddings": 8,
        "beta_fast": 32.0,
        "beta_slow": 1.0,
        "mscale": 1.0,
        "mscale_all_dim": 1.0,
        "llama_4_scaling_beta": 0.5,
        "rope_theta": 10000.0,
    },
    "sliding_window": None,
}
CONFIG = {
    "architectures": ["Mistral3ForConditionalGeneration"],
    "model_type": "mistral3",
    "tie_word_embeddings": False,
    "text_config": TEXT,
    "vision_config": {"model_type": "pixtral", "hidden_size": 32, "num_hidden_layers": 1, "patch_size": 14},
    "image_token_index": 10,
}
T = 40


def random_weights(rng):
    c = TEXT
    d, hd, h, kv, inter = c["hidden_size"], c["head_dim"], c["num_attention_heads"], c["num_key_value_heads"], c["intermediate_size"]
    w = {}

    def lin(name, out, inp):
        w[name] = rng.standard_normal((out, inp), dtype=np.float32) * inp**-0.5

    def norm(name):
        w[name] = 1.0 + 0.1 * rng.standard_normal(d, dtype=np.float32)

    lm = "language_model.model"
    w[f"{lm}.embed_tokens.weight"] = rng.standard_normal((c["vocab_size"], d), dtype=np.float32)
    norm(f"{lm}.norm.weight")
    lin("language_model.lm_head.weight", c["vocab_size"], d)
    for i in range(c["num_hidden_layers"]):
        p = f"{lm}.layers.{i}"
        norm(f"{p}.input_layernorm.weight")
        norm(f"{p}.post_attention_layernorm.weight")
        lin(f"{p}.self_attn.q_proj.weight", h * hd, d)
        lin(f"{p}.self_attn.k_proj.weight", kv * hd, d)
        lin(f"{p}.self_attn.v_proj.weight", kv * hd, d)
        lin(f"{p}.self_attn.o_proj.weight", d, h * hd)
        lin(f"{p}.mlp.gate_proj.weight", inter, d)
        lin(f"{p}.mlp.up_proj.weight", inter, d)
        lin(f"{p}.mlp.down_proj.weight", d, inter)
    # The tower and projector the text model never reads.
    w["vision_tower.patch_conv.weight"] = rng.standard_normal((32, 3, 14, 14), dtype=np.float32)
    w["multi_modal_projector.linear_1.weight"] = rng.standard_normal((d, 32), dtype=np.float32)
    return {k: mx.array(v).astype(mx.bfloat16).astype(mx.float32) for k, v in w.items()}


def reference_logits(config, weights, ids):
    model = mistral3.Model(mistral3.ModelArgs.from_dict(copy.deepcopy(config)))
    model.load_weights(list(model.sanitize(dict(weights)).items()), strict=True)
    logits = model(mx.array(ids)[None])
    mx.eval(logits)
    return logits[0].astype(mx.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=3)
    args = ap.parse_args()
    mx.set_default_device(mx.cpu)
    rng = np.random.default_rng(args.seed)
    out = Path(args.out).expanduser()
    weights = random_weights(rng)
    ids = rng.integers(3, TEXT["vocab_size"], size=T).astype(np.int32)

    logits = reference_logits(CONFIG, weights, ids)
    plain = copy.deepcopy(CONFIG)
    plain["text_config"]["rope_parameters"]["llama_4_scaling_beta"] = 0.0
    no_temp = reference_logits(plain, weights, ids)

    pack = out / "pack-bf16"
    pack.mkdir(parents=True, exist_ok=True)
    (pack / "config.json").write_text(json.dumps(CONFIG, indent=2))
    (pack / "generation_config.json").write_text(json.dumps({"bos_token_id": 1, "eos_token_id": 2}))
    mx.save_safetensors(str(pack / "model.safetensors"), {k: v.astype(mx.bfloat16) for k, v in weights.items()})
    mx.save_safetensors(
        str(out / "fixture-bf16.safetensors"),
        {"input_ids": mx.array(ids), "logits_full": logits, "logits_no_temp": no_temp},
    )
    a = np.array(logits)
    b = np.array(no_temp)
    cos = (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1))
    print(f"wrote {out}: {T} tokens, logits {tuple(logits.shape)}; beta 0 vs 0.5: rows 0-7 cos {cos[:8].min():.6f}, rows 8+ min cos {cos[8:].min():.5f}")


if __name__ == "__main__":
    main()
