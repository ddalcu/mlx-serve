#!/usr/bin/env python3
"""Oracle for dense Qwen4 on the qwen4_exp plugin: a TINY random transformers `Qwen4ForCausalLM`, saved as mlx-vlm
saves it (`language_model.*` keys, conv1d `[C, K, 1]`, zero-centered norms, no norm marker, no n-gram table), and the
reference's f32 logits from the same bf16 weights: full prefill, the prefill's last row, a stepwise decode past the
QSA budget.

  venv/bin/python tests/dump_qwen4_dense_fixture.py --out ~/claude-tmp/qwen4-dense
  QWEN4_DENSE_MODEL=~/claude-tmp/qwen4-dense/pack QWEN4_DENSE_FIXTURE=~/claude-tmp/qwen4-dense/fixture.safetensors \\
      zig build test -Dtest-filter="qwen4 dense fixture"

The venv needs torch and a transformers that carries `models/qwen4` (main, December 2026).
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from safetensors.numpy import save_file
from safetensors.torch import save_file as save_torch

LAYERS = 8
TINY = dict(
    vocab_size=128, hidden_size=64, num_hidden_layers=LAYERS, intermediate_size=128,
    layer_types=["indexed_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(LAYERS)],
    num_attention_heads=4, num_key_value_heads=2, head_dim=32, hc_count=4, hc_lowrank=16,
    linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=64, linear_value_head_dim=64,
    linear_conv_kernel_dim=4, indexer_n_heads=2, indexer_kv_heads=1, indexer_head_dim=16, indexer_budget=8,
    indexer_compress_ratio=4, rms_norm_eps=1e-6, hidden_act="silu", output_gate_type="sigmoid",
    rope_parameters={"rope_theta": 10000.0, "rope_type": "default", "partial_rotary_factor": 0.25,
                     "mrope_section": [2, 1, 1], "mrope_interleaved": True},
    max_position_embeddings=4096, bos_token_id=1, eos_token_id=1, tie_word_embeddings=False, attention_bias=False,
)
T_PREFILL = 14
T_DECODE = 6


def make_model():
    from transformers.models.qwen4.configuration_qwen4 import Qwen4TextConfig
    from transformers.models.qwen4.modeling_qwen4 import Qwen4ForCausalLM
    cfg = Qwen4TextConfig(**TINY)
    cfg._attn_implementation = "eager"
    torch.manual_seed(7)
    m = Qwen4ForCausalLM(cfg).float().eval()
    with torch.no_grad():
        for n, p in m.named_parameters():
            if p.dim() >= 2:
                p.normal_(0, 0.05)
            elif n.endswith("A_log"):
                p.uniform_(-2.0, 0.5)
            else:
                p.normal_(0, 0.2)  # dt_bias and the zero-centered norms
        # The reference runs the bf16 weights the pack stores.
        for p in m.parameters():
            p.copy_(p.to(torch.bfloat16).float())
    return m


def mlx_vlm_key(k):
    return "language_model.lm_head.weight" if k == "lm_head.weight" else "language_model." + k


def first_cache(out):
    return out.past_key_values if getattr(out, "past_key_values", None) is not None else out.cache


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    out = Path(os.path.expanduser(ap.parse_args().out))
    pack = out / "pack"
    pack.mkdir(parents=True, exist_ok=True)
    m = make_model()

    sd = {}
    for k, v in m.state_dict().items():
        v = v.to(torch.bfloat16)
        if k.endswith("conv1d.weight"):
            v = v.movedim(2, 1)  # mlx-vlm's sanitize: [C, 1, K] -> [C, K, 1]
        sd[mlx_vlm_key(k)] = v.contiguous()
    save_torch(sd, str(pack / "model.safetensors"), metadata={"format": "mlx"})
    text = dict(TINY, model_type="qwen4_text")
    (pack / "config.json").write_text(json.dumps({"model_type": "qwen4", "text_config": text, "tie_word_embeddings": False}, indent=1))

    T = T_PREFILL + T_DECODE
    torch.manual_seed(3)
    ids = torch.randint(2, TINY["vocab_size"], (1, T))
    with torch.no_grad():
        full = m(input_ids=ids, use_cache=False).logits[0]
        pre = m(input_ids=ids[:, :T_PREFILL], use_cache=True)
        cache = first_cache(pre)
        dec = []
        for t in range(T_PREFILL, T):
            step = m(input_ids=ids[:, t:t + 1], past_key_values=cache, use_cache=True)
            cache = first_cache(step)
            dec.append(step.logits[0, -1])
    dec = torch.stack(dec)
    save_file({
        "input_ids": ids[0].numpy().astype(np.int32),
        "logits_full": full.numpy().astype(np.float32),
        "logits_prefill_last": pre.logits[0, -1].numpy().astype(np.float32),
        "logits_decode": dec.numpy().astype(np.float32),
    }, str(out / "fixture.safetensors"))
    gap = (dec - full[T_PREFILL:]).abs().max().item()
    print(f"wrote {pack} and {out / 'fixture.safetensors'}; reference stepwise-vs-full max|d| = {gap:.2e}")


if __name__ == "__main__":
    main()
