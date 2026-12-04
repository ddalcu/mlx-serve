#!/usr/bin/env python3
"""Qwen/Qwen4-35B-A3B (qwen4_moe) bf16 -> imatrix-calibrated MLX pack (iQ-MLX), through
tests/convert_qwen38_flash_next.py (same trunk, same layout: `language_model.*`, folded norms, external
`ngram_table.bin`, vision appended bf16 by `--add-vision`). What differs for Qwen4:

- the routers (`mlp.gate`, 256 rows here) stay bf16, as in every released Qwen4 pack (the fused router reads bf16);
- `--alloc` covers EVERY layer (tests/qwen4_iq_allocate.py pins the tail itself); the MTP head's experts take
  `--mtp-expert-bits` (group 64);
- `--nonexpert-bits` / `--lmhead-bits` / `--embed-bits` set the projections, the output head and the embedding;
  `--widths sub=bits,...` overrides the projections whose name contains `sub`;
- the tokenizer, template and generation config come from `--tok` (the bf16 release ships tiktoken only);
- config.json lists every quantized module whose width is not the default 4-bit g64 (mlx-lm's per-module entries:
  2-bit g128 and 4-bit g64 share a geometry, so a reader without them guesses). `--fix-config --src <bf16> --dst
  <pack>` writes them into a pack converted before.

  venv/bin/python -I tests/convert_qwen4_iq.py --src ~/.mlx-serve/models/Qwen/Qwen4-35B-A3B --tok <8-bit pack> \
      --dst <pack> --imatrix im.safetensors --alloc alloc.json --mtp-expert-bits 8 --embed-bits 8
  venv/bin/python -I tests/convert_qwen38_flash_next.py --add-vision --src <bf16 dir> --dst <pack>
"""

import json
import os
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import convert_qwen38_flash_next as fn  # noqa: E402

TOK_FILES = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json",
             "vocab.json", "merges.txt", "LICENSE", "preprocessor_config.json", "video_preprocessor_config.json")


def take(flag, default, cast=str):
    if flag in sys.argv:
        i = sys.argv.index(flag)
        v = sys.argv[i + 1]
        del sys.argv[i:i + 2]
        return cast(v)
    return default


def module_widths(src, dst):
    """{module: {bits, group_size}} for each quantized tensor of `dst` off the default 4-bit g64, its input width read
    from the bf16 checkpoint `src` (routed experts: the fused `experts.gate_up_proj` / `down_proj` banks)."""
    def headers(d):
        out = {}
        for f in sorted(Path(d).glob("*.safetensors")):
            h, _ = fn.read_header(str(f))
            out.update({k: m for k, m in h.items() if k != "__metadata__"})
        return out

    in_dim = {}
    for k, m in headers(src).items():
        k = re.sub(r"^model\.language_model\.", "language_model.model.", k)
        k = re.sub(r"^(lm_head|mtp)\.", r"language_model.\1.", k)
        k = k.replace(".experts.gate_up_proj", ".switch_mlp.gate_proj.weight").replace(".experts.down_proj", ".switch_mlp.down_proj.weight")
        in_dim[k] = m["shape"][-1]
        if k.endswith(".switch_mlp.gate_proj.weight"):
            in_dim[k.replace(".gate_proj.", ".up_proj.")] = m["shape"][-1]
    pack, out = headers(dst), {}
    for k, m in pack.items():
        if not k.endswith(".scales") or (k[:-len(".scales")] + ".weight") not in in_dim:
            continue
        base = k[:-len(".scales")]
        n = in_dim[base + ".weight"]
        bits, gs = pack[base + ".weight"]["shape"][-1] * 32 // n, n // m["shape"][-1]
        if (bits, gs) != (4, 64):
            out[base] = {"bits": bits, "group_size": gs, "mode": "affine"}
    return out


def write_widths(src, dst):
    cfg = json.loads((dst / "config.json").read_text())
    q = {**cfg["quantization"], **module_widths(src, dst)}
    cfg["quantization"] = cfg["quantization_config"] = q
    (dst / "config.json").write_text(json.dumps(cfg, indent=2))
    return sum(isinstance(v, dict) for v in q.values())


def main():
    if "--fix-config" in sys.argv:
        src, dst = (Path(os.path.expanduser(take(f, None))) for f in ("--src", "--dst"))
        print(f"{dst}: {write_widths(src, dst)} per-module entries")
        return 0
    tok = take("--tok", None)
    mtp_bits = take("--mtp-expert-bits", 8, int)
    lmhead_bits = take("--lmhead-bits", None, int)
    # "--widths linear_attn.=6,self_attn.=6": the first matching name substring sets a projection's bits (group 64)
    widths = [(k, int(v)) for k, v in (kv.split("=") for kv in take("--widths", "", str).split(",") if kv)]
    base_width_for = fn.width_for

    def width_for(name, shape, nonexpert_bits=8, embed_bits=4):
        if name.endswith(".mlp.gate.weight"):
            return None
        if name.endswith("lm_head.weight") and lmhead_bits:
            return (lmhead_bits, 64) if lmhead_bits < 16 else None
        hit = None if ".mtp." in name else next((b for k, b in widths if k in name), None)   # the MTP head keeps --nonexpert-bits
        if hit is not None and base_width_for(name, shape, hit, embed_bits) is not None:
            return (hit, 64) if hit < 16 else None
        return base_width_for(name, shape, nonexpert_bits, embed_bits)

    def expert_width(name, role, args, n_layers):
        if ".mtp." in name:
            return mtp_bits, 64
        a = args.alloc[f"layers.{re.search(r'.layers.(\d+).', name).group(1)}.{role}"]
        return a["bits"], a["group_size"]

    src = Path(os.path.expanduser(sys.argv[sys.argv.index("--src") + 1]))
    tc = json.loads((src / "config.json").read_text())["text_config"]
    ngram_dim = tc["ple_embed_dim"] // ((tc["ngram_size"] - 1) * tc["heads_per_ngram"])

    class NgramTable(fn.NgramTable):   # the base hard-codes Flash Next's row width (160) on resume
        def __init__(self, path, rows, bits, gs, dim):
            super().__init__(path, rows, bits, gs, ngram_dim)

    fn.width_for, fn.expert_width, fn.NgramTable = width_for, expert_width, NgramTable
    dst = Path(os.path.expanduser(sys.argv[sys.argv.index("--dst") + 1]))
    rc = fn.main()
    if rc:
        return rc
    for f in TOK_FILES:
        if tok and (Path(tok) / f).exists():
            shutil.copy2(Path(tok) / f, dst / f)
    cfg = json.loads((dst / "config.json").read_text())
    cfg["eos_token_id"] = json.loads((Path(tok) / "config.json").read_text()).get("eos_token_id", cfg["text_config"]["eos_token_id"])
    (dst / "config.json").write_text(json.dumps(cfg, indent=2))
    write_widths(src, dst)
    (dst / "README.md").unlink(missing_ok=True)   # the Flash Next card; this pack gets its own
    return 0


if __name__ == "__main__":
    sys.exit(main())
