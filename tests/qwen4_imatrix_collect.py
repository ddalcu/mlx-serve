#!/usr/bin/env python3
"""Imatrix / held-out reference logits for Qwen4-35B-A3B (model_type qwen4_moe), on the exact bf16 checkpoint.

The layer-at-a-time pass of tests/qwen38_flash_next_imatrix_collect.py (same statistics contract, same held-out split,
same `--reference` npz), run on transformers' OWN Qwen4-MoE (>= 5.26: `Qwen4MoeTextConfig` over the qwen4_exp
modules, vectorized QSA). transformers 5.18's qwen4_exp is an older trunk: our engine agrees with it at only ~82%
top-1 on bf16, so it is not a reference for this model. Two steps, because the corpus builder needs pyarrow
(SWE-bench) and the 5.26 env may not have it:

  corpus    (any env with pyarrow) build and freeze the token windows: `--holdout` = the held-out tenth.
  run       (transformers >= 5.26) the pass, resumable in time-boxed pieces: after `--budget-min` minutes it saves
            its streams and statistics to `--state` and exits 3; the next call resumes. Exit 0 = output written.
            Adds the final mixer's projections and lm_head (input = the mixer's output) to the statistics.

  venv/bin/python -I tests/qwen4_imatrix_collect.py corpus --tok <8-bit pack> --out cal.pt [--holdout] [--max-tokens N]
  <venv with transformers >= 5.26>/bin/python -I tests/qwen4_imatrix_collect.py run --src <bf16 dir> --corpus cal.pt \
      --state <dir> --out im.safetensors        # or --reference ref.npz on the held-out corpus
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qwen38_flash_next_imatrix_collect as fn  # noqa: E402

PREFIX = fn.PREFIX


def corpus(args):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tok)
    seqs, composition, slice_of = fn.build_corpus(tok, args, holdout=args.holdout)
    torch.save({"seqs": seqs, "composition": composition, "slice_of": slice_of, "holdout": args.holdout}, args.out)
    print(f"{args.out}: {len(seqs)} sequences, {sum(len(s) for s in seqs)} tokens {composition}")
    return 0


def text_config(src):
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
    tc = dict(json.loads((Path(src) / "config.json").read_text())["text_config"])
    for k in ("model_type", "mtp", "dtype", "transformers_version"):
        tc.pop(k, None)
    cfg = Qwen4MoeTextConfig(**tc)
    cfg._attn_implementation = "sdpa"
    return cfg


def mixer_stats(args, tcfg, index, hidden, arrays, rows_meta, dev, M):
    """The final mixer's projections and lm_head (its input is the mixer's output), over every token."""
    torch.set_default_dtype(torch.bfloat16)
    with torch.device("meta"):
        mixer = M.Qwen4ExpTextGatedResidual(tcfg, use_combine=False)
    torch.set_default_dtype(torch.float32)
    mixer.to_empty(device=dev)
    mp = PREFIX + "hyper_connection_mixer."
    missing, unexpected = mixer.load_state_dict(fn.load_layer_state(args.src, index, mp, dev), strict=False)
    assert not missing and not unexpected, (missing, unexpected)
    stats = fn.Stats(dev)
    handles = fn.hook_linears(mixer, mp, stats)
    with torch.no_grad():
        for h in hidden:
            stats.observe("lm_head.weight", mixer(h.to(dev)))
    for hd in handles:
        hd.remove()
    for name, s in stats.acc.items():
        arrays[name] = (s / float(stats.rows[name])).cpu().numpy()
        rows_meta[name] = stats.rows[name]


def run(args):
    from safetensors import safe_open
    from safetensors.numpy import save_file
    from transformers.masking_utils import create_compression_mask, create_recurrent_attention_mask
    from transformers.models.qwen4_exp import modeling_qwen4_exp as M

    t0 = time.time()
    dev = torch.device(args.device)
    tcfg = text_config(args.src)
    index = json.loads((Path(args.src) / "model.safetensors.index.json").read_text())
    sdir = Path(os.path.expanduser(args.state))
    sdir.mkdir(parents=True, exist_ok=True)
    spath = sdir / "state.pt"
    if spath.exists():
        st = torch.load(spath, weights_only=False)
        print(f"resume at layer {st['next']}", flush=True)
    else:
        c = torch.load(args.corpus, weights_only=False)
        assert c["holdout"] == bool(args.reference), "--reference runs on the held-out corpus, statistics on the other"
        with safe_open(str(Path(args.src) / fn.shard_of(index, PREFIX + "embed_tokens.weight")), "pt", device="cpu") as fh:
            embed = fh.get_tensor(PREFIX + "embed_tokens.weight")
        st = {"next": 0, "seqs": c["seqs"], "composition": c["composition"], "slice_of": c["slice_of"],
              "total": sum(len(s) for s in c["seqs"]), "arrays": {}, "rows_meta": {},
              "hidden": [torch.nn.functional.embedding(s, embed)[None].repeat(1, 1, tcfg.hc_count) for s in c["seqs"]]}
        del embed
    seqs, hidden, arrays, rows_meta, total = st["seqs"], st["hidden"], st["arrays"], st["rows_meta"], st["total"]
    print(f"corpus: {len(seqs)} sequences, {total} tokens {st['composition']}", flush=True)
    rotary = M.Qwen4ExpTextRotaryEmbedding(tcfg).to(dev)

    def per_seq(i):   # Qwen4ExpTextModel.forward's masks and positions for one unpadded sequence, no cache
        ids = seqs[i][None].to(dev)
        L = ids.shape[1]
        probe = torch.empty(1, L, tcfg.hidden_size, device=dev, dtype=torch.bfloat16)
        pos = torch.arange(L, device=dev).view(1, 1, -1).expand(3, 1, -1)
        mask = create_compression_mask(config=tcfg, inputs_embeds=probe, attention_mask=None, cache=None)
        conv_mask = create_recurrent_attention_mask(config=tcfg, inputs_embeds=probe, attention_mask=None, cache=None)
        return ids, rotary(probe, pos), mask, conv_mask

    n_layers = tcfg.num_hidden_layers if args.layers is None else min(args.layers, tcfg.num_hidden_layers)
    while st["next"] < n_layers:
        if (time.time() - t0) / 60 > args.budget_min:
            torch.save(st, spath)
            print(f"budget spent: saved state at layer {st['next']} ({(time.time()-t0)/60:.1f} min)", flush=True)
            return 3
        li = st["next"]
        tl = time.time()
        lp = f"{PREFIX}layers.{li}."
        torch.set_default_dtype(torch.bfloat16)
        with torch.device("meta"):
            layer = M.Qwen4ExpTextDecoderLayer(tcfg, li)
        torch.set_default_dtype(torch.float32)
        ng = None
        if layer.ple is not None:
            ng = layer.ple.ple_embedding
            ng.ngram_embedding = fn.NgramGather(args.src, index, lp)
        layer.to_empty(device=dev)
        missing, unexpected = layer.load_state_dict(fn.load_layer_state(args.src, index, lp, dev), strict=False)
        assert not unexpected, unexpected
        assert not missing, missing
        if ng is not None:
            ng.ngram_heads_vocab_sizes.copy_(torch.tensor(ng.head_vocab_sizes))
            ng.ngram_heads_offsets.copy_(torch.tensor(ng.head_offsets))
        layer.eval()
        stats = fn.Stats(dev)
        ex = layer.mlp.experts
        E, H, I = ex.num_experts, ex.hidden_dim, ex.intermediate_dim
        gu_acc = torch.zeros(E, H, device=dev, dtype=torch.float32)
        dn_acc = torch.zeros(E, I, device=dev, dtype=torch.float32)
        erows = [0] * E
        handles = [] if args.reference else fn.hook_linears(layer, lp, stats)
        if not args.reference:
            ex.forward = fn.experts_forward_with_stats(ex, gu_acc, dn_acc, erows)
        with torch.no_grad():
            for i in range(len(seqs)):
                ids, pe, mask, conv_mask = per_seq(i)
                out = layer(hidden[i].to(dev), position_embeddings=pe, attention_mask=mask, conv_mask=conv_mask,
                            ple_input_ids=ids)
                hidden[i] = out.to("cpu")
                del out
                if dev.type == "mps" and i % 8 == 7:
                    torch.mps.empty_cache()
        for h in handles:
            h.remove()
        if not args.reference:
            for name, s in stats.acc.items():
                arrays[name] = (s / float(stats.rows[name])).cpu().numpy()
                rows_meta[name] = stats.rows[name]
            arrays[lp + "mlp.experts.gate_up_proj"] = (gu_acc / float(total)).reshape(-1).cpu().numpy()
            arrays[lp + "mlp.experts.down_proj"] = (dn_acc / float(total)).reshape(-1).cpu().numpy()
            arrays[lp + "mlp.experts.gate_up_proj.rows"] = np.array(erows, dtype=np.float32)
        del layer, stats, gu_acc, dn_acc, ex
        if dev.type == "mps":
            torch.mps.empty_cache()
        st["next"] = li + 1
        print(f"layer {li:2d} {time.time()-tl:5.0f}s  elapsed {(time.time()-t0)/60:.1f} min  "
              f"experts hit {sum(1 for r in erows if r)}/{E}", flush=True)

    if args.reference:
        fn.write_reference(args, tcfg, index, seqs, hidden, st["slice_of"], dev, M)
    else:
        mixer_stats(args, tcfg, index, hidden, arrays, rows_meta, dev, M)
        for name, a in arrays.items():
            assert np.isfinite(a).all(), name
        meta = {
            "source": args.src, "total_tokens": str(total), "layers": str(n_layers),
            "composition": json.dumps(st["composition"]), "rows_per_weight": json.dumps(rows_meta),
            "values": "mean-squared activation per INPUT channel; experts: sum(x^2)/layer tokens, per expert concatenated",
            "keys": "SOURCE checkpoint weight names (lm_head.weight: the final mixer's output)",
            "holdout": "calibrated on split_docs(holdout=False); every 10th document withheld",
        }
        out = Path(os.path.expanduser(args.out))
        out.parent.mkdir(parents=True, exist_ok=True)
        save_file(arrays, str(out), metadata=meta)
        print(f"wrote {out}: {len(arrays)} entries, {total} tokens", flush=True)
    spath.unlink(missing_ok=True)
    return 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("corpus")
    c.add_argument("--tok", required=True, help="dir with tokenizer.json + chat template (an MLX pack of the model)")
    c.add_argument("--out", required=True)
    c.add_argument("--holdout", action="store_true")
    c.add_argument("--max-tokens", type=int, default=400_000)
    c.add_argument("--seq-len", type=int, default=4096)
    c.add_argument("--seed", type=int, default=20260912)
    c.set_defaults(fn=corpus)
    r = sub.add_parser("run")
    r.add_argument("--src", required=True)
    r.add_argument("--corpus", required=True)
    r.add_argument("--state", required=True, help="resume dir (streams + partial statistics)")
    r.add_argument("--out", default=None)
    r.add_argument("--reference", default=None, help="held-out bf16 next-token logits (npz) instead of statistics")
    r.add_argument("--budget-min", type=float, default=13.0, help="stop and save after this many minutes")
    r.add_argument("--positions", type=int, default=6)
    r.add_argument("--seed", type=int, default=20260912)
    r.add_argument("--device", default="mps")
    r.add_argument("--layers", type=int, default=None, help="stop after N layers (smoke)")
    r.set_defaults(fn=run)
    args = ap.parse_args()
    if args.cmd == "run" and not args.out and not args.reference:
        ap.error("--out or --reference is required")
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
