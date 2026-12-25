#!/usr/bin/env python3
"""Dump the DSpine2 draft-graph reference case (golden parity fixture).

Reference = `dspine2_mlx.drafter.DSpine2Drafter` from
https://github.com/internet-projects/dspine2-mlx (tag v0.1.2) — the MLX
reading of Tencent's DSpine2 block drafter — run on the REAL
`tencent/Qwen4-35B-A3B-DSpine2-b8` checkpoint, greedy, for three requests.

The case is a hermetic numeric fixture: the checkpoint's shortlist/cluster
tables are overridden to a small fake vocabulary (default V=1024, the
smallest vocabulary the 1024-entry pass-1 shortlist `pass1_topk_cand` is
defined on) with seeded random `t_emb`/`t_lm_head` tables, so the file does
not carry the [248320, 2048] target tables. One `--seed` drives every random
tensor in a fixed order, so rerunning reproduces the same file byte for byte.

The default seed is the committed fixture's: the parity test compares greedy
tokens exactly against the per-request reference while the Zig graph runs the
three requests batched, and a different seed can land a tail argmax within
bf16 rounding noise of a flip. (The `tr.*` intermediates are diagnostic only;
they always differ in the last bf16 bits.)

Coverage (c=3): `valid_prev` true/true/false, QSA slot counts 5/0/0 over an
8-slot capture table, GDN state slots 1/0/-1 over a 2-row pool, and mixed
`gdn_bnd_valid` rows.

Writes `<out>/inputs.safetensors`, the fixture the Zig test
`dspine2 graph: draft matches the dspine2-mlx reference case` loads:
  inputs     anc_tok, anc_pos, valid_prev, h_prev, aux_prev,
             qsa_k/v/sel/cnt.0..4, gdn_ssm.0..1, gdn_slot,
             gdn_bnd_x.0..1, gdn_bnd_valid, t_emb, t_lm_head,
             bridge.core_ids, bridge.cluster_token_ids, bridge.cluster_is_novel
  reference  ref_tokens [c,7] i32, ref_cand.0..6 [c,1024] i32
  trace      `tr.*` intermediates the Zig test prints when a value drifts:
             the entry projections and, per backbone layer, the residual at
             layer entry (`h_in`), after attention (`h_mid`) and after the
             MLP (`h_mlp`), plus the final `h_raw` / `h_end`
             (`--all-trace` keeps every traced tensor instead).

Run from the repo root (needs Apple silicon + mlx + the checkpoint):
    python3 -m pip install "dspine2-mlx @ git+https://github.com/internet-projects/dspine2-mlx.git@v0.1.2"
    hf download tencent/Qwen4-35B-A3B-DSpine2-b8
    python3 tests/dump_dspine2_fixtures.py           # writes src/fixtures/dspine2/
    DSPINE2_CHECKPOINT=<checkpoint dir> \\
        zig build test -Doptimize=ReleaseFast -Dtest-filter="dspine2 graph"

Or point at a dspine2-mlx checkout instead of installing it with `--ref-src`.
The Zig test resolves the fixture from `DSPINE2_CASE` (default: repo-relative
`src/fixtures/dspine2`) and the checkpoint from `DSPINE2_CHECKPOINT` (default:
the Hugging Face cache snapshot; unset and not cached, the test skips).
"""
import argparse
import glob
import json
import os
import sys

DEFAULT_DIR_GLOBS = [
    "~/.cache/huggingface/hub/models--tencent--Qwen4-35B-A3B-DSpine2-b8/snapshots/*",
    "~/.mlx-serve/models/tencent/Qwen4-35B-A3B-DSpine2-b8",
]
DEFAULT_OUT = "src/fixtures/dspine2"
C = 3
SLOTS = 8

# Trace tensors kept by default: one residual checkpoint per backbone layer
# plus the entry/final projections (`--all-trace` keeps the full trace).
TRACE_ENTRY = ("raw_e", "h_fused", "mtp_delta", "tail_delta", "ctxd0", "h0", "hn0", "h_raw", "h_end")
TRACE_PER_LAYER = ("h_in", "h_mid", "h_mlp")


def find_checkpoint_dir(arg):
    if arg:
        return os.path.expanduser(arg)
    for pattern in DEFAULT_DIR_GLOBS:
        for hit in reversed(sorted(glob.glob(os.path.expanduser(pattern)))):
            if os.path.exists(os.path.join(hit, "config.json")):
                return hit
    sys.exit("DSpine2 checkpoint not found; pass --checkpoint (tencent/Qwen4-35B-A3B-DSpine2-b8)")


def keep_trace(name, all_trace):
    if all_trace:
        return True
    if name in TRACE_ENTRY:
        return True
    return name.startswith(TRACE_PER_LAYER) and name[-1].isdigit()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", help="tencent/Qwen4-35B-A3B-DSpine2-b8 dir (default: HF cache snapshot)")
    ap.add_argument("--out", default=DEFAULT_OUT, help="fixture dir (default: %(default)s, from the repo root)")
    ap.add_argument("--ref-src", help="dspine2-mlx checkout's src/ dir, instead of an installed dspine2_mlx")
    ap.add_argument("--vocab", type=int, default=1024, help="fake vocabulary rows of t_emb/t_lm_head (min 1024)")
    ap.add_argument("--gdn-slots", type=int, default=2, help="GDN state pool rows (min 2: slots 1, 0 and -1 are used)")
    ap.add_argument("--seed", type=int, default=20261225, help="seeded stream for every random tensor (default: the committed fixture's)")
    ap.add_argument("--all-trace", action="store_true", help="keep every traced tensor, not the curated subset")
    args = ap.parse_args()

    if args.vocab < 1024:
        sys.exit("--vocab must be >= 1024: the pass-1 shortlist picks 1024 candidates per step")
    if args.gdn_slots < 2:
        sys.exit("--gdn-slots must be >= 2: the requests address state slots 1, 0 and -1")

    if args.ref_src:
        sys.path.insert(0, os.path.abspath(args.ref_src))
    import mlx.core as mx
    from dspine2_mlx.drafter import DraftInputs, DSpine2Config, DSpine2Drafter

    ckpt = find_checkpoint_dir(args.checkpoint)
    out_dir = os.path.abspath(args.out)
    os.makedirs(out_dir, exist_ok=True)
    H, V = 2048, args.vocab

    cfg = DSpine2Config.from_dict(json.load(open(os.path.join(ckpt, "config.json"))))
    print("cfg:", cfg.hidden_size, cfg.qsa_num_heads, cfg.gdn_modes, cfg.dense_intermediate_size)

    raw = dict(mx.load(os.path.join(ckpt, "model.safetensors")))

    mx.random.seed(args.seed)
    core_ids = mx.sort(mx.random.randint(0, V, (8192,))).astype(mx.int32)
    cluster_ids = mx.random.randint(0, V, (1024, 256)).astype(mx.int32)
    cluster_novel = mx.random.uniform(shape=(1024, 256)) > 0.3
    raw["bridge.core_ids"] = core_ids
    raw["bridge.cluster_token_ids"] = cluster_ids
    raw["bridge.cluster_is_novel"] = cluster_novel

    # one seeded stream drives every random tensor (cluster tables, weights, inputs)
    emb = (mx.random.normal((V, H)) * 0.2).astype(mx.bfloat16)
    lm_head = (mx.random.normal((V, H)) * 0.2).astype(mx.bfloat16)

    d = DSpine2Drafter(cfg, raw, emb, lm_head)
    print("unused:", d.unused)

    # ── inputs for 3 requests ──
    anc_tok = mx.array([11, V // 3, V - 7], dtype=mx.int32)
    anc_pos = mx.array([17, 5, 0], dtype=mx.int32)
    valid_prev = mx.array([True, True, False], dtype=mx.bool_)
    h_prev = (mx.random.normal((C, H)) * 0.3).astype(mx.bfloat16)
    aux_prev = (mx.random.normal((C, 5, H)) * 0.3).astype(mx.bfloat16)
    h_prev[2] = mx.zeros((H,), dtype=mx.bfloat16)
    aux_prev[2] = mx.zeros((5, H), dtype=mx.bfloat16)

    cnts = [5, 0, 0]
    qsa = {}
    for l in range(5):
        qsa[f"qsa_k.{l}"] = (mx.random.normal((SLOTS, 2, 256)) * 0.2).astype(mx.bfloat16)
        qsa[f"qsa_v.{l}"] = (mx.random.normal((SLOTS, 2, 256)) * 0.2).astype(mx.bfloat16)
        sel = mx.zeros((C, 2048), dtype=mx.int32)
        sel[0, :5] = mx.array([2, 7, 0, 4, 1], dtype=mx.int32)
        qsa[f"qsa_sel.{l}"] = sel
        qsa[f"qsa_cnt.{l}"] = mx.array(cnts, dtype=mx.int32)

    gdn_slot = mx.array([1, 0, -1], dtype=mx.int32)
    bnd_valid = mx.array([[True, True, True], [True, True, False], [False, False, False]], dtype=mx.bool_)
    gdn = {}
    for p in range(2):
        gdn[f"gdn_ssm.{p}"] = (mx.random.normal((args.gdn_slots, 32, 128, 128)) * 0.05).astype(mx.bfloat16)
        bx = (mx.random.normal((C, 3, H)) * 0.3).astype(mx.bfloat16)
        bx[2] = mx.zeros((3, H), dtype=mx.bfloat16)
        gdn[f"gdn_bnd_x.{p}"] = bx

    # ── run the reference per request ──
    ref_tokens = []
    ref_cand = {s: [] for s in range(7)}
    ref_trace = {}

    for r in range(C):
        cnt = cnts[r]
        qsa_kv = []
        for l in range(5):
            if cnt > 0:
                k = qsa[f"qsa_k.{l}"][qsa[f"qsa_sel.{l}"][r, :cnt]].transpose(1, 0, 2)
                v = qsa[f"qsa_v.{l}"][qsa[f"qsa_sel.{l}"][r, :cnt]].transpose(1, 0, 2)
            else:
                k = mx.zeros((2, 0, 256), dtype=mx.bfloat16)
                v = mx.zeros((2, 0, 256), dtype=mx.bfloat16)
            qsa_kv.append((k, v))
        state = {}
        bx = {}
        for p, lid in enumerate((34, 38)):
            if bool(valid_prev[r]) and int(gdn_slot[r]) >= 0:
                state[lid] = gdn[f"gdn_ssm.{p}"][int(gdn_slot[r])]
            else:
                state[lid] = None
            bx[lid] = gdn[f"gdn_bnd_x.{p}"][r]
        inp = DraftInputs(
            anc_tok=int(anc_tok[r]),
            anc_pos=int(anc_pos[r]),
            valid=bool(valid_prev[r]),
            h_prev=h_prev[r],
            aux_prev=aux_prev[r],
            qsa_kv=qsa_kv,
            gdn_state=state,
            gdn_bnd_x=bx,
            gdn_bnd_valid=tuple(bool(x) for x in bnd_valid[r].tolist()),
            kv_len=(mx.array(cnt, dtype=mx.int32) if cnt > 0 else None),
        )
        d._trace = {}
        out = d.draft(inp)
        print("req", r, "tokens", out.tokens)
        ref_tokens.append(mx.array(out.tokens, dtype=mx.int32))
        for k, v in d._trace.items():
            ref_trace.setdefault(k, []).append(v)
        for s in range(7):
            ref_cand[s].append(d._trace[f"cand{s}"].astype(mx.int32).reshape(-1))
        d._trace = None

    save = {
        "t_emb": emb,
        "t_lm_head": lm_head,
        "bridge.core_ids": core_ids,
        "bridge.cluster_token_ids": cluster_ids,
        "bridge.cluster_is_novel": cluster_novel,
        "anc_tok": anc_tok,
        "anc_pos": anc_pos,
        "valid_prev": valid_prev,
        "h_prev": h_prev,
        "aux_prev": aux_prev,
        "gdn_slot": gdn_slot,
        "gdn_bnd_valid": bnd_valid,
        "ref_tokens": mx.stack(ref_tokens),
    }
    save.update(qsa)
    save.update(gdn)
    for s in range(7):
        save[f"ref_cand.{s}"] = mx.stack(ref_cand[s])
    for k, vs in ref_trace.items():
        if len(vs) != C or not keep_trace(k, args.all_trace):
            continue
        save[f"tr.{k}"] = mx.stack(vs)
    mx.eval(list(save.values()))
    path = os.path.join(out_dir, "inputs.safetensors")
    mx.save_safetensors(path, save)
    print(f"saved {len(save)} tensors ({os.path.getsize(path) / 1e6:.1f} MB) to {path}")


if __name__ == "__main__":
    main()
