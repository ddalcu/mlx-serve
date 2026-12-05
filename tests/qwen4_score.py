#!/usr/bin/env python3
"""Score SERVED Qwen4 packs against bf16 reference logits (tests/qwen4_imatrix_collect.py --reference), and report.

  score   tests/qwen38_flash_next_score.py's per-row measure (one greedy token per held-out position via
          /v1/completions with logprobs 1024; top-1 vs the reference argmax, KL(bf16 || pack) over the reference's
          top-1024 support), resumable: rows already in --out are skipped, `--minutes` bounds one call (exit 3 =
          rows left). Boot the server with `--prefix-cache-entries 0` (a hybrid restore is not bit-identical).
  seqscore  the served-reference measure at scale: ONE echo request per held-out sequence (`--corpus`, the
          imatrix collector's frozen windows) returns the prompt's own top-k logprobs at every position, ~`--per-seq`
          of them kept per sequence (`--save-dist` rows only: score the served bf16 and each pack, then `report --ref-pack`).
  report  per slice on the rows EVERY given pack answered: top-1, median KLD, mean KLD (outlier-driven), and
          the first pack's paired KLD wins against each other. `--ref-pack` measures against a served bf16 scored
          with `--save-dist` instead (quantization error alone, the engine's own numerics cancel).

  python3 tests/qwen4_score.py score --ref ref.npz --url http://127.0.0.1:18450 --tokenizer <pack> --out a.json
  python3 tests/qwen4_score.py report a.json b.json ...
"""

import argparse
import json
import math
import os
import sys
import time
import urllib.request
from collections import defaultdict

import numpy as np


def softmax(x):
    x = x - x.max()
    e = np.exp(x)
    return e / e.sum()


def score(args):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(f"{args.tokenizer}/tokenizer.json")
    ref = np.load(args.ref, allow_pickle=True)
    rows = json.load(open(args.out))["per_row"] if os.path.exists(args.out) else []
    done = {r["i"] for r in rows}
    skipped = defaultdict(int)
    t0 = time.time()
    dec = {}

    def d(t):
        if t not in dec:
            dec[t] = tok.decode([int(t)], skip_special_tokens=False)
        return dec[t]

    rc = 0
    for i in range(len(ref["pos"])):
        if i in done:
            continue
        if (time.time() - t0) / 60 > args.minutes:
            rc = 3
            break
        ids = ref["ids"][i].astype(np.int64).tolist()
        text = tok.decode(ids, skip_special_tokens=False)
        if tok.encode(text, add_special_tokens=False).ids != ids:
            skipped["roundtrip"] += 1
            continue
        body = json.dumps({"model": args.model, "prompt": text, "max_tokens": 1, "temperature": 0,
                           "logprobs": 1024}).encode()
        req = urllib.request.Request(f"{args.url}/v1/completions", data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            resp = json.load(r)
        if resp["usage"]["prompt_tokens"] != len(ids):
            skipped["prompt_tokens"] += 1
            continue
        lp = resp["choices"][0].get("logprobs")
        if not lp or not lp.get("tokens"):
            skipped["no_logprobs"] += 1
            continue
        got = lp["tokens"][0]
        p = softmax(ref["logits"][i].astype(np.float32))
        q = lp["top_logprobs"][0] if lp.get("top_logprobs") else {}
        floor = min(q.values()) if q else -30.0
        top_m = np.argpartition(-p, 1024)[:1024]
        kl = sum(float(p[t]) * (float(np.log(max(p[t], 1e-30))) - q.get(d(t), floor)) for t in top_m)
        row = {"i": i, "slice": str(ref["slice"][i]), "top1": float(got == d(int(p.argmax()))), "kld": kl, "pick": got}
        nxt = ref["ids"][i + 1] if i + 1 < len(ref["pos"]) else None   # the held-out text's own next token, when known
        if nxt is not None and len(nxt) > len(ids) and nxt[:len(ids)].astype(np.int64).tolist() == ids:
            row["truth_lp"] = q.get(d(int(nxt[len(ids)])), floor)
            row["truth_pick"] = float(got == d(int(nxt[len(ids)])))
        if args.save_dist:   # the pack's own top-1024, so two served packs compare directly (engine bf16 as the reference)
            row["dist"] = q
        rows.append(row)
        if len(rows) % 50 == 0:
            json.dump({"per_row": rows}, open(args.out, "w"))
            print(f"  {len(rows)}/{len(ref['pos'])} rows ({(time.time()-t0)/60:.1f} min)", flush=True)
    json.dump({"per_row": rows, "skipped": dict(skipped)}, open(args.out, "w"))
    print(f"{args.out}: {len(rows)} rows, skipped {dict(skipped)}, rc {rc}", flush=True)
    return rc


def seqscore(args):
    import torch
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(f"{args.tokenizer}/tokenizer.json")
    c = torch.load(args.corpus, weights_only=False)
    rows = json.load(open(args.out))["per_row"] if os.path.exists(args.out) else []
    done = {r["i"].split(":")[0] for r in rows}
    skipped = defaultdict(int)
    t0, rc = time.time(), 0
    for k, (seq, sl) in enumerate(zip(c["seqs"], c["slice_of"])):
        if str(k) in done:
            continue
        if (time.time() - t0) / 60 > args.minutes:
            rc = 3
            break
        ids = seq[:args.max_len].tolist()
        text = tok.decode(ids, skip_special_tokens=False)
        if tok.encode(text, add_special_tokens=False).ids != ids:
            skipped["roundtrip"] += 1
            continue
        body = json.dumps({"model": args.model, "prompt": text, "max_tokens": 1, "temperature": 0, "echo": True,
                           "logprobs": args.k}).encode()
        req = urllib.request.Request(f"{args.url}/v1/completions", data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=1800) as r:
            resp = json.load(r)
        top = (resp["choices"][0].get("logprobs") or {}).get("top_logprobs") or []
        if resp["usage"]["prompt_tokens"] != len(ids) or len(top) < len(ids):
            skipped["shape"] += 1
            continue
        step = max(1, (len(ids) - 32) // args.per_seq)
        for p in range(32, len(ids), step):   # top[p] predicts ids[p] from ids[:p]
            q = top[p]
            if q:
                rows.append({"i": f"{k}:{p}", "slice": sl, "pick": max(q, key=q.get), "kld": 0.0, "top1": 0.0, "dist": q})
        json.dump({"per_row": rows}, open(args.out, "w"))
        print(f"  seq {k + 1}/{len(c['seqs'])}: {len(rows)} rows ({(time.time()-t0)/60:.1f} min)", flush=True)
    json.dump({"per_row": rows, "skipped": dict(skipped)}, open(args.out, "w"))
    print(f"{args.out}: {len(rows)} rows, skipped {dict(skipped)}, rc {rc}", flush=True)
    return rc


def served_kld(ref_rows, rows):
    """KL(served reference || pack) over the reference's top-1024; a token the pack left out takes its floor."""
    for i, r in rows.items():
        p, q = ref_rows[i]["dist"], r["dist"]
        floor = min(q.values())
        r["kld"] = sum(math.exp(lp) * (lp - q.get(t, floor)) for t, lp in p.items())
        r["top1"] = float(r["pick"] == ref_rows[i]["pick"])


def report(args):
    packs = [(os.path.basename(p).rsplit(".", 1)[0], {r["i"]: r for r in json.load(open(p))["per_row"]}) for p in args.files]
    if args.ref_pack:
        ref_rows = {r["i"]: r for r in json.load(open(args.ref_pack))["per_row"]}
        for _, rows in packs:
            for i in [i for i in rows if i not in ref_rows]:
                del rows[i]
            served_kld(ref_rows, rows)
    common = sorted(set.intersection(*(set(rows) for _, rows in packs)))
    slices = sorted({packs[0][1][i]["slice"] for i in common})
    print(f"{len(common)} common rows")
    print(f"{'pack':44s} {'slice':6s} {'n':>5s} {'top1':>6s} {'medKLD':>8s} {'meanKLD':>8s} {'p99KLD':>8s}")
    for name, rows in packs:
        for s in slices + ["all"]:
            sel = [rows[i] for i in common if s == "all" or rows[i]["slice"] == s]
            k = np.array([r["kld"] for r in sel])
            print(f"{name:44s} {s:6s} {len(sel):5d} {100*np.mean([r['top1'] for r in sel]):5.1f}% {np.median(k):8.4f} {k.mean():8.4f} {np.percentile(k, 99):8.4f}")
    base_name, base = packs[0]
    for name, rows in packs[1:]:
        w = sum(base[i]["kld"] < rows[i]["kld"] for i in common)
        f, n = w / len(common), len(common)
        print(f"paired: {base_name} lower KLD than {name} on {w}/{n} rows ({100*f:.1f}% +- {196*math.sqrt(f*(1-f)/n):.1f}, 95% CI)")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("--ref", required=True)
    s.add_argument("--url", default="http://127.0.0.1:18450")
    s.add_argument("--model", default="m")
    s.add_argument("--tokenizer", required=True, help="dir with tokenizer.json")
    s.add_argument("--out", required=True)
    s.add_argument("--minutes", type=float, default=1e9)
    s.add_argument("--save-dist", action="store_true", help="keep each row's top-1024 logprobs (for `report --ref-pack`)")
    s.set_defaults(fn=score)
    q = sub.add_parser("seqscore")
    q.add_argument("--corpus", required=True)
    q.add_argument("--url", default="http://127.0.0.1:18450")
    q.add_argument("--model", default="m")
    q.add_argument("--tokenizer", required=True, help="dir with tokenizer.json")
    q.add_argument("--out", required=True)
    q.add_argument("--minutes", type=float, default=1e9)
    q.add_argument("--k", type=int, default=64, help="top-k logprobs per prompt position")
    q.add_argument("--per-seq", type=int, default=40)
    q.add_argument("--max-len", type=int, default=2048)
    q.set_defaults(fn=seqscore)
    r = sub.add_parser("report")
    r.add_argument("files", nargs="+")
    r.add_argument("--ref-pack", default=None, help="a --save-dist score of the served bf16: measure against it instead")
    r.set_defaults(fn=report)
    args = ap.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
