#!/usr/bin/env python3
"""M3 Ultra Phase-1 benchmark: decode, prefill, 4-way parallel and optional 129k needle.

Usage:
  scripts/bench-m3-ultra.py [--base URL] [--model ID] [--runs N] [--needle] [--out FILE]

Protocol: run on an idle Mac (no other user's MLX server, no screen sharing load),
temperature 0, thinking off, unique prefix per prompt (prefix-uncached).
"""
import argparse
import concurrent.futures
import json
import os
import platform
import statistics
import sys
import time
import urllib.request
import uuid

TEXT = "1から300まで数字だけをカンマ区切りで、前置きなしで出力して。"
CODE = "Pythonで二分探索の関数を書いて。コードだけ。"


def value_for(line):
    return (line * 7919) % 100000


def filler(lines):
    out = ["以下はダミーのログです。内容は無視してください。"]
    for i in range(1, lines + 1):
        out.append("L%04d sensor=%08x value=%d label=%s" % (
            i, (i * 2654435761) & 0xFFFFFFFF, value_for(i), "abcdefgh"[i % 8] * 5))
    return "\n".join(out)


def nonce():
    return uuid.uuid4().hex[:10]


def ask(cfg, prompt, max_tokens, temperature=0, timeout=3600):
    body = {
        "model": cfg.model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if temperature is not None:
        body["temperature"] = temperature
    headers = {"Content-Type": "application/json"}
    if cfg.api_key:
        headers["Authorization"] = "Bearer " + cfg.api_key
    req = urllib.request.Request(cfg.base + "/chat/completions", data=json.dumps(body).encode(), headers=headers)
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.load(r)
    wall = time.time() - t0
    ti = d.get("timings") or {}
    usage = d.get("usage") or {}
    content = ((d.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
    return {
        "wall": round(wall, 2),
        "prompt": usage.get("prompt_tokens"),
        "comp": usage.get("completion_tokens"),
        "prefill_tps": round(ti.get("prompt_per_second") or 0),
        "decode_tps": round(ti.get("predicted_per_second") or 0),
        "draft_acc": (round(ti.get("draft_n_accepted", 0) / ti.get("draft_n", 1), 2)
                      if ti.get("draft_n") else None),
        "answer": content.strip()[:80],
    }


def prefill_prompt(lines):
    return "session=" + nonce() + "\n" + filler(lines) + "\n\n質問: L0427 の value は？数字だけ。"


def bench(cfg):
    res = {
        "label": cfg.label,
        "model": cfg.model,
        "base": cfg.base,
        "runs": cfg.runs,
        "host": platform.node(),
    }
    ask(cfg, "2+2は？数字だけ。", 16, 0)
    ask(cfg, "ref %s\n%s" % (nonce(), TEXT), 200, 0)

    texts, codes = [], []
    for i in range(cfg.runs):
        r = ask(cfg, "ref %s\n%s" % (nonce(), TEXT), 200, 0)
        texts.append(r["decode_tps"])
        res["text%d" % i] = r
        r = ask(cfg, "ref %s\n%s" % (nonce(), CODE), 256, 0)
        codes.append(r["decode_tps"])
        res["code%d" % i] = r
    res["text_median"] = statistics.median(texts)
    res["code_median"] = statistics.median(codes)
    res["text_comp"] = res["text0"]["comp"]
    res["code_comp"] = res["code0"]["comp"]

    for lines, key in ((560, "prefill_10k"), (2240, "prefill_42k")):
        r = ask(cfg, prefill_prompt(lines), 8, 0)
        r["needle_ok"] = r["answer"] == str(value_for(427))
        res[key] = r

    def one(_):
        return ask(cfg, "ref %s\n%s" % (nonce(), CODE), 256, 0)

    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        rs = list(ex.map(one, range(4)))
    wall = round(time.time() - t0, 2)
    total = sum((r["comp"] or 0) for r in rs)
    res["parallel4"] = {
        "wall": wall,
        "total_tokens": total,
        "agg_tok_s": round(total / wall, 1) if wall > 0 else 0,
        "per_stream_decode": round(statistics.mean(r["decode_tps"] for r in rs), 1),
    }

    if cfg.needle:
        r = ask(cfg, prefill_prompt(6880), 8, 0)
        r["needle_ok"] = r["answer"] == str(value_for(427))
        res["needle_129k"] = r
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--model", default="botdevhq/DeepSeek-V4.1-Flash-1214-MLX-256GB-v3")
    ap.add_argument("--api-key", default=os.environ.get("MLX_API_KEY", ""))
    ap.add_argument("--label", default=platform.node())
    ap.add_argument("--runs", type=int, default=4)
    ap.add_argument("--needle", action="store_true", help="also run the ~129k-token needle pass")
    ap.add_argument("--out", default="")
    cfg = ap.parse_args()
    result = bench(cfg)
    text = json.dumps(result, ensure_ascii=False, indent=2)
    print(text, flush=True)
    if cfg.out:
        with open(cfg.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:  # noqa: BLE001
        print(json.dumps({"error": str(e)}, ensure_ascii=False), file=sys.stderr)
        sys.exit(1)
