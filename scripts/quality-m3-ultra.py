#!/usr/bin/env python3
"""Deterministic M3 Ultra smoke quality suite (11 short checks).

This is a fast regression gate, not the historical long-context quality corpus.
Run with an idle server: temperature 0, thinking off.
"""
import argparse
import json
import os
import sys
import urllib.request

CASES = [
    ("arith", "2+2は？数字だけ。", lambda s: s.strip() == "4"),
    ("arith2", "13*17は？数字だけ。", lambda s: "221" in s),
    ("jp_format", "「ありがとう」を英語1語で。", lambda s: "thank" in s.lower()),
    ("count", "apple,banana,cherry は何個？数字だけ。", lambda s: s.strip() == "3"),
    ("code_def", "Pythonで add(a, b) 関数を書いて。コードだけ。", lambda s: "def add" in s),
    ("code_loop", "Pythonで1から10を出力するコードだけ。", lambda s: "for" in s or "print" in s),
    ("json", "jsonだけ: {\"ok\": true} を返して。", lambda s: '"ok"' in s and "true" in s),
    ("logic", "A>B, B>C のとき A と C はどちらが大きい？A か C だけ。", lambda s: s.strip().startswith("A")),
    ("reverse", "abc を逆順にして。3文字だけ。", lambda s: "cba" in s.lower()),
    ("binary", "10 を 2進数で。数字だけ。", lambda s: "1010" in s),
    ("prime", "最初の素数は？数字だけ。", lambda s: s.strip() == "2"),
]


def ask(base, model, key, prompt, timeout=600):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 120,
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    req = urllib.request.Request(base + "/chat/completions", data=json.dumps(body).encode(), headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.load(r)
    return ((d.get("choices") or [{}])[0].get("message") or {}).get("content") or ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--model", default="ddalcu/DeepSeek-V4.1-Flash-1214-MLX-Serve-Lossless")
    ap.add_argument("--api-key", default=os.environ.get("MLX_API_KEY", ""))
    cfg = ap.parse_args()
    passed = 0
    results = []
    for name, prompt, check in CASES:
        try:
            ans = ask(cfg.base, cfg.model, cfg.api_key, prompt)
            ok = bool(check(ans))
        except Exception as e:  # noqa: BLE001
            ans, ok = "ERROR: %s" % e, False
        passed += int(ok)
        results.append({"name": name, "ok": ok, "answer": ans.strip()[:120]})
        print("%-12s %s  %s" % (name, "PASS" if ok else "FAIL", ans.strip().replace("\n", " ")[:80]), flush=True)
    print("\nscore: %d/%d" % (passed, len(CASES)))
    print(json.dumps({"passed": passed, "total": len(CASES), "results": results}, ensure_ascii=False))
    sys.exit(0 if passed == len(CASES) else 1)


if __name__ == "__main__":
    main()
