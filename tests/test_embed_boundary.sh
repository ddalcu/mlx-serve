#!/bin/bash
# test_embed_boundary.sh: a /v1/embeddings request posted during a long chat prefill runs at the prefill's next chunk
# boundary instead of waiting out the prompt. One server: a chat model plus a Qwen3-Embedding encoder, prefix reuse off
# so every prefill is cold. [1] RUNS times: a ~B_TOKENS chat prefill, a one-word embed posted 1 s in; the embed's wall
# is under half of what was left of the prefill. [2] an embed on the chat model itself, posted the same way, also runs
# at a boundary, returns the vector a solo call does, and the chat's greedy reply matches its solo run.
#
#   CHAT_TEST_MODEL=<dir> QWEN3_EMBED_TEST_MODEL=<dir> ./tests/test_embed_boundary.sh [port]
#
# Hermetic twin: media_runner.zig "runQueuedEmbed". SKIPs without a model.
source "$(dirname "$0")/_lib_models.sh"

set -u
source "$(dirname "$0")/lib/server.sh"

PORT="${1:-11331}"
BINARY="${MLX_SERVE_BINARY:-./zig-out/bin/mlx-serve}"
CHAT_MODEL="${CHAT_TEST_MODEL:-$(find_model mlx-community/Qwen3.5-4B-MLX-8bit mlx-community/gemma-4-E2B-it-qat-4bit)}"
EMBED_MODEL="${QWEN3_EMBED_TEST_MODEL:-$(find_model mlx-community/Qwen3-Embedding-0.6B-4bit-DWQ)}"
B_TOKENS="${B_TOKENS:-24000}"
RUNS="${RUNS:-3}"
LOG="$(mktemp)"
SRV=""
trap 'srv_stop "$SRV"; rm -f "$LOG"' EXIT

[ -x "$BINARY" ] || { echo "FAIL: $BINARY not found, build first: zig build -Doptimize=ReleaseFast"; exit 1; }
if [ ! -d "${CHAT_MODEL:-}" ] || [ ! -d "${EMBED_MODEL:-}" ]; then
    echo "SKIP: need CHAT_TEST_MODEL and QWEN3_EMBED_TEST_MODEL"
    exit 0
fi

srv_preclean "$PORT"
"$BINARY" --serve --port "$PORT" --model "$CHAT_MODEL" --model-dir "$(dirname "$EMBED_MODEL")" \
    --max-resident-models 2 --prefix-cache-entries 0 --log-level info >"$LOG" 2>&1 &
SRV=$!
srv_wait_health "http://127.0.0.1:$PORT" 240 0.5 "$SRV" || { echo "FAIL: no server"; tail -5 "$LOG"; exit 1; }

python3 - "$PORT" "$(basename "$EMBED_MODEL")" "$B_TOKENS" "$RUNS" <<'PYEOF'
import json, random, sys, threading, time, urllib.request

PORT, EMBED_ID, B_TOKENS, RUNS = int(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
BASE = f"http://127.0.0.1:{PORT}"
fails = 0


def post(path, body, timeout=900):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def embed(model):
    t = time.monotonic()
    r = post("/v1/embeddings", {"model": model, "input": "hi"})
    return r["model"], r["data"][0]["embedding"], time.monotonic() - t


def prompt(target):
    """Salted filler of about `target` tokens in the chat model's tokenizer."""
    salt = random.randint(0, 10**9)
    sample = " ".join(f"w{salt}x{i}" for i in range(200))
    n = max(1, round(200 * target / len(post("/tokenize", {"content": sample, "add_special": False})["tokens"])))
    return "Reply with the single word ok. " + " ".join(f"w{salt}x{i}" for i in range(n))


def chat(content, out):
    t = time.monotonic()
    r = post("/v1/chat/completions", {"model": "mlx-serve", "temperature": 0.0, "max_tokens": 8,
                                      "messages": [{"role": "user", "content": content}]})
    out["end"] = time.monotonic()
    out["wall"] = out["end"] - t
    # A thinking model may spend all 8 tokens on reasoning: either field is decoded text.
    msg = r["choices"][0]["message"]
    out["text"] = msg.get("content") or msg.get("reasoning_content") or ""


def guest(content, model):
    """The chat prefill of `content`; an embed on `model` posted 1 s in. Returns (chat, embed wall, left, vec)."""
    out = {}
    th = threading.Thread(target=chat, args=(content, out))
    th.start()
    time.sleep(1.0)
    start = time.monotonic()
    served, vec, wall = embed(model)
    th.join()
    return out, wall, out["end"] - start, served, vec


def check(desc, ok, detail=""):
    global fails
    print(f"  {'PASS' if ok else 'FAIL'} {desc}" + ("" if ok else f"\n    {detail}"))
    fails += 0 if ok else 1


served, _, _ = embed(EMBED_ID)
if served != EMBED_ID:
    sys.exit(f"FAIL: {EMBED_ID} was served by {served}")
chat("Reply with the single word ok.", {})

print(f"=== [1] embed on {EMBED_ID} during a ~{B_TOKENS}-token prefill ===")
for i in range(RUNS):
    out, wall, left, _, _ = guest(prompt(B_TOKENS), EMBED_ID)
    print(f"  run {i + 1}: embed {wall:.2f} s, prefill left when posted {left:.2f} s, chat total {out['wall']:.2f} s")
    check("embed waits under half of the prefill's remainder", wall < 0.5 * left, f"{wall:.2f} s of {left:.2f} s")

print("=== [2] embed on the chat model itself during its prefill ===")
_, solo_vec, _ = embed("mlx-serve")
content = prompt(B_TOKENS)
solo = {}
chat(content, solo)
out, wall, left, _, vec = guest(content, "mlx-serve")
print(f"  embed {wall:.2f} s, prefill left when posted {left:.2f} s, reply {out['text']!r}")
check("embed waits under half of the prefill's remainder", wall < 0.5 * left, f"{wall:.2f} s of {left:.2f} s")
dot = sum(a * b for a, b in zip(solo_vec, vec))
check("the vector matches a solo call", dot > 0.9999, f"cosine {dot:.6f}")
check("the chat's greedy reply matches its solo run", out["text"] and out["text"] == solo["text"], f"{out['text']!r} vs {solo['text']!r}")
sys.exit(1 if fails else 0)
PYEOF
rc=$?
[ "$rc" -eq 0 ] && echo "test_embed_boundary: all checks passed" || echo "test_embed_boundary: FAILED"
exit "$rc"
