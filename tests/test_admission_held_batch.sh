#!/bin/bash
# test_admission_held_batch.sh — a warm request held for memory does not stall a small request admitted beside it.
# Under a tight GPU ceiling: W, a ~100k-token prompt already in the hot cache (tiny uncached tail, cold bill too big
# to admit beside company), and S, a small cold prompt, arrive while A decodes. The batch sorts W first; W is held.
# S is sent once the log shows W held (else the fixture proves nothing). [1] S's first token arrives while A still
# decodes; [2] every request finishes.
#
#   HELD_TEST_MODEL=<dir> BINARY=./zig-out/bin/mlx-serve ./tests/test_admission_held_batch.sh [port]
#
# SKIPs without a model. The ceiling and W's size are tuned for Qwen3.5-0.8B (HELD_CEILING_GIB, HELD_W_WORDS).
source "$(dirname "$0")/_lib_models.sh"

set -u
source "$(dirname "$0")/lib/server.sh"

PORT="${1:-11491}"
BINARY="${BINARY:-./zig-out/bin/mlx-serve}"
MODEL="${HELD_TEST_MODEL:-$(find_model mlx-community/Qwen3.5-0.8B-MLX-4bit || echo "$HOME/.mlx-serve/models/mlx-community/Qwen3.5-0.8B-MLX-4bit")}"
CEILING="${HELD_CEILING_GIB:-5}"
W_WORDS="${HELD_W_WORDS:-19000}"
WORK="$(mktemp -d)"
SERVER_PID=""

cleanup() {
    srv_stop "$SERVER_PID"
    rm -rf "$WORK"
}
trap cleanup EXIT

if [ ! -x "$BINARY" ]; then
    echo "[fail] $BINARY not found — build first: zig build -Doptimize=ReleaseFast"
    exit 1
fi
if [ ! -d "$MODEL" ]; then
    echo "[skip] no model at $MODEL (set HELD_TEST_MODEL)"
    exit 0
fi

cat > "$WORK/probe.py" <<'PYEOF'
import json, re, sys, threading, time, urllib.request

PORT, W_WORDS, LOG = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
URL = f"http://127.0.0.1:{PORT}/v1/chat/completions"


def stream(content, max_tokens, out):
    out["start"] = time.monotonic()
    body = {"model": "mlx-serve", "temperature": 0.0, "max_tokens": max_tokens, "stream": True,
            "messages": [{"role": "user", "content": content}]}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            for ch in json.loads(line[6:]).get("choices", []):
                d = ch.get("delta", {})
                if d.get("content") or d.get("reasoning_content"):
                    out.setdefault("first", time.monotonic())
                    out["n"] = out.get("n", 0) + 1
                if ch.get("finish_reason"):
                    out["finish"] = ch["finish_reason"]
    out["end"] = time.monotonic()


long_prompt = "Here is a list. " + " ".join(f"w{i}" for i in range(W_WORDS))
stream(long_prompt, 1, {})  # W's prefix into the hot cache

a, w, s = {}, {}, {}
ta = threading.Thread(target=stream, args=("Count from 1 to 3000, one number per line.", 3000, a))
ta.start()
while a.get("n", 0) < 100:  # past the 64 tokens that release A's admission promise
    time.sleep(0.01)
tw = threading.Thread(target=stream, args=(long_prompt + " Reply with one word.", 4, w))
ts = threading.Thread(target=stream, args=(f"Reply with the single word ok. salt {time.time_ns()} " + " ".join(str(i) for i in range(30)), 4, s))
tw.start()
deadline = time.monotonic() + 60
while not re.search(r"\[admission\] held: \d{5,} tokens", open(LOG, errors="replace").read()):
    if time.monotonic() > deadline:
        sys.exit("W was never held: lower HELD_CEILING_GIB or raise HELD_W_WORDS for this model")
    time.sleep(0.02)
ts.start()  # W is back at the head of `pending`, so it leads every batch S joins
ts.join()
s_during_a = ta.is_alive()
ta.join()
tw.join()
print(json.dumps({"s_ttft_ms": round((s["first"] - s["start"]) * 1000), "s_during_a": s_during_a,
                  "finished": all(x.get("finish") for x in (a, w, s))}))
PYEOF

srv_preclean "$PORT"
mkdir -p "$WORK/home"
HOME="$WORK/home" "$BINARY" --serve --model "$MODEL" --host 127.0.0.1 --port "$PORT" --gpu-ceiling-gib "$CEILING" \
    --ctx-size 131072 --max-concurrent 8 --log-level debug --log-file "$WORK/server.log" >"$WORK/stdout" 2>&1 &
SERVER_PID=$!
srv_wait_health "http://127.0.0.1:$PORT" 480 0.5 "$SERVER_PID" || { echo "[fail] server did not start"; tail -5 "$WORK/stdout"; exit 1; }
python3 "$WORK/probe.py" "$PORT" "$W_WORDS" "$WORK/server.log" > "$WORK/result.json" || { echo "[fail] probe crashed"; exit 1; }
srv_stop "$SERVER_PID"; SERVER_PID=""
echo "held batch: $(cat "$WORK/result.json")"

python3 - "$WORK/result.json" <<'PY' || exit 1
import json, sys
r = json.load(open(sys.argv[1]))
if not r["finished"]:
    sys.exit("[fail] a request ended without a finish reason")
if not r["s_during_a"]:
    sys.exit(f"[fail] S waited {r['s_ttft_ms']} ms, until A ended: the held W stalled it")
PY
echo "[pass] a request held for memory leaves the small request beside it admitted"
