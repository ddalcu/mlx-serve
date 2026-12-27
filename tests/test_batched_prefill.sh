#!/bin/bash
# test_batched_prefill.sh — prompts admitted together on qwen4_exp prefill as one forward
# (`engines/mlx/batched/prefill_rows.zig`). Four greedy requests sent at once: [1] the log names the batched prefill
# with at least three rows; [2] every answer names its fact; [3] each answer's first tokens equal the same request run
# alone; [4] a follow-up turn of a batched conversation restores the checkpoint the batched prefill took.
#
#   BATCHED_PREFILL_TEST_MODEL=<dir> BINARY=./zig-out/bin/mlx-serve ./tests/test_batched_prefill.sh [port]
#
# SKIPs without a model.
source "$(dirname "$0")/_lib_models.sh"

set -u
source "$(dirname "$0")/lib/server.sh"

PORT="${1:-11492}"
BINARY="${BINARY:-./zig-out/bin/mlx-serve}"
MODEL="${BATCHED_PREFILL_TEST_MODEL:-$(find_model mlx-community/Qwen4-35B-A3B-oQ4e-mtp || echo "$HOME/.mlx-serve/models/mlx-community/Qwen4-35B-A3B-oQ4e-mtp")}"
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
    echo "[skip] no model at $MODEL (set BATCHED_PREFILL_TEST_MODEL)"
    exit 0
fi

cat > "$WORK/probe.py" <<'PYEOF'
import json, sys, threading, urllib.request

BASE = f"http://127.0.0.1:{sys.argv[1]}"
FACTS = [("What is the capital of France?", "paris"), ("What is the chemical symbol for gold?", "au"),
         ("Which planet is known as the Red Planet?", "mars"), ("How many legs does a spider have?", "eight")]
PAD = "Background notes, not needed for the answer: " + " ".join(f"note {i} is about the weather on day {i}." for i in range(60))


def ask(messages):
    body = {"messages": messages, "temperature": 0, "max_tokens": 48, "stream": False,
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())


def convo(i, tag=""):
    return [{"role": "user", "content": f"[{tag}{i}] {PAD}\n\n{FACTS[i][0]} Answer in one short sentence. Spell out any numbers as English words."}]


def at_once(tag):
    out = [None] * len(FACTS)
    gate = threading.Barrier(len(FACTS))

    def run(i):
        gate.wait()
        out[i] = ask(convo(i, tag))

    threads = [threading.Thread(target=run, args=(i,)) for i in range(len(FACTS))]
    for t in threads: t.start()
    for t in threads: t.join()
    return out


fails = 0
# Cold: every prompt prefills whole in the joint forward.
for i, r in enumerate(at_once("cold ")):
    text = r["choices"][0]["message"]["content"] or ""
    ok = FACTS[i][1] in text.lower()
    print(f"[{'ok' if ok else 'fail'}] cold {FACTS[i][0]} -> {text.strip()[:60]!r}")
    fails += 0 if ok else 1
# Warm: the same prompts alone, then together past their cached prefixes.
solo = [ask(convo(i))["choices"][0]["message"]["content"] or "" for i in range(len(FACTS))]
together = at_once("")
for i, (q, want) in enumerate(FACTS):
    text = together[i]["choices"][0]["message"]["content"] or ""
    ok = want in text.lower()
    same = text[:24] == solo[i][:24]
    print(f"[{'ok' if ok and same else 'fail'}] {q} -> {text.strip()[:60]!r} (alone: {solo[i].strip()[:60]!r})")
    fails += 0 if ok and same else 1
follow = convo(0) + [{"role": "assistant", "content": together[0]["choices"][0]["message"]["content"]},
                     {"role": "user", "content": "And of Italy?"}]
cached = (ask(follow).get("usage", {}).get("prompt_tokens_details") or {}).get("cached_tokens", 0)
print(f"[{'ok' if cached > 0 else 'fail'}] follow-up turn restored {cached} cached tokens")
fails += 0 if cached > 0 else 1
sys.exit(1 if fails else 0)
PYEOF

srv_preclean "$PORT"
LOG="$WORK/server.log"
HOME="$WORK" "$BINARY" --serve --model "$MODEL" --host 127.0.0.1 --port "$PORT" >"$LOG" 2>&1 &
SERVER_PID=$!
srv_wait_health "http://127.0.0.1:$PORT" 600 0.5 "$SERVER_PID" || { echo "[fail] server did not start"; tail -5 "$LOG"; exit 1; }

python3 -I "$WORK/probe.py" "$PORT"
rc=$?
if grep -qE "\[batched-prefill\] engaged \(rows=[3-8] " "$LOG"; then
    echo "[ok] $(grep -m1 -o '\[batched-prefill\] engaged ([^)]*)' "$LOG")"
else
    echo "[fail] no batched prefill engaged"
    rc=1
fi
[ $rc -eq 0 ] && echo "PASS test_batched_prefill" || echo "FAIL test_batched_prefill"
exit $rc
