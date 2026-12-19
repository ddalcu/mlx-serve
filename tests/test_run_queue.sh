#!/bin/bash
# test_run_queue.sh — the lab run queue end to end on one small model. [1] a run's X-MLX-Run-Profile loads the model
# with those settings (`ctx_size` shows in /v1/models, `prefill_chunk` as the `[admission]` width) and a bad profile is
# a 400; [2] a high-priority request reloads the model with its own settings; [3] prod preempts a long run: the run's
# stream ends `preempted`, prod answers, the run's next request is a 503 `preempted`; [4] /v1/lab/exclusive frees the
# model and holds requests (503 past `exclusive_wait_secs`, `exclusive_hold`) until DELETE; [5] inside an
# `exclusive_blocked` window the POST is a 409.
#
#   RUN_QUEUE_TEST_MODEL=<dir> BINARY=./zig-out/bin/mlx-serve ./tests/test_run_queue.sh [port]
#
# SKIPs without a model.
source "$(dirname "$0")/_lib_models.sh"

set -u
source "$(dirname "$0")/lib/server.sh"

PORT="${1:-11492}"
BINARY="${BINARY:-./zig-out/bin/mlx-serve}"
MODEL="${RUN_QUEUE_TEST_MODEL:-$(find_model mlx-community/gemma-4-e2b-it-4bit || echo "$HOME/.mlx-serve/models/mlx-community/gemma-4-e2b-it-4bit")}"
BASE="http://127.0.0.1:$PORT"
WORK="$(mktemp -d)"
SERVER_PID=""
FAILS=0

cleanup() {
    srv_stop "$SERVER_PID"
    rm -rf "$WORK"
}
trap cleanup EXIT

[ -x "$BINARY" ] || { echo "[fail] $BINARY not found — build first: zig build -Doptimize=ReleaseFast"; exit 1; }
[ -d "$MODEL" ] || { echo "[skip] no model at $MODEL (set RUN_QUEUE_TEST_MODEL)"; exit 0; }

check() { if [ "$2" = "$3" ]; then echo "[ok]   $1"; else echo "[FAIL] $1: got '$2', want '$3'"; FAILS=$((FAILS + 1)); fi; }

# boot <name> <run-queue.json body>: a server whose scratch HOME holds that config.
boot() {
    mkdir -p "$WORK/$1/.mlx-serve"
    printf '%s' "$2" > "$WORK/$1/.mlx-serve/run-queue.json"
    srv_preclean "$PORT"
    HOME="$WORK/$1" "$BINARY" --serve --model "$MODEL" --host 127.0.0.1 --port "$PORT" \
        --log-level debug --log-file "$WORK/$1.log" >"$WORK/$1.stdout" 2>&1 &
    SERVER_PID=$!
    srv_wait_health "$BASE" 480 0.5 "$SERVER_PID" || { echo "[fail] server did not start ($1)"; tail -5 "$WORK/$1.stdout"; exit 1; }
    ID="$(curl -s "$BASE/v1/models" | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')"
}

ctx() { curl -s "$BASE/v1/models" | python3 -c "import json,sys; print(next(r['context_length'] for r in json.load(sys.stdin)['data'] if r['id'] == '$ID'))"; }

# chat <out file> <max tokens> [header ...]: a streamed request; prints the HTTP status.
chat() {
    local out="$1" n="$2"; shift 2
    local hdrs=()
    for h in "$@"; do hdrs+=(-H "$h"); done
    curl -s -N -o "$out" -w '%{http_code}' "$BASE/v1/chat/completions" -H 'Content-Type: application/json' ${hdrs[@]+"${hdrs[@]}"} \
        -d "{\"model\":\"$ID\",\"stream\":true,\"max_tokens\":$n,\"temperature\":0,\"messages\":[{\"role\":\"user\",\"content\":\"Count from 1 to 5000, one number per line.\"}]}"
}
admission_width() { grep -F '[admission]' "$WORK/main.log" | grep -o 'width=[0-9]*' | tail -1; }
finish() { grep -o '"finish_reason":"[a-z_]*"' "$1" | tail -1 | cut -d'"' -f4; }

boot main '{"exclusive_wait_secs": 2}'

# [1] profile load, bad profile
check "[1] a run's request with a profile answers" "$(chat "$WORK/p.sse" 4 'X-MLX-Run: prof' 'X-MLX-Run-Profile: {"ctx_size": 4096, "prefill_chunk": 512}' 'X-MLX-Run-End: 1')" "200"
check "[1] ... and loaded the model with it" "$(ctx)" "4096"
check "[1] ... and its prefill chunk" "$(admission_width)" "width=512"
check "[1] a bad profile is a 400" "$(chat "$WORK/bad.sse" 4 'X-MLX-Run: bad' 'X-MLX-Run-Profile: [1]')" "400"

# [2] prod reloads with the model's own settings
chat "$WORK/prod0.sse" 4 'X-MLX-Priority: high' >/dev/null
[ "$(ctx)" != "4096" ] && [ "$(admission_width)" != "width=512" ] && echo "[ok]   [2] prod reloads the model without the run's profile" || { echo "[FAIL] [2] prod kept the run's ctx_size"; FAILS=$((FAILS + 1)); }

# [3] preemption
chat "$WORK/long.sse" 4000 'X-MLX-Run: long' 'X-MLX-Run-Estimate: 600' >"$WORK/long.code" &
LONG=$!
for _ in {1..100}; do
    curl -fsS "$BASE/v1/lab/runs" | grep -q '"id":"long"' && break
    sleep 0.1
done
check "[3] the queue lists the active run" "$(curl -s "$BASE/v1/lab/runs" | grep -c '"id":"long"')" "1"
check "[3] prod answers past a long run" "$(chat "$WORK/prod.sse" 8 'X-MLX-Priority: high')" "200"
wait "$LONG"
check "[3] the run's stream ends preempted" "$(finish "$WORK/long.sse")" "preempted"
check "[3] the run's next request is a 503" "$(chat "$WORK/again.sse" 4 'X-MLX-Run: long')" "503"
grep -q '"preempted"' "$WORK/again.sse" && echo "[ok]   [3] ... named preempted" || { echo "[FAIL] [3] 503 body: $(cat "$WORK/again.sse")"; FAILS=$((FAILS + 1)); }

# [4] exclusive hold
check "[4] POST /v1/lab/exclusive" "$(curl -s -o /dev/null -w '%{http_code}' -X POST "$BASE/v1/lab/exclusive")" "200"
check "[4] the hold freed the model" "$(curl -s "$BASE/v1/models" | python3 -c "import json,sys; print(next(r['loaded'] for r in json.load(sys.stdin)['data'] if r['id'] == '$ID'))")" "False"
check "[4] a request past the hold's wait is a 503" "$(chat "$WORK/held.sse" 4)" "503"
grep -q 'exclusive_hold' "$WORK/held.sse" && echo "[ok]   [4] ... named exclusive_hold" || { echo "[FAIL] [4] 503 body: $(cat "$WORK/held.sse")"; FAILS=$((FAILS + 1)); }
check "[4] an explicit load also waits out the hold" "$(curl -s -o /dev/null -w '%{http_code}' "$BASE/v1/load-model" -H 'Content-Type: application/json' -d "{\"model\":\"$ID\"}")" "503"
check "[4] DELETE ends the hold" "$(curl -s -o /dev/null -w '%{http_code}' -X DELETE "$BASE/v1/lab/exclusive")" "200"
check "[4] requests load again" "$(chat "$WORK/after.sse" 4)" "200"
srv_stop "$SERVER_PID"; SERVER_PID=""

# [5] blocked window around now (local time)
NOW=$((10#$(date +%H) * 60 + 10#$(date +%M)))
FROM=$(( (NOW + 1440 - 5) % 1440 )); TO=$(( (NOW + 5) % 1440 ))
WIN="$(printf '%02d:%02d-%02d:%02d' $((FROM / 60)) $((FROM % 60)) $((TO / 60)) $((TO % 60)))"
boot blocked "{\"exclusive_blocked\": [\"$WIN\"]}"
check "[5] POST inside a blocked window is a 409" "$(curl -s -o /dev/null -w '%{http_code}' -X POST "$BASE/v1/lab/exclusive")" "409"

[ "$FAILS" -eq 0 ] && echo "PASS: run queue" || { echo "FAIL: $FAILS check(s)"; exit 1; }
