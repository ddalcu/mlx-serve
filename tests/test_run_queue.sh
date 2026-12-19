#!/bin/bash
# test_run_queue.sh — the lab run queue end to end on one small model. [1] a run's X-MLX-Run-Profile loads the model
# with those settings (`ctx_size` shows in /v1/models, `prefill_chunk` as the `[admission]` width) and a bad profile is
# a 400, as are an unknown profile key, an unreadable run header and a run marked high priority; [2] a high-priority
# request reloads the model with its own settings; [3] prod preempts a long run: the run's stream ends `preempted`,
# prod answers, the run's next request is a 503 `preempted`; a run still generating past its estimate and its end
# header is preempted too, a short one is waited for; non-stream chat, /v1/messages, /v1/responses and /api/chat each
# name the preemption; [4] /v1/lab/exclusive frees the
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

PROMPT='Count from 1 to 5000, one number per line.'
listed() { for _ in {1..100}; do curl -fsS "$BASE/v1/lab/runs" | grep -q "\"id\":\"$1\"" && return 0; sleep 0.1; done; return 1; }
# preempt_on <run id> <path> <body>: a long non-stream request of that run, stopped by a prod request; the reply is $WORK/<id>.json.
preempt_on() {
    curl -s -o "$WORK/$1.json" "$BASE$2" -H 'Content-Type: application/json' -H "X-MLX-Run: $1" -H 'X-MLX-Run-Estimate: 600' -d "$3" &
    local pid=$!
    listed "$1"; sleep 1
    chat "$WORK/$1.prod" 8 'X-MLX-Priority: high' >/dev/null
    wait "$pid"
}
field() { python3 -c "import json,sys; d=json.load(open(sys.argv[1])); print($2)" "$1" 2>/dev/null; }

boot main '{"exclusive_wait_secs": 2, "wait_cap_secs": 3}'

# [1] profile load, bad profile
check "[1] a run's request with a profile answers" "$(chat "$WORK/p.sse" 4 'X-MLX-Run: prof' 'X-MLX-Run-Profile: {"ctx_size": 4096, "prefill_chunk": 512}' 'X-MLX-Run-End: 1')" "200"
check "[1] ... and loaded the model with it" "$(ctx)" "4096"
check "[1] ... and its prefill chunk" "$(admission_width)" "width=512"
check "[1] a bad profile is a 400" "$(chat "$WORK/bad.sse" 4 'X-MLX-Run: bad' 'X-MLX-Run-Profile: [1]')" "400"
check "[1] the same profile spelled another way answers" "$(chat "$WORK/p2.sse" 4 'X-MLX-Run: prof2' 'X-MLX-Run-Profile: { "prefill_chunk":512,"ctx_size":4096 }' 'X-MLX-Run-End: 1')" "200"
check "[1] ... on the same load" "$(ctx) $(admission_width)" "4096 width=512"
check "[1] an unknown profile key is a 400" "$(chat "$WORK/key.sse" 4 'X-MLX-Run: key' 'X-MLX-Run-Profile: {"ctx_sise": 4096}')" "400"
check "[1] ... and changed nothing" "$(ctx)" "4096"
check "[1] a run id over 64 bytes is a 400" "$(chat "$WORK/id.sse" 4 "X-MLX-Run: $(printf 'r%.0s' {1..65})")" "400"
check "[1] an unreadable estimate is a 400" "$(chat "$WORK/est.sse" 4 'X-MLX-Run: est' 'X-MLX-Run-Estimate: soon')" "400"
check "[1] a run marked high priority is a 400" "$(chat "$WORK/both.sse" 4 'X-MLX-Run: both' 'X-MLX-Priority: high')" "400"
check "[1] ... and none of them registered a run" "$(curl -s "$BASE/v1/lab/runs" | grep -cE '"id":"(key|est|both|r{65})"')" "0"
check "[1] the same headers on /v1/messages answer in its error shape" "$(curl -s "$BASE/v1/messages" -H 'Content-Type: application/json' -H 'X-MLX-Run: est' -H 'X-MLX-Run-Estimate: soon' \
    -d "{\"model\":\"$ID\",\"max_tokens\":4,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}" | python3 -c 'import json,sys; d=json.load(sys.stdin); print(d["type"], d["error"]["type"])')" "error invalid_request_error"
check "[1] an unmarked request is untouched" "$(chat "$WORK/plain.sse" 4)" "200"

# [2] prod reloads with the model's own settings
chat "$WORK/prod0.sse" 4 'X-MLX-Priority: high' >/dev/null
[ "$(ctx)" != "4096" ] && [ "$(admission_width)" != "width=512" ] && echo "[ok]   [2] prod reloads the model without the run's profile" || { echo "[FAIL] [2] prod kept the run's ctx_size"; FAILS=$((FAILS + 1)); }

# [3] preemption
chat "$WORK/long.sse" 4000 'X-MLX-Run: long' 'X-MLX-Run-Estimate: 600' >"$WORK/long.code" &
LONG=$!
listed long
check "[3] the queue lists the active run" "$(curl -s "$BASE/v1/lab/runs" | grep -c '"id":"long"')" "1"
check "[3] ... with its request in flight" "$(curl -s "$BASE/v1/lab/runs" | python3 -c 'import json,sys; print(next(r["live"] for r in json.load(sys.stdin)["runs"] if r["id"] == "long"))')" "1"
check "[3] prod answers past a long run" "$(chat "$WORK/prod.sse" 8 'X-MLX-Priority: high')" "200"
wait "$LONG"
check "[3] the run's stream ends preempted" "$(finish "$WORK/long.sse")" "preempted"
check "[3] the run's next request is a 503" "$(chat "$WORK/again.sse" 4 'X-MLX-Run: long')" "503"
grep -q '"preempted"' "$WORK/again.sse" && echo "[ok]   [3] ... named preempted" || { echo "[FAIL] [3] 503 body: $(cat "$WORK/again.sse")"; FAILS=$((FAILS + 1)); }

# A run past its estimate and its end header is still a run while its request generates.
chat "$WORK/late.sse" 4000 'X-MLX-Run: late' 'X-MLX-Run-Estimate: 1' 'X-MLX-Run-End: 1' >/dev/null &
LATE=$!
listed late; sleep 2
check "[3] prod answers past a run that outlived its estimate" "$(chat "$WORK/prod2.sse" 8 'X-MLX-Priority: high')" "200"
wait "$LATE"
check "[3] ... which was stopped, not left generating beside prod" "$(finish "$WORK/late.sse")" "preempted"

# A run about to finish is waited for.
chat "$WORK/short.sse" 24 'X-MLX-Run: short' 'X-MLX-Run-Estimate: 2' >/dev/null &
SHORT=$!
listed short
check "[3] prod answers after a short run" "$(chat "$WORK/prod3.sse" 8 'X-MLX-Priority: high')" "200"
wait "$SHORT"
check "[3] ... which finished on its own" "$(finish "$WORK/short.sse")" "length"

# The same stop, named on each surface's own field.
MSGS="\"messages\":[{\"role\":\"user\",\"content\":\"$PROMPT\"}]"
preempt_on ns-chat /v1/chat/completions "{\"model\":\"$ID\",\"max_tokens\":4000,\"temperature\":0,$MSGS}"
check "[3] non-stream chat: finish_reason" "$(field "$WORK/ns-chat.json" 'd["choices"][0]["finish_reason"]')" "preempted"
preempt_on ns-msg /v1/messages "{\"model\":\"$ID\",\"max_tokens\":4000,\"temperature\":0,$MSGS}"
check "[3] /v1/messages: stop_reason" "$(field "$WORK/ns-msg.json" 'd["stop_reason"]')" "preempted"
preempt_on ns-resp /v1/responses "{\"model\":\"$ID\",\"max_output_tokens\":4000,\"temperature\":0,\"input\":\"$PROMPT\"}"
check "[3] /v1/responses: incomplete, with the reason" "$(field "$WORK/ns-resp.json" 'd["status"], d["incomplete_details"]["reason"]')" "incomplete preempted"
preempt_on ns-oll /api/chat "{\"model\":\"$ID\",\"stream\":false,\"options\":{\"temperature\":0,\"num_predict\":4000},$MSGS}"
check "[3] /api/chat: done_reason" "$(field "$WORK/ns-oll.json" 'd["done_reason"]')" "preempted"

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
