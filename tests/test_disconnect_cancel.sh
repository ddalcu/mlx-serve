#!/bin/bash
# test_disconnect_cancel.sh — client disconnects during a long prefill: SSE keepalives flow every 5 s while a request
# waits for its first token (Anthropic `ping`, OpenAI `: keepalive`), and a vanished client cancels its slot within
# one probe interval (the chunk loop aborts with error.Cancelled) instead of prefilling for a ghost.
#
#   ./tests/test_disconnect_cancel.sh [model_dir] [port]   # starts its own server; default Gemma 4 E4B 8-bit

T=$(mktemp -d)  # per run: another user's leftovers in /tmp are not ours to overwrite
set -u
source "$(dirname "$0")/lib/server.sh"

source "$(dirname "$0")/_lib_models.sh"
# The ~27k-token prompt needs ~4 GB of KV beside the weights.
MODEL="${1:-$(MODEL_HEADROOM_GB=6 find_fitting_model mlx-community/gemma-4-e4b-it-8bit mlx-community/gemma-4-e4b-it-4bit)}"
PORT="${2:-11264}"
BASE="http://127.0.0.1:$PORT"
BINARY="${BINARY:-./zig-out/bin/mlx-serve}"
LOG=$T/test_disconnect_cancel.log
PASS=0
FAIL=0

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[0;33m'
NC='\033[0m'

check() {
    local desc="$1" ok="$2"
    if [ "$ok" = "1" ]; then
        PASS=$((PASS + 1)); echo -e "  ${GREEN}PASS${NC} $desc"
    else
        FAIL=$((FAIL + 1)); echo -e "  ${RED}FAIL${NC} $desc"
    fi
}
# check_timed: a check that needs a prefill longer than the keepalive window (see FAST below).
check_timed() {
    if [ "$FAST" = 1 ]; then echo -e "  ${YELLOW}SKIP${NC} $1 (prefill ${DUR}s: raise DISCONNECT_PROMPT_WORDS)"
    else check "$@"; fi
}

if [ ! -d "$MODEL" ]; then
    echo "SKIP: model dir not found: $MODEL"
    exit 0
fi

srv_preclean "$PORT"
sleep 1
# --no-pld for predictable prefill timing; big ctx for the long prompt.
# A prefill shorter than two 5 s keepalive periods observes nothing, and checks 1-2 SKIP: on a chip that
# prefills E4B past 8k tok/s (M5 Ultra, 3.2 s for the default prompt) raise the word count to run them.
WORDS="${DISCONNECT_PROMPT_WORDS:-9000}"
CTX=$(( (WORDS * 3 + 8191) / 8192 * 8192 + 8192 ))
"$BINARY" --model "$MODEL" --serve --port "$PORT" --ctx-size "$CTX" --no-pld --metrics --log-level debug > "$LOG" 2>&1 &
SERVER_PID=$!
trap 'srv_stop $SERVER_PID' EXIT

srv_wait_health "$BASE" 120 2 || { echo "FAIL: server did not come up"; exit 1; }

# ~27K-token unique-ish prompts (≈40-60s cold prefill on E4B) — slow enough
# that keepalives and the disconnect window are clearly observable. Distinct
# seeds per check: a shared prompt would let check 2's ghost ride check 1's
# hot-prefix-cache entry and skip the cold prefill entirely.
big_body() { # $1 = seed -> JSON on stdout
    python3 - "$1" "$WORDS" <<'EOF'
import json, random, sys
random.seed(int(sys.argv[1]))
n_words = int(sys.argv[2])
words = ["alpha","bridge","cobalt","delta","ember","fjord","glacier","harbor",
         "isotope","jasper","kelvin","lumen","meridian","nectar","onyx","prism"]
text = " ".join(random.choice(words) + str(i % 97) for i in range(n_words))
print(json.dumps({
    "model": "m", "max_tokens": 40, "stream": True,
    "messages": [{"role": "user", "content": "Summarize this in one word: " + text}],
}))
EOF
}
big_body 7 > $T/disconnect_cancel_big.json
big_body 1234 > $T/disconnect_cancel_big2.json

echo "1. keepalive pings flow during a long prefill (/v1/messages stream)"
T0=$(date +%s)
curl -sN -m 120 "$BASE/v1/messages" -H 'Content-Type: application/json' \
    -d @$T/disconnect_cancel_big.json > $T/disconnect_keepalive.sse
DUR=$(( $(date +%s) - T0 ))
# Under two 5 s keepalive periods the stream carries only the initial ping, and check 2's client (gone at 3 s)
# leaves after the ghost already prefilled, so nothing here can be observed: SKIP, never a vacuous PASS or FAIL.
FAST=$(( DUR < 10 ? 1 : 0 ))
PINGS=$(grep -c '"type":"ping"' $T/disconnect_keepalive.sse)
echo "    -> $PINGS ping event(s) over ${DUR}s"
check_timed "≥2 ping events (initial + ≥1 during prefill)" "$([ "$PINGS" -ge 2 ] && echo 1 || echo 0)"
grep -q '"type":"message_stop"' $T/disconnect_keepalive.sse
check "request still completes normally" "$([ $? -eq 0 ] && echo 1 || echo 0)"

echo "2. disconnect mid-prefill cancels the ghost; next request not blocked"
# Client gives up after 3s — mirrors Claude Code's timeout+retry behavior.
curl -sN -m 3 "$BASE/v1/messages" -H 'Content-Type: application/json' \
    -d @$T/disconnect_cancel_big2.json > /dev/null 2>&1
START=$(date +%s)
SMALL=$(curl -s -m 60 "$BASE/v1/messages" -H 'Content-Type: application/json' \
    -d '{"model":"m","max_tokens":8,"messages":[{"role":"user","content":"Say OK."}]}')
ELAPSED=$(( $(date +%s) - START ))
echo "    -> follow-up request took ${ELAPSED}s"
echo "$SMALL" | grep -q '"type":"message"'
check "follow-up request succeeded" "$([ $? -eq 0 ] && echo 1 || echo 0)"
# Post-fix: ghost noticed within one keepalive interval (10s) + chunk abort.
# Pre-fix: the follow-up waits out the ghost's entire remaining prefill+decode.
check_timed "follow-up completed in <12s (ghost cancelled)" "$([ "$ELAPSED" -lt 12 ] && echo 1 || echo 0)"
# A follow-up admitted at a chunk boundary can finish before the next liveness probe.
for _ in $(seq 1 15); do grep -q "client disconnected" "$LOG" && break; sleep 1; done
grep -q "client disconnected" "$LOG"
check_timed "server logged the disconnect-cancel" "$([ $? -eq 0 ] && echo 1 || echo 0)"

echo "3. disconnect mid-decode cancels a non-stream ghost (stream=false)"
# A non-stream request never idles once tokens flow, so an idle-only peer probe misses a client that left mid-decode.
# ignore_eos keeps it decoding past the client's 5 s even when the checkpoint abbreviates the count.
curl -s -m 5 "$BASE/v1/chat/completions" -H 'Content-Type: application/json' \
    -d '{"model":"m","max_tokens":6000,"stream":false,"ignore_eos":true,"messages":[{"role":"user","content":"Count from 1 to 3000, one number per line."}]}' > /dev/null 2>&1
# A batching server serves a follow-up beside a ghost, so timing cannot tell; the running count can.
sleep 8
LIVE=$(curl -s -m 10 "$BASE/metrics.json" | python3 -c 'import sys,json; print(json.load(sys.stdin).get("gauges",{}).get("requests_running",-1))')
echo "    -> requests still running 8s after the client left: $LIVE"
check "no request still decoding for the departed client" "$([ "$LIVE" = 0 ] && echo 1 || echo 0)"
SMALL=$(curl -s -m 120 "$BASE/v1/messages" -H 'Content-Type: application/json' \
    -d '{"model":"m","max_tokens":8,"messages":[{"role":"user","content":"Say OK."}]}')
echo "$SMALL" | grep -q '"type":"message"'
check "follow-up request succeeded" "$([ $? -eq 0 ] && echo 1 || echo 0)"
grep -q "client disconnected while decoding (non-stream)" "$LOG"
check "server logged the non-stream decode cancel" "$([ $? -eq 0 ] && echo 1 || echo 0)"

echo ""
echo "===== $PASS passed, $FAIL failed ====="
[ "$FAIL" -eq 0 ] || exit 1
