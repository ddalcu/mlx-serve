#!/bin/bash
# Integration tests for the opt-in observability layer (--metrics):
#   * GET /metrics       — Prometheus text exposition (headless scraping)
#   * GET /metrics.json  — open JSON feed (drives the console's Monitoring pane)
#
# There is NO admin dashboard, NO auth, and NO admin mutations — the panel is
# open and read-only.
#
# Tests:
#  1. Without --metrics: /metrics + /metrics.json → 503.
#  2. With    --metrics: /metrics → 200 Prometheus text; /metrics.json → 200 JSON.
#  3. After one chat request: counters/histograms increment; live-gauge holds
#                             (live > 0 after a request, live == total at rest).
#  6. An embedding request counts in its model's usage row, a refused one nowhere (EMBED_TEST_MODEL, default bge-small).
#  7. An image job counts in its row and mlx_serve:media_job_seconds (IMAGE_TEST_MODEL, else SKIP).
#
# Usage: ./tests/test_metrics.sh [model_dir] [port]
#   Starts its own servers. Default model: Gemma 4 E4B 8-bit.
source "$(dirname "$0")/_lib_models.sh"

set -u
source "$(dirname "$0")/lib/server.sh"

MODEL="${1:-$(find_model mlx-community/gemma-4-e4b-it-8bit || echo "$HOME/.mlx-serve/models/mlx-community/gemma-4-e4b-it-8bit")}"
PORT="${2:-11291}"
BASE="http://127.0.0.1:$PORT"
BINARY="${BINARY:-./zig-out/bin/mlx-serve}"
LOG=/tmp/test_metrics.log
PASS=0
FAIL=0

RED='\033[0;31m'
GREEN='\033[0;32m'
NC='\033[0m'

check() {
    local desc="$1" ok="$2"
    if [ "$ok" = "1" ]; then
        PASS=$((PASS + 1)); echo -e "  ${GREEN}PASS${NC} $desc"
    else
        FAIL=$((FAIL + 1)); echo -e "  ${RED}FAIL${NC} $desc"
    fi
}

if [ ! -d "$MODEL" ]; then
    echo "SKIP: model dir not found: $MODEL (pass as first arg)"
    exit 0
fi

srv_preclean "$PORT"
sleep 1

wait_health() {
    srv_wait_health "$BASE" 90 1 && return 0
    echo "FAIL: server never became healthy on port $PORT"
    return 1
}

# ════════════════════════════════════════════════════════════════════════════
# Phase 1: Without --metrics, /metrics* return 503
# ════════════════════════════════════════════════════════════════════════════
echo ""
echo "── Phase 1: without --metrics ──"

"$BINARY" --model "$MODEL" --serve --port "$PORT" --no-pld --log-level warn > "$LOG" 2>&1 &
SERVER_PID=$!
trap 'kill "$SERVER_PID" 2>/dev/null; wait "$SERVER_PID" 2>/dev/null || true' EXIT
wait_health

STATUS=$(curl -s -o /dev/null -w "%{http_code}" "$BASE/metrics")
check "GET /metrics without --metrics → 503" "$([ "$STATUS" = "503" ] && echo 1 || echo 0)"

BODY=$(curl -s "$BASE/metrics")
check "503 body mentions 'not enabled'" "$(echo "$BODY" | grep -q "not enabled" && echo 1 || echo 0)"

STATUS=$(curl -s -o /dev/null -w "%{http_code}" "$BASE/metrics.json")
check "GET /metrics.json without --metrics → 503" "$([ "$STATUS" = "503" ] && echo 1 || echo 0)"

kill "$SERVER_PID" 2>/dev/null; wait "$SERVER_PID" 2>/dev/null || true
srv_preclean "$PORT"

# ════════════════════════════════════════════════════════════════════════════
# Phase 2: With --metrics, the endpoints answer
# ════════════════════════════════════════════════════════════════════════════
echo ""
echo "── Phase 2: with --metrics (idle — no requests yet) ──"

# --log-level info so the "Prometheus metrics: ENABLED" startup line is visible.
"$BINARY" --model "$MODEL" --serve --port "$PORT" --metrics --no-pld --ctx-size 32768 --log-level info > "$LOG" 2>&1 &
SERVER_PID=$!
trap 'kill "$SERVER_PID" 2>/dev/null; wait "$SERVER_PID" 2>/dev/null || true' EXIT
wait_health

check "startup log: 'Prometheus metrics: ENABLED'" \
    "$(grep -q "Prometheus metrics: ENABLED" "$LOG" && echo 1 || echo 0)"

STATUS=$(curl -s -o /dev/null -w "%{http_code}" "$BASE/metrics")
check "GET /metrics with --metrics → 200" "$([ "$STATUS" = "200" ] && echo 1 || echo 0)"

CT=$(curl -s -D - -o /dev/null "$BASE/metrics" | grep -i "^content-type:" | tr -d '\r')
check "Content-Type is Prometheus text MIME" \
    "$(echo "$CT" | grep -q "text/plain" && echo "$CT" | grep -q "version=0.0.4" && echo 1 || echo 0)"

BODY=$(curl -s "$BASE/metrics")
check "# HELP vllm:prompt_tokens_total present" \
    "$(echo "$BODY" | grep -q "# HELP vllm:prompt_tokens_total" && echo 1 || echo 0)"
check "# TYPE vllm:prompt_tokens_total counter" \
    "$(echo "$BODY" | grep -q "# TYPE vllm:prompt_tokens_total counter" && echo 1 || echo 0)"
check "# TYPE vllm:time_to_first_token_seconds histogram" \
    "$(echo "$BODY" | grep -q "# TYPE vllm:time_to_first_token_seconds histogram" && echo 1 || echo 0)"
check "TTFT +Inf bucket present" \
    "$(echo "$BODY" | grep -q 'vllm:time_to_first_token_seconds_bucket{le="+Inf"}' && echo 1 || echo 0)"
check "vllm:num_requests_running gauge present" \
    "$(echo "$BODY" | grep -q "# TYPE vllm:num_requests_running gauge" && echo 1 || echo 0)"
check "mlx_serve:gpu_utilization_pct gauge present" \
    "$(echo "$BODY" | grep -q "mlx_serve:gpu_utilization_pct" && echo 1 || echo 0)"
check "mlx_serve:memory_mb gauge present (TYPE line)" \
    "$(echo "$BODY" | grep -q "# TYPE mlx_serve:memory_mb gauge" && echo 1 || echo 0)"
check "mlx_serve:generation_tokens_live gauge present (TYPE line)" \
    "$(echo "$BODY" | grep -q "# TYPE mlx_serve:generation_tokens_live gauge" && echo 1 || echo 0)"

check "request_success_total is 0 before any requests" \
    "$(echo "$BODY" | grep "^vllm:request_success_total " | grep -q " 0$" && echo 1 || echo 0)"
check "prompt_tokens_total is 0 before any requests" \
    "$(echo "$BODY" | grep "^vllm:prompt_tokens_total " | grep -q " 0$" && echo 1 || echo 0)"

# JSON feed shape
JSTATUS=$(curl -s -o /dev/null -w "%{http_code}" "$BASE/metrics.json")
check "GET /metrics.json with --metrics → 200" "$([ "$JSTATUS" = "200" ] && echo 1 || echo 0)"
JCT=$(curl -s -D - -o /dev/null "$BASE/metrics.json" | grep -i "^content-type:" | tr -d '\r')
check "/metrics.json Content-Type is application/json" \
    "$(echo "$JCT" | grep -q "application/json" && echo 1 || echo 0)"
JBODY=$(curl -s "$BASE/metrics.json")
check "/metrics.json has 'counters' key"   "$(echo "$JBODY" | grep -q '"counters"' && echo 1 || echo 0)"
check "/metrics.json has 'gauges' key"     "$(echo "$JBODY" | grep -q '"gauges"' && echo 1 || echo 0)"
check "/metrics.json has 'histograms' key" "$(echo "$JBODY" | grep -q '"histograms"' && echo 1 || echo 0)"
check "/metrics.json has 'generation_tokens_live'" \
    "$(echo "$JBODY" | grep -q '"generation_tokens_live"' && echo 1 || echo 0)"
check "/metrics.json has 'bucket_counts'"  "$(echo "$JBODY" | grep -q '"bucket_counts"' && echo 1 || echo 0)"

# ════════════════════════════════════════════════════════════════════════════
# Phase 3: After one chat request, counters are non-zero
# ════════════════════════════════════════════════════════════════════════════
echo ""
echo "── Phase 3: after one chat completion ──"

CHAT=$(curl -s -X POST "$BASE/v1/chat/completions" \
    -H "Content-Type: application/json" \
    -d '{"model":"mlx-serve","messages":[{"role":"user","content":"Reply with one word: OK"}],"max_tokens":5,"temperature":0}')

check "chat completion returned a response" \
    "$(echo "$CHAT" | grep -q '"choices"' && echo 1 || echo 0)"

BODY2=$(curl -s "$BASE/metrics")

check "request_success_total == 1 after one request" \
    "$(echo "$BODY2" | grep "^vllm:request_success_total " | grep -q " 1$" && echo 1 || echo 0)"

PT=$(echo "$BODY2" | grep "^vllm:prompt_tokens_total " | awk '{print $2}')
check "prompt_tokens_total > 0 after one request" \
    "$([ -n "$PT" ] && [ "$PT" -gt 0 ] 2>/dev/null && echo 1 || echo 0)"

check "vllm:time_to_first_token_seconds_count == 1" \
    "$(echo "$BODY2" | grep "^vllm:time_to_first_token_seconds_count " | grep -q " 1$" && echo 1 || echo 0)"

check "vllm:e2e_request_latency_seconds_count == 1" \
    "$(echo "$BODY2" | grep "^vllm:e2e_request_latency_seconds_count " | grep -q " 1$" && echo 1 || echo 0)"

TTFT_INF=$(echo "$BODY2" | grep 'vllm:time_to_first_token_seconds_bucket{le="+Inf"}' | awk '{print $2}')
check "TTFT +Inf bucket == 1" \
    "$([ "$TTFT_INF" = "1" ] && echo 1 || echo 0)"

check "request_cancelled_total == 0" \
    "$(echo "$BODY2" | grep "^vllm:request_cancelled_total " | grep -q " 0$" && echo 1 || echo 0)"

# memory_mb must reflect the loaded model footprint (phys_footprint, not
# resident_size). Any loaded model footprints >500 MB.
MEM=$(echo "$BODY2" | grep "^mlx_serve:memory_mb " | awk '{print $2}')
check "mlx_serve:memory_mb > 500 (phys_footprint, not resident_size)" \
    "$([ -n "$MEM" ] && [ "$MEM" -gt 500 ] 2>/dev/null && echo 1 || echo 0)"

# generation_tokens_live (live tok/s source) = completed + in-flight. The gauge
# sampler ticks every 2s, so wait one cadence. With nothing decoding at scrape
# time it must equal generation_tokens_total AND be > 0.
sleep 3
BODY3=$(curl -s "$BASE/metrics")
GEN=$(echo "$BODY3" | grep "^vllm:generation_tokens_total " | awk '{print $2}')
LIVE=$(echo "$BODY3" | grep "^mlx_serve:generation_tokens_live " | awk '{print $2}')
check "generation_tokens_live > 0 after one request (sampler ticked)" \
    "$([ -n "$LIVE" ] && [ "$LIVE" -gt 0 ] 2>/dev/null && echo 1 || echo 0)"
check "generation_tokens_live == generation_tokens_total at rest (no slots decoding)" \
    "$([ -n "$LIVE" ] && [ -n "$GEN" ] && [ "$LIVE" = "$GEN" ] && echo 1 || echo 0)"

# ── Phase 4: prefill is visible WHILE it runs, not only when the request ends ──
#
# Regression: `prompt_tokens_total` and the prefill_time histogram only advance
# at request completion, and generated tokens only accrue during decode. So a
# multi-minute prefill pinned the GPU while the panel showed 0 tok/s decode and
# "—" prefill — the user could not tell a long prefill from a hung server.
# `mlx_serve:prefill_tokens_live` is the missing signal.
echo ""
echo "── Phase 4: live prefill gauge ──"

# At rest, no prefill is in flight.
sleep 3
IDLE_PRE=$(curl -s "$BASE/metrics" | grep "^mlx_serve:prefill_tokens_live " | awk '{print $2}')
IDLE_FWD=$(curl -s "$BASE/metrics" | grep "^mlx_serve:prefill_tokens_forwarded " | awk '{print $2}')
check "prefill_tokens_live == 0 at rest" \
    "$([ "$IDLE_PRE" = "0" ] && echo 1 || echo 0)"

# Build a prompt big enough that prefill spans several chunks (chunk = 8192
# tokens), then poll the gauge WHILE the request is still in flight.
BIG=$(python3 -c "print(('The quick brown fox jumps over the lazy dog. ' * 2600).strip())")
REQ=$(python3 -c "
import json,sys
print(json.dumps({'model':'mlx-serve','stream':False,'max_tokens':1,'temperature':0,
                  'messages':[{'role':'user','content':sys.stdin.read()}]}))" <<< "$BIG")

curl -s -m 300 "$BASE/v1/chat/completions" -H 'Content-Type: application/json' -d "$REQ" >/dev/null &
CURL_PID=$!

SAW_LIVE=0
SAW_PHASE=0
MAX_SEEN=0
for _ in $(seq 1 200); do
    kill -0 $CURL_PID 2>/dev/null || break     # request finished
    read -r V P <<< "$(curl -s -m 2 "$BASE/metrics.json" | python3 -c "
import json,sys
try:
    g = json.load(sys.stdin)['gauges']
    print(g.get('prefill_tokens_live', 0), g.get('requests_prefilling', 0))
except Exception: print(0, 0)" 2>/dev/null)"
    [ -n "$P" ] && [ "$P" -gt 0 ] 2>/dev/null && SAW_PHASE=1
    [ -n "$V" ] && [ "$V" -gt "$MAX_SEEN" ] 2>/dev/null && MAX_SEEN=$V
    [ -n "$V" ] && [ "$V" -gt 0 ] 2>/dev/null && SAW_LIVE=1 && break
    sleep 0.5
done
wait $CURL_PID 2>/dev/null

check "prefill_tokens_live > 0 DURING a long prefill (saw $MAX_SEEN tokens in flight)" "$SAW_LIVE"
check "requests_prefilling was 1 during the prefill (phase visible before the first chunk)" "$SAW_PHASE"

# ...and it returns to 0 once the prefill is done.
sleep 3
DONE_PRE=$(curl -s "$BASE/metrics" | grep "^mlx_serve:prefill_tokens_live " | awk '{print $2}')
DONE_PHASE=$(curl -s "$BASE/metrics" | grep "^mlx_serve:requests_prefilling " | awk '{print $2}')
check "prefill_tokens_live back to 0 after the request completes" \
    "$([ "$DONE_PRE" = "0" ] && echo 1 || echo 0)"
DONE_FWD=$(curl -s "$BASE/metrics" | grep "^mlx_serve:prefill_tokens_forwarded " | awk '{print $2}')
check "prefill_tokens_forwarded kept what the prefill read ($IDLE_FWD -> $DONE_FWD)" \
    "$([ -n "$IDLE_FWD" ] && [ -n "$DONE_FWD" ] && [ $((DONE_FWD - IDLE_FWD)) -ge 8192 ] && echo 1 || echo 0)"
check "requests_prefilling back to 0 after the request completes" \
    "$([ "$DONE_PHASE" = "0" ] && echo 1 || echo 0)"

# ── Phase 5: prefill throughput must exclude prefix-cache restores ──
#
# `prompt_tokens_total` bills every prompt token; `prefill_time_seconds` only
# ticks for tokens actually forwarded. Dividing the first by the second inflated
# the panel's prefill tok/s by prompt/(prompt-cached) — 10.6x on a warm
# multi-turn 35B MoE session (9.8K tok/s reported, ~220 real).
echo ""
echo "── Phase 5: prefill tok/s excludes cached tokens ──"

read_counter() { curl -s "$BASE/metrics" | grep "^$1 " | awk '{print $2}'; }

# Same prompt twice: the second request must hit the hot prefix cache.
WARM='{"model":"mlx-serve","max_tokens":1,"temperature":0,"messages":[{"role":"user","content":"Count slowly and describe each number in one clause: one two three four five six seven eight nine ten eleven twelve."}]}'
curl -s -m 120 "$BASE/v1/chat/completions" -H 'Content-Type: application/json' -d "$WARM" >/dev/null
P1=$(read_counter "vllm:prompt_tokens_total")
F1=$(read_counter "mlx_serve:prefill_tokens_total")

curl -s -m 120 "$BASE/v1/chat/completions" -H 'Content-Type: application/json' -d "$WARM" >/dev/null
P2=$(read_counter "vllm:prompt_tokens_total")
F2=$(read_counter "mlx_serve:prefill_tokens_total")
C2=$(read_counter "mlx_serve:prefix_cache_tokens_total")

DP=$((P2 - P1))   # billed prompt tokens of the warm request
DF=$((F2 - F1))   # tokens it actually forwarded

check "warm request still bills its full prompt (prompt_tokens_total +$DP)" \
    "$([ "$DP" -gt 0 ] 2>/dev/null && echo 1 || echo 0)"
check "warm request forwards FEWER tokens than it bills ($DF < $DP)" \
    "$([ "$DF" -lt "$DP" ] 2>/dev/null && echo 1 || echo 0)"
check "prefix_cache_tokens_total > 0 after a cache hit" \
    "$([ -n "$C2" ] && [ "$C2" -gt 0 ] 2>/dev/null && echo 1 || echo 0)"
# The invariant that makes prefill tok/s trustworthy.
check "forwarded + restored == billed ($F2 + $C2 == $P2)" \
    "$([ $((F2 + C2)) -eq "$P2" ] 2>/dev/null && echo 1 || echo 0)"

# The panel divides by this counter; it must never exceed the billed total.
check "prefill_tokens_total <= prompt_tokens_total" \
    "$([ "$F2" -le "$P2" ] 2>/dev/null && echo 1 || echo 0)"

# ── Phase 6: an embedding request counts in its model's usage row ──
#
# An embedding that answered carries its request, tokens and forward time on its row's embedding fields, and nothing
# in the generation counters; one refused after its forward (an oversized `dimensions`) counts nowhere. Each pack is
# loaded first: a `--model <path>` server registers nothing else, and the row is keyed by the id the load returns.
load_id() { # load_id <model path>: the registry id POST /v1/load-model gives it, empty on failure
    curl -s -m 600 -X POST "$BASE/v1/load-model" -H 'Content-Type: application/json' -d "{\"model\":\"$1\"}" |
        python3 -c 'import json, sys; print(json.load(sys.stdin)["model"]["id"])' 2>/dev/null
}
usage_field() { # usage_field <model id> <field>; -1 when the model has no row
    curl -s "$BASE/metrics.json" | python3 -c '
import json, sys
for r in json.load(sys.stdin)["usage"]:
    if r["model"] == sys.argv[1]:
        print(r[sys.argv[2]]); break
else:
    print(-1)' "$1" "$2"
}

EMBED_MODEL="${EMBED_TEST_MODEL:-$(find_model mlx-community/bge-small-en-v1.5-8bit || true)}"
echo ""
if [ -d "$EMBED_MODEL" ]; then
    echo "── Phase 6: embeddings in the per-model usage ──"
    EID=$(load_id "$EMBED_MODEL")
    check "embedding model loads ($EID)" "$([ -n "$EID" ] && echo 1 || echo 0)"
    P6=$(read_counter "vllm:prompt_tokens_total"); S6=$(read_counter "vllm:request_success_total")
    E_TOKENS=$(curl -s -m 120 "$BASE/v1/embeddings" -H 'Content-Type: application/json' \
        -d "{\"model\":\"$EID\",\"input\":[\"one fox\",\"two quick brown foxes jump\"]}" |
        python3 -c 'import json, sys; print(json.load(sys.stdin)["usage"]["prompt_tokens"])' 2>/dev/null)
    check "embedding answered with usage tokens ($E_TOKENS)" "$([ -n "$E_TOKENS" ] && [ "$E_TOKENS" -gt 0 ] 2>/dev/null && echo 1 || echo 0)"
    check "its row counts one embedding request" "$([ "$(usage_field "$EID" embedding_requests)" = "1" ] && echo 1 || echo 0)"
    check "its row counts the request's tokens ($E_TOKENS)" "$([ "$(usage_field "$EID" embedding_tokens)" = "$E_TOKENS" ] && echo 1 || echo 0)"
    check "its row carries the forward time" "$([ "$(usage_field "$EID" embedding_ns)" -gt 0 ] 2>/dev/null && echo 1 || echo 0)"
    check "mlx_serve:embedding_seconds_count == 1" "$([ "$(read_counter "mlx_serve:embedding_seconds_count")" = "1" ] && echo 1 || echo 0)"
    check "the generation counters did not move (prompt $P6, success $S6)" \
        "$([ "$(read_counter "vllm:prompt_tokens_total")" = "$P6" ] && [ "$(read_counter "vllm:request_success_total")" = "$S6" ] && echo 1 || echo 0)"
    CODE=$(curl -s -m 120 -o /dev/null -w "%{http_code}" "$BASE/v1/embeddings" -H 'Content-Type: application/json' \
        -d "{\"model\":\"$EID\",\"input\":\"one fox\",\"dimensions\":100000}")
    check "an oversized dimensions → 400 ($CODE), counted nowhere" \
        "$([ "$CODE" = "400" ] && [ "$(usage_field "$EID" embedding_requests)" = "1" ] && echo 1 || echo 0)"
else
    echo "── Phase 6: SKIP (no embedding model; set EMBED_TEST_MODEL) ──"
fi

# ── Phase 7: an image job counts in its model's usage row and the media histogram ──
IMAGE_MODEL="${IMAGE_TEST_MODEL:-}"
echo ""
if [ -d "$IMAGE_MODEL" ]; then
    echo "── Phase 7: an image job in the per-model usage ──"
    IID=$(load_id "$IMAGE_MODEL")
    check "image model loads ($IID)" "$([ -n "$IID" ] && echo 1 || echo 0)"
    M0=$(read_counter "mlx_serve:media_job_seconds_count")
    CODE=$(curl -s -m 900 -o /dev/null -w "%{http_code}" "$BASE/v1/images/generations" -H 'Content-Type: application/json' \
        -d "{\"model\":\"$IID\",\"prompt\":\"a red apple on a wooden table\",\"size\":\"256x256\",\"steps\":2}")
    check "image request → 200 ($CODE)" "$([ "$CODE" = "200" ] && echo 1 || echo 0)"
    M1=$(read_counter "mlx_serve:media_job_seconds_count")
    check "mlx_serve:media_job_seconds_count +1 ($M0 -> $M1)" "$([ $((M1 - M0)) -eq 1 ] 2>/dev/null && echo 1 || echo 0)"
    check "its row counts one media job" "$([ "$(usage_field "$IID" media_requests)" = "1" ] && echo 1 || echo 0)"
    check "its row carries the job's time" "$([ "$(usage_field "$IID" media_ns)" -gt 0 ] 2>/dev/null && echo 1 || echo 0)"
    check "its row counts no token request" "$([ "$(usage_field "$IID" requests)" = "0" ] && echo 1 || echo 0)"
else
    echo "── Phase 7: SKIP (set IMAGE_TEST_MODEL to an image pack) ──"
fi

# ── Summary ─────────────────────────────────────────────────────────────────
echo ""
TOTAL=$((PASS + FAIL))
if [ "$FAIL" -eq 0 ]; then
    echo -e "${GREEN}PASS${NC} $TOTAL/$TOTAL tests passed"
    exit 0
else
    echo -e "${RED}FAIL${NC} $FAIL/$TOTAL tests failed"
    echo ""
    echo "--- Server log (last 20 lines) ---"
    tail -20 "$LOG" 2>/dev/null || true
    exit 1
fi
