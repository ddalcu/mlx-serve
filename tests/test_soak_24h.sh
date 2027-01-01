#!/bin/bash
# test_soak_24h.sh — 4-way concurrent soak (`--max-concurrent 4 --kv-quant 4`): plain chat, an agent loop with
# thinking, /v1/messages and a tool round trip run in parallel for SOAK_DURATION_HOURS (default 24). RSS/VSZ every
# 5 min (every minute under 2 h) to tests/soak_log.csv, /health within 5 s every 30 min; FAIL when RSS drifts > 5%
# from the first sample 3 minutes in, past warm-up (> 10% under 4 h). Require successful requests
# from every worker, positive RSS samples and final health. Warn on transient health failures.
#
#   SOAK_DURATION_HOURS=1 [SOAK_MODEL=<dir>] ./tests/test_soak_24h.sh
#   SOAK_DURATION_MINUTES=30 ./tests/test_soak_24h.sh   (a release check; wins over the hours)

set -e
source "$(dirname "$0")/lib/server.sh"

SOAK_DURATION_HOURS="${SOAK_DURATION_HOURS:-24}"
PORT="${PORT:-8095}"
source "$(dirname "$0")/_lib_models.sh"
MODEL="${SOAK_MODEL:-${1:-$(find_model mlx-community/gemma-4-e4b-it-4bit || true)}}"
BASE="http://127.0.0.1:$PORT"
LOG_DIR="${SOAK_LOG_DIR:-./tests}"
SAMPLE_LOG="$LOG_DIR/soak_log.csv"

DURATION_SEC=$(( ${SOAK_DURATION_MINUTES:-$(( SOAK_DURATION_HOURS * 60 ))} * 60 ))
# Drift threshold: 5% for ≥4h runs, 10% for shorter runs (warm-up dominates).
if [ "$DURATION_SEC" -ge 14400 ]; then
    DRIFT_THRESHOLD_PCT="${DRIFT_THRESHOLD_PCT:-5}"
else
    DRIFT_THRESHOLD_PCT="${DRIFT_THRESHOLD_PCT:-10}"
fi

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[0;33m'
NC='\033[0m'

if [ ! -d "$MODEL" ]; then
    echo -e "${YELLOW}SKIP${NC} test_soak_24h: $MODEL not found."
    exit 0
fi
if [ ! -f "$MODEL/config.json" ]; then
    echo -e "${RED}FAIL${NC} $MODEL/config.json missing — not a valid model directory."
    exit 1
fi
BINARY="${MLX_SERVE_BINARY:-./zig-out/bin/mlx-serve}"
if [ ! -x "$BINARY" ]; then
    echo -e "${RED}FAIL${NC} $BINARY not found. Build first with 'zig build -Doptimize=ReleaseFast'."
    exit 1
fi

SAMPLE_INTERVAL_SEC=300            # 5 minutes
HEALTH_INTERVAL_SEC=1800           # 30 minutes
# Shorter test → shorter sample interval so we get >= 4 samples even at 1h.
if [ "$DURATION_SEC" -lt 7200 ]; then
    SAMPLE_INTERVAL_SEC=60
    HEALTH_INTERVAL_SEC=300
fi

echo "== Plan 01 A8 — 24h concurrent soak =="
echo "  duration:           ${DURATION_SEC}s"
echo "  model:              $MODEL"
echo "  drift threshold:    ${DRIFT_THRESHOLD_PCT}%"
echo "  sample interval:    ${SAMPLE_INTERVAL_SEC}s"
echo "  health interval:    ${HEALTH_INTERVAL_SEC}s"
echo "  log:                $SAMPLE_LOG"
echo

srv_preclean "$PORT"
sleep 2

SERVER_LOG=$(mktemp)
CHECK_LOG=$(mktemp)
echo "  starting server (--max-concurrent 4 --kv-quant 4)..."
"$BINARY" --model "$MODEL" --serve --port "$PORT" \
    --max-concurrent 4 --kv-quant 4 \
    ${MLX_SERVE_TEST_EXTRA_ARGS:-} > "$SERVER_LOG" 2>&1 &
SERVER_PID=$!

# Background-worker PIDs (recorded so cleanup can kill them).
WORKER_PIDS=()
SAMPLER_PID=""
HEALTH_PID=""

cleanup() {
    echo
    echo "  shutting down workers + server..."
    for pid in "${WORKER_PIDS[@]}"; do kill "$pid" 2>/dev/null || true; done
    [ -n "$SAMPLER_PID" ] && kill "$SAMPLER_PID" 2>/dev/null || true
    [ -n "$HEALTH_PID" ] && kill "$HEALTH_PID" 2>/dev/null || true
    kill "$SERVER_PID" 2>/dev/null || true
    wait 2>/dev/null || true
}
trap cleanup EXIT INT TERM

up=0
srv_wait_health "$BASE" 120 1 "$SERVER_PID" && up=1
if [ "$up" != "1" ]; then
    echo -e "${RED}FAIL${NC} server did not become healthy within 120s"
    tail -50 "$SERVER_LOG"
    exit 1
fi
echo -e "  ${GREEN}server up${NC} (pid=$SERVER_PID)"

mkdir -p "$LOG_DIR"
echo "ts,rss_kb,vsz_kb" > "$SAMPLE_LOG"

# Background functions run in subshells. Record the first success per worker
# and latch errors outside the server's stdout/stderr.
workload_request() {
    local worker=$1 attempt=$2 status
    shift 2
    if status=$(curl -sS --max-time 600 -o /dev/null -w '%{http_code}' "$@") && [[ "$status" == 2?? ]]; then
        if [ "$attempt" = 0 ]; then echo "$worker OK" >> "$CHECK_LOG"; fi
    else
        echo "$worker failed (HTTP $status)" >> "$CHECK_LOG"
        echo -e "${RED}FAIL${NC} $worker request failed (HTTP $status)" >&2
        return 1
    fi
}

healthy() {
    local status
    status=$(curl -s --max-time 5 -o /dev/null -w '%{http_code}' "$BASE/health") && [ "$status" = 200 ]
}

# ── Workload 1: chat completions ───────────────────────────────────────────
workload_chat() {
    local i=0
    while true; do
        local mt=$(( 50 + (i % 10) * 50 ))
        workload_request chat "$i" -X POST -H "Content-Type: application/json" \
            -d "{\"model\":\"mlx-serve\",\"messages\":[{\"role\":\"user\",\"content\":\"Briefly describe item ${i}.\"}],\"max_tokens\":${mt},\"temperature\":0.0,\"stream\":false}" \
            "$BASE/v1/chat/completions"
        i=$(( i + 1 ))
        sleep 0.5
    done
}

# ── Workload 2: agent-loop style (multi-turn fact recall) ─────────────────
workload_agent() {
    local i=0
    while true; do
        # Three-turn synthetic conversation with thinking enabled.
        workload_request agent "$i" -X POST -H "Content-Type: application/json" \
            -d "{\"model\":\"mlx-serve\",\"messages\":[{\"role\":\"system\",\"content\":\"You are a helpful assistant.\"},{\"role\":\"user\",\"content\":\"Remember: my favorite color is #${i}.\"},{\"role\":\"assistant\",\"content\":\"Got it.\"},{\"role\":\"user\",\"content\":\"What did I just say?\"}],\"max_tokens\":80,\"temperature\":0.0,\"stream\":false}" \
            "$BASE/v1/chat/completions"
        i=$(( i + 1 ))
        sleep 1
    done
}

# ── Workload 3: Anthropic /v1/messages ────────────────────────────────────
workload_anthropic() {
    local i=0
    while true; do
        workload_request anthropic "$i" -X POST -H "Content-Type: application/json" -H "anthropic-version: 2023-06-01" \
            -d "{\"model\":\"mlx-serve\",\"max_tokens\":64,\"messages\":[{\"role\":\"user\",\"content\":\"List ${i} random colors.\"}]}" \
            "$BASE/v1/messages"
        i=$(( i + 1 ))
        sleep 1
    done
}

# ── Workload 4: tool-calling round-trip ───────────────────────────────────
workload_tools() {
    local i=0
    while true; do
        workload_request tools "$i" -X POST -H "Content-Type: application/json" \
            -d "{\"model\":\"mlx-serve\",\"messages\":[{\"role\":\"user\",\"content\":\"What's the weather in city #${i}? Use the get_weather tool.\"}],\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"description\":\"Look up weather.\",\"parameters\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}},\"required\":[\"city\"]}}}],\"max_tokens\":64,\"temperature\":0.0,\"stream\":false}" \
            "$BASE/v1/chat/completions"
        i=$(( i + 1 ))
        sleep 1
    done
}

# ── Sampler: ps every $SAMPLE_INTERVAL_SEC ───────────────────────────────
sampler() {
    while true; do
        local rss vsz ts
        ts=$(date +%s)
        # macOS ps emits header; tail -n1 takes the data line.
        read -r rss vsz < <(ps -o rss=,vsz= -p "$SERVER_PID" 2>/dev/null) || rss=0
        echo "${ts},${rss},${vsz}" >> "$SAMPLE_LOG"
        sleep "$SAMPLE_INTERVAL_SEC"
    done
}

# ── Health checker: every $HEALTH_INTERVAL_SEC ─────────────────────────────
health_checker() {
    while true; do
        if ! healthy; then
            echo HEALTH-FAIL >> "$CHECK_LOG"
            echo -e "$(date '+%Y-%m-%d %H:%M:%S') ${RED}HEALTH-FAIL${NC}: /health did not respond within 5s" >&2
            # Don't exit — the main loop will catch a true crash via pid check.
        fi
        sleep "$HEALTH_INTERVAL_SEC"
    done
}

echo "  starting 4 workers + sampler + health checker..."
workload_chat       & WORKER_PIDS+=($!)
workload_agent      & WORKER_PIDS+=($!)
workload_anthropic  & WORKER_PIDS+=($!)
workload_tools      & WORKER_PIDS+=($!)
sampler             & SAMPLER_PID=$!
health_checker      & HEALTH_PID=$!

START_TS=$(date +%s)
END_TS=$(( START_TS + DURATION_SEC ))

while [ "$(date +%s)" -lt "$END_TS" ]; do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
        echo -e "${RED}FAIL${NC} server pid $SERVER_PID is gone — crashed at $(date '+%Y-%m-%d %H:%M:%S')."
        tail -100 "$SERVER_LOG"
        exit 1
    fi
    if grep -q ' failed ' "$CHECK_LOG"; then exit 1; fi
    # Sleep until next health check window — but cap so the kill -0 above
    # runs at least every minute.
    sleep 60
done

echo
echo "  duration elapsed; analyzing samples..."

if ! kill -0 "$SERVER_PID" 2>/dev/null || ! healthy; then
    echo -e "${RED}FAIL${NC} server unavailable at end of soak"
    exit 1
fi
for worker in chat agent anthropic tools; do
    if ! grep -qx "$worker OK" "$CHECK_LOG"; then
        echo -e "${RED}FAIL${NC} $worker had no successful requests"
        exit 1
    fi
done

N_SAMPLES=$(tail -n +2 "$SAMPLE_LOG" | wc -l | tr -d ' ')

DRIFT=$(python3 - "$SAMPLE_LOG" <<'PY'
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1])))
if any(int(r['rss_kb']) <= 0 for r in rows):
    sys.exit("FAIL: invalid RSS sample")
# Baseline: the first sample 3 minutes in, so warm-up (page faults, kernel compiles, the
# workers' caches and the allocator pool filling) doesn't count as drift. A run with no sample
# past it (the server died early) has no drift to measure: "short".
t0 = int(rows[0]['ts']) if rows else 0
base_idx = next((i for i, r in enumerate(rows) if int(r['ts']) - t0 >= 180), None)
if base_idx is None or base_idx == len(rows) - 1:
    print("short")
else:
    base = int(rows[base_idx]['rss_kb'])
    print(f"{100.0 * (int(rows[-1]['rss_kb']) - base) / base:.2f}")
PY
)
if [ "$DRIFT" = "short" ]; then
    echo -e "${RED}FAIL${NC} $N_SAMPLES sample(s), none past minute 3 with one after it: the run ended too early to measure drift"
    exit 1
fi
echo "  samples:   $N_SAMPLES"
echo "  RSS drift: ${DRIFT}% (threshold ${DRIFT_THRESHOLD_PCT}%)"

FAIL=0
# Growth is the leak; a footprint that shrinks (pools returned, caches trimmed) is not.
OK=$(python3 -c "print(1 if ${DRIFT} <= ${DRIFT_THRESHOLD_PCT} else 0)")
if [ "$OK" != "1" ]; then
    echo -e "${RED}FAIL${NC} RSS drift ${DRIFT}% exceeded threshold ${DRIFT_THRESHOLD_PCT}%"
    FAIL=1
else
    echo -e "${GREEN}PASS${NC} RSS drift within bound"
fi

if grep -q ' failed ' "$CHECK_LOG"; then FAIL=1; fi
HEALTH_FAILS=$(grep -cx HEALTH-FAIL "$CHECK_LOG" || true)
if [ "$HEALTH_FAILS" -gt 0 ]; then
    echo -e "${YELLOW}WARN${NC} $HEALTH_FAILS /health failures observed during run"
fi

exit $FAIL
