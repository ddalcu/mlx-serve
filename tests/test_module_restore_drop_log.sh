#!/bin/bash
# DeepSeek-V4.1: a RAM module restore that admission drops says so in the log, and the turn prefills cold.
# DSV41_TEST_MODEL=<pack> MLX_SERVE_BINARY=<ReleaseFast binary> bash tests/test_module_restore_drop_log.sh
# The drop needs a GPU ceiling where the warm turn does not fit beside its own restored state but the cold one does.
# Without DROP_CEILING_MB the script finds one: a first boot measures the weights, the entry and the bill, a second
# boot runs under weights + bill + half the entry. Pass DROP_CEILING_MB to reuse a measured ceiling.
# DROP_PROMPT_LINES sizes the conversation (default 9000 lines, about 200k tokens; the window is about one entry).

set -euo pipefail
source "$(dirname "$0")/lib/server.sh"

MODEL="${DSV41_TEST_MODEL:-}"
[ -n "$MODEL" ] || { echo "SKIP: DSV41_TEST_MODEL not set"; exit 0; }
BINARY="${MLX_SERVE_BINARY:-./zig-out/bin/mlx-serve}"
[ -x "$BINARY" ] || { echo "FAIL: $BINARY not found. Build first."; exit 1; }
PORT="${DROP_TEST_PORT:-19048}"
BASE="http://127.0.0.1:$PORT"
LINES="${DROP_PROMPT_LINES:-9000}"
CTX="${DROP_CTX:-262144}"
mkdir -p "$HOME/claude-tmp"
OUT=$(mktemp -d "$HOME/claude-tmp/module-restore-drop.XXXXXX")
SERVER_PID=""

cleanup() {
    local rc=$?
    trap - EXIT
    srv_stop "$SERVER_PID"
    if [ "$rc" = 0 ]; then rm -rf "$OUT"; else echo "artifacts: $OUT"; fi
    exit "$rc"
}
trap cleanup EXIT

start_server() { # label, ceiling MB (0 = the machine's), log level
    local label="$1" ceiling="$2" level="$3"
    LOG="$OUT/$label.server.log"
    srv_preclean "$PORT"
    mkdir -p "$OUT/$label-home"
    # The forced ceiling sits a few GB above the weights, below the load pre-flight's warm-up margin.
    local preflight=()
    [ "$ceiling" = 0 ] || preflight=(--skip-mem-preflight)
    env HOME="$OUT/$label-home" MLX_SERVE_GPU_CEILING_MB="$ceiling" "$BINARY" --model "$MODEL" --serve \
        --host 127.0.0.1 --port "$PORT" --ctx-size "$CTX" --max-resident-models 1 --metrics \
        --prefill-chunk 4096 --prefix-cache-entries 8 --prefix-cache-mem 8GB --prefix-cache-disk off \
        ${preflight[@]+"${preflight[@]}"} --log-level "$level" > "$LOG" 2>&1 &
    SERVER_PID=$!
    srv_wait_health "$BASE" 1800 1 "$SERVER_PID" || { echo "FAIL: server did not start"; tail -20 "$LOG"; exit 1; }
}
stop_server() { srv_stop "$SERVER_PID"; SERVER_PID=""; }

# The second prompt extends the first, so its restore is the first prompt's checkpoint.
python3 - "$OUT" "$LINES" <<'PY'
import json, sys
out, n = sys.argv[1], int(sys.argv[2])
head = "".join(f"Entry {i}: subsystem {i % 17}, latency {i * 7 % 131} ms, checksum {i * i % 9973}.\n" for i in range(n))
for name, text in (("a1", head + "Summary:"), ("a2", head + "Summary: the log has no gaps.\nNext entry:")):
    json.dump({"model": "mlx-serve", "prompt": text, "max_tokens": 1, "temperature": 0}, open(f"{out}/{name}.req", "w"))
PY

request() { # name; writes "<prompt tokens> <cached tokens>" to $OUT/<name>.usage
    local code
    code=$(curl -s -m 3600 -o "$OUT/$1.json" -w '%{http_code}' "$BASE/v1/completions" -H 'Content-Type: application/json' -d @"$OUT/$1.req" || true)
    if [ "$code" = 000 ]; then
        echo "FAIL: $1 got no answer; the server stopped or timed out"; tail -20 "$LOG"; exit 1
    elif [ "$code" != 200 ]; then
        echo "SKIP: $1 answered HTTP $code under DROP_CEILING_MB=${CEILING:-0}; raise the ceiling: $(head -c 300 "$OUT/$1.json")" >&2
        stop_server
        exit 0
    fi
    python3 -c 'import json,sys; u=json.load(open(sys.argv[1]))["usage"]; print(u["prompt_tokens"], (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0))' "$OUT/$1.json" > "$OUT/$1.usage"
}
metric() { curl -sf "$BASE/metrics" | awk -v k="mlx_serve:$1" '$1 == k { printf "%d\n", $2 }'; }

CEILING="${DROP_CEILING_MB:-}"
if [ -z "$CEILING" ]; then
    start_server calibrate 0 debug
    request a1
    sleep 5
    active=$(metric mlx_active_bytes)
    entry=$(metric hot_cache_bytes)
    request a2; read -r _ cached < "$OUT/a2.usage"
    [ "$cached" -gt 0 ] || { echo "FAIL: calibration turn restored nothing (cached $cached)"; exit 1; }
    needed=$(grep -o 'needed=[0-9]* MB' "$LOG" | tail -1 | tr -dc 0-9 || true)
    stop_server
    [ -n "$needed" ] && [ "$entry" -gt 0 ] || { echo "FAIL: no admission bill or hot-cache entry to calibrate from"; exit 1; }
    CEILING=$(( (active - entry) / 1048576 + needed + entry / 2097152 ))
    echo "calibrated: weights+base $(( (active - entry) / 1048576 )) MB, entry $(( entry / 1048576 )) MB, bill $needed MB -> DROP_CEILING_MB=$CEILING"
fi

start_server forced "$CEILING" info
request a1; read -r p1 c1 < "$OUT/a1.usage"
request a2; read -r p2 c2 < "$OUT/a2.usage"
echo "a1: $p1 prompt, $c1 cached; a2: $p2 prompt, $c2 cached"
grep -E '\[admission\]|module restored|dropped for admission|evicted' "$LOG" | tail -8 || true
stop_server

if [ "$c2" -gt 0 ]; then
    echo "SKIP: the warm turn fit under DROP_CEILING_MB=$CEILING, so nothing was dropped; lower the ceiling"
    exit 0
fi
grep -q "module restored source=ram" "$LOG" || { echo "SKIP: a2 restored nothing; no drop to observe"; exit 0; }
grep -q "dropped for admission; prefilling $p2 tokens cold" "$LOG" || { echo "FAIL: a2 prefilled cold after a RAM restore with no drop line"; exit 1; }
echo "PASS test_module_restore_drop_log"
