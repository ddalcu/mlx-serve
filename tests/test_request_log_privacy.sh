#!/bin/bash
# test_request_log_privacy.sh — request text stays out of the log at the default level. One request each to
# /v1/chat/completions, /v1/messages and /v1/completions carries a marker word: at INFO neither stderr nor the
# --log-file sink holds it while each handler's POST line is still there; at --log-level debug the 3 previews are
# back. A failure is user text in a log that a service manager keeps with no size cap.
#
#   PRIVACY_TEST_MODEL=<dir> BINARY=./zig-out/bin/mlx-serve ./tests/test_request_log_privacy.sh [port]
#
# SKIPs without a model.
source "$(dirname "$0")/_lib_models.sh"

set -u
source "$(dirname "$0")/lib/server.sh"

PORT="${1:-11497}"
BINARY="${BINARY:-./zig-out/bin/mlx-serve}"
MODEL="${PRIVACY_TEST_MODEL:-$(find_model mlx-community/Qwen3.5-0.8B-MLX-4bit || echo "$HOME/.mlx-serve/models/mlx-community/Qwen3.5-0.8B-MLX-4bit")}"
MARK="privacy-marker-7q"
WORK="$(mktemp -d)"
SERVER_PID=""
FAIL=0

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
    echo "[skip] no model at $MODEL (set PRIVACY_TEST_MODEL)"
    exit 0
fi
srv_preclean "$PORT"

post() {
    curl -sf -o /dev/null -m 120 -H 'content-type: application/json' "http://127.0.0.1:$PORT$1" -d "$2" \
        || { echo "  FAIL: POST $1"; FAIL=1; }
}

# run <name> [flags...]: boot, one request per endpoint, stop. Leaves $WORK/<name>.err (stderr) and <name>.log (sink).
run() {
    local name=$1 id
    shift
    HOME="$WORK" "$BINARY" --serve --model "$MODEL" --host 127.0.0.1 --port "$PORT" \
        --log-file "$WORK/$name.log" "$@" >"$WORK/$name.err" 2>&1 &
    SERVER_PID=$!
    srv_wait_health "http://127.0.0.1:$PORT" 240 0.5 "$SERVER_PID" \
        || { echo "[fail] $name: server did not start"; tail -5 "$WORK/$name.err"; exit 1; }
    id=$(curl -s "http://127.0.0.1:$PORT/v1/models" | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')
    post /v1/chat/completions "{\"model\":\"$id\",\"max_tokens\":4,\"messages\":[{\"role\":\"user\",\"content\":\"$MARK chat\"}]}"
    post /v1/messages "{\"model\":\"$id\",\"max_tokens\":4,\"messages\":[{\"role\":\"user\",\"content\":\"$MARK messages\"}]}"
    post /v1/completions "{\"model\":\"$id\",\"max_tokens\":4,\"prompt\":\"$MARK completion\"}"
    srv_stop "$SERVER_PID"
    SERVER_PID=""
}

expect() {  # <what> <got> <want>
    if [ "$2" = "$3" ]; then echo "  PASS: $1 = $2"; else echo "  FAIL: $1 = $2, want $3"; FAIL=1; fi
}

echo "== default level (info) =="
run info
expect "stderr lines with the marker" "$(grep -c -- "$MARK" "$WORK/info.err")" 0
expect "log-file lines with the marker" "$(grep -c -- "$MARK" "$WORK/info.log")" 0
expect "log-file POST lines" "$(grep -c -E ' INFO  #[0-9]+ POST /v1/(chat/completions|messages|completions) ' "$WORK/info.log")" 3

echo "== --log-level debug =="
run debug --log-level debug
expect "log-file request previews" "$(grep -c -- "DEBUG #[0-9]* *  > \"$MARK" "$WORK/debug.log")" 3

[ "$FAIL" -eq 0 ] && echo "PASS" || { echo "FAIL"; exit 1; }
