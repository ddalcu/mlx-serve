#!/bin/bash
# test_streamed_log_timing.sh — a streamed reply's done line carries its wall time, as a non-streamed one does. One
# streamed request each to /v1/chat/completions, /v1/messages and /v1/completions; each request's
# `<- P+G tokens streamed (Nms) [prefill: ...` line must be in the --log-file sink. A failure is a log reader that
# times requests by that line seeing every streamed turn as untimed.
#
#   STREAM_LOG_TEST_MODEL=<dir> BINARY=./zig-out/bin/mlx-serve ./tests/test_streamed_log_timing.sh [port]
#
# SKIPs without a model.
source "$(dirname "$0")/_lib_models.sh"

set -u
source "$(dirname "$0")/lib/server.sh"

PORT="${1:-11498}"
BINARY="${BINARY:-./zig-out/bin/mlx-serve}"
MODEL="${STREAM_LOG_TEST_MODEL:-$(find_model mlx-community/Qwen3.5-0.8B-MLX-4bit || echo "$HOME/.mlx-serve/models/mlx-community/Qwen3.5-0.8B-MLX-4bit")}"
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
    echo "[skip] no model at $MODEL (set STREAM_LOG_TEST_MODEL)"
    exit 0
fi
srv_preclean "$PORT"

HOME="$WORK" "$BINARY" --serve --model "$MODEL" --host 127.0.0.1 --port "$PORT" \
    --log-file "$WORK/server.log" >"$WORK/server.err" 2>&1 &
SERVER_PID=$!
srv_wait_health "http://127.0.0.1:$PORT" 240 0.5 "$SERVER_PID" \
    || { echo "[fail] server did not start"; tail -5 "$WORK/server.err"; exit 1; }
id=$(curl -s "http://127.0.0.1:$PORT/v1/models" | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')

stream() {
    curl -sfN -o /dev/null -m 120 -H 'content-type: application/json' "http://127.0.0.1:$PORT$1" -d "$2" \
        || { echo "  FAIL: POST $1"; FAIL=1; }
}
stream /v1/chat/completions "{\"model\":\"$id\",\"max_tokens\":4,\"stream\":true,\"messages\":[{\"role\":\"user\",\"content\":\"Say hi.\"}]}"
stream /v1/messages "{\"model\":\"$id\",\"max_tokens\":4,\"stream\":true,\"messages\":[{\"role\":\"user\",\"content\":\"Say hi.\"}]}"
stream /v1/completions "{\"model\":\"$id\",\"max_tokens\":4,\"stream\":true,\"prompt\":\"Say hi.\"}"
# Stopping the server flushes the sink, so every done line is in the file before it is read.
srv_stop "$SERVER_PID"
SERVER_PID=""

check() {  # <path>: that request's done line, found by the request id on its POST line
    local rid
    rid=$(grep -oE " INFO  #[0-9]+ POST $1 " "$WORK/server.log" | head -1 | grep -oE '#[0-9]+')
    if [ -z "$rid" ]; then
        echo "  FAIL: no POST line for $1"
        FAIL=1
    elif grep -qE " INFO  $rid +<- [0-9]+\+[0-9]+ tokens streamed \([0-9]+ms\) \[prefill" "$WORK/server.log"; then
        echo "  PASS: $1 done line carries (Nms)"
    else
        echo "  FAIL: $1 done line carries no (Nms):"
        grep -E " $rid +<- " "$WORK/server.log" | sed 's/^/        /'
        FAIL=1
    fi
}
check /v1/chat/completions
check /v1/messages
check /v1/completions

[ "$FAIL" -eq 0 ] && echo "PASS" || { echo "FAIL"; exit 1; }
