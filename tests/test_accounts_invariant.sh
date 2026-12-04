#!/bin/bash
# test_accounts_invariant.sh — with the memory accounts on (MLX_SERVE_ACCOUNTS=1), a real prompt and its decode leave
# every live MLX byte in an account: once the slot is cleaned up, the census's accounts equal /props active_bytes (to
# the stragglers a command buffer frees after it), and unscoped holds no more than the synchronize-point leftovers the
# server logged. Prints unscoped beside the total.
#
#   ACCOUNTS_TEST_MODEL=<dir> BINARY=./zig-out/bin/mlx-serve ./tests/test_accounts_invariant.sh [port]
#
# SKIPs without a model; Qwen3.5-0.8B by default.
source "$(dirname "$0")/_lib_models.sh"

set -u
source "$(dirname "$0")/lib/server.sh"

PORT="${1:-11493}"
BINARY="${BINARY:-./zig-out/bin/mlx-serve}"
MODEL="${ACCOUNTS_TEST_MODEL:-$(find_model mlx-community/Qwen3.5-0.8B-MLX-4bit || echo "$HOME/.mlx-serve/models/mlx-community/Qwen3.5-0.8B-MLX-4bit")}"
# Command-buffer frees that land between the census and the /props read.
SLACK_BYTES="${ACCOUNTS_SLACK_BYTES:-1048576}"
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
    echo "[skip] no model at $MODEL (set ACCOUNTS_TEST_MODEL)"
    exit 0
fi

srv_preclean "$PORT"
mkdir -p "$WORK/home"
# No idle warm-up: its requests would allocate between the census and the /props read.
HOME="$WORK/home" MLX_SERVE_ACCOUNTS=1 "$BINARY" --serve --model "$MODEL" --host 127.0.0.1 --port "$PORT" \
    --no-warmup-eager --log-level info --log-file "$WORK/server.log" >"$WORK/stdout" 2>&1 &
SERVER_PID=$!
srv_wait_health "http://127.0.0.1:$PORT" 480 0.5 "$SERVER_PID" || { echo "[fail] server did not start"; tail -5 "$WORK/stdout"; exit 1; }
cat "$WORK/server.log" "$WORK/stdout" | grep -q "\[accounts\] MLX's allocator records" || { echo "[fail] the recorder is not on"; exit 1; }

words=$(for i in $(seq 1 600); do printf 'w%d ' "$i"; done)
body="{\"model\":\"x\",\"messages\":[{\"role\":\"user\",\"content\":\"Count the words. $words\"}],\"max_tokens\":48,\"temperature\":0,\"stream\":false}"
curl -sf -m 300 "http://127.0.0.1:$PORT/v1/chat/completions" -H 'Content-Type: application/json' -d "$body" > "$WORK/reply.json" ||
    { echo "[fail] the request failed"; tail -5 "$WORK/server.log"; exit 1; }
srv_wait_log "$WORK/server.log" "\[accounts\] census" 120 0.5 "$SERVER_PID" || { echo "[fail] no census after the request"; exit 1; }
sleep 1
census=$(grep -a "\[accounts\] census" "$WORK/server.log" | tail -1)
active=$(curl -sf -m 10 "http://127.0.0.1:$PORT/props" | python3 -c 'import json,sys; print(json.load(sys.stdin)["memory"]["active_bytes"])')
accounts=$(sed -E 's/.*: accounts ([0-9]+) B,.*/\1/' <<< "$census")
unscoped=$(sed -E 's/.*, unscoped ([0-9]+) B;.*/\1/' <<< "$census")
leftovers=$(grep -aoE "\(([0-9]+) B\) left in a" "$WORK/server.log" | grep -oE "[0-9]+" | awk '{s += $1} END {print s + 0}')
echo "census:${census#*\[accounts\] census}"
echo "accounts $accounts B, MLX active $active B; unscoped $unscoped B, synchronize-point leftovers logged $leftovers B"
diff=$((accounts > active ? accounts - active : active - accounts))
ok=1
if [ "$diff" -gt "$SLACK_BYTES" ]; then echo "[fail] accounts and active memory differ by $diff B"; ok=0; fi
if [ "$unscoped" -gt "$leftovers" ]; then echo "[fail] unscoped holds $unscoped B, more than the $leftovers B of leftovers"; ok=0; fi
[ "$ok" = 1 ] || exit 1
echo "[pass] every live MLX byte is in an account; unscoped $unscoped B of $accounts B, within the leftovers"
