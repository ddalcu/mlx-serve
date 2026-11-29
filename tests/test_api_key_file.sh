#!/bin/bash
# test_api_key_file.sh — --api-key-file: a 0600 file boots an authenticated
# server (Bearer and x-api-key accepted, /health stays open, loopback 401s
# with --api-key-strict), a missing, empty, group-readable or conflicting
# launch is refused with a non-zero exit, and the key value never reaches
# the log.
#
#   ./tests/test_api_key_file.sh [port]
#
# FULLY HERMETIC: headless over an empty --model-dir; runs in seconds.

set -u
source "$(dirname "$0")/lib/server.sh"

PORT="${1:-11267}"
BINARY="${BINARY:-./zig-out/bin/mlx-serve}"
BASE="http://127.0.0.1:$PORT"
KEY="key-file-secret-$$"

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

# refuses <desc> <args...>: the launch must exit non-zero with the repo's
# refusal wording ("refused" from the key-file checks, "give one" from the
# conflict check) — an unknown-argument rejection, or a boot (fail-open), is
# not a pass. Bounded wait: a server that refuses to die fails, not hangs.
refuses() {
    local desc="$1"; shift
    local out rc waited
    HOME="$WORK/home" "$BINARY" --serve --host 127.0.0.1 --port "$PORT" "$@" > "$WORK/refusal.log" 2>&1 &
    local pid=$!
    waited=0
    while kill -0 "$pid" 2>/dev/null && [ "$waited" -lt 60 ]; do
        sleep 0.5; waited=$((waited + 1))
    done
    if kill -0 "$pid" 2>/dev/null; then
        kill "$pid" 2>/dev/null || true
        wait "$pid" 2>/dev/null || true
        rc=99
    else
        wait "$pid"; rc=$?
    fi
    out="$(cat "$WORK/refusal.log")"
    check "$desc (exit $rc)" "$([ "$rc" -ne 0 ] && echo 1 || echo 0)"
    check "$desc (names the reason)" "$([ -n "$(grep -E 'refused|give one' <<<"$out")" ] && echo 1 || echo 0)"
    check "$desc (key not printed)" "$([ -z "$(grep -F "$KEY" "$WORK/refusal.log")" ] && echo 1 || echo 0)"
}

if [ ! -x "$BINARY" ]; then
    echo "[fail] $BINARY not found — build first: zig build -Doptimize=ReleaseFast"
    exit 1
fi

WORK="$(mktemp -d)"
LOG="$(mktemp)"
EMPTY_DIR="$WORK/models"
mkdir -p "$EMPTY_DIR"
KEYFILE="$WORK/api-key"
printf '%s\n' "$KEY" > "$KEYFILE"
chmod 600 "$KEYFILE"
EMPTYFILE="$WORK/empty"
printf '  \n\t\r\n ' > "$EMPTYFILE"
chmod 600 "$EMPTYFILE"
PERMISSIVE="$WORK/permissive"
printf '%s\n' "$KEY" > "$PERMISSIVE"
chmod 644 "$PERMISSIVE"

SRV=""
cleanup() {
    [ -n "$SRV" ] && srv_stop "$SRV"
    rm -rf "$WORK" "$LOG"
}
trap cleanup EXIT

echo "-- refusals (no server boots)"
refuses "missing file" --api-key-file "$WORK/nope"
refuses "empty path" --api-key-file ""
refuses "empty file" --api-key-file "$EMPTYFILE"
refuses "group/world-readable file" --api-key-file "$PERMISSIVE"
refuses "--api-key + --api-key-file conflict" --api-key other --api-key-file "$KEYFILE"
refuses "--api-key-env + --api-key-file conflict" --api-key-env MLX_SERVE_TEST_VAR --api-key-file "$KEYFILE"

echo "-- server with --api-key-file + --api-key-strict"
HOME="$WORK/home" "$BINARY" --serve --host 127.0.0.1 --port "$PORT" --model-dir "$EMPTY_DIR" \
    --api-key-file "$KEYFILE" --api-key-strict --metrics > "$LOG" 2>&1 &
SRV=$!
if ! srv_wait_health "$BASE" 90 1 "$SRV"; then
    echo "[fail] server did not start"; tail -20 "$LOG"; exit 1
fi

code() { curl -s -o /dev/null -w '%{http_code}' "$@"; }
check "/health stays open"                    "$([ "$(code "$BASE/health")" = 200 ] && echo 1 || echo 0)"
check "/v1/models without key 401"            "$([ "$(code "$BASE/v1/models")" = 401 ] && echo 1 || echo 0)"
check "/v1/models wrong key 401"              "$([ "$(code -H "Authorization: Bearer wrong" "$BASE/v1/models")" = 401 ] && echo 1 || echo 0)"
check "/v1/models Bearer 200"                 "$([ "$(code -H "Authorization: Bearer $KEY" "$BASE/v1/models")" = 200 ] && echo 1 || echo 0)"
check "/v1/models x-api-key 200"              "$([ "$(code -H "x-api-key: $KEY" "$BASE/v1/models")" = 200 ] && echo 1 || echo 0)"
check "/metrics without key 401"              "$([ "$(code "$BASE/metrics")" = 401 ] && echo 1 || echo 0)"
check "/metrics Bearer 200"                   "$([ "$(code -H "Authorization: Bearer $KEY" "$BASE/metrics")" = 200 ] && echo 1 || echo 0)"

srv_stop "$SRV"; SRV=""
check "key value never in the log" "$([ -z "$(grep -F "$KEY" "$LOG")" ] && echo 1 || echo 0)"

echo
if [ "$FAIL" -eq 0 ]; then
    echo "PASS test_api_key_file ($PASS checks)"
    exit 0
fi
echo "FAIL test_api_key_file: $FAIL of $((PASS + FAIL)) checks failed"
exit 1
