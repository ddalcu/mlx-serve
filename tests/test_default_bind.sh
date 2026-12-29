#!/bin/bash
# test_default_bind.sh — without --host the server listens on 127.0.0.1 only: a connection to this machine's LAN
# address is refused. --host 0.0.0.0 and --lan-share open it; an explicit --host 127.0.0.1 keeps --lan-share closed.
#
#   ./tests/test_default_bind.sh [port]
#
# HERMETIC: headless over an empty --model-dir. The LAN-address checks SKIP without a non-loopback IP.

set -u
source "$(dirname "$0")/lib/server.sh"

PORT="${1:-11268}"
BINARY="${BINARY:-./zig-out/bin/mlx-serve}"
LAN_IP="$(ipconfig getifaddr en0 2>/dev/null || ipconfig getifaddr en1 2>/dev/null || true)"
WORK="$(mktemp -d)"
mkdir -p "$WORK/home" "$WORK/models"
SRV=""
trap 'srv_stop "$SRV"; rm -rf "$WORK"' EXIT

PASS=0
FAIL=0
check() { # <desc> <got> <want>
    if [ "$2" = "$3" ]; then PASS=$((PASS + 1)); echo "  PASS $1 ($2)"; else FAIL=$((FAIL + 1)); echo "  FAIL $1: got $2, want $3"; fi
}

code() { curl -s -o /dev/null -m 5 -w '%{http_code}' "http://$1:$PORT/health"; }

# run <desc> <lan code wanted: 200 | 000> <server flags...>
run() {
    local desc="$1" want="$2"; shift 2
    srv_preclean "$PORT"
    HOME="$WORK/home" "$BINARY" --serve --port "$PORT" --model-dir "$WORK/models" --log-file off "$@" \
        >"$WORK/server.log" 2>&1 &
    SRV=$!
    srv_wait_health "http://127.0.0.1:$PORT" 60 0.25 "$SRV" || { echo "FAIL: $desc never became healthy"; tail -5 "$WORK/server.log"; exit 1; }
    check "$desc: loopback" "$(code 127.0.0.1)" 200
    if [ -n "$LAN_IP" ]; then
        check "$desc: LAN address $LAN_IP" "$(code "$LAN_IP")" "$want"
    else
        echo "  SKIP $desc: no non-loopback IP"
    fi
    srv_stop "$SRV"
    SRV=""
}

run "no --host" 000
check "no --host: bound to" "$(grep -o 'listening on http://[0-9.]*' "$WORK/server.log" | sed 's#.*//##')" 127.0.0.1
run "--host 0.0.0.0" 200 --host 0.0.0.0
run "--lan-share all" 200 --lan-share all --lan-name "bind-test-$$"
run "--lan-share all --host 127.0.0.1" 000 --host 127.0.0.1 --lan-share all --lan-name "bind-test-$$"

echo ""
echo "── test_default_bind: $PASS passed, $FAIL failed"
[ "$FAIL" -eq 0 ]
