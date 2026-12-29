#!/bin/bash
# Guard: POST /v1/models/rescan adds new stubs and drops missing ones.

# FULLY HERMETIC: an empty --model-dir boots headless in seconds; the "new
# model" is a fake dir (config.json + a stub safetensors) — stubs never load
# weights, so nothing real is needed.
#
# Usage: ./tests/test_model_rescan.sh [port]

set -u
source "$(dirname "$0")/lib/server.sh"

PORT="${1:-11267}"
BINARY="${BINARY:-./zig-out/bin/mlx-serve}"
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

if [ ! -x "$BINARY" ]; then
    echo "[fail] $BINARY not found — build first: zig build -Doptimize=ReleaseFast"
    exit 1
fi

ROOT_DIR="$(mktemp -d)"
# No providers.json or model-settings from the real home: this test owns every row.
HOME_DIR="$(mktemp -d)"
LOG="$(mktemp)"
SERVER_PID=""
cleanup() {
    [ -n "$SERVER_PID" ] && kill "$SERVER_PID" 2>/dev/null
    srv_preclean "$PORT"
    rm -rf "$ROOT_DIR" "$HOME_DIR" "$LOG"
}
trap cleanup EXIT

srv_preclean "$PORT"
sleep 0.5
HOME="$HOME_DIR" "$BINARY" --serve --model-dir "$ROOT_DIR" --port "$PORT" --log-file off > "$LOG" 2>&1 &
SERVER_PID=$!
UP=0
srv_wait_health "http://127.0.0.1:$PORT" 60 0.5 "$SERVER_PID" && UP=1
if [ "$UP" != "1" ]; then
    echo "[fail] server did not come up; log follows"; cat "$LOG"; exit 1
fi

echo "POST /v1/models/rescan (port $PORT)"

# Boot saw an empty root.
MODELS=$(curl -s "http://127.0.0.1:$PORT/v1/models")
check "boot: /v1/models has no entries" \
    "$(echo "$MODELS" | grep -q '"id"' && echo 0 || echo 1)"

# A model lands on disk after boot (what a Model Browser download does).
mkdir -p "$ROOT_DIR/org/late-model"
echo '{"model_type":"minimax_h3"}' > "$ROOT_DIR/org/late-model/config.json"
echo "stub" > "$ROOT_DIR/org/late-model/transformer.safetensors"

RESCAN=$(curl -s -X POST "http://127.0.0.1:$PORT/v1/models/rescan")
check "rescan reports the new model ({\"added\":1}, got $RESCAN)" \
    "$(echo "$RESCAN" | grep -q '"added":1' && echo 1 || echo 0)"

MODELS=$(curl -s "http://127.0.0.1:$PORT/v1/models")
check "/v1/models now lists org/late-model" \
    "$(echo "$MODELS" | grep -q '"org/late-model"' && echo 1 || echo 0)"
check "the stub advertises its media capability" \
    "$(echo "$MODELS" | grep -q '"video"' && echo 1 || echo 0)"

# Idempotent: nothing new → nothing added.
RESCAN=$(curl -s -X POST "http://127.0.0.1:$PORT/v1/models/rescan")
check "second rescan adds nothing (got $RESCAN)" \
    "$(echo "$RESCAN" | grep -q '"added":0' && echo 1 || echo 0)"

# Moving an unloaded model outside the scan roots removes its catalog row.
mv "$ROOT_DIR/org/late-model" "$HOME_DIR/"
RESCAN=$(curl -s -X POST "http://127.0.0.1:$PORT/v1/models/rescan")
check "removal keeps the added count at zero (got $RESCAN)" \
    "$([ "$RESCAN" = '{"added":0}' ] && echo 1 || echo 0)"
MODELS=$(curl -s "http://127.0.0.1:$PORT/v1/models")
check "the missing model disappears from /v1/models" \
    "$(echo "$MODELS" | grep -q '"org/late-model"' && echo 0 || echo 1)"
mv "$HOME_DIR/late-model" "$ROOT_DIR/org/"
RESCAN=$(curl -s -X POST "http://127.0.0.1:$PORT/v1/models/rescan")
check "restoring the model registers it again (got $RESCAN)" \
    "$([ "$RESCAN" = '{"added":1}' ] && echo 1 || echo 0)"

# An INCOMPLETE media pack (media model_type, required marker missing — an
# in-flight download or a turbo-lora fragment) stays invisible to rescan, and
# a load by absolute path is refused by name instead of falling through to
# the text loader (which globs whatever safetensors exist and DIES on the
# first missing weight — live 2026-08-08).
mkdir -p "$ROOT_DIR/org/fragment"
echo '{"model_type":"minimax_h3"}' > "$ROOT_DIR/org/fragment/config.json"
echo "stub" > "$ROOT_DIR/org/fragment/turbo_lora.safetensors"

RESCAN=$(curl -s -X POST "http://127.0.0.1:$PORT/v1/models/rescan")
check "incomplete media pack is not absorbed (got $RESCAN)" \
    "$(echo "$RESCAN" | grep -q '"added":0' && echo 1 || echo 0)"

LOAD=$(curl -s -X POST "http://127.0.0.1:$PORT/v1/load-model" \
    -H 'Content-Type: application/json' \
    -d "{\"model\":\"$ROOT_DIR/org/fragment\"}")
check "load-by-path refuses the incomplete pack by name (got $LOAD)" \
    "$(echo "$LOAD" | grep -qi 'incomplete media pack' && echo 1 || echo 0)"
HEALTH=$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:$PORT/health")
check "server survived the refused load (health $HEALTH)" \
    "$([ "$HEALTH" = "200" ] && echo 1 || echo 0)"

# A failed load is not forever: rescan puts an entry whose dir is still there
# back to "unloaded", so the next load re-reads the dir instead of replaying
# the stored error until a restart.
mkdir -p "$ROOT_DIR/org/no-tokenizer"
echo '{"model_type":"llama"}' > "$ROOT_DIR/org/no-tokenizer/config.json"
echo "stub" > "$ROOT_DIR/org/no-tokenizer/model.safetensors"
curl -s -X POST "http://127.0.0.1:$PORT/v1/models/rescan" >/dev/null
curl -s -X POST "http://127.0.0.1:$PORT/v1/load-model" -H 'Content-Type: application/json' \
    -d '{"model":"org/no-tokenizer"}' >/dev/null
state_of() {
    curl -s "http://127.0.0.1:$PORT/v1/models" | python3 -c \
        "import json,sys; print(next((m.get('state','') for m in json.load(sys.stdin)['data'] if m['id']=='$1'),''))"
}
STATE=$(state_of org/no-tokenizer)
check "a load missing tokenizer.json leaves the entry in error (got $STATE)" \
    "$([ "$STATE" = "error" ] && echo 1 || echo 0)"
curl -s -X POST "http://127.0.0.1:$PORT/v1/models/rescan" >/dev/null
STATE=$(state_of org/no-tokenizer)
check "rescan clears the failed load (got $STATE)" \
    "$([ "$STATE" = "unloaded" ] && echo 1 || echo 0)"
check "rescan logs the cleared entry" \
    "$(grep -q 'rescan cleared 1 failed load' "$LOG" && echo 1 || echo 0)"

echo ""
echo "Results: $PASS passed, $FAIL failed"
[ "$FAIL" = "0" ] || exit 1
