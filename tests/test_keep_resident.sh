#!/bin/bash
# test_keep_resident.sh — `"keep_resident": true` in model-settings.json: with --max-resident-models 1 and a 2 s
# --idle-evict-secs, the pinned model outlives the idle sweep, a second model is refused (503) rather than evicting it
# and the log names it, an explicit /v1/unload-model still unloads it. The second model, already loaded, is then pinned
# in the file with no reload and outlives the sweep, and once unpinned the same way it idle-evicts. Last, a pinned
# model whose saved prompts hold the room of the second: the oldest of them leave for it, and both models stay.
# Runs under a scratch HOME so its model-settings.json is the only one read.
#
#   ./tests/test_keep_resident.sh [root] [port] [pinned] [other]   # root holds >= 2 small models; ids default to
#   the first two `list_supported_models` finds
#
# Hermetic twins (registry.zig): "keep_resident: no resident cap, idle sweep or RAM preflight unloads a pinned model",
# "keep_resident: pinning and unpinning a resident model applies without a reload".

set -e
source "$(dirname "$0")/lib/server.sh"

ROOT="${1:-$HOME/.mlx-serve/models}"
PORT="${2:-8099}"
BASE="http://127.0.0.1:$PORT"
RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[0;33m'; NC='\033[0m'

if [ -d "$ROOT" ]; then ROOT=$(cd "$ROOT" && pwd -P); else
    echo -e "${YELLOW}SKIP${NC} keep-resident: $ROOT not found."
    exit 0
fi
source "$(dirname "$0")/_lib_supported_models.sh"
MODELS=("${3:-}" "${4:-}")
[ -n "${4:-}" ] || { MODELS=(); while IFS= read -r m; do MODELS+=("$m"); done < <(list_supported_models "$ROOT" 2); }
if [ "${#MODELS[@]}" -lt 2 ]; then
    echo -e "${YELLOW}SKIP${NC} keep-resident: need >= 2 models under $ROOT (found ${#MODELS[@]})."
    exit 0
fi
PINNED="${MODELS[0]}"; OTHER="${MODELS[1]}"
echo "  pinned: $PINNED, other: $OTHER (cap 1, idle window 2s)"

SCRATCH_HOME=$(mktemp -d)
mkdir -p "$SCRATCH_HOME/.mlx-serve"
printf '{"%s": {"keep_resident": true}}\n' "$ROOT/$PINNED" > "$SCRATCH_HOME/.mlx-serve/model-settings.json"

BINARY="${MLX_SERVE_BINARY:-./zig-out/bin/mlx-serve}"
srv_preclean "$PORT"
LOGFILE=$(mktemp)
HOME="$SCRATCH_HOME" "$BINARY" --model-dir "$ROOT" --serve --port "$PORT" --max-resident-models 1 \
    --idle-evict-secs 2 ${MLX_SERVE_TEST_EXTRA_ARGS:-} > "$LOGFILE" 2>&1 &
SERVER_PID=$!
cleanup() {
    srv_stop "$SERVER_PID"
    rm -rf "$LOGFILE" "$SCRATCH_HOME"
}
trap cleanup EXIT
srv_wait_health "$BASE" 30 1 || true
FAIL=0

chat() {  # prints the HTTP status
    curl -s -o /dev/null -w '%{http_code}' -X POST "$BASE/v1/chat/completions" -H 'Content-Type: application/json' \
        -d "{\"model\":\"$1\",\"messages\":[{\"role\":\"user\",\"content\":\"Say hi.\"}],\"max_tokens\":4}"
}
resident() { curl -fs "$BASE/api/ps" | grep -c "\"name\":\"$1:latest\"" || true; }

[ "$(chat "$PINNED")" = "200" ] || { echo -e "${RED}FAIL${NC} pinned model did not serve"; FAIL=1; }
sleep 6
if [ "$(resident "$PINNED")" = "1" ]; then
    echo "  pinned model still resident 6s into a 2s idle window"
else
    echo -e "${RED}FAIL${NC} the idle sweep unloaded the pinned model"; FAIL=1
fi

CODE=$(chat "$OTHER" || true)
if [ "$CODE" = "503" ] && [ "$(resident "$PINNED")" = "1" ] && grep -q "$PINNED is idle but kept resident" "$LOGFILE"; then
    echo "  $OTHER refused (503), the pinned model stays, the log names it"
else
    echo -e "${RED}FAIL${NC} loading $OTHER at cap 1: HTTP $CODE, pinned resident=$(resident "$PINNED")"; FAIL=1
fi

curl -fs -X POST "$BASE/v1/unload-model" -H 'Content-Type: application/json' -d "{\"model\":\"$PINNED\"}" >/dev/null || true
[ "$(resident "$PINNED")" = "0" ] || { echo -e "${RED}FAIL${NC} explicit unload left the pinned model resident"; FAIL=1; }
[ "$(chat "$OTHER")" = "200" ] || { echo -e "${RED}FAIL${NC} $OTHER did not load after the explicit unload"; FAIL=1; }

settings() {  # rewrites model-settings.json the way the app saves it (a new file moved over the old one)
    printf '{"%s": {"keep_resident": true}, "%s": {"keep_resident": %s}}\n' "$ROOT/$PINNED" "$ROOT/$OTHER" "$1" \
        > "$SCRATCH_HOME/.mlx-serve/model-settings.json.tmp"
    mv "$SCRATCH_HOME/.mlx-serve/model-settings.json.tmp" "$SCRATCH_HOME/.mlx-serve/model-settings.json"
}
settings true
sleep 6
if [ "$(resident "$OTHER")" = "1" ]; then
    echo "  $OTHER pinned while loaded, no reload: still resident 6s into a 2s idle window"
else
    echo -e "${RED}FAIL${NC} pinning the loaded $OTHER did not stop the idle sweep"; FAIL=1
fi
settings false
GONE=1
for _ in $(seq 1 40); do
    [ "$(resident "$OTHER")" = "0" ] && { GONE=0; break; }
    sleep 0.5
done
[ "$GONE" = "0" ] && echo "  $OTHER unpinned while loaded: idle-evicted" || { echo -e "${RED}FAIL${NC} unpinned $OTHER never idle-evicted"; FAIL=1; }

active() { curl -fs "$BASE/props" | python3 -c 'import json, sys; print(json.load(sys.stdin)["memory"]["active_bytes"])'; }
beside() {  # $1 = cap in MB; four chats fill the pinned model's cache (EMPTY to FULL bytes live), then CODE = the other's status
    srv_stop "$SERVER_PID"
    HOME="$SCRATCH_HOME" "$BINARY" --model-dir "$ROOT" --model "$ROOT/$PINNED" --serve --port "$PORT" \
        --max-resident-mem "${1}MB" --prefix-cache-disk off ${MLX_SERVE_TEST_EXTRA_ARGS:-} > "$LOGFILE" 2>&1 &
    SERVER_PID=$!
    srv_wait_health "$BASE" 120 1 "$SERVER_PID" || true
    chat "$PINNED" >/dev/null
    EMPTY=$(active)
    for t in apple birch copper dune; do
        curl -fs -o /dev/null -X POST "$BASE/v1/chat/completions" -H 'Content-Type: application/json' \
            -d "{\"model\":\"$PINNED\",\"messages\":[{\"role\":\"user\",\"content\":\"$(printf "$t %s costs a coin. " $(seq "${PROMPT_LINES:-150}"))\"}],\"max_tokens\":2}"
    done
    sleep 1
    FULL=$(active)
    CODE=$(chat "$OTHER" || true)
}
# Nothing fits beside the first server: its refusal names the size of $OTHER, and the cap leaves half the cache too much.
beside 1
NEED=$(grep -o 'needs ~[0-9.]* GB' "$LOGFILE" | tail -1 | tr -dc '0-9.')
beside "$(python3 -c "print(int(($FULL + $EMPTY) / 2 / 2**20 + ${NEED:-0} * 1024))")"
LEFT=$(grep -c 'evicted LRU entry (making room' "$LOGFILE" || true)
if [ "$CODE" = "200" ] && [ "$(resident "$PINNED")" = "1" ] && [ "$LEFT" -gt 0 ] && [ "$LEFT" -lt 4 ]; then
    echo "  $OTHER took the room of $LEFT old prompts of the pinned model"
else
    echo -e "${RED}FAIL${NC} loading $OTHER beside a full prompt cache: HTTP $CODE, pinned resident=$(resident "$PINNED"), $LEFT prompts left"; FAIL=1
fi

if [ "$FAIL" = "0" ]; then
    echo -e "${GREEN}PASS${NC} keep-resident: survives the idle sweep and the model cap, explicit unload still works, a pin or unpin on a loaded model applies without a reload, its old prompts make room"
else
    echo -e "${RED}FAIL${NC} keep-resident"
    echo "--- server log (tail) ---"; tail -40 "$LOGFILE"
fi
exit $FAIL
