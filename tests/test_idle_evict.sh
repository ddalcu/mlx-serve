#!/bin/bash
# test_idle_evict.sh — --idle-evict-secs: a model nobody uses leaves residency (read from /api/ps, never the `state`
# field: "unloaded" with the memory still held is the failure) and the next request cold-loads it back. Each cycle
# fires /api/tags, /api/show and a chat (the three readers of retained CPU state that hold no refcount) concurrently
# with the reload; a status poll (GET /props) must not reload; RSS stays flat across cycles that end with nothing
# resident (64 MB bar on settled readings, cycles 6..12: the allocator grows for ~5 cycles, then holds); a boot
# without the flag keeps the model resident. 2 s window.
#
#   ./tests/test_idle_evict.sh [root] [port]   # IDLE_EVICT_CYCLES, IDLE_EVICT_RSS_LIMIT_MB
#
# Hermetic twins: idleEvictable, pickIdleEvictable, idleEvictTickMs, the `.loading` reader predicates.

set -e
source "$(dirname "$0")/lib/server.sh"

ROOT="${1:-$HOME/.mlx-serve/models}"
PORT="${2:-8098}"
BASE="http://127.0.0.1:$PORT"
CYCLES="${IDLE_EVICT_CYCLES:-12}"
# Resident bytes may not grow across cycles that all end with NOTHING loaded:
# each reload replaces the previous generation of CPU state and must free it.
# Measured from cycle 4 — the first concurrent cycles pay a one-time warm-up
# (prefix cache, MLX buffer pool, the OS returning freed pages lazily) worth
# hundreds of MB, and on LFM2.5 it takes three to settle. Cycles 4..9 are flat.
# Bar: above one ~40 MB step of freed large blocks malloc keeps resident (live heap flat), far
# below the ~196 MB/cycle orphan.
RSS_GROWTH_LIMIT_MB="${IDLE_EVICT_RSS_LIMIT_MB:-64}"
RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[0;33m'; NC='\033[0m'

if [ ! -d "$ROOT" ]; then
    echo -e "${YELLOW}SKIP${NC} idle-evict: $ROOT not found."
    exit 0
fi
source "$(dirname "$0")/_lib_supported_models.sh"
MODELS=()
while IFS= read -r m; do MODELS+=("$m"); done < <(list_supported_models "$ROOT" 1)
if [ "${#MODELS[@]}" -lt 1 ]; then
    echo -e "${YELLOW}SKIP${NC} idle-evict: no supported model under $ROOT."
    exit 0
fi
M="${MODELS[0]}"
echo "  using $M"

BINARY="${MLX_SERVE_BINARY:-./zig-out/bin/mlx-serve}"
srv_preclean "$PORT"
sleep 1
LOGFILE=$(mktemp)
# 2s window: idleEvictTickMs floors the sweep at 1s, so eviction lands ~3s after
# the last request instead of making the test wait out a realistic window.
"$BINARY" --model-dir "$ROOT" --serve --port "$PORT" --idle-evict-secs 2 \
    ${MLX_SERVE_TEST_EXTRA_ARGS:-} > "$LOGFILE" 2>&1 &
SERVER_PID=$!
cleanup() {
    kill $SERVER_PID 2>/dev/null || true
    wait $SERVER_PID 2>/dev/null || true
    rm -f "$LOGFILE"
}
trap cleanup EXIT

srv_wait_health "$BASE" 30 1 || true
FAIL=0

chat() {  # prints the HTTP status
    curl -s -o /dev/null -w '%{http_code}' -X POST "$BASE/v1/chat/completions" \
        -H 'Content-Type: application/json' \
        -d "{\"model\":\"$M\",\"messages\":[{\"role\":\"user\",\"content\":\"Say hi.\"}],\"max_tokens\":4}"
}
# Resident entries only — /api/ps lists `.ready` models with their bytes.
resident_count() { curl -fs "$BASE/api/ps" | grep -o '"name"' | wc -l | tr -d ' '; }
raw_rss_mb() { ps -o rss= -p $SERVER_PID | awk '{printf "%d", $1/1024}'; }
# Settled: the OS hands an unloaded model's pages back lazily (a read right after
# eviction can still carry GBs of them), so read until it stops dropping.
server_rss_mb() {
    local prev cur; prev=$(raw_rss_mb)
    for _ in $(seq 1 20); do
        sleep 0.5; cur=$(raw_rss_mb)
        [ $((prev - cur)) -le 4 ] && break
        prev=$cur
    done
    echo "$cur"
}

wait_unloaded() {  # 0 = nothing resident within the timeout
    for _ in $(seq 1 40); do
        [ "$(resident_count)" = "0" ] && return 0
        sleep 0.5
    done
    return 1
}

echo "  cycle 1: load, go idle, evict"
[ "$(chat)" = "200" ] || { echo -e "${RED}FAIL${NC} first request did not return 200"; FAIL=1; }
[ "$(resident_count)" = "1" ] || { echo -e "${RED}FAIL${NC} model not resident after a request"; FAIL=1; }
if wait_unloaded; then
    grep -q "idle-evicting model id=" "$LOGFILE" || {
        echo -e "${RED}FAIL${NC} residency dropped but the sweep never logged it"; FAIL=1; }
else
    echo -e "${RED}FAIL${NC} model still resident 20s into a 2s idle window"; FAIL=1
fi
echo "    resident bytes released; server RSS $(server_rss_mb) MB"
BASE_RSS=""

# A status poll must not be a load. The app's tray polls /props every 3s and the
# OpenCode plugin polls it too, so a /props that cold-loads takes the memory
# straight back and eviction looks broken.
curl -fs "$BASE/props" >/dev/null || { echo -e "${RED}FAIL${NC} /props did not answer with nothing loaded"; FAIL=1; }
curl -fs "$BASE/metrics" >/dev/null 2>&1 || true
curl -fs "$BASE/v1/models" >/dev/null || true
sleep 2
if [ "$(resident_count)" = "0" ]; then
    echo "  status polls left it unloaded"
else
    echo -e "${RED}FAIL${NC} a status poll reloaded the model — eviction cannot win against it"; FAIL=1
fi

# Unload frees the tokenizer; /tokenize must reload via ensureLoaded before touching it.
echo "  POST /tokenize on an evicted model reloads and succeeds"
TOK_OUT=$(curl -fs -X POST "$BASE/tokenize" -H 'Content-Type: application/json' \
    -d "{\"model\":\"$M\",\"content\":\"hello world\"}" || true)
if echo "$TOK_OUT" | grep -q '"tokens":\[' && [ "$(resident_count)" = "1" ]; then
    echo "    reloaded and tokenized cleanly"
else
    echo -e "${RED}FAIL${NC} /tokenize after eviction did not reload cleanly: $TOK_OUT"; FAIL=1
fi
wait_unloaded || { echo -e "${RED}FAIL${NC} model did not re-evict after /tokenize"; FAIL=1; }

# A status poll must not be USE, either. /props is the only status route that
# reaches it: the Ollama endpoints answer in handleOllamaEarly, above
# ensureLoaded. /props shares handleConnection's
# ensureLoaded/release pair with the generation routes, so a release that
# restamps the idle clock lets a 1s watcher (or the app's 3s tray) hold every
# model resident forever while the sweep sits armed and never fires.
echo "  polling /props on a RESIDENT model must not pin it"
[ "$(chat)" = "200" ] || { echo -e "${RED}FAIL${NC} could not reload for the polling arm"; FAIL=1; }
[ "$(resident_count)" = "1" ] || { echo -e "${RED}FAIL${NC} not resident at the start of the polling arm"; FAIL=1; }
POLLED_OUT=1
for _ in $(seq 1 40); do          # 20s of polling against a 2s window
    curl -fs "$BASE/props" >/dev/null 2>&1
    sleep 0.5
    if [ "$(resident_count)" = "0" ]; then POLLED_OUT=0; break; fi
done
if [ "$POLLED_OUT" = "0" ]; then
    echo "    evicted while being polled"
else
    echo -e "${RED}FAIL${NC} /props polling pinned the model for 20s against a 2s window"; FAIL=1
fi

# Each cycle reloads the model while three unrefcounted readers of its retained
# CPU state run against it.
for i in $(seq 2 "$CYCLES"); do
    PIDS=()
    for _ in 1 2 3; do ( chat >/dev/null ) & PIDS+=($!); done
    for _ in 1 2 3 4 5 6; do
        ( curl -fs "$BASE/api/tags" >/dev/null ) & PIDS+=($!)
        ( curl -fs -X POST "$BASE/api/show" -H 'Content-Type: application/json' \
            -d "{\"model\":\"$M\"}" >/dev/null ) & PIDS+=($!)
    done
    for p in "${PIDS[@]}"; do wait "$p" || { echo -e "${RED}FAIL${NC} cycle $i: a concurrent request failed"; FAIL=1; }; done
    curl -fs "$BASE/health" >/dev/null || { echo -e "${RED}FAIL${NC} cycle $i: server died"; FAIL=1; break; }
    wait_unloaded || { echo -e "${RED}FAIL${NC} cycle $i: never went idle"; FAIL=1; break; }
    CYCLE_RSS=$(server_rss_mb)
    [ "$i" -lt 6 ] || [ -n "$BASE_RSS" ] || BASE_RSS="$CYCLE_RSS"   # cycle 6 = the warm baseline
    echo "    cycle $i ok — RSS ${CYCLE_RSS} MB"
done

if [ "$FAIL" = "0" ] && [ -n "$BASE_RSS" ]; then
    END_RSS=$(server_rss_mb)
    GROWTH=$((END_RSS - BASE_RSS))
    echo "  RSS across cycles 6..$CYCLES, nothing resident at either end: ${BASE_RSS} → ${END_RSS} MB (+${GROWTH})"
    if [ "$GROWTH" -gt "$RSS_GROWTH_LIMIT_MB" ]; then
        echo -e "${RED}FAIL${NC} +${GROWTH} MB with nothing resident — a reload is orphaning its CPU state"
        FAIL=1
    fi
fi

# Default off: the same binary with no flag must keep the model resident.
srv_preclean "$PORT"
wait $SERVER_PID 2>/dev/null || true
"$BINARY" --model-dir "$ROOT" --serve --port "$PORT" ${MLX_SERVE_TEST_EXTRA_ARGS:-} > "$LOGFILE" 2>&1 &
SERVER_PID=$!
srv_wait_health "$BASE" 30 1 || true
[ "$(chat)" = "200" ] || { echo -e "${RED}FAIL${NC} control server did not serve"; FAIL=1; }
sleep 8
if [ "$(resident_count)" = "1" ]; then
    echo "  default off: still resident after 8s idle"
else
    echo -e "${RED}FAIL${NC} model evicted with no --idle-evict-secs — the flag is not the gate"; FAIL=1
fi

if [ "$FAIL" = "0" ]; then
    echo -e "${GREEN}PASS${NC} idle-evict: evicts when idle, reloads under concurrent readers, frees what it replaces"
else
    echo -e "${RED}FAIL${NC} idle-evict"
    echo "--- server log (tail) ---"; tail -40 "$LOGFILE"
fi
exit $FAIL
