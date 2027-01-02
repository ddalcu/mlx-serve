#!/usr/bin/env bash
# Per-model settings (`~/.mlx-serve/model-settings.json`, issue #269): a model's
# `ctx_size` / `kv_quant` / `mtp_greedy_tail` / `config_overrides` follow the MODEL, apply on its load
# (boot AND cold load), and a second model in the same process keeps the globals. `prefix_cache_mem` applies to a
# loaded model.
#
# Runs under a private HOME so the real settings file is never touched.
# NEEDS REAL MODELS: skips when the two small defaults are absent.
#
# Usage: ./tests/test_model_settings.sh [port]
set -uo pipefail
source "$(dirname "$0")/lib/server.sh"
PORT="${1:-11384}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="$ROOT/zig-out/bin/mlx-serve"
[ -x "$BIN" ] || { echo "FAIL: build first (zig build -Doptimize=ReleaseFast)"; exit 1; }

MODELS_ROOT="${MODELS_ROOT:-$HOME/.mlx-serve/models}"
MODEL_A="${MODEL_A:-$MODELS_ROOT/mlx-community/Qwen3.5-0.8B-MLX-4bit}"
MODEL_B="${MODEL_B:-$MODELS_ROOT/lmstudio-community/Qwen3.5-2B-MLX-4bit}"
if [ ! -f "$MODEL_A/config.json" ] || [ ! -f "$MODEL_B/config.json" ]; then
    echo "SKIP: needs two local chat models (MODEL_A=$MODEL_A, MODEL_B=$MODEL_B)"
    exit 0
fi

PASS=0; FAIL=0
RED='\033[0;31m'; GREEN='\033[0;32m'; NC='\033[0m'
check() {
    if [ "$2" = "1" ]; then PASS=$((PASS + 1)); echo -e "  ${GREEN}PASS${NC} $1"
    else FAIL=$((FAIL + 1)); echo -e "  ${RED}FAIL${NC} $1"; fi
}

FAKE_HOME="$(mktemp -d)"
mkdir -p "$FAKE_HOME/.mlx-serve"
SETTINGS="$FAKE_HOME/.mlx-serve/model-settings.json"
LOG="$FAKE_HOME/server.log"
SRV=""
cleanup() {
    [ -n "$SRV" ] && kill "$SRV" 2>/dev/null
    srv_preclean "$PORT"
    rm -rf "$FAKE_HOME"
}
trap cleanup EXIT
srv_preclean "$PORT"
sleep 0.5

write_settings() { # write_settings <ctx> <kv>  — override for MODEL_A only
    cat >"$SETTINGS" <<JSON
{ "$MODEL_A/": { "ctx_size": $1, "kv_quant": "$2", "mtp_acceptance": "typical", "mtp_greedy_tail": false }, "not-a-model": 1 }
JSON
}
write_settings 4096 8

start() { # start <flags...>: a server with a fresh log
    HOME="$FAKE_HOME" "$BIN" --serve --model "$MODEL_A" --model-dir "$MODELS_ROOT" --port "$PORT" --log-file off "$@" >"$LOG" 2>&1 &
    SRV=$!
    srv_wait_health "http://127.0.0.1:$PORT" 240 0.5 "$SRV" || { echo "FAIL: server never became healthy"; tail -5 "$LOG"; exit 1; }
}
start --ctx-size 16384 --mtp-greedy-tail --prefix-cache-mem 900MB

row() { # row <model path> <field> — context_length, meta.kv_quant or meta.model_max_tokens of the READY row
    curl -s "http://127.0.0.1:$PORT/v1/models" | python3 -c "
import sys, json
want = sys.argv[1].rstrip('/')
for m in json.load(sys.stdin)['data']:
    if want.endswith('/' + m['id']):
        f = sys.argv[2]
        print(m['context_length'] if f == 'ctx' else m['meta'].get('kv_quant' if f == 'kv' else 'model_max_tokens'))
        break
" "$1" "$2"
}
props_tail() { # props_tail <model path> — /props settings.mtp.greedy_tail
    local id
    id="$(curl -s "http://127.0.0.1:$PORT/v1/models" | python3 -c "
import sys, json
want = sys.argv[1].rstrip('/')
print(next(m['id'] for m in json.load(sys.stdin)['data'] if want.endswith('/' + m['id'])))
" "$1")"
    curl -s --get --data-urlencode "model=$id" "http://127.0.0.1:$PORT/props" |
        python3 -c "import sys, json; print(str(json.load(sys.stdin)['settings']['mtp']['greedy_tail']).lower())"
}
post() { # post <route> <json>
    curl -s -o /dev/null -w '%{http_code}' --max-time 300 -X POST "http://127.0.0.1:$PORT/v1/$1" \
        -H 'Content-Type: application/json' -d "$2"
}

CHAT="{\"model\":\"$MODEL_A\",\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}],\"max_tokens\":4}"
entries_allowed() { # entries_allowed <count> <label>: what the last save's line allows
    local got
    for _ in $(seq 1 40); do
        got="$(grep "\[hot-cache\] resident=" "$LOG" | tail -1 | sed -E 's#.*/([0-9]+) entries.*#\1#')"
        [ "$got" = "$1" ] && break
        sleep 0.25
    done
    check "$2: $1 entries (got ${got:-no line})" "$([ "$got" = "$1" ] && echo 1 || echo 0)"
}

# [1] boot load honours the file
check "[1] boot: context_length 4096 from the file (got $(row "$MODEL_A" ctx))" "$([ "$(row "$MODEL_A" ctx)" = "4096" ] && echo 1 || echo 0)"
check "[1] boot: meta.kv_quant 8 from the file (got $(row "$MODEL_A" kv))" "$([ "$(row "$MODEL_A" kv)" = "8" ] && echo 1 || echo 0)"
check "[1] log names the override" "$(grep -q "\[model-settings\] .*ctx=4096 kv=8" "$LOG" && echo 1 || echo 0)"
check "[1] log names the MTP acceptance mode" "$(grep -q "\[model-settings\] .*accept=typical" "$LOG" && echo 1 || echo 0)"
check "[1] mtp_greedy_tail:false outranks --mtp-greedy-tail" "$(grep -q "\[mtp\] greedy tail off (model-settings.json)" "$LOG" && echo 1 || echo 0)"
check "[1] /props greedy_tail false (got $(props_tail "$MODEL_A"))" "$([ "$(props_tail "$MODEL_A")" = "false" ] && echo 1 || echo 0)"
post chat/completions "$CHAT" >/dev/null
entries_allowed 512 "[1] a size at launch, no count and no key in the file"

# [2] a second model keeps the globals
CODE="$(post load-model "{\"model\":\"$MODEL_B\"}")"
check "[2] cold load of model B -> 200 (got $CODE)" "$([ "$CODE" = "200" ] && echo 1 || echo 0)"
check "[2] model B keeps --ctx-size 16384 (got $(row "$MODEL_B" ctx))" "$([ "$(row "$MODEL_B" ctx)" = "16384" ] && echo 1 || echo 0)"
check "[2] model B keeps kv off (got $(row "$MODEL_B" kv))" "$([ "$(row "$MODEL_B" kv)" = "off" ] && echo 1 || echo 0)"
check "[2] model A still 4096 (got $(row "$MODEL_A" ctx))" "$([ "$(row "$MODEL_A" ctx)" = "4096" ] && echo 1 || echo 0)"
check "[2] model B keeps --mtp-greedy-tail" "$(grep -q "\[mtp\] greedy tail on (--mtp-greedy-tail)" "$LOG" && echo 1 || echo 0)"
check "[2] /props greedy_tail true for B (got $(props_tail "$MODEL_B"))" "$([ "$(props_tail "$MODEL_B")" = "true" ] && echo 1 || echo 0)"

# [3] edit + unload + load applies the new values, no restart
write_settings 8192 4
CODE="$(post unload-model "{\"model\":\"$MODEL_A\"}")"
check "[3] unload model A -> 200 (got $CODE)" "$([ "$CODE" = "200" ] && echo 1 || echo 0)"
CODE="$(post load-model "{\"model\":\"$MODEL_A\"}")"
check "[3] reload model A -> 200 (got $CODE)" "$([ "$CODE" = "200" ] && echo 1 || echo 0)"
check "[3] model A now 8192 (got $(row "$MODEL_A" ctx))" "$([ "$(row "$MODEL_A" ctx)" = "8192" ] && echo 1 || echo 0)"
check "[3] model A now kv 4 (got $(row "$MODEL_A" kv))" "$([ "$(row "$MODEL_A" kv)" = "4" ] && echo 1 || echo 0)"
kill -0 "$SRV" 2>/dev/null; check "[3] server never restarted" "$([ $? = 0 ] && echo 1 || echo 0)"

# [4] a malformed file never stops a load
echo '{nope' >"$SETTINGS"
post unload-model "{\"model\":\"$MODEL_A\"}" >/dev/null
CODE="$(post load-model "{\"model\":\"$MODEL_A\"}")"
check "[4] malformed file: load -> 200 (got $CODE), globals apply (ctx $(row "$MODEL_A" ctx))" \
    "$([ "$CODE" = "200" ] && [ "$(row "$MODEL_A" ctx)" = "16384" ] && echo 1 || echo 0)"
check "[4] malformed file logged" "$(grep -q "\[model-settings\] .*malformed" "$LOG" && echo 1 || echo 0)"

# [5] the per-model drafter: "off" silences a pack's own drafter/, "auto" brings it back
source "$(dirname "$0")/_lib_models.sh"
DRAFT_MODEL="${DRAFT_MODEL:-$(find_model mlx-community/LFM2.5-2.6B-8bit)}"
if [ -f "$DRAFT_MODEL/drafter/config.json" ]; then
    drafter_loaded() {
        curl -s "http://127.0.0.1:$PORT/v1/models" | python3 -c "
import sys, json
want = sys.argv[1].rstrip('/')
print(next((m['meta'].get('drafter_loaded') for m in json.load(sys.stdin)['data'] if want.endswith('/' + m['id'])), None))
" "$DRAFT_MODEL"
    }
    for want in off:False auto:True; do
        printf '{ "%s": { "drafter": "%s" } }' "$DRAFT_MODEL" "${want%%:*}" >"$SETTINGS"
        post unload-model "{\"model\":\"$DRAFT_MODEL\"}" >/dev/null
        CODE="$(post load-model "{\"model\":\"$DRAFT_MODEL\"}")"
        GOT="$(drafter_loaded)"
        check "[5] drafter ${want%%:*}: load -> $CODE, drafter_loaded $GOT" \
            "$([ "$CODE" = "200" ] && [ "$GOT" = "${want##*:}" ] && echo 1 || echo 0)"
    done
else
    echo "  SKIP [5]: no pack with a drafter/ (DRAFT_MODEL=$DRAFT_MODEL)"
fi

# [6] config_overrides: the pack's config.json is merged per model before it is parsed, so the window
# the model loads with follows the FILE and not only the pack. MODEL_A is a flat qwen3_5 pack, where
# `max_position_embeddings` sits at the root of its config.json. The row's `context_length` stays
# `--ctx-size` here (the manual context outranks the window); the merged document shows in
# `meta.model_max_tokens`.
NATIVE="$(row "$MODEL_A" maxtok)"
# The block goes where THIS pack states its window (a nested pack reads `text_config` first, per field).
MPK="$(python3 -c "
import json,sys
d = json.load(open(sys.argv[1] + '/config.json'))
print('text_config' if isinstance(d.get('text_config'), dict) and d['text_config'].get('max_position_embeddings') else 'root')" "$MODEL_A")"
if [ "$MPK" = "text_config" ]; then
    OV='{ "text_config": { "max_position_embeddings": 4096 } }'
else
    OV='{ "max_position_embeddings": 4096 }'
fi
printf '{ "%s": { "config_overrides": %s } }' "$MODEL_A" "$OV" >"$SETTINGS"
post unload-model "{\"model\":\"$MODEL_A\"}" >/dev/null
CODE="$(post load-model "{\"model\":\"$MODEL_A\"}")"
check "[6] config_overrides load -> 200 (got $CODE)" "$([ "$CODE" = "200" ] && echo 1 || echo 0)"
check "[6] config_overrides moves the loaded window to 4096 (pack native $NATIVE at $MPK, got $(row "$MODEL_A" maxtok))" \
    "$([ "$(row "$MODEL_A" maxtok)" = "4096" ] && echo 1 || echo 0)"
check "[6] the load line names cfg" "$(grep -q "\[model-settings\].*cfg={.*4096" "$LOG" && echo 1 || echo 0)"
# A non-object is not the key: the pack loads on its own config.
printf '{ "%s": { "config_overrides": "yarn" } }' "$MODEL_A" >"$SETTINGS"
post unload-model "{\"model\":\"$MODEL_A\"}" >/dev/null
CODE="$(post load-model "{\"model\":\"$MODEL_A\"}")"
check "[6] a non-object config_overrides is ignored (load $CODE, maxtok $(row "$MODEL_A" maxtok), pack native $NATIVE)" \
    "$([ "$CODE" = "200" ] && [ "$(row "$MODEL_A" maxtok)" = "$NATIVE" ] && echo 1 || echo 0)"

# [7] prefix_cache_mem: the loaded model follows the file. The first edit that names the key applies with the next
# request, a later one on the idle server too.
cache_mem() { curl -s "http://127.0.0.1:$PORT/props" | python3 -c "import sys, json; print(json.load(sys.stdin)['settings']['prefix_cache']['mem_bytes'])"; }
cache_becomes() { # cache_becomes <bytes> <label>
    local got
    for _ in $(seq 1 40); do got="$(cache_mem)"; [ "$got" = "$1" ] && break; sleep 0.25; done
    check "[7] $2: budget $1 (got $got)" "$([ "$got" = "$1" ] && echo 1 || echo 0)"
}
printf '{ "%s": { "prefix_cache_mem": "300MB" } }' "$MODEL_A" >"$SETTINGS"
sleep 1.1 # the file is looked at once a second
post chat/completions "$CHAT" >/dev/null
cache_becomes $((300 << 20)) "named for the first time"
printf '{ "%s": { "prefix_cache_mem": "1200MB" } }' "$MODEL_A" >"$SETTINGS"
cache_becomes $((1200 << 20)) "edited while idle"
printf '{ "%s": { "prefix_cache_mem": "a lot" } }' "$MODEL_A" >"$SETTINGS"
sleep 7
cache_becomes $((1200 << 20)) "a value that is no size"
check "[7] logged once" "$([ "$(grep -c "prefix_cache_mem not applied" "$LOG")" = "1" ] && echo 1 || echo 0)"
rm "$SETTINGS"
cache_becomes $((900 << 20)) "taken back"
printf '{ "%s": { "prefix_cache_mem": "0" } }' "$MODEL_A" >"$SETTINGS"
for _ in $(seq 1 40); do [ "$(cache_mem)" != "$((900 << 20))" ] && break; sleep 0.25; done
post chat/completions "${CHAT/Hi/Hello}" >/dev/null
entries_allowed 32 "[7] without a byte budget the default count holds"

# [8] a count given at launch stays beside a size
kill "$SRV"; wait "$SRV" 2>/dev/null
rm "$SETTINGS"
start --prefix-cache-mem 900MB --prefix-cache-entries 8
post chat/completions "$CHAT" >/dev/null
entries_allowed 8 "[8] a size and a count at launch"

echo "$PASS passed, $FAIL failed"
[ "$FAIL" = "0" ]
