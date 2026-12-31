#!/usr/bin/env bash
# A NemoChonk Nano `.gguf` on Splash with its real DFlash2 draft and projector: what /v1/models says of it cold, ready,
# evicted and reloaded, what it answers, and what it says once the projector, the draft or the engine pin changes under
# it. The bundled llama.cpp has no such architecture, so every load Splash cannot serve is an error by name.
# Needs an M3 or later with macOS 26.4+, and room for the model.
#
#   SPLASH_GGUF_MODEL=/path/m.gguf SPLASH_GGUF_MMPROJ=/path/mmproj.gguf SPLASH_GGUF_DRAFT=/path/draft-dir \
#       ./tests/test_splash_gguf.sh [port]      # any of the three unset = SKIP
#   SPLASH_GGUF_WRONG_DRAFT=<dir>   another family's draft, which must not load
#   SPLASH_GGUF_WORK=<dir>          a folder on the models' APFS volume (default: the model's own), where the files are
#                                   cloned for the run: behind a symlink the search finds a projector's real folder
set -uo pipefail
cd "$(dirname "$0")/.."
source tests/lib/server.sh

PORT="${1:-8147}"
BASE="http://127.0.0.1:$PORT"
BIN="${MLX_SERVE_BIN:-./zig-out/bin/mlx-serve}"
MODEL="${SPLASH_GGUF_MODEL:-}"; MMPROJ="${SPLASH_GGUF_MMPROJ:-}"; DRAFT="${SPLASH_GGUF_DRAFT:-}"
if [ ! -f "$MODEL" ] || [ ! -f "$MMPROJ" ] || [ ! -f "$DRAFT/config.json" ]; then
    echo "SKIP: set SPLASH_GGUF_MODEL, SPLASH_GGUF_MMPROJ and SPLASH_GGUF_DRAFT"
    exit 0
fi
head -c 65536 "$MODEL" | grep -aq nemochonk || { echo "FAIL: $MODEL is not a NemoChonk GGUF"; exit 1; }
case "$PORT" in 11234 | 11240 | 11250) echo "FAIL: port $PORT is the app's"; exit 1 ;; esac
[ -x "$BIN" ] || { echo "FAIL: build first: zig build -Doptimize=ReleaseFast"; exit 1; }
command -v jq >/dev/null || { echo "FAIL: jq is required"; exit 1; }

SRV=""; WORK=""; CLONES=""
cleanup() {
    srv_stop "$SRV"
    for d in "$WORK" "$CLONES"; do [ -n "$d" ] && rm -rf "$d"; done
}
trap cleanup EXIT
mkdir -p "$HOME/claude-tmp"
WORK="$(mktemp -d "$HOME/claude-tmp/splash-gguf.XXXXXX")" || exit 1
CLONES="$(mktemp -d "${SPLASH_GGUF_WORK:-$(dirname "$MODEL")}/.splash-gguf.XXXXXX")" || exit 1
PACK="$CLONES/models/org/pack"
ID="org/pack"
mkdir -p "$PACK" "$CLONES/aside" "$WORK/.mlx-serve"
for f in "$MODEL" "$MMPROJ"; do
    # Across volumes `cp -c` copies every byte.
    [ "$(stat -Lf %d "$f")" = "$(stat -f %d "$PACK")" ] ||
        { echo "FAIL: set SPLASH_GGUF_WORK to a folder on the volume of $f"; exit 1; }
done
cp -c "$MODEL" "$PACK/m.gguf" && cp -c "$MMPROJ" "$PACK/mmproj-m.gguf" || { echo "FAIL: cannot clone the files"; exit 1; }
ln -s "$(cd "$DRAFT" && pwd -P)" "$PACK/drafter"

PASS=0; FAIL=0
check() { if [ "$2" = "$3" ]; then PASS=$((PASS + 1)); echo "  PASS: $1"; else FAIL=$((FAIL + 1)); echo "  FAIL: $1 (got '$2', want '$3')"; fi; }
away() { mv "$PACK/$1" "$CLONES/aside/$1"; }
back() { mv "$CLONES/aside/$1" "$PACK/$1"; }
# <engine or "">: the pack's settings; read again within a second.
pin() {
    local engine=""
    [ -n "$1" ] && engine=", \"engine\": \"$1\""
    echo "{ \"$PACK/\": { \"alias\": \"nano\"$engine } }" >"$WORK/.mlx-serve/model-settings.json"
    sleep 1.2
}
boot() {
    srv_preclean "$PORT"
    HOME="$WORK" HF_HUB_CACHE="$WORK/hub" "$BIN" --serve --model-dir "$CLONES/models" --host 127.0.0.1 --port "$PORT" \
        --strict-model-ids --max-resident-models 1 --log-level debug --log-file off >"$WORK/server.log" 2>&1 &
    SRV=$!
    srv_wait_health "$BASE" 120 0.5 "$SRV" || { echo "FAIL: no server"; tail -5 "$WORK/server.log"; exit 1; }
}
OUT="$WORK/out.json"
post() { curl -s -o "$OUT" -w '%{http_code}' -m 900 "$BASE$1" -H 'Content-Type: application/json' -d "@$2"; }
named() { echo "{\"model\":\"$2\"}" >"$WORK/named.json"; post "$1" "$WORK/named.json"; }
# <model> <text> [image file]: one greedy reply with thinking off.
ask() {
    python3 -I - "$@" >"$WORK/ask.json" <<'PY'
import base64, json, sys
content = [{"type": "text", "text": sys.argv[2]}]
if len(sys.argv) > 3:
    data = base64.b64encode(open(sys.argv[3], "rb").read()).decode()
    content.insert(0, {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + data}})
print(json.dumps({"model": sys.argv[1], "messages": [{"role": "user", "content": content}], "max_tokens": 400,
                  "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}))
PY
    post /v1/chat/completions "$WORK/ask.json"
}
says() { jq -r '.choices[0].message.content' "$OUT"; }
# "<loaded> <engine> <vision> <image input> <context>" of the pack's row.
row() {
    curl -s -m 60 "$BASE/v1/models" | jq -r --arg id "$ID" '.data[] | select(.id == $id) |
        "\(.loaded) \(.meta.engine) \(.capabilities | index("vision") != null) \(.input_modalities | index("image") != null) \(.context_length)"'
}
logged() { grep -cE "$1" "$WORK/server.log"; }
LLAMA='\[llama\] opening engine'
SPLASH_FAILED='\[splash\] engine open failed: Splash (refused model start|exited before reporting ready)'
# <what was asked> <status> <error name>: the failure named in the reply just made and on the pack's one row.
failed() {
    check "$1 is a 500" "$2" 500
    check "  that names the failure" "$(jq -r '"\(.error.type): \(.error.message)"' "$OUT")" "model_load_failed: Model load failed: $3"
    check "  as does the pack's one row, not loaded" "$(curl -s -m 60 "$BASE/v1/models" | jq -r --arg id "$ID" \
        '[.data[] | select(.id == $id or .loaded) | "\(.id) \(.loaded) \(.state) \(.error)"] | join("; ")')" "$ID false error $3"
}
offers_splash() { curl -s -m 60 "$BASE/v1/models" | jq -r --arg id "$ID" '.data[] | select(.id == $id) | .engines | index("splash") != null'; }

echo "=== cold ==="
pin ""
boot
FULL="splash true true 1048576"
check "the row names Splash, images and its context before any load" "$(row)" "false $FULL"
away mmproj-m.gguf
check "without the projector it is text only" "$(row)" "false splash false false 1048576"
back mmproj-m.gguf
away drafter
check "without the draft it is llama.cpp's, at its context" "$(row)" "false gguf false false 8192"
back drafter
check "with both back it is as before" "$(row)" "false $FULL"
pin llama
check "pinned to llama.cpp" "$(row)" "false gguf false false 8192"
check "  Splash stays a choice" "$(offers_splash)" true
pin splash
check "pinned to Splash" "$(row)" "false $FULL"
pin ""

echo "=== strict ids ==="
check "an unknown id is a 404" "$(ask gpt-4o hi)" 404
check "  and loads nothing" "$(row)" "false $FULL"

echo "=== ready ==="
check "a chat by the alias" "$(ask nano 'What is the capital of France? One word.')" 200
check "  answers" "$(says | grep -c Paris)" 1
check "  with no template marker in it" "$(says | grep -cE '\[/?(INST|THINK|MODEL_SETTINGS|SYSTEM_PROMPT)\]')" 0
check "  with the draft beside it loaded" "$(curl -s -m 60 "$BASE/v1/models" | jq -r --arg id "$ID" '.data[] | select(.id == $id) |
    "\(.meta.drafter_loaded) \(.meta.drafter_path | endswith("org/pack/drafter"))"')" "true true"
check "the ready row" "$(row)" "true $FULL"
TEXT_TOKENS="$(jq -r .usage.prompt_tokens "$OUT")"
check "a picture" "$(ask "$ID" 'What building is in this picture? One word.' tests/fixtures/house.jpeg)" 200
check "  is read" "$(says | grep -ciE 'house|home|villa|cottage|mansion')" 1
check "  as image tokens" "$([ "$(jq -r .usage.prompt_tokens "$OUT")" -gt $((TEXT_TOKENS + 50)) ] && echo yes)" yes

echo "=== evicted and reloaded ==="
check "unload" "$(named /v1/unload-model "$ID")" 200
check "the evicted row" "$(row)" "false $FULL"
away mmproj-m.gguf
check "the evicted row without the projector" "$(row)" "false splash false false 1048576"
check "a picture on the text-only reload is refused" "$(ask "$ID" 'What is this?' tests/fixtures/house.jpeg)" 400
check "  while text is answered" "$(ask "$ID" 'What is the capital of France? One word.')" 200
check "the reloaded row" "$(row)" "true splash false false 1048576"
check "unload" "$(named /v1/unload-model "$ID")" 200
back mmproj-m.gguf
check "the row with the projector back" "$(row)" "false $FULL"
check "a picture after the reload" "$(ask "$ID" 'What building is in this picture? One word.' tests/fixtures/house.jpeg)" 200
check "the row after it" "$(row)" "true $FULL"

echo "=== pinned to Splash ==="
check "unload" "$(named /v1/unload-model "$ID")" 200
pin splash
check "a load by its id" "$(named /v1/load-model "$ID")" 200
check "the pinned ready row" "$(row)" "true $FULL"
check "a chat" "$(ask nano 'What is the capital of France? One word.')" 200
check "  answers" "$(says | grep -c Paris)" 1
check "  and no load so far tried llama.cpp or failed on Splash" "$(logged "$LLAMA|$SPLASH_FAILED")" 0
check "unload" "$(named /v1/unload-model "$ID")" 200
pin ""

echo "=== without the draft ==="
away drafter
check "the evicted row shows llama.cpp's context, not Splash's" "$(row)" "false gguf false false 8192"
STATUS="$(ask "$ID" 'What is the capital of France? One word.')"
failed "a chat" "$STATUS" EngineOpenFailed
check "  llama.cpp was tried once, Splash never" "$(logged "$LLAMA") $(logged "$SPLASH_FAILED")" "1 0"
srv_stop "$SRV"

# <pin or ""> <error name> <llama.cpp opens> <Splash opens>: a load Splash cannot serve, on a server of its own.
refused() {
    pin "$1"
    boot
    STATUS="$(named /v1/load-model "$ID")"
    failed "the load" "$STATUS" "$2"
    check "  opens tried on llama.cpp and on Splash" "$(logged "$LLAMA") $(logged "$SPLASH_FAILED")" "$3 $4"
    check "  the server stays up" "$(curl -s -o /dev/null -w '%{http_code}' -m 10 "$BASE/v1/models")" 200
    srv_stop "$SRV"
}
echo "=== pinned to Splash without a draft ==="
refused splash EngineProbeRefused 0 0
if [ -f "${SPLASH_GGUF_WRONG_DRAFT:-}/config.json" ]; then
    WRONG="$(cd "$SPLASH_GGUF_WRONG_DRAFT" && pwd -P)"
    ln -s "$WRONG" "$PACK/drafter"
    check "the draft beside the model is now another family's" "$(cd "$PACK/drafter" && pwd -P)" "$WRONG"
    echo "=== another family's draft, pinned ==="
    refused splash EngineOpenFailed 0 1
    echo "=== another family's draft, automatic ==="
    refused "" EngineOpenFailed 1 1
fi
SRV=""

echo "=== Result: $PASS/$((PASS + FAIL)) passed ==="
[ "$FAIL" -eq 0 ]
