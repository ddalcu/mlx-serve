#!/bin/bash
# test_unregistered_model_400.sh — a media request naming a model id the server has not registered falls back to the
# default like any unknown id, and when the default cannot serve it the 400 names the missing id and points at
# GET /v1/models and POST /v1/models/rescan, instead of telling the client to target the kind of model it already named.
# With a Qwen3-ASR pack on disk, the same multipart form naming it transcribes.
#
#   ./tests/test_unregistered_model_400.sh [port]   (TEST_MODEL=<text dir>, ASR_MODEL=<Qwen3-ASR dir>)

set -u
cd "$(dirname "$0")/.."
source tests/lib/server.sh
source tests/_lib_models.sh

PORT=${1:-8134}
BASE="http://127.0.0.1:$PORT"
MODEL="${TEST_MODEL:-$(find_model mlx-community/Qwen3.5-0.8B-MLX-4bit mlx-community/Qwen3.5-4B-MLX-8bit)}"
[ -n "$MODEL" ] || { echo "SKIP: no small Qwen3.5 pack on this box"; exit 0; }
ASR="${ASR_MODEL:-$(find_model mlx-community/Qwen3-ASR-0.6B-8bit mlx-community/Qwen3-ASR-1.7B-8bit)}"
[ -x ./zig-out/bin/mlx-serve ] || { echo "FAIL: build first: zig build -Doptimize=ReleaseFast"; exit 1; }
command -v jq >/dev/null || { echo "FAIL: jq is required"; exit 1; }

SCRATCH=$(mktemp -d)
LOG="$SCRATCH/server.log"
mkdir -p "$SCRATCH/models/mlx-community"
[ -n "$ASR" ] && ln -s "$ASR" "$SCRATCH/models/mlx-community/$(basename "$ASR")"
printf 'RIFF\0\0\0\0WAVE' > "$SCRATCH/clip.wav"
srv_preclean "$PORT"
HOME="$SCRATCH" ./zig-out/bin/mlx-serve serve --model "$MODEL" --model-dir "$SCRATCH/models" --port "$PORT" \
    --host 127.0.0.1 --log-level info --log-file "$LOG" --max-resident-models 1 >/dev/null 2>&1 &
SRV=$!
trap 'srv_stop $SRV; rm -rf "$SCRATCH"' EXIT
srv_wait_health "$BASE" 300 1 "$SRV" || { echo "FAIL: server did not start"; tail -5 "$LOG"; exit 1; }

PASS=0; FAIL=0
check() { if [ "$2" = "$3" ]; then PASS=$((PASS + 1)); echo "  PASS: $1"; else FAIL=$((FAIL + 1)); echo "  FAIL: $1 (got '$2', want '$3')"; fi; }
has() { case "$2" in *"$3"*) check "$1" yes yes ;; *) check "$1" "${2:0:160}" "...$3..." ;; esac; }
lacks() { case "$2" in *"$3"*) check "$1" "${2:0:160}" "no '$3'" ;; *) check "$1" yes yes ;; esac; }
transcribe() { curl -s -m 300 -w '\n%{http_code}' "$BASE/v1/audio/transcriptions" -F "file=@$1" "${@:2}"; }

GONE=org/Not-Downloaded-ASR-8bit
echo "=== a transcription naming an unregistered id ==="
R=$(transcribe "$SCRATCH/clip.wav" -F "model=$GONE")
check "-> 400" "$(tail -1 <<< "$R")" 400
MSG=$(sed '$d' <<< "$R" | jq -r '.error.message')
has "names the id" "$MSG" "\"$GONE\" is not registered"
has "points at the listing" "$MSG" "GET /v1/models"
has "points at the rescan" "$MSG" "POST /v1/models/rescan"
lacks "no longer says to target a Qwen3-ASR model" "$MSG" "target a Qwen3-ASR model"

echo "=== a transcription naming no model keeps the default's own refusal ==="
R=$(transcribe "$SCRATCH/clip.wav")
check "-> 400" "$(tail -1 <<< "$R")" 400
has "says to target a Qwen3-ASR model" "$(sed '$d' <<< "$R" | jq -r '.error.message')" "target a Qwen3-ASR model"

echo "=== an image generation naming an unregistered id ==="
R=$(curl -s -m 60 -w '\n%{http_code}' "$BASE/v1/images/generations" -H 'Content-Type: application/json' \
    -d '{"model":"org/Not-Downloaded-Image","prompt":"a cat"}')
check "-> 400" "$(tail -1 <<< "$R")" 400
has "names the id" "$(sed '$d' <<< "$R" | jq -r '.error.message')" '"org/Not-Downloaded-Image" is not registered'

echo "=== chat naming an unregistered id is still served by the default ==="
check "-> 200" "$(curl -s -o /dev/null -w '%{http_code}' -m 300 "$BASE/v1/chat/completions" -H 'Content-Type: application/json' \
    -d '{"model":"no-such-model-xyz","messages":[{"role":"user","content":"hi"}],"max_tokens":1}')" 200

if [ -n "$ASR" ] && command -v say >/dev/null; then
    echo "=== the same form naming the registered ASR pack transcribes ==="
    say -o "$SCRATCH/speech.wav" --data-format=LEI16@16000 "The quick brown fox jumps over the lazy dog."
    R=$(transcribe "$SCRATCH/speech.wav" -F "model=mlx-community/$(basename "$ASR")")
    check "-> 200" "$(tail -1 <<< "$R")" 200
    has "transcript has the words" "$(sed '$d' <<< "$R" | jq -r '.text' | tr 'A-Z' 'a-z')" "fox"
else
    echo "  SKIP: positive case (no Qwen3-ASR pack or no macOS say)"
fi

echo "=== Result: $PASS/$((PASS + FAIL)) passed ==="
[ "$FAIL" -eq 0 ]
