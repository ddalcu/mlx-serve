#!/bin/bash
# test_strict_model_ids.sh — under --strict-model-ids a model id the server does not serve is a 404 in the calling
# API's error shape (OpenAI model_not_found, Anthropic not_found_error, Ollama {"error"}), while the default's own
# spellings (its id, a Model Settings alias, "mlx-serve", an omitted `model`) still answer 200. Runs under a private HOME.
#
#   ./tests/test_strict_model_ids.sh [port]        (TEST_MODEL=<dir> to pick the checkpoint)

set -u
cd "$(dirname "$0")/.."
source tests/lib/server.sh
source tests/_lib_models.sh

PORT=${1:-8139}
BASE="http://127.0.0.1:$PORT"
MODEL="${TEST_MODEL:-$(find_model mlx-community/Qwen3.5-0.8B-MLX-4bit mlx-community/Qwen3.5-4B-MLX-8bit)}"
[ -n "$MODEL" ] || { echo "SKIP: no small Qwen3.5 pack on this box"; exit 0; }
[ -x ./zig-out/bin/mlx-serve ] || { echo "FAIL: build first: zig build -Doptimize=ReleaseFast"; exit 1; }
command -v jq >/dev/null || { echo "FAIL: jq is required"; exit 1; }

SCRATCH=$(mktemp -d)
mkdir -p "$SCRATCH/.mlx-serve"
echo "{ \"${MODEL%/}/\": { \"alias\": \"small\" } }" >"$SCRATCH/.mlx-serve/model-settings.json"
srv_preclean "$PORT"
HOME="$SCRATCH" ./zig-out/bin/mlx-serve serve --model "$MODEL" --port "$PORT" --host 127.0.0.1 --strict-model-ids \
    --log-level info --log-file "$SCRATCH/server.log" --max-resident-models 1 >/dev/null 2>&1 &
SRV=$!
trap 'srv_stop $SRV; rm -rf "$SCRATCH"' EXIT
srv_wait_health "$BASE" 300 1 "$SRV" || { echo "FAIL: server did not start"; tail -5 "$SCRATCH/server.log"; exit 1; }
ID=$(curl -s "$BASE/v1/models" | jq -r '.data[0].id')

PASS=0; FAIL=0
check() { if [ "$2" = "$3" ]; then PASS=$((PASS + 1)); echo "  PASS: $1"; else FAIL=$((FAIL + 1)); echo "  FAIL: $1 (got '$2', want '$3')"; fi; }
BODY="$SCRATCH/body.json"
post() { curl -s -o "$BODY" -w '%{http_code}' -m 300 "$BASE$1" -H 'Content-Type: application/json' -d "$2"; }
msgs='"messages":[{"role":"user","content":"hi"}]'
# <route> <model field or ""> <extra fields>: a body built here, not inside "$(...)", which bash 3.2 brace-expands.
ask() { post "$1" "{$2$msgs$3}"; }

echo "=== --strict-model-ids ($ID) ==="
for m in "\"model\":\"$ID\"," '"model":"small",' '"model":"mlx-serve",' ""; do
    check "chat with {${m%,}} -> 200" "$(ask /v1/chat/completions "$m" ',"max_tokens":1')" 200
done

check "chat naming gpt-4o -> 404" "$(ask /v1/chat/completions '"model":"gpt-4o",' ',"max_tokens":1')" 404
check "  OpenAI error type" "$(jq -r .error.type "$BODY")" model_not_found
check "messages naming gpt-4o -> 404" "$(ask /v1/messages '"model":"gpt-4o",' ',"max_tokens":1')" 404
check "  Anthropic error type" "$(jq -r .error.type "$BODY")" not_found_error
check "/api/chat naming gpt-4o -> 404" "$(ask /api/chat '"model":"gpt-4o",' ',"stream":false')" 404
check "  Ollama error is a string" "$(jq -r '.error | type' "$BODY")" string
check "an unknown id on a route that does not exist -> 404" "$(ask /v1/load '"model":"gpt-4o",' ',"max_tokens":1')" 404
check "  the route's 404, not the model's" "$(jq -r .error.type "$BODY")" not_found
check "a path no model lives at is still 404" "$(ask /v1/chat/completions '"model":"/nowhere/model",' ',"max_tokens":1')" 404

echo "=== Result: $PASS/$((PASS + FAIL)) passed ==="
[ "$FAIL" -eq 0 ]
