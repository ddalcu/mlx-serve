#!/bin/bash
# test_model_fallback_log.sh — a request naming a model id the server does not hold is served by the default, and the
# server says so: one `[router] unknown model "<id>" -> default <id>` info line per id (repeats log at debug) and
# `mlx_serve:model_fallback_total` counts every request.
# The default's own spellings (its id, an omitted `model`, "mlx-serve") are not fallbacks and move nothing.
#
#   ./tests/test_model_fallback_log.sh [port]        (TEST_MODEL=<dir> to pick the checkpoint)

set -u
cd "$(dirname "$0")/.."
source tests/lib/server.sh
source tests/_lib_models.sh

PORT=${1:-8133}
BASE="http://127.0.0.1:$PORT"
MODEL="${TEST_MODEL:-$(find_model mlx-community/Qwen3.5-0.8B-MLX-4bit mlx-community/Qwen3.5-4B-MLX-8bit)}"
[ -n "$MODEL" ] || { echo "SKIP: no small Qwen3.5 pack on this box"; exit 0; }
[ -x ./zig-out/bin/mlx-serve ] || { echo "FAIL: build first: zig build -Doptimize=ReleaseFast"; exit 1; }
command -v jq >/dev/null || { echo "FAIL: jq is required"; exit 1; }

SCRATCH=$(mktemp -d)
LOG="$SCRATCH/server.log"
srv_preclean "$PORT"
HOME="$SCRATCH" ./zig-out/bin/mlx-serve serve --model "$MODEL" --port "$PORT" --host 127.0.0.1 --metrics \
    --log-level info --log-file "$LOG" --max-resident-models 1 >/dev/null 2>&1 &
SRV=$!
trap 'srv_stop $SRV; rm -rf "$SCRATCH"' EXIT
srv_wait_health "$BASE" 300 1 "$SRV" || { echo "FAIL: server did not start"; tail -5 "$LOG"; exit 1; }
ID=$(curl -s "$BASE/v1/models" | jq -r '.data[0].id')

PASS=0; FAIL=0
check() { if [ "$2" = "$3" ]; then PASS=$((PASS + 1)); echo "  PASS: $1"; else FAIL=$((FAIL + 1)); echo "  FAIL: $1 (got '$2', want '$3')"; fi; }
fallbacks() { curl -s "$BASE/metrics" | awk '$1 == "mlx_serve:model_fallback_total" { print $2 }'; }
post() { curl -s -o /dev/null -w '%{http_code}' -m 300 "$BASE$1" -H 'Content-Type: application/json' -d "$2"; }
chat() { post /v1/chat/completions "{$1\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":1}"; }

echo "=== unknown model ids are logged and counted ($ID) ==="
check "counter starts at 0" "$(fallbacks)" 0
for m in "\"model\":\"$ID\"," "" "\"model\":\"mlx-serve\","; do
    check "chat with {${m%,}} -> 200" "$(chat "$m")" 200
done
check "the default's own spellings are not fallbacks" "$(fallbacks)" 0

check "chat naming no-such-model-xyz -> 200 (served by the default)" "$(chat '"model":"no-such-model-xyz",')" 200
check "/api/chat naming retired-model -> 200" \
    "$(post /api/chat '{"model":"retired-model","messages":[{"role":"user","content":"hi"}],"stream":false,"options":{"num_predict":1}}')" 200
check "a repeat of no-such-model-xyz -> 200" "$(chat '"model":"no-such-model-xyz",')" 200
check "counter counts every fallback, repeats included" "$(fallbacks)" 3
check "an unknown id on a route that does not exist -> 404" "$(post /v1/load '{"model":"no-such-model-xyz"}')" 404
check "the 404 is not a fallback" "$(fallbacks)" 3
check "log names the requested id, the default and the route, once per id at info" \
    "$(grep -c "\[router\] unknown model \"no-such-model-xyz\" -> default $ID (POST /v1/chat/completions)" "$LOG")" 1
check "log line for the Ollama route" "$(grep -c "\[router\] unknown model \"retired-model\" -> default $ID (POST /api/chat)" "$LOG")" 1

echo "=== Result: $PASS/$((PASS + FAIL)) passed ==="
[ "$FAIL" -eq 0 ]
