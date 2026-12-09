#!/usr/bin/env bash
# Qwen4 pack whose lm_head is quantized apart from the rest (oQ8e: gs 128 head in a gs 64 pack): warmup and three greedy turns run with no MLX error and answer the same.
#
# Usage: tests/test_qwen4_head_quant.sh [model_dir] [port]   (MLX_SERVE_BIN picks the binary)
source "$(dirname "$0")/lib/server.sh"
set -uo pipefail
cd "$(dirname "$0")/.."

source tests/_lib_models.sh
MODEL="${1:-${QWEN4_HEAD_QUANT_MODEL:-$(find_model mlx-community/Qwen4-35B-A3B-oQ8e-mtp)}}"
PORT="${2:-11392}"
BIN="${MLX_SERVE_BIN:-./zig-out/bin/mlx-serve}"

if [ ! -f "$MODEL/config.json" ]; then echo "SKIP: model not found at $MODEL"; exit 0; fi
model_fits "$MODEL" || { echo "SKIP: $(model_gb "$MODEL") GB > $(max_model_gb) GB"; exit 0; }

if (exec 3<>"/dev/tcp/127.0.0.1/$PORT") 2>/dev/null; then
  echo "FAIL: port $PORT is already in use: stop that server or pass another port"; exit 1
fi

mkdir -p "$HOME/claude-tmp"
WORK=$(mktemp -d "$HOME/claude-tmp/qwen4-head-quant.XXXXXX"); LOG="$WORK/server.log"
mkdir -p "$WORK/home"
SRV=""
cleanup() { srv_stop "$SRV"; rm -rf "$WORK"; }
trap cleanup EXIT

HOME="$WORK/home" "$BIN" --model "$MODEL" --serve --host 127.0.0.1 --port "$PORT" --ctx-size 4096 --no-vision --no-mtp --no-pld --prefix-cache-entries 0 --log-level info > "$LOG" 2>&1 &
SRV=$!
srv_wait_health "http://127.0.0.1:$PORT" 240 1 "$SRV" || { echo "FAIL: server never came up"; tail -20 "$LOG"; exit 1; }

FAIL=0
echo "== [1/2] warmup runs the head with no MLX error =="
grep -q "Warmup failed" "$LOG" && { echo "  FAIL: $(grep -m1 '\[mlx\]' "$LOG")"; FAIL=1; } || echo "  OK: warmup"

echo "== [2/2] three greedy turns answer, and answer the same =="
BODY='{"model":"qwen4","max_tokens":48,"temperature":0,"enable_thinking":false,"messages":[{"role":"user","content":"What is the capital of France? One word."}]}'
FIRST=""
for n in 1 2 3; do
  T=$(curl -s --max-time 300 "127.0.0.1:$PORT/v1/chat/completions" -H 'content-type: application/json' -d "$BODY" | python3 -c "import sys,json;print(json.load(sys.stdin)['choices'][0]['message']['content'])" 2>/dev/null)
  echo "  -> ${T:0:80}"
  echo "$T" | grep -qi "paris" || { echo "  FAIL: turn $n expected 'Paris'"; FAIL=1; }
  [ -z "$FIRST" ] && FIRST="$T"
  [ "$T" = "$FIRST" ] || { echo "  FAIL: turn $n differs from turn 1"; FAIL=1; }
done

if grep -q '\[mlx\]' "$LOG"; then echo "FAIL: MLX errors in the log:"; grep '\[mlx\]' "$LOG" | head -5; FAIL=1; fi
[ "$FAIL" = 0 ] && echo "PASS" || echo "FAILED"
exit "$FAIL"
