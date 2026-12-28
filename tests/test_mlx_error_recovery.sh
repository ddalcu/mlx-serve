#!/bin/bash
# test_mlx_error_recovery.sh — an MLX error costs ONE REQUEST, never the server. MLX_SERVE_DIAG=mlx-fault-chunk=<n> /
# mlx-fault-step=<n> latch a synthetic Metal OOM at the n-th prefill-chunk / decode-step checkpoint and disarm: the faulting
# request gets a 503 with a body (streaming: the SSE `error` event), `[mlx]` is logged, the process lives, and the
# next request is a 200 with content; plus a long prompt with no max_tokens. mlx-fault-kind=cuda_lost: the
# faulting and every later request answer the named 503 `gpu_context_lost`, /health answers 503 `gpu context lost`,
# the loss is logged once, the process stays up.
#
#   ./tests/test_mlx_error_recovery.sh [model_dir] [port]
source "$(dirname "$0")/_lib_models.sh"

set -u
source "$(dirname "$0")/lib/server.sh"
MODEL="${1:-$(find_model mlx-community/Qwen3.5-0.8B-MLX-4bit || echo "$HOME/.mlx-serve/models/mlx-community/Qwen3.5-0.8B-MLX-4bit")}"
PORT=${2:-8151}
BASE="http://127.0.0.1:$PORT"
PASS=0; FAIL=0
ok()   { echo "  PASS: $1"; PASS=$((PASS+1)); }
bad()  { echo "  FAIL: $1"; FAIL=$((FAIL+1)); }

[ -d "$MODEL" ] || { echo "SKIP: model not found at $MODEL"; exit 0; }
[ -x ./zig-out/bin/mlx-serve ] || { echo "FAIL: build with -Doptimize=ReleaseFast first"; exit 1; }

LOG=$(mktemp -t mlxerr.XXXXXX).log
# Background warmup can consume the one-shot fault before the HTTP request.
# Chunk 2, not 1, so real forward work precedes the fault.
MLX_SERVE_DIAG=mlx-fault-chunk=2 ./zig-out/bin/mlx-serve serve --no-warmup-eager --model "$MODEL" \
  --host 127.0.0.1 --port "$PORT" --log-level info > "$LOG" 2>&1 &
SRV=$!
trap 'kill $SRV 2>/dev/null' EXIT
srv_wait_health "$BASE" 120 1 || true

req() { # $1 = prompt
  curl -s -o /tmp/mlxerr_body.json -w '%{http_code}' -m 300 \
    -H 'content-type: application/json' \
    -d "{\"model\":\"mlx-serve\",\"messages\":[{\"role\":\"user\",\"content\":\"$1\"}],\"max_tokens\":8,\"temperature\":0,\"stream\":false}" \
    "$BASE/v1/chat/completions"
}

echo "[1] the request that hits the injected MLX error is refused, by name"
# Long enough to prefill in more than one chunk (the default chunk is 512 at
# its narrowest), so the fault lands after real forward work.
FAULT_PROMPT=$(python3 -c "print('Explain the following list. ' + ' '.join(str(i) for i in range(4000)))")
CODE=$(req "$FAULT_PROMPT")
# 503 ONLY: the memory classification is part of what is under test, and a body is as
# load-bearing as the code.
case "$CODE" in
  503) ok "injected MLX OOM answered 503 ($(head -c 120 /tmp/mlxerr_body.json))" ;;
  000|"") bad "no HTTP response — the server died (the #353 symptom)" ;;
  500) bad "answered 500: the memory class was lost between the latch and the surface" ;;
  *)   bad "unexpected status $CODE: $(head -c 200 /tmp/mlxerr_body.json)" ;;
esac
grep -q "FAULT INJECTION armed" "$LOG" || bad "injector never armed — the env hook moved"
grep -q "\[mlx\] " "$LOG" || bad "no [mlx] line logged for the latched error"

echo "[2] the server is still serving: the NEXT request succeeds"
kill -0 $SRV 2>/dev/null || bad "server process is gone"
CODE2=$(req "Say hello.")
if [ "$CODE2" = "200" ] && grep -q '"content"' /tmp/mlxerr_body.json; then
  ok "second request answered 200 with content"
else
  bad "second request status $CODE2: $(head -c 200 /tmp/mlxerr_body.json)"
fi

echo "[3] the fault is ONE-SHOT: a third request is unaffected"
CODE3=$(req "Say goodbye.")
[ "$CODE3" = "200" ] && ok "third request answered 200" || bad "third request status $CODE3"

kill $SRV 2>/dev/null; wait $SRV 2>/dev/null

# The decode checkpoint: a decode-time failure used to finish 200 and become the next request's 503.
echo "[4] an MLX error during DECODE fails that request, not the next one"
LOG2=$(mktemp -t mlxerr2.XXXXXX).log
MLX_SERVE_DIAG=mlx-fault-step=2 ./zig-out/bin/mlx-serve serve --no-warmup-eager --model "$MODEL" \
  --host 127.0.0.1 --port "$PORT" --log-level info > "$LOG2" 2>&1 &
SRV=$!
trap 'kill $SRV 2>/dev/null' EXIT
srv_wait_health "$BASE" 120 1 || true
CODE4=$(req "Write one sentence about the sea.")
case "$CODE4" in
  503|500) ok "decode-time MLX error answered $CODE4" ;;
  000|"")  bad "no HTTP response — the server died during decode" ;;
  200)     bad "decode-time MLX error was SWALLOWED: request answered 200 (the defect)" ;;
  *)       bad "unexpected status $CODE4: $(head -c 200 /tmp/mlxerr_body.json)" ;;
esac
kill -0 $SRV 2>/dev/null || bad "server process is gone after the decode fault"
CODE5=$(req "Say hello.")
if [ "$CODE5" = "200" ] && grep -q '"content"' /tmp/mlxerr_body.json; then
  ok "the request after a decode fault answered 200 with content"
else
  bad "post-decode-fault request status $CODE5: $(head -c 200 /tmp/mlxerr_body.json)"
fi

# The streaming half: the SSE head is already on the wire, so the bar is the terminal `error` event.
echo "[6] a decode-time MLX error on a STREAMING request sends the mapped SSE error"
kill $SRV 2>/dev/null; wait $SRV 2>/dev/null
LOG3=$(mktemp -t mlxerr3.XXXXXX).log
MLX_SERVE_DIAG=mlx-fault-step=2 ./zig-out/bin/mlx-serve serve --no-warmup-eager --model "$MODEL" \
  --host 127.0.0.1 --port "$PORT" --log-level info > "$LOG3" 2>&1 &
SRV=$!
trap 'kill $SRV 2>/dev/null' EXIT
srv_wait_health "$BASE" 120 1 || true
curl -s -m 300 -N -H 'content-type: application/json' \
  -d '{"model":"mlx-serve","messages":[{"role":"user","content":"Write one sentence about the sea."}],"max_tokens":32,"temperature":0,"stream":true}' \
  "$BASE/v1/chat/completions" > /tmp/mlxerr_stream.txt 2>&1
if grep -q '"finish_reason":"error"' /tmp/mlxerr_stream.txt &&
   grep -q 'ran out of GPU memory' /tmp/mlxerr_stream.txt &&
   grep -q '"code":503' /tmp/mlxerr_stream.txt; then
  ok "streaming decode fault sent the mapped 503 error event"
else
  bad "streaming decode fault frame: $(tail -c 300 /tmp/mlxerr_stream.txt)"
fi
# The pre-review shape: a raw Zig error name shipped to the client.
grep -q 'Internal server error: GenerationOutOfMemory' /tmp/mlxerr_stream.txt &&
  bad "the raw error NAME is still what the streaming client is told"
# And the same server still serves.
CODE7=$(req "Say hello.")
[ "$CODE7" = "200" ] && ok "the request after a streaming decode fault answered 200" ||
  bad "post-streaming-fault request status $CODE7"

# A long prompt with NO max_tokens field: the omitted sentinel (maxInt/4) must be clamped before the guard bills it.
echo "[5] a long prompt with NO max_tokens field is admitted"
# Needs a prompt past KVCache.RESERVE_MIN_TOKENS (32k) that still fits the context.
CTX=$(curl -s -m 10 "$BASE/v1/models" | python3 -c "import json,sys; d=json.load(sys.stdin); print(max([m.get('context_length',0) for m in d.get('data',[])] or [0]))" 2>/dev/null || echo 0)
if [ "${CTX:-0}" -lt 65536 ]; then
  echo "  SKIP: model context $CTX < 65536 — no room for a 45k-token prompt"
else
# Built in Python: one 180 KB argv string is past Linux's 128 KB per-argument limit.
CODE6=$(python3 - "$BASE" <<'PY2'
import json,sys,urllib.request,urllib.error
base=sys.argv[1]
long_text=('The quick brown fox jumps over the lazy dog. ' * 9000)[:180000]
body={"model":"mlx-serve","messages":[{"role":"user","content":long_text+"\n\nReply with one word."}],
      "temperature":0,"stream":False}   # NO max_tokens field on purpose
req=urllib.request.Request(base+"/v1/chat/completions",data=json.dumps(body).encode(),
                           headers={"content-type":"application/json"})
try:
    with urllib.request.urlopen(req,timeout=1800) as r:
        json.load(r); print("200")
except urllib.error.HTTPError as e:
    open("/tmp/mlxerr_body.json","w").write(e.read().decode("utf-8","replace")); print(e.code)
except Exception as e:
    open("/tmp/mlxerr_body.json","w").write(f"{type(e).__name__}: {e}"); print("000")
PY2
)
if [ "$CODE6" = "200" ]; then
  ok "omitted max_tokens on a long prompt answered 200"
else
  bad "omitted max_tokens refused with $CODE6: $(head -c 240 /tmp/mlxerr_body.json)"
fi
fi

# A sticky CUDA error poisons the context for good: refuse by name and say so on /health, never crash.
echo "[7] a lost GPU context: every request is a named 503, /health says so, the process stays up"
kill $SRV 2>/dev/null; wait $SRV 2>/dev/null
LOG7=$(mktemp -t mlxerr7.XXXXXX).log
MLX_SERVE_DIAG=mlx-fault-step=2,mlx-fault-kind=cuda_lost ./zig-out/bin/mlx-serve serve --no-warmup-eager --model "$MODEL" \
  --host 127.0.0.1 --port "$PORT" --log-level info > "$LOG7" 2>&1 &
SRV=$!
trap 'kill $SRV 2>/dev/null' EXIT
srv_wait_health "$BASE" 120 1 || true
CODE8=$(req "Write one sentence about the sea.")
[ "$CODE8" = "503" ] && grep -q 'GPU context was lost' /tmp/mlxerr_body.json &&
  ok "the faulting request answered the named 503" ||
  bad "faulting request status $CODE8: $(head -c 200 /tmp/mlxerr_body.json)"
CODE9=$(req "Say hello.")
[ "$CODE9" = "503" ] && grep -q 'gpu_context_lost' /tmp/mlxerr_body.json &&
  ok "the next request is refused by name" ||
  bad "post-loss request status $CODE9: $(head -c 200 /tmp/mlxerr_body.json)"
HEALTH=$(curl -s -m 5 -w ' %{http_code}' "$BASE/health")
[ "$HEALTH" = '{"status":"gpu context lost"} 503' ] && ok "/health answers 503 gpu context lost" ||
  bad "/health after the loss: $HEALTH"
kill -0 $SRV 2>/dev/null && ok "the process is still up" || bad "the process died"
N=$(grep -c 'GPU context lost' "$LOG7")
[ "$N" = "1" ] && ok "the loss is logged once" || bad "the loss is logged $N times"

kill $SRV 2>/dev/null; wait $SRV 2>/dev/null

echo "[8] Ollama returns the decode error, not a successful stop"
for stream in true false; do
  MLX_SERVE_DIAG=mlx-fault-step=5 ./zig-out/bin/mlx-serve serve --no-warmup-eager --model "$MODEL" \
    --host 127.0.0.1 --port "$PORT" --log-level info > "$LOG.ollama" 2>&1 &
  SRV=$!
  srv_wait_health "$BASE" 120 1 "$SRV" || true
  CODE=$(curl -sS -m 300 -o "$LOG.ndjson" -w '%{http_code}' -H 'content-type: application/json' \
    -d '{"model":"mlx-serve","raw":true,"prompt":"Once upon a time in a distant land","stream":'"$stream"',"options":{"num_predict":32,"temperature":0}}' \
    "$BASE/api/generate")
  python3 - "$LOG.ndjson" "$stream" "$CODE" <<'PY' && ok "Ollama stream=$stream" || bad "Ollama stream=$stream: $(tail -c 300 "$LOG.ndjson")"
import json, sys
rows = [json.loads(line) for line in open(sys.argv[1])]
if sys.argv[2] == "true":
    assert sys.argv[3] == "200" and len(rows) > 1 and all(row["done"] is False for row in rows[:-1])
else:
    assert sys.argv[3] == "503" and len(rows) == 1
assert "ran out of GPU memory" in rows[-1]["error"]
PY
  kill $SRV 2>/dev/null; wait $SRV 2>/dev/null
done
echo "---- $PASS passed, $FAIL failed ----"
[ "$FAIL" -eq 0 ]
