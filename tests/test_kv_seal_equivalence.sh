#!/bin/bash
# test_kv_seal_equivalence.sh — --kv-quant seal4 and seal-k4v2 agree with --kv-quant off on the first N greedy tokens
# (KV_SEAL_FIRST_N, default 30: a seal/dequant bug diverges early, quant noise only later).
#
#   ./tests/test_kv_seal_equivalence.sh [/path/to/model] [port]
source "$(dirname "$0")/lib/server.sh"
source "$(dirname "$0")/_lib_models.sh"

set -e

MODEL="${1:-$(find_model mlx-community/gemma-4-e4b-it-4bit || echo "$HOME/.mlx-serve/models/mlx-community/gemma-4-e4b-it-4bit")}"
PORT="${2:-8094}"
BASE="http://127.0.0.1:$PORT"
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[0;33m'
NC='\033[0m'

if [ ! -d "$MODEL" ]; then
    echo -e "${YELLOW}SKIP${NC} test_kv_seal_equivalence: $MODEL not found."
    echo "  Pass a model dir as the first argument, e.g.:"
    echo "    $0 ~/.mlx-serve/models/mlx-community/Qwen3.5-4B-MLX-4bit"
    exit 0
fi
if [ ! -f "$MODEL/config.json" ]; then
    echo -e "${RED}FAIL${NC} $MODEL/config.json missing — not a valid model directory."
    exit 1
fi

BINARY="${MLX_SERVE_BINARY:-./zig-out/bin/mlx-serve}"
if [ ! -x "$BINARY" ]; then
    echo -e "${RED}FAIL${NC} $BINARY not found. Build first with 'zig build -Doptimize=ReleaseFast'."
    exit 1
fi

PROMPT='Recite the first paragraph of "A Tale of Two Cities" by Charles Dickens.'

JSON_PAYLOAD=$(python3 -c "
import json
print(json.dumps({
    'model': 'mlx-serve',
    'messages': [{'role': 'user', 'content': '''$PROMPT'''}],
    'max_tokens': 200,
    'temperature': 0.0,
    'stream': False,
}))
")

run_and_tokenize() {
    # Start server with kv-quant flag, fire the request, tokenize the
    # completion, return tokens via global vars.
    local label="$1" kv_flag="$2" out_completion_var="$3" out_tokens_var="$4"
    echo "  starting server ($label)..." >&2
    local logfile
    logfile=$(mktemp)
    "$BINARY" --model "$MODEL" --serve --port "$PORT" $kv_flag ${MLX_SERVE_TEST_EXTRA_ARGS:-} > "$logfile" 2>&1 &
    local pid=$!
    local up=0
    local i
    for i in $(seq 1 60); do
        if curl -s -f "$BASE/health" > /dev/null 2>&1; then
            up=1
            break
        fi
        sleep 1
    done
    if [ "$up" != "1" ]; then
        echo -e "  ${RED}FAIL${NC} server did not become healthy in 60s" >&2
        tail -30 "$logfile" >&2
        kill $pid 2>/dev/null || true
        rm -f "$logfile"
        return 1
    fi
    grep -o "\[args\] kv-quant: .*" "$logfile" | head -1 >&2
    local body
    body=$(echo "$JSON_PAYLOAD" | curl -s -X POST -H "Content-Type: application/json" -d @- "$BASE/v1/chat/completions")
    local completion
    completion=$(echo "$body" | python3 -c "import sys,json; print(json.load(sys.stdin)['choices'][0]['message']['content'])")
    local tok_payload
    tok_payload=$(python3 -c "import json,sys; print(json.dumps({'content': sys.argv[1]}))" "$completion")
    local tokens
    tokens=$(echo "$tok_payload" | curl -s -X POST -H "Content-Type: application/json" -d @- "$BASE/tokenize" | python3 -c "import sys,json; print(','.join(str(t) for t in json.load(sys.stdin)['tokens']))")
    kill $pid 2>/dev/null || true
    wait $pid 2>/dev/null || true
    rm -f "$logfile"
    printf -v "$out_completion_var" '%s' "$completion"
    printf -v "$out_tokens_var" '%s' "$tokens"
}

compare_first_n_tokens() {
    local label="$1" tokens_ref="$2" tokens_quant="$3" n="$4"
    local result
    result=$(python3 - <<PY
ref = "$tokens_ref".split(",") if "$tokens_ref" else []
quant = "$tokens_quant".split(",") if "$tokens_quant" else []
n = $n
a = ref[:n]
b = quant[:n]
if len(a) < n or len(b) < n:
    print(f"SHORT len(ref)={len(ref)} len(quant)={len(quant)} need>={n}")
else:
    diverge = -1
    for i,(x,y) in enumerate(zip(a,b)):
        if x != y:
            diverge = i
            break
    if diverge < 0:
        print("OK")
    else:
        print(f"DIFF at index {diverge}: ref={a[diverge]} quant={b[diverge]}")
PY
)
    if [ "$result" = "OK" ]; then
        echo -e "${GREEN}PASS${NC} $label: first $n tokens byte-identical"
        return 0
    else
        echo -e "${RED}FAIL${NC} $label: $result"
        echo "  ref first $n tokens:   $(echo "$tokens_ref" | cut -d',' -f1-$n)"
        echo "  quant first $n tokens: $(echo "$tokens_quant" | cut -d',' -f1-$n)"
        return 1
    fi
}

FIRST_N="${KV_SEAL_FIRST_N:-30}"

echo "== SealKV cache equivalence =="
echo "  model: $MODEL"
echo "  prompt: <memorized recital, max_tokens=200>"
echo

srv_preclean "$PORT"
sleep 1

REF_COMPLETION=""
REF_TOKENS=""
run_and_tokenize "off" "--kv-quant off" REF_COMPLETION REF_TOKENS || exit 1
echo "  off: $(echo "$REF_COMPLETION" | wc -c) bytes, $(echo "$REF_TOKENS" | tr ',' '\n' | wc -l | tr -d ' ') tokens"

sleep 2

SEAL_COMPLETION=""
SEAL_TOKENS=""
run_and_tokenize "seal4" "--kv-quant seal4" SEAL_COMPLETION SEAL_TOKENS || exit 1
echo "  seal4: $(echo "$SEAL_COMPLETION" | wc -c) bytes, $(echo "$SEAL_TOKENS" | tr ',' '\n' | wc -l | tr -d ' ') tokens"

sleep 2

K4V2_COMPLETION=""
K4V2_TOKENS=""
run_and_tokenize "seal-k4v2" "--kv-quant seal-k4v2" K4V2_COMPLETION K4V2_TOKENS || exit 1
echo "  seal-k4v2: $(echo "$K4V2_COMPLETION" | wc -c) bytes, $(echo "$K4V2_TOKENS" | tr ',' '\n' | wc -l | tr -d ' ') tokens"

echo

if [ -z "$SEAL_COMPLETION" ] || [ -z "$K4V2_COMPLETION" ]; then
    echo -e "${RED}FAIL${NC} a seal arm produced an empty completion"
    exit 1
fi

rc=0
compare_first_n_tokens "seal4"    "$REF_TOKENS" "$SEAL_TOKENS"  "$FIRST_N" || rc=1
compare_first_n_tokens "seal-k4v2" "$REF_TOKENS" "$K4V2_TOKENS" "$FIRST_N" || rc=1

if [ "$rc" = "0" ]; then
    echo -e "${GREEN}PASS${NC} test_kv_seal_equivalence"
else
    echo -e "${RED}FAIL${NC} test_kv_seal_equivalence"
fi
exit "$rc"
