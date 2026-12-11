#!/bin/bash
# test_batched_equivalence.sh — the batched-decode kernel is byte-identical to single-slot decode at temp 0:
# MLX_SERVE_FORCE_BATCHED=1 routes even one slot through forwardBatchedDecode (a [N,1,d] layout single-slot never
# runs), compared on the first FIRST_N_TOKENS (INT4 near-ties may flip past ~30). Also a real two-stream arm, and a
# last section under --kv-quant 8 (the batched kernel once fed raw packed KV to SDPA and crashed).
#
#   BATCHED_TEST_MODEL=<dir> ./tests/test_batched_equivalence.sh [port]   # default gemma-4-e4b-it-8bit
source "$(dirname "$0")/_lib_models.sh"

set -e
source "$(dirname "$0")/lib/server.sh"

PORT=${1:-8092}
BASE="http://127.0.0.1:$PORT"
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[0;33m'
NC='\033[0m'

MODEL="${BATCHED_TEST_MODEL:-${PLD_TEST_MODEL:-$(find_model mlx-community/gemma-4-e4b-it-8bit || echo "$HOME/.mlx-serve/models/mlx-community/gemma-4-e4b-it-8bit")}}"

if [ ! -d "$MODEL" ]; then
    echo -e "${YELLOW}SKIP${NC} test_batched_equivalence: model directory not found."
    echo "  Set BATCHED_TEST_MODEL or place an MLX checkpoint at"
    echo "  ~/.mlx-serve/models/mlx-community/gemma-4-e4b-it-8bit."
    exit 0
fi

if [ ! -f "$MODEL/config.json" ]; then
    echo -e "${RED}FAIL${NC} $MODEL/config.json missing — not a valid model directory."
    exit 1
fi

BINARY="${MLX_SERVE_BINARY:-./zig-out/bin/mlx-serve}"
if [ ! -x "$BINARY" ]; then
    echo -e "${RED}FAIL${NC} $BINARY not found or not executable. Build first."
    exit 1
fi

# Short prompt for the strict byte-identical assertion. The model's response
# is short enough to land entirely within the float-noise-stable window.
read -r -d '' PROMPT <<'EOF' || true
List the first ten prime numbers, separated by commas, with nothing else.
EOF

JSON_PAYLOAD=$(python3 -c "
import json, sys
print(json.dumps({
    'model': 'mlx-serve',
    'messages': [{'role': 'user', 'content': '''$PROMPT'''}],
    'max_tokens': 32,
    'temperature': 0.0,
    'stream': False,
}))
")

# Long-greedy memorized recital for the first-N-tokens assertion. Same
# rationale as test_pld_equivalence.sh — we accept float-noise divergence
# past the first ~30 tokens but require the prefix to match exactly.
LONG_PROMPT='Recite the first paragraph of "A Tale of Two Cities" by Charles Dickens.'
LONG_JSON_PAYLOAD=$(python3 -c "
import json, sys
print(json.dumps({
    'model': 'mlx-serve',
    'messages': [{'role': 'user', 'content': '''$LONG_PROMPT'''}],
    'max_tokens': 200,
    'temperature': 0.0,
    'stream': False,
}))
")

FIRST_N_TOKENS=30

run_request() {
    # All progress to stderr; stdout is the captured completion text.
    local label="$1" force_flag="$2" payload="${3:-$JSON_PAYLOAD}"
    echo "  starting server ($label)..." >&2
    local logfile
    logfile=$(mktemp)
    if [ "$force_flag" = "1" ]; then
        MLX_SERVE_FORCE_BATCHED=1 "$BINARY" --model "$MODEL" --serve --port "$PORT" --no-pld --no-mtp --no-drafter > "$logfile" 2>&1 &
    else
        "$BINARY" --model "$MODEL" --serve --port "$PORT" --no-pld --no-mtp --no-drafter > "$logfile" 2>&1 &
    fi
    local pid=$!
    local up=0
    for i in $(seq 1 60); do
        if curl -s -f "$BASE/health" > /dev/null 2>&1; then
            up=1
            break
        fi
        sleep 1
    done
    if [ "$up" != "1" ]; then
        echo -e "  ${RED}FAIL${NC} server did not become healthy in 60s" >&2
        tail -20 "$logfile" >&2
        kill $pid 2>/dev/null || true
        rm -f "$logfile"
        return 1
    fi
    # Confirm force_batched state from the log.
    if [ "$force_flag" = "1" ]; then
        if ! grep -q "force_batched=on" "$logfile"; then
            echo -e "  ${RED}FAIL${NC} expected force_batched=on log line not found" >&2
            tail -20 "$logfile" >&2
            kill $pid 2>/dev/null || true
            rm -f "$logfile"
            return 1
        fi
    fi
    local body
    body=$(echo "$payload" | curl -s -X POST -H "Content-Type: application/json" -d @- "$BASE/v1/chat/completions")
    # Engagement is only observable AFTER a decode has run.
    if [ "$force_flag" = "1" ] && batched_missing "$logfile"; then
        echo -e "  ${RED}FAIL${NC} a batching model never entered the batched kernel —" >&2
        echo "    this comparison would be serial-vs-serial and pass for free." >&2
        tail -20 "$logfile" >&2
        kill $pid 2>/dev/null || true
        rm -f "$logfile"
        return 1
    fi
    kill $pid 2>/dev/null || true
    wait $pid 2>/dev/null || true
    rm -f "$logfile"
    echo "$body" | python3 -c "import sys, json; m=json.load(sys.stdin)['choices'][0]['message']; print((m.get('reasoning_content') or '') + (m.get('content') or ''))"
}

run_and_tokenize() {
    local label="$1" force_flag="$2" payload="$3" out_completion_var="$4" out_tokens_var="$5"
    echo "  starting server ($label)..." >&2
    local logfile
    logfile=$(mktemp)
    if [ "$force_flag" = "1" ]; then
        MLX_SERVE_FORCE_BATCHED=1 "$BINARY" --model "$MODEL" --serve --port "$PORT" --no-pld --no-mtp --no-drafter > "$logfile" 2>&1 &
    else
        "$BINARY" --model "$MODEL" --serve --port "$PORT" --no-pld --no-mtp --no-drafter > "$logfile" 2>&1 &
    fi
    local pid=$!
    local up=0
    for i in $(seq 1 60); do
        if curl -s -f "$BASE/health" > /dev/null 2>&1; then
            up=1
            break
        fi
        sleep 1
    done
    if [ "$up" != "1" ]; then
        echo -e "  ${RED}FAIL${NC} server did not become healthy in 60s" >&2
        tail -20 "$logfile" >&2
        kill $pid 2>/dev/null || true
        rm -f "$logfile"
        return 1
    fi
    local body
    body=$(echo "$payload" | curl -s -X POST -H "Content-Type: application/json" -d @- "$BASE/v1/chat/completions")
    local completion
    completion=$(echo "$body" | python3 -c "import sys, json; m=json.load(sys.stdin)['choices'][0]['message']; print((m.get('reasoning_content') or '') + (m.get('content') or ''))")
    local tok_payload
    tok_payload=$(python3 -c "import json,sys; print(json.dumps({'content': sys.argv[1]}))" "$completion")
    if [ "$force_flag" = "1" ] && batched_missing "$logfile"; then
        echo -e "  ${RED}FAIL${NC} a batching model never entered the batched kernel (long arm)" >&2
        tail -20 "$logfile" >&2
        kill $pid 2>/dev/null || true
        rm -f "$logfile"
        return 1
    fi
    local tokens
    tokens=$(echo "$tok_payload" | curl -s -X POST -H "Content-Type: application/json" -d @- "$BASE/tokenize" | python3 -c "import sys,json; print(','.join(str(t) for t in json.load(sys.stdin)['tokens']))")
    kill $pid 2>/dev/null || true
    wait $pid 2>/dev/null || true
    rm -f "$logfile"
    printf -v "$out_completion_var" '%s' "$completion"
    printf -v "$out_tokens_var" '%s' "$tokens"
}

# A model /props says batches must show a batched kernel engaged in a forced arm (the standard tick or the
# recurrent one, `forwardMoeBatchedDecode`): equal output alone cannot tell it from serial.
batched_missing() {
    curl -s "$BASE/props" | grep -q '"batching":{"supported":true' && ! grep -qE "\[batched\] (gdn batched decode|batched decode) engaged" "$1"
}

echo "== batched-kernel byte-equivalence test =="
echo "  model: $MODEL"
echo

srv_preclean "$PORT"
sleep 1

OUT_SINGLE=$(run_request "single-slot path (default)" "0") || exit 1
echo "  single-slot output captured ($(echo "$OUT_SINGLE" | wc -c) bytes)"

sleep 2
OUT_BATCHED=$(run_request "force-batched path" "1") || exit 1
echo "  force-batched output captured ($(echo "$OUT_BATCHED" | wc -c) bytes)"

if [ "$OUT_SINGLE" = "$OUT_BATCHED" ]; then
    echo -e "${GREEN}PASS${NC} short-prompt byte-identical (single vs batched)"
else
    echo -e "${RED}FAIL${NC} outputs differ:"
    echo "  single-slot:"
    echo "$OUT_SINGLE" | sed 's/^/    /'
    echo "  force-batched:"
    echo "$OUT_BATCHED" | sed 's/^/    /'
    diff <(echo "$OUT_SINGLE") <(echo "$OUT_BATCHED") | sed 's/^/    /'
    exit 1
fi

echo
echo "== batched-kernel long-greedy first-${FIRST_N_TOKENS}-tokens equivalence =="
echo "  prompt: <memorized recital, max_tokens=200>"
echo "  rationale: see CLAUDE.md 'MTP/PLD/drafter long-greedy byte-divergence at INT4'"
echo

sleep 2
LONG_SINGLE_TEXT=""
LONG_SINGLE_TOKS=""
run_and_tokenize "single-slot (long)" "0" "$LONG_JSON_PAYLOAD" LONG_SINGLE_TEXT LONG_SINGLE_TOKS || exit 1
echo "  single long completion ($(echo "$LONG_SINGLE_TEXT" | wc -c) bytes, $(echo "$LONG_SINGLE_TOKS" | tr ',' '\n' | wc -l | tr -d ' ') tokens)"

sleep 2
LONG_BATCHED_TEXT=""
LONG_BATCHED_TOKS=""
run_and_tokenize "force-batched (long)" "1" "$LONG_JSON_PAYLOAD" LONG_BATCHED_TEXT LONG_BATCHED_TOKS || exit 1
echo "  batched long completion ($(echo "$LONG_BATCHED_TEXT" | wc -c) bytes, $(echo "$LONG_BATCHED_TOKS" | tr ',' '\n' | wc -l | tr -d ' ') tokens)"

DIVERGENCE=$(python3 - <<PY
single = "$LONG_SINGLE_TOKS".split(",") if "$LONG_SINGLE_TOKS" else []
batched = "$LONG_BATCHED_TOKS".split(",") if "$LONG_BATCHED_TOKS" else []
n = $FIRST_N_TOKENS
a = single[:n]
b = batched[:n]
if len(a) < n or len(b) < n:
    print(f"SHORT len(single)={len(single)} len(batched)={len(batched)} need>={n}")
else:
    diverge = -1
    for i,(x,y) in enumerate(zip(a,b)):
        if x != y:
            diverge = i
            break
    if diverge < 0:
        print("OK")
    else:
        print(f"DIFF at index {diverge}: single={a[diverge]} batched={b[diverge]}")
PY
)

if [ "$DIVERGENCE" = "OK" ]; then
    echo -e "${GREEN}PASS${NC} first ${FIRST_N_TOKENS} tokens byte-identical (single vs batched)"
else
    echo -e "${RED}FAIL${NC} first-${FIRST_N_TOKENS}-tokens divergence: $DIVERGENCE"
    echo "  single  first ${FIRST_N_TOKENS}: $(echo "$LONG_SINGLE_TOKS" | cut -d',' -f1-${FIRST_N_TOKENS})"
    echo "  batched first ${FIRST_N_TOKENS}: $(echo "$LONG_BATCHED_TOKS" | cut -d',' -f1-${FIRST_N_TOKENS})"
    exit 1
fi

echo
echo "== real N=2 concurrency (batch != 1) =="
# Everything above forces the batched kernel at N=1, which is the ONE width
# where `batch == 1` still holds inside the forward — and several decisions key
# on exactly that. `attnProj` passes `batch == 1 and !is_prefill` as its
# decode_shape, so `--decode-attn-quant` (default ON) engages at forced-N=1 and
# does NOT at real N>1; the fused QK-norm+RoPE gates are `batch == 1` too. A
# guard that only ever runs at N=1 therefore pins a shape that never ships.
# This arm runs two genuinely concurrent streams and holds each to the same
# first-N-tokens bar against the serial answer.
sleep 2
CONC_LOG=$(mktemp)
"$BINARY" --model "$MODEL" --serve --port "$PORT" --no-pld --no-mtp --no-drafter --max-concurrent 4 > "$CONC_LOG" 2>&1 &
CONC_PID=$!
up=0
srv_wait_health "$BASE" 60 1 && up=1
if [ "$up" != "1" ]; then
    echo -e "${RED}FAIL${NC} concurrent server did not become healthy in 60s"
    tail -20 "$CONC_LOG"; kill $CONC_PID 2>/dev/null || true; rm -f "$CONC_LOG"; exit 1
fi

# A raw prompt (no chat template, so a thinking model answers in text whose logprobs are reported): the serial
# reference first, alone, with its top-10 logprobs for the near-tie acquittal; then the same prompt twice at once.
RAW_PAYLOAD=$(python3 -c "import json; print(json.dumps({'prompt': 'The river Po rises in the Cottian Alps and flows east across northern Italy, through Turin, past Piacenza and Cremona, and on to the Adriatic. Along its banks', 'max_tokens': $FIRST_N_TOKENS + 10, 'temperature': 0, 'stream': False}))")
RAW_SERIAL=$(mktemp)
python3 -c "import json,sys; d=json.loads(sys.argv[1]); d['logprobs']=10; print(json.dumps(d))" "$RAW_PAYLOAD" |
    curl -s -m 180 -X POST -H "Content-Type: application/json" -d @- "$BASE/v1/completions" > "$RAW_SERIAL"
CONC_A=$(mktemp); CONC_B=$(mktemp)
echo "$RAW_PAYLOAD" | curl -s -m 180 -X POST -H "Content-Type: application/json" -d @- "$BASE/v1/completions" > "$CONC_A" &
CA=$!
echo "$RAW_PAYLOAD" | curl -s -m 180 -X POST -H "Content-Type: application/json" -d @- "$BASE/v1/completions" > "$CONC_B" &
CB=$!
wait $CA; wait $CB

# Engagement: output equality alone cannot tell a batched run from two serial
# ones, and two concurrent requests are not guaranteed to overlap. The log line
# is the only proof the batched path ran at N>1.
if ! grep -qE "\[batched\] (gdn batched decode|batched decode) engaged \(slots=[2-9]" "$CONC_LOG"; then
    echo -e "  ${YELLOW}NOT RUN${NC} the two requests never overlapped into a batch of >= 2"
    grep "\[batched\]" "$CONC_LOG" | head -3 | sed 's/^/    /'
    CONC_SKIPPED=1
fi

# A batch of >= 2 is not bit-identical to serial (B=2 matmul / recurrence tiles accumulate in a different order; a
# hybrid's prefix-cache restore adds its own class): a divergence at a serial near-tie is acquitted, wider is a bug.
TIE_NATS=0.15
# inkling2's batched rows round apart from a solo row upstream of its experts (its verify rows' class): its parity bar.
# A Gemma 4 pack with experts too: two rows take other matmul kernels than one, ahead of its router.
[ "$(python3 -c "import json,sys; c=json.load(open(sys.argv[1]+'/config.json')); t=c.get('text_config') or c; print(int(c.get('model_type')=='inkling2_loop' or (c.get('model_type','').startswith('gemma4') and (t.get('num_experts') or 0) > 0)))" "$MODEL")" = 1 ] && TIE_NATS=0.75

check_conc_against_serial() {
    local label="$1" serial_file="$2" conc_file="$3"
    local verdict
    verdict=$(python3 - "$serial_file" "$conc_file" "$FIRST_N_TOKENS" "$TIE_NATS" <<'PYEOF'
import json, sys
serial = json.load(open(sys.argv[1]))["choices"][0]
conc = json.load(open(sys.argv[2]))["choices"][0]["text"].encode()
n, tie = int(sys.argv[3]), float(sys.argv[4])
lp = serial["logprobs"]
st, offs = serial["text"].encode(), lp["text_offset"]
if not st or not conc:
    print("EMPTY"); raise SystemExit
# The first n generated tokens, read on the serial run's own token boundaries (re-tokenizing merges a token the
# concurrent run took with the next one).
end = offs[n] if len(offs) > n else len(st)
c = next((k for k in range(min(end, len(conc))) if st[k] != conc[k]), None)
if c is None and len(conc) >= end:
    print("OK"); raise SystemExit
c = len(conc) if c is None else c
i = max(k for k in range(len(offs)) if offs[k] <= c)
alts = lp["top_logprobs"][i] or {}
rest = conc[offs[i]:]
# Acquitted only when the concurrent text takes another of serial's candidates there, within the bound of its top.
cands = [t for t in alts if t != lp["tokens"][i] and rest.startswith(t.encode())]
alt = max(cands, key=lambda t: len(t.encode()), default=None)
gap = max(alts.values()) - alts[alt] if alt is not None else 99.0
why = f"took {alt!r}, {gap:.3f} nats under serial's top" if alt is not None else "took none of serial's top 10"
print(f"{'TIE' if gap <= tie else 'DIFF'} at token {i}: serial {lp['tokens'][i]!r}, concurrent {rest[:12].decode(errors='replace')!r} ({why}, bound {tie})")
PYEOF
)
    case "$verdict" in
        OK) return 0 ;;
        TIE*) echo -e "  ${YELLOW}near-tie${NC} acquitted ($label): $verdict"; return 0 ;;
        *) echo -e "${RED}FAIL${NC} $label diverged from serial: $verdict"; return 1 ;;
    esac
}

if [ -z "${CONC_SKIPPED:-}" ]; then
    CONC_FAIL=0
    for f in "$CONC_A" "$CONC_B"; do
        check_conc_against_serial "N=2 concurrent stream" "$RAW_SERIAL" "$f" || { CONC_FAIL=1; break; }
    done
    if [ "$CONC_FAIL" != "0" ]; then
        tail -20 "$CONC_LOG"
        kill $CONC_PID 2>/dev/null || true; rm -f "$CONC_LOG" "$CONC_A" "$CONC_B" "$RAW_SERIAL"; exit 1
    fi
    echo -e "${GREEN}PASS${NC} both concurrent streams match serial for ${FIRST_N_TOKENS} tokens (batch >= 2; near-ties acquitted)"
fi
rm -f "$RAW_SERIAL"

# Observability: the verdict a user reads without the log. /props and
# /v1/models both say the loaded model batches, and a slot that cannot
# (logprobs) names its reason once beside live company.
if ! curl -s "$BASE/props" | grep -q '"batching":{"supported":true'; then
    echo -e "${RED}FAIL${NC} /props does not report batching.supported=true"
    curl -s "$BASE/props" | head -c 600; echo; kill $CONC_PID 2>/dev/null || true; exit 1
fi
if ! curl -s "$BASE/v1/models" | grep -q '"batched_decode":true'; then
    echo -e "${RED}FAIL${NC} /v1/models row lacks batched_decode:true"
    kill $CONC_PID 2>/dev/null || true; exit 1
fi
LP_PAYLOAD=$(python3 -c "import json,sys; d=json.loads(sys.argv[1]); d['logprobs']=True; d['top_logprobs']=1; print(json.dumps(d))" "$LONG_JSON_PAYLOAD")
echo "$LP_PAYLOAD" | curl -s -m 180 -X POST -H "Content-Type: application/json" -d @- "$BASE/v1/chat/completions" > /dev/null &
LA=$!
echo "$LONG_JSON_PAYLOAD" | curl -s -m 180 -X POST -H "Content-Type: application/json" -d @- "$BASE/v1/chat/completions" > /dev/null &
LB=$!
wait $LA; wait $LB
if grep -q "\[batched\] slot serial: logprobs" "$CONC_LOG"; then
    echo -e "${GREEN}PASS${NC} a logprobs slot beside a batched one names its serial reason"
else
    echo -e "  ${YELLOW}NOT RUN${NC} the logprobs request never overlapped a live slot (no serial-reason line)"
fi
kill $CONC_PID 2>/dev/null || true
wait $CONC_PID 2>/dev/null || true
rm -f "$CONC_LOG" "$CONC_A" "$CONC_B"

echo
echo "== batched-kernel x kv-quant crash guard =="
# Regression: forwardBatchedDecode read cache.entries[].key_view/value_view
# RAW. Under --kv-quant those hold the packed quantized words (hd 256 at
# 8-bit -> last dim 64), so the first concurrent decode fed them straight
# into SDPA and the MLX shape error killed the whole server:
#   [scaled_dot_product_attention] ... query shape (1,8,1,256) for keys
#   shape (1,1,22,64)
# Attention must read KVCache.denseView (the kv-quant contract). Forcing the
# batched kernel at N=1 reproduces it deterministically, no race needed.

sleep 2
KVQ_LOG=$(mktemp)
MLX_SERVE_FORCE_BATCHED=1 "$BINARY" --model "$MODEL" --serve --port "$PORT" --no-pld --no-mtp --no-drafter --kv-quant 8 > "$KVQ_LOG" 2>&1 &
KVQ_PID=$!
up=0
for i in $(seq 1 60); do
    if curl -s -f "$BASE/health" > /dev/null 2>&1; then
        up=1
        break
    fi
    sleep 1
done
if [ "$up" != "1" ]; then
    echo -e "${RED}FAIL${NC} kv-quant server did not become healthy in 60s"
    tail -20 "$KVQ_LOG"
    kill $KVQ_PID 2>/dev/null || true
    rm -f "$KVQ_LOG"
    exit 1
fi

KVQ_BODY=$(echo "$JSON_PAYLOAD" | curl -s -m 60 -X POST -H "Content-Type: application/json" -d @- "$BASE/v1/chat/completions" || true)
KVQ_CONTENT=$(echo "$KVQ_BODY" | python3 -c "import sys, json; m=json.load(sys.stdin)['choices'][0]['message']; print((m.get('reasoning_content') or '') + (m.get('content') or ''))" 2>/dev/null || true)

KVQ_OK=1
if [ -z "$KVQ_CONTENT" ]; then
    echo -e "${RED}FAIL${NC} kv-quant batched request returned no completion"
    echo "  body: $KVQ_BODY"
    KVQ_OK=0
elif ! curl -s -f "$BASE/health" > /dev/null 2>&1; then
    echo -e "${RED}FAIL${NC} server died after kv-quant batched request"
    KVQ_OK=0
elif grep -q "MLX error" "$KVQ_LOG"; then
    echo -e "${RED}FAIL${NC} MLX error in server log during kv-quant batched decode"
    KVQ_OK=0
fi

if [ "$KVQ_OK" != "1" ]; then
    tail -20 "$KVQ_LOG"
    kill $KVQ_PID 2>/dev/null || true
    rm -f "$KVQ_LOG"
    exit 1
fi

kill $KVQ_PID 2>/dev/null || true
wait $KVQ_PID 2>/dev/null || true
rm -f "$KVQ_LOG"
echo -e "${GREEN}PASS${NC} batched decode survives --kv-quant 8 (server alive, completion returned)"

run_long_n2_arm() {
    local label="$1"; shift
    echo
    echo "== real N=2 >2048 KV tokens ($label) =="
    sleep 2
    local logf sa sb ca cb pa pb
    logf=$(mktemp); sa=$(mktemp); sb=$(mktemp); ca=$(mktemp); cb=$(mktemp); pa=$(mktemp); pb=$(mktemp)
    "$BINARY" --model "$MODEL" --serve --port "$PORT" --no-pld --no-mtp --no-drafter --max-concurrent 4 "$@" > "$logf" 2>&1 &
    local pid=$!
    local up=0
    srv_wait_health "$BASE" 60 1 && up=1
    if [ "$up" != "1" ]; then
        echo -e "${RED}FAIL${NC} $label server did not become healthy in 60s"
        tail -20 "$logf"; kill $pid 2>/dev/null || true; rm -f "$logf" "$sa" "$sb" "$ca" "$cb" "$pa" "$pb"; exit 1
    fi

    python3 - "$BASE" "$((FIRST_N_TOKENS + 10))" "$pa" "$pb" <<'PYEOF'
import json, pathlib, sys, urllib.request
base, max_toks, out_a, out_b = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
def tok_count(text):
    req = urllib.request.Request(base + "/tokenize", json.dumps({"content": text}).encode(), {"Content-Type": "application/json"})
    return len(json.load(urllib.request.urlopen(req))["tokens"])
def make_prompt(target_tokens, tail):
    chunk = "The river Po rises in the Cottian Alps and flows east across northern Italy through Turin past Piacenza and Cremona toward the Adriatic coast. "
    text = chunk * 70
    while tok_count(text + tail) <= target_tokens:
        text += chunk * 10
    return text + tail
pathlib.Path(out_a).write_text(json.dumps({"prompt": make_prompt(2100, "Along its northern banks"), "max_tokens": max_toks, "temperature": 0, "stream": False}))
pathlib.Path(out_b).write_text(json.dumps({"prompt": make_prompt(2350, "Past its quiet reeds"), "max_tokens": max_toks, "temperature": 0, "stream": False}))
PYEOF

    python3 -c "import json,sys; d=json.load(open(sys.argv[1])); d['logprobs']=10; print(json.dumps(d))" "$pa" |
        curl -s -m 240 -X POST -H "Content-Type: application/json" -d @- "$BASE/v1/completions" > "$sa"
    python3 -c "import json,sys; d=json.load(open(sys.argv[1])); d['logprobs']=10; print(json.dumps(d))" "$pb" |
        curl -s -m 240 -X POST -H "Content-Type: application/json" -d @- "$BASE/v1/completions" > "$sb"

    curl -s -m 240 -X POST -H "Content-Type: application/json" -d @"$pa" "$BASE/v1/completions" > "$ca" &
    local pid_a=$!
    curl -s -m 240 -X POST -H "Content-Type: application/json" -d @"$pb" "$BASE/v1/completions" > "$cb" &
    local pid_b=$!
    wait $pid_a; wait $pid_b

    local arm_skipped=""
    local desc_hw=0
    if sysctl -n machdep.cpu.brand_string 2>/dev/null | grep -qE "M5 (Max|Ultra)"; then
        desc_hw=1
    fi
    if ! grep -qE "\[batched\] (gdn batched decode|batched decode) engaged \(slots=[2-9]" "$logf"; then
        echo -e "  ${YELLOW}NOT RUN${NC} $label requests did not overlap into slots >= 2"
        arm_skipped=1
    fi

    if [ -z "$arm_skipped" ]; then
        if ! check_conc_against_serial "$label slot A (>2k)" "$sa" "$ca" || ! check_conc_against_serial "$label slot B (>2k)" "$sb" "$cb"; then
            tail -20 "$logf"; kill $pid 2>/dev/null || true; rm -f "$logf" "$sa" "$sb" "$ca" "$cb" "$pa" "$pb"; exit 1
        fi
        local has_fused=0 has_desc=0
        grep -qF "[kv-attn] fused engaged" "$logf" && has_fused=1
        grep -qF "[batched] descriptor quantized batched attention engaged" "$logf" && has_desc=1
        if [ "$desc_hw" = "1" ]; then
            if [ "$has_desc" = "1" ]; then
                echo -e "${GREEN}PASS${NC} $label N=2 >2048 KV tokens matched serial (descriptor quantized batched attention)"
            elif [ "$has_fused" = "1" ]; then
                echo -e "${RED}FAIL${NC} $label batched slots >= 2 past 2048 fused KV tokens without descriptor quantized batched attention log"
                grep -E "\[batched\]|\[kv-attn\]" "$logf" | head -10 | sed 's/^/    /'
                tail -20 "$logf"; kill $pid 2>/dev/null || true; rm -f "$logf" "$sa" "$sb" "$ca" "$cb" "$pa" "$pb"; exit 1
            else
                echo -e "  ${YELLOW}NOT RUN${NC} $label model does not engage fused kv-attn (concurrent parity matched serial)"
            fi
        else
            if [ "$has_fused" = "1" ]; then
                echo -e "${GREEN}PASS${NC} $label N=2 >2048 KV tokens matched serial (fused kv-attn)"
            else
                echo -e "  ${YELLOW}NOT RUN${NC} $label model does not engage fused kv-attn (concurrent parity matched serial)"
            fi
        fi
    fi
    kill $pid 2>/dev/null || true
    wait $pid 2>/dev/null || true
    rm -f "$logf" "$sa" "$sb" "$ca" "$cb" "$pa" "$pb"
}

run_long_n2_arm "kv-quant 8 fused" --kv-quant 8 --kv-attn-mode fused

# Pad-waste cap arm (opt-in: MLX_SERVE_PADWASTE_ARM=1): one ~1k-token stream beside one ~64k
# one. A group past 1024 tokens attends PER SLOT (nothing padded), so the pair batches; only
# qwen4's QSA reads still stack, and there the cap must SPLIT the pair. Off by default: it
# needs a long-context checkpoint and a multi-minute 64k prefill.
if [ "${MLX_SERVE_PADWASTE_ARM:-0}" = "1" ]; then
    echo
    echo "== pad-waste cap: a 1k stream must NOT batch with a 64k one =="

    PROMPTS_DIR="${PADWASTE_PROMPTS_DIR:-$HOME/claude-tmp/bench-qwen4-ladder/prompts_judge}"
    PW_LOG=$(mktemp)
    PW_LONG=$(mktemp); PW_SHORT=$(mktemp)
    PW_LONG_BODY=$(mktemp); PW_SHORT_BODY=$(mktemp)
    PW_PID=""
    cleanup_padwaste() {
        if [ -n "$PW_PID" ]; then
            kill $PW_PID 2>/dev/null || true
            wait $PW_PID 2>/dev/null || true
        fi
        rm -f "$PW_LOG" "$PW_LONG" "$PW_SHORT" "$PW_LONG_BODY" "$PW_SHORT_BODY"
        return 0
    }

    # Request bodies: the bench corpus rungs when they are there (already
    # OpenAI chat bodies), else synthetic filler of the same token order.
    python3 - "$PROMPTS_DIR" "$PW_LONG" "$PW_SHORT" <<'PW_PYEOF'
import json, pathlib, sys

d = pathlib.Path(sys.argv[1])


def body(rung, words, max_tokens):
    src = d / ("rung_%s.json" % rung)
    if src.is_file():
        b = json.loads(src.read_text())
    else:
        # ~1.3 tokens per word of prose-shaped filler.
        filler = " ".join("section %d paragraph body text" % i for i in range(words))
        b = {"messages": [{"role": "user", "content": filler}]}
    b["model"] = "mlx-serve"
    b["max_tokens"] = max_tokens
    b["temperature"] = 0.0
    b["stream"] = True
    b.pop("enable_thinking", None)
    b.pop("enable_pld", None)
    return b


pathlib.Path(sys.argv[2]).write_text(json.dumps(body("64k", 50000, 600)))
pathlib.Path(sys.argv[3]).write_text(json.dumps(body("1k", 800, 400)))
PW_PYEOF

    "$BINARY" --model "$MODEL" --serve --port "$PORT" --no-pld --no-mtp --no-drafter --max-concurrent 4 > "$PW_LOG" 2>&1 &
    PW_PID=$!
    up=0
    srv_wait_health "$BASE" 90 1 && up=1
    if [ "$up" != "1" ]; then
        echo -e "${RED}FAIL${NC} pad-waste server did not become healthy in 90s"
        tail -20 "$PW_LOG"; cleanup_padwaste; exit 1
    fi

    # The long stream first, and the short one only once the long one is decoding.
    curl -s -N -m 900 -X POST -H "Content-Type: application/json" -d @"$PW_LONG" \
        "$BASE/v1/chat/completions" > "$PW_LONG_BODY" &
    PW_A=$!
    decoding=0
    for i in $(seq 1 900); do
        if [ -s "$PW_LONG_BODY" ]; then decoding=1; break; fi
        if ! kill -0 $PW_A 2>/dev/null; then break; fi
        sleep 1
    done
    if [ "$decoding" != "1" ]; then
        echo -e "  ${YELLOW}NOT RUN${NC} the 64k stream never reached decode (prefill refused, or too slow)"
        grep -iE "context|memory|refus|error" "$PW_LOG" | head -5 | sed 's/^/    /'
        cleanup_padwaste
        exit 0
    fi

    curl -s -N -m 300 -X POST -H "Content-Type: application/json" -d @"$PW_SHORT" \
        "$BASE/v1/chat/completions" > "$PW_SHORT_BODY" &
    PW_B=$!
    wait $PW_B 2>/dev/null || true
    wait $PW_A 2>/dev/null || true

    PW_FAIL=0
    if grep -q "\[batched\] per-slot attention engaged" "$PW_LOG"; then
        if grep -q "pad-waste cap" "$PW_LOG"; then
            echo -e "${RED}FAIL${NC} the pair attends per slot and was still capped"; PW_FAIL=1
        else
            echo -e "${GREEN}PASS${NC} the 1k+64k pair batched per slot (no pad, no cap)"
        fi
        if [ "$PW_FAIL" != "0" ]; then tail -20 "$PW_LOG"; cleanup_padwaste; exit 1; fi
        cleanup_padwaste
        exit 0
    fi
    # (a) the cap must have fired on the pair, naming the waste it compared.
    if ! grep -qE "\[batched\] pad-waste cap: kept [0-9]+ of [0-9]+ slots \(waste " "$PW_LOG"; then
        echo -e "${RED}FAIL${NC} the 1k+64k pair never hit the pad-waste cap —"
        echo "    on a linear-layer-0 trunk this is the dead-cap defect: every slot"
        echo "    reports cache.step == 0, so the waste ratio is 1.0 and nothing caps."
        grep "\[batched\]" "$PW_LOG" | head -5 | sed 's/^/    /'
        PW_FAIL=1
    else
        echo "  $(grep -m1 'pad-waste cap' "$PW_LOG" | sed 's/^ *//')"
    fi
    # (b) and the pair must NOT have been dispatched as one batch of 2: the
    # long slot falls out of the group and decodes serially.
    if grep -qE "engaged \(slots=2\)" "$PW_LOG"; then
        echo -e "${RED}FAIL${NC} the 1k+64k pair batched anyway (engaged (slots=2)) —"
        echo "    the long slot must fall out of the group and decode serially."
        grep -E "engaged \(slots=" "$PW_LOG" | head -5 | sed 's/^/    /'
        PW_FAIL=1
    fi
    if [ "$PW_FAIL" != "0" ]; then
        tail -20 "$PW_LOG"; cleanup_padwaste; exit 1
    fi
    echo -e "${GREEN}PASS${NC} pad-waste cap split the 1k+64k pair (no batch of 2; long slot serial)"
    cleanup_padwaste
fi

# --no-batched-decode is single-flight decode: the second request waits for the
# first to finish instead of batching beside it, so a concurrent pair answers
# exactly what each answers alone (the deterministic option).
echo
echo "== no-batched-decode is single-flight decode =="
SF_LOG=$(mktemp)
"$BINARY" --model "$MODEL" --serve --port "$PORT" --no-pld --no-mtp --no-drafter --no-batched-decode > "$SF_LOG" 2>&1 &
SF_PID=$!
up=0
srv_wait_health "$BASE" 60 1 && up=1
if [ "$up" != "1" ]; then
    echo -e "${RED}FAIL${NC} no-batched-decode server did not become healthy in 60s"
    tail -20 "$SF_LOG"; kill $SF_PID 2>/dev/null || true; rm -f "$SF_LOG"; exit 1
fi
SF_A=$(mktemp); SF_B=$(mktemp); SF_SERIAL=$(mktemp)
# A serial reference of the same prompt on THIS server, then the pair at once.
echo "$RAW_PAYLOAD" | curl -s -m 180 -X POST -H "Content-Type: application/json" -d @- "$BASE/v1/completions" > "$SF_SERIAL"
echo "$RAW_PAYLOAD" | curl -s -m 180 -X POST -H "Content-Type: application/json" -d @- "$BASE/v1/completions" > "$SF_A" &
SA=$!
echo "$RAW_PAYLOAD" | curl -s -m 180 -X POST -H "Content-Type: application/json" -d @- "$BASE/v1/completions" > "$SF_B" &
SB=$!
wait $SA; wait $SB
SF_FAIL=0
if grep -qE "\[batched\] (gdn batched decode|batched decode) engaged \(slots=[2-9]" "$SF_LOG"; then
    echo -e "${RED}FAIL${NC} a batched group formed under --no-batched-decode"
    SF_FAIL=1
fi
for f in "$SF_A" "$SF_B"; do
    verdict=$(python3 - "$SF_SERIAL" "$f" <<'PYEOF'
import json, sys
serial = json.load(open(sys.argv[1]))["choices"][0]["text"]
conc = json.load(open(sys.argv[2]))["choices"][0]["text"]
if serial == conc:
    print("OK")
else:
    for i in range(min(len(serial), len(conc))):
        if serial[i] != conc[i]:
            print(f"DIFF at char {i}: serial={serial[i:i+20]!r} concurrent={conc[i:i+20]!r}")
            break
    else:
        print(f"LENGTH DIFF: serial {len(serial)} chars, concurrent {len(conc)} chars")
PYEOF
)
    case "$verdict" in
        OK) ;;
        *) echo -e "${RED}FAIL${NC} no-batched-decode stream differs from serial: $verdict"; SF_FAIL=1 ;;
    esac
done
if [ "$SF_FAIL" != "0" ]; then
    tail -20 "$SF_LOG"
    kill $SF_PID 2>/dev/null || true; wait $SF_PID 2>/dev/null || true
    rm -f "$SF_LOG" "$SF_A" "$SF_B" "$SF_SERIAL"; exit 1
fi
echo -e "${GREEN}PASS${NC} both concurrent streams equal serial byte for byte under --no-batched-decode (no batched group)"
kill $SF_PID 2>/dev/null || true
wait $SF_PID 2>/dev/null || true
rm -f "$SF_LOG" "$SF_A" "$SF_B" "$SF_SERIAL"

exit 0
