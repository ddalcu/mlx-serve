#!/bin/bash
# test_prefix_cache_workloads.sh — workload-fair hot-cache eviction: one model, a 4-entry hot cache, a conversation under
# a system prompt and a sweep of six documents. Eviction takes the LRU of the workload key holding the most entries
# (`requestCacheKey`: prompt_cache_key > metadata.user_id > system-prompt hash > anonymous), so the sweep evicts only
# its own documents. [1] turn 2 is warm (cached_tokens > 1000); [2] six docs keyed "batch", turn 3 still warm; [3] every
# sweep eviction names the batch key; [4] six unkeyed, system-less docs, turn 4 still warm; [5] that control sweep
# evicts key-0 entries; [6] on a 2-entry cache that serves one request at a time, conversation A's next turn waits while
# C answers: C's save evicts B, not A (the log tells whether A came long before that save; if not, again with a longer C).
# Only the NEWEST conversation entry is the bar (a turn may evict its own stale entry; a tie between groups falls back to
# plain LRU).
#
#   ./tests/test_prefix_cache_workloads.sh [/path/to/model] [port]
source "$(dirname "$0")/_lib_models.sh"

set -e
source "$(dirname "$0")/lib/server.sh"

MODEL="${1:-$(find_model mlx-community/gemma-4-e4b-it-4bit || echo "$HOME/.mlx-serve/models/mlx-community/gemma-4-e4b-it-4bit")}"
PORT="${2:-11433}"
BASE="http://127.0.0.1:$PORT"
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[0;33m'
NC='\033[0m'

if [ ! -d "$MODEL" ]; then
    echo -e "${YELLOW}SKIP${NC} test_prefix_cache_workloads: $MODEL not found."
    exit 0
fi
BINARY="${MLX_SERVE_BINARY:-./zig-out/bin/mlx-serve}"
if [ ! -x "$BINARY" ]; then
    echo -e "${RED}FAIL${NC} $BINARY not found. Build first with 'zig build -Doptimize=ReleaseFast'."
    exit 1
fi

srv_preclean "$PORT"
sleep 1

LOGFILE=$(mktemp)
echo "  starting server (--prefix-cache-entries 4)..."
"$BINARY" --model "$MODEL" --serve --port "$PORT" --host 127.0.0.1 --prefix-cache-entries 4 --prefix-cache-disk off --log-level info ${MLX_SERVE_TEST_EXTRA_ARGS:-} > "$LOGFILE" 2>&1 &
SERVER_PID=$!
cleanup() {
    kill $SERVER_PID 2>/dev/null || true
    wait $SERVER_PID 2>/dev/null || true
    rm -f "$LOGFILE"
}
trap cleanup EXIT

up=0
srv_wait_health "$BASE" 90 1 && up=1
if [ "$up" != "1" ]; then
    echo -e "${RED}FAIL${NC} server did not become healthy"; tail -30 "$LOGFILE"; exit 1
fi

# ~2k tokens of system prompt so the conversation is a real entry.
SYSTEM=$(python3 -c "print('You are a careful assistant for the Orion project. Rule %d: answer briefly. ' * 220 % tuple(range(220)))")
HISTORY="[]"

# $1 = user text; appends the turn to HISTORY, prints cached_tokens.
conv_turn() {
    local body resp reply
    body=$(python3 -c "
import json,sys
hist=json.loads(sys.argv[1]); hist.append({'role':'user','content':sys.argv[2]})
print(json.dumps({'messages':[{'role':'system','content':sys.argv[3]}]+hist,'max_tokens':12,'temperature':0}))
" "$HISTORY" "$1" "$SYSTEM")
    resp=$(curl -s -X POST "$BASE/v1/chat/completions" -H 'Content-Type: application/json' -d "$body")
    reply=$(echo "$resp" | python3 -c "import json,sys; print(json.load(sys.stdin)['choices'][0]['message']['content'])")
    HISTORY=$(python3 -c "
import json,sys
hist=json.loads(sys.argv[1]); hist.append({'role':'user','content':sys.argv[2]}); hist.append({'role':'assistant','content':sys.argv[3]})
print(json.dumps(hist))" "$HISTORY" "$1" "$reply")
    echo "$resp" | python3 -c "import json,sys; print(json.load(sys.stdin)['usage']['prompt_tokens_details']['cached_tokens'])"
}

# $1 = doc index, $2 = extra JSON fields (e.g. '"prompt_cache_key":"batch",')
sweep_doc() {
    local doc
    doc=$(python3 -c "print(('Document $1 paragraph %d about topic $1. ' * 8) % tuple(range(8)) * 20)")
    python3 -c "
import json,sys
print(json.dumps({'messages':[{'role':'user','content':'Summarize in three words: '+sys.argv[1]}],'max_tokens':8,'temperature':0}))" "$doc" \
      | sed "s/^{/{$2/" \
      | curl -s -X POST "$BASE/v1/chat/completions" -H 'Content-Type: application/json' -d @- > /dev/null
}

# $1 = log line count at the start of the phase.
evicted_keys_since() {
    tail -n +"$(($1 + 1))" "$LOGFILE" | grep -o 'evicted LRU entry ([^;]*; key=[0-9a-f]*' | sed 's/.*key=//' | sort -u
}

FAIL=0
c1=$(conv_turn "Say hello.")
c2=$(conv_turn "What is rule 3?")
if [ "$c2" -gt 1000 ]; then echo -e "${GREEN}PASS${NC} [1] turn 2 warm (cached_tokens=$c2)"; else echo -e "${RED}FAIL${NC} [1] turn 2 cold (cached_tokens=$c2)"; FAIL=1; fi

mark=$(wc -l < "$LOGFILE")
for i in 1 2 3 4 5 6; do sweep_doc "$i" '"prompt_cache_key":"batch",'; done
keys=$(evicted_keys_since "$mark")
c3=$(conv_turn "And rule 7?")
if [ "$c3" -gt 1000 ]; then echo -e "${GREEN}PASS${NC} [2] turn 3 warm after a keyed sweep (cached_tokens=$c3)"; else echo -e "${RED}FAIL${NC} [2] keyed sweep evicted the conversation (cached_tokens=$c3)"; FAIL=1; fi

nkeys=$(echo "$keys" | grep -c . || true)
if [ "$nkeys" = "1" ] && [ "$keys" != "0" ]; then
    echo -e "${GREEN}PASS${NC} [3] every eviction names the batch key ($keys)"
else
    echo -e "${RED}FAIL${NC} [3] expected one non-anonymous evicted key, got: $(echo $keys)"; grep 'evicted LRU' "$LOGFILE"; FAIL=1
fi
BATCH_KEY="$keys"

mark=$(wc -l < "$LOGFILE")
for i in 7 8 9 10 11 12; do sweep_doc "$i" ''; done
anon_evicted=$(evicted_keys_since "$mark" | grep -c -x 0 || true)
c4=$(conv_turn "Rule 11?")
if [ "$c4" -gt 1000 ]; then echo -e "${GREEN}PASS${NC} [4] turn 4 warm after an anonymous sweep (cached_tokens=$c4)"; else echo -e "${RED}FAIL${NC} [4] anonymous sweep evicted the conversation (cached_tokens=$c4)"; FAIL=1; fi

if [ "$anon_evicted" = "1" ]; then
    echo -e "${GREEN}PASS${NC} [5] the anonymous sweep evicts its own documents"
else
    echo -e "${RED}FAIL${NC} [5] no key=0 eviction during the anonymous sweep"; grep 'evicted LRU' "$LOGFILE"; FAIL=1
fi

kill $SERVER_PID 2>/dev/null || true
wait $SERVER_PID 2>/dev/null || true
"$BINARY" --model "$MODEL" --serve --port "$PORT" --host 127.0.0.1 --prefix-cache-entries 2 --no-batched-decode --prefix-cache-disk off --log-level info ${MLX_SERVE_TEST_EXTRA_ARGS:-} > "$LOGFILE" 2>&1 &
SERVER_PID=$!
srv_wait_health "$BASE" 90 1 || { echo -e "${RED}FAIL${NC} [6] server did not become healthy"; tail -30 "$LOGFILE"; exit 1; }
c6=$(python3 - "$BASE" "$LOGFILE" <<'PY'
import json, re, sys, threading, urllib.request
def post(messages, n, **more):
    body = json.dumps({'messages': messages, 'max_tokens': n, 'temperature': 0, 'ignore_eos': True, **more}).encode()
    request = urllib.request.Request(sys.argv[1] + '/v1/chat/completions', body, {'Content-Type': 'application/json'})
    return urllib.request.urlopen(request, timeout=600)
def turn(messages):
    reply = json.load(post(messages, 4))
    messages += [{'role': 'assistant', 'content': reply['choices'][0]['message'].get('content') or ''}, {'role': 'user', 'content': 'And the next one?'}]
    return reply['usage']
def chat(topic):
    return [{'role': 'user', 'content': ' '.join(f'{topic} item {i} costs {i * 7 % 97} coins.' for i in range(40))}]
def log(): return open(sys.argv[2], errors='replace').read()
cached = -1
for n in 400, 3200, 25600:
    a, b, answers, mark = chat(f'apple{n}'), chat(f'birch{n}'), {}, len(log())
    turn(a); turn(a); turn(b)
    waiting = threading.Thread(target=lambda: answers.update(a=turn(a)))
    with post(chat(f'copper{n}'), n, stream=True) as answer:
        for _ in range(8): answer.readline()  # C is answering
        waiting.start(); answer.read()
    waiting.join()
    at = {}  # what the log says of each request, in seconds of the day
    for h, m, sec, who, what in re.findall(r'(\d\d):(\d\d):([\d.]+) INFO +#(\d+) +(prompt|\[hot-cache\] resident)=', log()[mark:]):
        at.setdefault(what, {})[int(who)] = int(h) * 3600 + int(m) * 60 + float(sec)
    last = max(at['prompt']); began, came, saved = at['prompt'][last - 1], at['prompt'][last], at['[hot-cache] resident'].get(last - 1, 0)
    if answers and came - began < saved - came:  # logged is not yet in line, so not just before the save
        cached = answers['a']['prompt_tokens_details']['cached_tokens']; break
print(cached)
PY
)
if [ "$c6" = "-1" ]; then echo -e "${RED}FAIL${NC} [6] nothing tested: A's turn did not wait, or an answer failed"; tail -20 "$LOGFILE"; FAIL=1
elif [ "$c6" -gt 300 ]; then echo -e "${GREEN}PASS${NC} [6] a waiting turn keeps its entry (cached_tokens=$c6)"
else echo -e "${RED}FAIL${NC} [6] C's save evicted the entry A's waiting turn goes on from (cached_tokens=$c6)"; grep 'evicted LRU' "$LOGFILE"; FAIL=1; fi

[ "$FAIL" = "0" ] && echo -e "${GREEN}ALL PASS${NC} test_prefix_cache_workloads" || { tail -40 "$LOGFILE"; exit 1; }
