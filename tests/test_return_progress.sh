#!/usr/bin/env bash
#
# Guard for `return_progress` prefill frames on streaming /v1/chat/completions.
#   Phase A: flag on  -> prompt_progress frames arrive before the first token,
#                        well-formed, absolute-scale, monotonic, time_ms sane.
#   Phase B: flag off -> not one frame, stream identical (the prefill path pays
#                        nothing without the ask).
#   Phase C: non-streaming with the flag -> answered normally, field ignored.
#   Phase D: two flagged streams overlap (cold ~20k + cold ~8k) -> each shows its
#                        own monotonic, bounded series, strictly separated from the
#                        other's range: the counters are per-request under batched prefill.
#
# Usage: ./tests/test_return_progress.sh [model_dir] [port]
#   Starts its own servers. Default model: Gemma 4 E4B 8-bit.
#   Build ReleaseFast first (zig build -Doptimize=ReleaseFast): the suite's bar,
#   Debug is 2-4x slower (tests/CLAUDE.md). Scratch lives under ~/claude-tmp/.
source "$(dirname "$0")/_lib_models.sh"

set -u
source "$(dirname "$0")/lib/server.sh"

MODEL="${1:-$(find_model mlx-community/gemma-4-e4b-it-8bit || echo "$HOME/.mlx-serve/models/mlx-community/gemma-4-e4b-it-8bit")}"
PORT="${2:-11295}"
BASE="http://127.0.0.1:$PORT"
BINARY="${BINARY:-./zig-out/bin/mlx-serve}"
LOG="$HOME/claude-tmp/test_return_progress.log"
TMP="$HOME/claude-tmp/test_return_progress"
PASS=0
FAIL=0

RED='\033[0;31m'
GREEN='\033[0;32m'
NC='\033[0m'

check() {
    local desc="$1" ok="$2"
    if [ "$ok" = "1" ]; then
        PASS=$((PASS + 1)); echo -e "  ${GREEN}PASS${NC} $desc"
    else
        FAIL=$((FAIL + 1)); echo -e "  ${RED}FAIL${NC} $desc"
    fi
}

if [ ! -d "$MODEL" ]; then
    echo "SKIP: model dir not found: $MODEL (pass as first arg)"
    exit 0
fi

mkdir -p "$TMP"

# ~20k tokens of filler: long enough that a cold prefill outlives several
# 1 s polls on any Mac the suite runs on, so phase A sees more than one frame.
python3 -c "
import sys
line = 'The quick brown fox jumps over the lazy dog. Pack my box with five dozen liquor jugs. '
sys.stdout.write(line * 900)
" > "$TMP/prompt.txt"

# make_body <stream:true|false> <extra-json-fragment> > body.json
make_body() {
    local prompt_file="${3:-$TMP/prompt.txt}"
    python3 - "$1" "$2" "$prompt_file" <<'PYEOF'
import json, sys
stream, frag, prompt_path = sys.argv[1] == "true", sys.argv[2], sys.argv[3]
body = {
    "model": "mlx-serve",
    "messages": [{"role": "user", "content": open(prompt_path).read()}],
    "max_tokens": 8,
    "temperature": 0,
    "stream": stream,
}
if frag.strip():
    body.update(json.loads(frag))
print(json.dumps(body))
PYEOF
}

# validate_frames <sse-file>: one "ok<TAB>description" line per assertion.
validate_frames() {
    python3 - "$1" <<'PYEOF'
import json, sys

path = sys.argv[1]
frames = []            # parsed objects carrying prompt_progress
first_frame_idx = None
first_content_idx = None
done_seen = False
parse_ok = True
idx = 0
with open(path, encoding="utf-8", errors="replace") as f:
    for line in f:
        line = line.rstrip("\n")
        if line == "data: [DONE]":
            done_seen = True
            continue
        if not line.startswith("data: "):
            continue
        try:
            obj = json.loads(line[6:])
        except Exception:
            parse_ok = False
            idx += 1
            continue
        if obj.get("prompt_progress") is not None:
            if first_frame_idx is None:
                first_frame_idx = idx
            frames.append(obj)
        if first_content_idx is None:
            choices = obj.get("choices") or []
            delta = choices[0].get("delta") or {} if choices else {}
            if delta.get("content") or delta.get("reasoning_content"):
                first_content_idx = idx
        idx += 1

def out(ok, desc):
    print(("1" if ok else "0") + "\t" + desc)

out(parse_ok, "phase A: every data line parses as JSON")
out(done_seen, "phase A: stream ran to [DONE]")
out(len(frames) >= 1, f"phase A: at least one prompt_progress frame ({len(frames)} seen)")
out(all(f.get("choices") == [] for f in frames), "phase A: progress frames carry an EMPTY choices array")
out(first_frame_idx is not None and first_content_idx is not None and first_frame_idx < first_content_idx,
    "phase A: progress starts before the first content delta")

wellformed = True
for f in frames:
    pp = f["prompt_progress"]
    t, c, p, ms = pp.get("total"), pp.get("cache", 0), pp.get("processed", 0), pp.get("time_ms", 0)
    if not isinstance(t, int) or t <= 0: wellformed = False; break
    if not (isinstance(c, int) and isinstance(p, int) and isinstance(ms, int)): wellformed = False; break
    if not (0 <= c <= t and c <= p <= t): wellformed = False; break
    if ms < 0: wellformed = False; break
out(wellformed, "phase A: counts absolute-scaled (0<=cache<=processed<=total), time_ms >= 0")

if len(frames) >= 2:
    procs = [f["prompt_progress"].get("processed", 0) for f in frames]
    times = [f["prompt_progress"].get("time_ms", 0) for f in frames]
    out(all(b >= a for a, b in zip(procs, procs[1:])), "phase A: processed never goes backwards")
    out(all(b >= a for a, b in zip(times, times[1:])), "phase A: time_ms never goes backwards")
else:
    out(True, "phase A: processed never goes backwards (single frame)")
    out(True, "phase A: time_ms never goes backwards (single frame)")
PYEOF
}

# validate_concurrent <big-sse> <small-sse>: one "ok<TAB>description" line per assertion.
validate_concurrent() {
    python3 - "$1" "$2" <<'PYEOF'
import json, sys

def frames(path):
    out = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            try:
                obj = json.loads(line[6:])
            except Exception:
                continue
            if obj.get("prompt_progress") is not None:
                pp = obj["prompt_progress"]
                out.append((pp.get("total", 0), pp.get("cache", 0), pp.get("processed", 0), obj.get("choices")))
    return out

big = frames(sys.argv[1])
small = frames(sys.argv[2])

def out(ok, desc):
    print(("1" if ok else "0") + "\t" + desc)

out(len(big) >= 1 and len(small) >= 1, f"phase D: both streams rendered frames (big={len(big)} small={len(small)})")
out(all(f[3] == [] for f in big + small), "phase D: every progress frame carries an EMPTY choices array")
bp = [f[2] for f in big]; sp = [f[2] for f in small]
bmax = max(bp) if bp else -1; smax = max(sp) if sp else -1
out(all(b >= a for a, b in zip(bp, bp[1:])), "phase D: big stream processed monotonic")
out(all(b >= a for a, b in zip(sp, sp[1:])), "phase D: small stream processed monotonic")
out(all(t > 0 and 0 <= c <= p <= t for (t, c, p, _) in big + small),
    "phase D: counts bounded (0<=cache<=processed<=total) in both streams")
bt = big[-1][0] if big else 0; st = small[-1][0] if small else 0
out(bt > st, f"phase D: distinct totals per stream (big={bt} small={st})")
out(bmax > st, f"phase D: big runs past the small stream's total (max={bmax} > {st}) - counters are per-request")
out(smax >= 0 and smax <= st, "phase D: small stays within its own total")
PYEOF
}

srv_preclean "$PORT"
sleep 1

"$BINARY" --model "$MODEL" --serve --port "$PORT" --no-pld --ctx-size 32768 --log-level warn > "$LOG" 2>&1 &
SERVER_PID=$!
trap 'srv_stop "$SERVER_PID"' EXIT
srv_wait_health "$BASE" 90 1 "$SERVER_PID" || { echo "FAIL: server never became healthy on port $PORT"; tail -5 "$LOG"; exit 1; }

# ════════════════════════════════════════════════════════════════════════════
# Phase A: the flag on — frames flow during the cold prefill
# ════════════════════════════════════════════════════════════════════════════
echo ""
echo "── Phase A: return_progress on a streaming request ──"

make_body true '{"return_progress": true}' > "$TMP/a.json"
curl -sN -m 300 -H 'Content-Type: application/json' -d @"$TMP/a.json" \
    "$BASE/v1/chat/completions" > "$TMP/a.sse"

check "phase A: stream produced bytes" "$([ -s "$TMP/a.sse" ] && echo 1 || echo 0)"
while IFS=$'\t' read -r ok desc; do
    [ -n "$desc" ] && check "$desc" "$ok"
done < <(validate_frames "$TMP/a.sse")

# ════════════════════════════════════════════════════════════════════════════
# Phase B: the flag off — the same stream, and not one frame
# ════════════════════════════════════════════════════════════════════════════
echo ""
echo "── Phase B: control, no return_progress ──"

make_body true '{}' > "$TMP/b.json"
curl -sN -m 300 -H 'Content-Type: application/json' -d @"$TMP/b.json" \
    "$BASE/v1/chat/completions" > "$TMP/b.sse"

check "phase B: control stream ran to [DONE]" "$(grep -q '^data: \[DONE\]$' "$TMP/b.sse" && echo 1 || echo 0)"
check "phase B: not one prompt_progress frame without the flag" \
    "$(grep -q prompt_progress "$TMP/b.sse" && echo 0 || echo 1)"

# ════════════════════════════════════════════════════════════════════════════
# Phase C: non-streaming ignores the field
# ════════════════════════════════════════════════════════════════════════════
echo ""
echo "── Phase C: non-streaming with the flag ──"

make_body false '{"return_progress": true}' > "$TMP/c.json"
HTTP=$(curl -s -m 300 -o "$TMP/c.json" -w '%{http_code}' \
    -H 'Content-Type: application/json' -d @"$TMP/c.json" "$BASE/v1/chat/completions")
check "phase C: non-streaming with the flag answers 200" "$([ "$HTTP" = "200" ] && echo 1 || echo 0)"
check "phase C: response carries choices" \
    "$(python3 -c "import json; d = json.load(open('$TMP/c.json')); print(1 if d.get('choices') else 0)" 2>/dev/null || echo 0)"
check "phase C: no prompt_progress in a non-stream body" \
    "$(grep -q prompt_progress "$TMP/c.json" && echo 0 || echo 1)"

# ════════════════════════════════════════════════════════════════════════════
# Phase D: two flagged streams overlap mid-prefill — each must show its OWN
#          counters. Both prompts are FRESH random fillers every run: a warm
#          prefix prefills in one step, beats the first render wake, and the
#          case would prove nothing. The big (~20k) goes first; the small (~8k)
#          starts one second later and is admitted WHILE the big prefills —
#          the batched/boundary path.
#          Rendered frames stop near the first content token, so "ending at its
#          own total" is pinned as "never exceeds its own total AND strictly
#          separated from the other stream's range".
# ════════════════════════════════════════════════════════════════════════════
echo ""
echo "── Phase D: concurrent flagged streams (cold ~20k + cold ~8k) ──"

gen_filler() { # <outfile> <words>
    python3 - "$2" > "$1" <<'PYEOF'
import random, sys
random.seed()
words = ['quartz','velvet','harbor','cinder','meadow','thistle','copper','willow',
         'granite','feather','orchid','basalt','saddle','drift','ember','summit']
out = []
while len(out) < int(sys.argv[1]):
    w = random.choice(words)
    if not out or out[-1] != w:
        out.append(w)
print(' '.join(out))
PYEOF
}

gen_filler "$TMP/prompt_d_big.txt" 17000
gen_filler "$TMP/prompt_small.txt" 6000

make_body true '{"return_progress": true}' "$TMP/prompt_d_big.txt" > "$TMP/d_big.json"
make_body true '{"return_progress": true}' "$TMP/prompt_small.txt" > "$TMP/d_small.json"

curl -sN -m 300 -H 'Content-Type: application/json' -d @"$TMP/d_big.json" \
    "$BASE/v1/chat/completions" > "$TMP/d_big.sse" &
BIG_CURL=$!
sleep 1
curl -sN -m 300 -H 'Content-Type: application/json' -d @"$TMP/d_small.json" \
    "$BASE/v1/chat/completions" > "$TMP/d_small.sse" &
SMALL_CURL=$!
wait "$BIG_CURL"; wait "$SMALL_CURL"

check "phase D: both streams ran to [DONE]" \
    "$(grep -q '^data: \[DONE\]$' "$TMP/d_big.sse" && grep -q '^data: \[DONE\]$' "$TMP/d_small.sse" && echo 1 || echo 0)"

while IFS=$'\t' read -r ok desc; do
    [ -n "$desc" ] && check "$desc" "$ok"
done < <(validate_concurrent "$TMP/d_big.sse" "$TMP/d_small.sse")

srv_stop "$SERVER_PID"
srv_preclean "$PORT"

echo ""
echo -e "PASS=$PASS FAIL=$FAIL"
[ "$FAIL" = "0" ]
