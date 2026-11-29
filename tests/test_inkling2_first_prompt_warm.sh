#!/usr/bin/env bash
# test_inkling2_first_prompt_warm.sh <inkling2-pack-with-drafter> — a boot that reads a stored round ladder serves its
# prompt warm before it listens (`warm_requests.warmPrompt`), while its pipeline record is open: the record closes at
# ready, after the warm and before the server listens, and a request after ready leaves its bytes as they were.
# GPU; a real Mac with the pack.
#   BIN (default ./zig-out/bin/mlx-serve, ReleaseFast), PORT (default 8131).
set -uo pipefail
MODEL="${1:?usage: test_inkling2_first_prompt_warm.sh <inkling2 pack with drafter/>}"
BIN="${BIN:-./zig-out/bin/mlx-serve}"; PORT="${PORT:-8131}"
T=$(mktemp -d "${TMPDIR:-/tmp}/ink2-warm.XXXXXX")
export MLX_SERVE_ROUNDS_LADDER=$T/rounds MLX_SERVE_INKLING2_PIPELINES_AT_LOAD=$T/pipes
mkdir -p "$T/rounds" "$T/pipes" "$T/h1" "$T/h2"
fail() { echo "FAIL: $*"; [ -n "${SRV:-}" ] && kill "$SRV" 2>/dev/null; exit 1; }
boot() { # $1 home, $2 log
  HOME=$1 "$BIN" --serve --model "$MODEL" --host 127.0.0.1 --port "$PORT" --ctx-size 8192 --prefix-cache-entries 0 \
    --log-level info > "$2" 2>&1 < /dev/null &
  SRV=$!
  for _ in $(seq 1 600); do curl -s -m 2 "http://127.0.0.1:$PORT/health" | grep -q ok && return 0; kill -0 "$SRV" 2>/dev/null || break; sleep 1; done
  fail "no server ($(tail -3 "$2" | tr '\n' ' '))"
}
stop() { kill "$SRV" 2>/dev/null; wait "$SRV" 2>/dev/null; SRV=; }

# A first boot times the rounds after ready and stores the ladder.
boot "$T/h1" "$T/boot1.log"
for _ in $(seq 1 900); do grep -aqE '\[rounds\] ladder (stored|read)' "$T/boot1.log" && break; sleep 1; done
stop
grep -aq '\[rounds\] ladder stored' "$T/boot1.log" || fail "the first boot stored no ladder"

# A second boot reads the ladder, so nothing times the rounds: it serves its prompt warm with the record open, then
# closes the record, before it listens.
boot "$T/h2" "$T/boot2.log"
grep -aq '\[rounds\] ladder read' "$T/boot2.log" || fail "the second boot did not read the ladder"
w=$(grep -an '\[warm\] the load served one' "$T/boot2.log" | head -1 | cut -d: -f1)
c=$(grep -an 'pipelines at load: record closed at ready' "$T/boot2.log" | head -1 | cut -d: -f1)
l=$(grep -an 'Server listening' "$T/boot2.log" | head -1 | cut -d: -f1)
[ -n "$w" ] && [ -n "$c" ] && [ -n "$l" ] && [ "$w" -lt "$c" ] && [ "$c" -lt "$l" ] || fail "the prompt warm did not run with the record open before the server listened (warm line ${w:-none}, record closed ${c:-none}, listening ${l:-none})"
rec=$(ls "$T"/pipes/inkling2-pipelines-*.txt 2>/dev/null | head -1); [ -n "$rec" ] || fail "no pipeline record"
before=$(shasum -a 256 < "$rec")
prompt=$(/usr/bin/python3 -I -c 'print(" ".join(f"def f{i}(x): return x * {i} + {i % 7}" for i in range(110)))')
body=$(/usr/bin/python3 -I -c 'import json,sys; print(json.dumps({"messages":[{"role":"user","content":sys.argv[1]}],"temperature":0,"max_tokens":8,"stream":False}))' "$prompt")
code=$(curl -s -m 300 -o "$T/resp.json" -w '%{http_code}' "http://127.0.0.1:$PORT/v1/chat/completions" -H 'Content-Type: application/json' -d "$body")
[ "$code" = 200 ] || fail "the first request: HTTP $code"
stop
[ "$(shasum -a 256 < "$rec")" = "$before" ] || fail "a request after ready changed the pipeline record (its last lines: $(tail -2 "$rec" | cut -c1-120 | tr '\n' ' '))"
echo "PASS: the warm ran with the record open, the record closed before the server listened, and the first request left it as it was ($T)"
