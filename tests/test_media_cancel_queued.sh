#!/usr/bin/env bash
# A queued media job whose client left must never run: job B waits behind job A, its client hangs up, and when A
# finishes the server logs B as cancelled before it started. Red on trees without the pre-start probe: B runs its
# prompt encode first and is cancelled only at its first step (FLUX), with no "before the job started".
#
# Usage: FLUX_MODEL=<dir> ./tests/test_media_cancel_queued.sh [port]
set -uo pipefail
source "$(dirname "$0")/lib/server.sh"
PORT="${1:-11298}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${MLX_SERVE_BIN:-$ROOT/zig-out/bin/mlx-serve}"
[ -x "$BIN" ] || { echo "FAIL: build first (zig build -Doptimize=ReleaseFast)"; exit 1; }

FLUX="${FLUX_MODEL:-$(ls -d ~/.mlx-serve/models/Runpod/FLUX.2-klein-4B-mflux-4bit 2>/dev/null | head -1)}"
[ -n "$FLUX" ] || { echo "SKIP: no FLUX model (set FLUX_MODEL)"; exit 0; }
FLUX_ID="$(basename "$FLUX")"
STEPS="${STEPS:-24}"

TMP="$(mktemp -d)"
LOG="$TMP/server.log"
BASE="http://127.0.0.1:$PORT"
now() { perl -MTime::HiRes=time -e 'printf "%.2f\n", time'; }
gen() { echo "{\"model\":\"$FLUX_ID\",\"prompt\":\"$1\",\"size\":\"1024x1024\",\"steps\":$STEPS$2}"; }

"$BIN" --serve --model-dir "$(dirname "$FLUX")" --port "$PORT" >"$LOG" 2>&1 &
SRV=$!
A_PID=""
trap 'kill $A_PID 2>/dev/null; srv_stop $SRV; rm -rf "$TMP"' EXIT
srv_wait_health "$BASE" 60 1 "$SRV" || { echo "FAIL: server did not start"; tail -5 "$LOG"; exit 1; }
curl -s -m 300 "$BASE/v1/load-model" -X POST -H 'Content-Type: application/json' -d "{\"model\":\"$FLUX\"}" >/dev/null

# Job A holds the inference thread; wait until its denoise is running.
curl -sN -m 600 -X POST "$BASE/v1/images/generations" -H 'Content-Type: application/json' \
  -d "$(gen 'a lighthouse at dusk' ',"stream":true')" >"$TMP/a.sse" &
A_PID=$!
for _ in $(seq 1 300); do
  [ "$(grep -c '"type":"progress"' "$TMP/a.sse" 2>/dev/null)" -ge 2 ] && break
  kill -0 $A_PID 2>/dev/null || break
  sleep 0.5
done
[ "$(grep -c '"type":"progress"' "$TMP/a.sse")" -ge 2 ] || { echo "FAIL: job A never reached its denoise"; tail -5 "$LOG"; exit 1; }

# Job B queues behind A; its client gives up after 2 s.
curl -s -m 2 -X POST "$BASE/v1/images/generations" -H 'Content-Type: application/json' \
  -d "$(gen 'a red bicycle' '')" -o /dev/null
echo "client B hung up while queued"
wait $A_PID
A_PID=""
T_A=$(now)
grep -q '"type":"error"' "$TMP/a.sse" && { echo "FAIL: job A failed"; tail -5 "$LOG"; exit 1; }

VERDICT=""
for _ in $(seq 1 3000); do
  if grep -qE '\[gen\] [a-z0-9_]+ job cancelled: the client left before the job started' "$LOG"; then VERDICT=cancelled; break; fi
  if grep -qE '\[gen\] [a-z0-9_]+ job cancelled: the client left$' "$LOG"; then VERDICT=late; break; fi
  [ "$(grep -cE '\[gen\] [a-z0-9_]+ -> ' "$LOG")" -ge 2 ] && { VERDICT=completed; break; }
  sleep 0.1
done
T_B=$(now)
SPENT=$(perl -e "printf '%.1f', $T_B - $T_A")
case "$VERDICT" in
  cancelled) echo "PASS: queued job cancelled ${SPENT}s after job A finished" ;;
  late)      echo "FAIL: queued job started for a client that left (cancelled ${SPENT}s after job A, inside the job)"; exit 1 ;;
  completed) echo "FAIL: queued job rendered for a client that left (${SPENT}s of GPU after job A)"; exit 1 ;;
  *)         echo "FAIL: queued job neither cancelled nor completed"; tail -5 "$LOG"; exit 1 ;;
esac
grep -q 'job failed' "$LOG" && { echo "FAIL: cancel misreported as a failure"; exit 1; }

# The inference thread is free: a small follow-up job answers 200.
code=$(curl -s -m 300 -X POST "$BASE/v1/images/generations" -H 'Content-Type: application/json' \
  -d "{\"model\":\"$FLUX_ID\",\"prompt\":\"a green circle\",\"size\":\"512x512\",\"steps\":2}" -o /dev/null -w "%{http_code}")
[ "$code" = "200" ] || { echo "FAIL: follow-up job http $code"; exit 1; }
echo "ALL PASS"
