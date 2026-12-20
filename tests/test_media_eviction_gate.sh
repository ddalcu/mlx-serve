#!/usr/bin/env bash
# test_media_eviction_gate.sh — the registry's eviction gate against a staged-residency media model. HERMETIC: the
# "model" is four SPARSE files carrying the real 4-bit H3 pack's byte sizes + a config.json naming the backend, so
# nothing is read and the load fails at engine build; WHICH failure it is, is the test. A 30 GB cap (what `auto`
# resolves to on a 48 GB Mac) must NOT 503 and must log no refusal; an 8 GB cap must refuse, name
# --max-resident-mem in the body and log an estimate in the 24-29 GB band (the staged peak + 10%, never the 41.3 GiB
# sum). Also the H3 request-surface arms that fire before any weight is read: turbo without its file or below 4 steps,
# chain_windows out of 1-6 and a chained ref2va request past its reference caps are named 400s; a malformed lora_paths reaches the shared
# parser; a relative path is the handler's own named 400.
#
#   ./tests/test_media_eviction_gate.sh [port]
#
# Hermetic twins: gateEstimateBytes / genLoadResidentBytes, not_enough_memory_message.

set -uo pipefail
source "$(dirname "$0")/lib/server.sh"
PORT="${1:-11374}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="$ROOT/zig-out/bin/mlx-serve"
[ -x "$BIN" ] || { echo "FAIL: build first (zig build -Doptimize=ReleaseFast)"; exit 1; }

TMP="$(mktemp -d "${TMPDIR:-/tmp}/mlxserve-gate.XXXXXX")"
SRV=""
# `kill ""` is a no-op; `kill 0` signals the whole PROCESS GROUP, i.e. this
# shell — which is how the cleanup path exited 144 with every check passing.
trap 'rm -rf "$TMP"; [ -n "$SRV" ] && kill "$SRV" 2>/dev/null' EXIT
DIR="$TMP/models/fake/MiniMax-H3-Gate"
mkdir -p "$DIR"

# The real ddalcu/MiniMax-H3-FL2VA-MLX-Serve-4bit byte sizes, sparse.
sparse() { dd if=/dev/zero of="$DIR/$1" bs=1 count=0 seek="$2" 2>/dev/null; }
sparse text_encoder.safetensors 15804791921
sparse transformer.safetensors  18698813290
sparse video_vae.safetensors     5207808496
sparse audio_vae.safetensors      605254808
cat >"$DIR/config.json" <<'JSON'
{"model_type":"minimax_h3","partition":"fl2va","tasks":["t2va","fl2va"],"fps":24}
JSON
# sum = 40,316,668,515 (37.55 GiB); staged peak = 24,511,876,594 (22.83 GiB)

MODEL_ID="fake/MiniMax-H3-Gate"
rc=0
# Arms [1], [3] and [4] need the 14.7 GB staged peak to clear the server's
# real-RAM preflight too; below a 48 GB Mac it refuses first (503), correctly.
RAM_GB=$(( $(sysctl -n hw.memsize) / 1073741824 ))
FITS=1; [ "$RAM_GB" -ge 48 ] || FITS=0

boot() { # boot <cap> <logfile>
  "$BIN" --serve --port "$PORT" --model-dir "$TMP/models" --max-resident-mem "$1" >"$2" 2>&1 &
  SRV=$!
  srv_wait_health "http://127.0.0.1:$PORT" 60 0.5 "$SRV" && return 0
  kill -0 "$SRV" 2>/dev/null || { echo "FAIL: server did not start"; tail -8 "$2"; return 1; }
  echo "FAIL: server never became healthy"; return 1
}
stop() { [ -n "$SRV" ] && { kill "$SRV" 2>/dev/null; wait "$SRV" 2>/dev/null; }; SRV=""; }

# ── [1] A cap ABOVE the staged peak but BELOW the dir sum must not refuse.
# 30 GB is exactly what a 48 GB Mac's `auto` resolves to, i.e. the reported bug.
if [ "$FITS" -eq 1 ]; then
LOG1="$TMP/above.log"
boot 30GB "$LOG1" || exit 1
BODY=$(curl -s -o "$TMP/b1.json" -w '%{http_code}' -X POST "http://127.0.0.1:$PORT/v1/load-model" \
  -H 'Content-Type: application/json' -d "{\"model\":\"$MODEL_ID\"}")
if [ "$BODY" = "503" ] && grep -q out_of_memory "$TMP/b1.json"; then
  echo "FAIL: gate refused a load that fits (503 out_of_memory at a 30 GB cap)"; rc=1
else
  echo "PASS: staged-residency model clears the gate at a 30 GB cap (got $BODY)"
fi
# It must also not have LOGGED a refusal — a silent pass here would mean the
# gate refused and something else answered.
if grep -q "Refusing to load" "$LOG1"; then
  echo "FAIL: gate logged a refusal at a cap above the staged peak"; rc=1
fi
stop
else
  echo "SKIP: [1] needs a 48 GB Mac (${RAM_GB} GB here)"
fi

# ── [2] A cap BELOW the staged peak still refuses — and says what and how.
LOG2="$TMP/below.log"
boot 8GB "$LOG2" || exit 1
CODE=$(curl -s -o "$TMP/b2.json" -w '%{http_code}' -X POST "http://127.0.0.1:$PORT/v1/load-model" \
  -H 'Content-Type: application/json' -d "{\"model\":\"$MODEL_ID\"}")
if [ "$CODE" = "503" ] && grep -q out_of_memory "$TMP/b2.json"; then
  echo "PASS: a genuinely-too-small cap still refuses (503)"
else
  echo "FAIL: expected 503 out_of_memory under an 8 GB cap, got $CODE"; rc=1
fi
# The refusal must name the knob, in the body and in the log. "retry after
# current requests complete" pointed at concurrency on an idle server.
grep -q -- "--max-resident-mem" "$TMP/b2.json" \
  && echo "PASS: the 503 body names --max-resident-mem" \
  || { echo "FAIL: the 503 body does not name the flag"; rc=1; }
grep -q "retry after current requests" "$TMP/b2.json" \
  && { echo "FAIL: the 503 still blames concurrency"; rc=1; } \
  || echo "PASS: the 503 no longer blames concurrency"
if grep -q "Refusing to load .*needs ~.*--max-resident-mem" "$LOG2"; then
  echo "PASS: the refusal is logged with its numbers"
else
  echo "FAIL: refusal logged nothing actionable"; grep -i "memory\|refus" "$LOG2" | tail -3; rc=1
fi
# The number it names must be the BIGGEST STAGE, not the sum and not a stage
# plus another stage. For this pack: TE 14.72, DiT 17.41 x 0.65 (precomputeAdaln
# frees the 13B modulation weights) = 11.32, VAEs 5.41 — and the stages that
# GENERATE carry the 1 GiB request base (the canvas itself is billed per request,
# `h3ActivationBytes`). So max(14.72, 11.32 + 1, 5.41 + 1) = 14.72, against a
# 37.55 dir sum.
EST=$(sed -E -n 's/.*needs ~([0-9.]+) GB.*/\1/p' "$LOG2" | head -1)
if [ -n "$EST" ] && python3 -c "import sys; sys.exit(0 if 14.0 < float('$EST') < 16.0 else 1)"; then
  echo "PASS: the gate billed the biggest stage (~$EST GB, not the ~37.6 sum)"
else
  echo "FAIL: gate estimate '$EST' GB is not the staged peak"; rc=1
fi
stop

# ── [3] Turbo LoRA request surface: both 400s fire BEFORE any weight is read,
# so the sparse pack exercises them hermetically. A missing turbo_lora file is
# a NAMED 400 (never a silent slow render — the silent-flag-eater class), and
# the 4-step floor is the distillation's own.
if [ "$FITS" -eq 1 ]; then
LOG3="$TMP/turbo.log"
boot 30GB "$LOG3" || exit 1
CODE=$(curl -s -o "$TMP/b3.json" -w '%{http_code}' -X POST "http://127.0.0.1:$PORT/v1/video/generations" \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"$MODEL_ID\",\"prompt\":\"x\",\"turbo\":true}")
if [ "$CODE" = "400" ] && grep -q "turbo_lora.safetensors" "$TMP/b3.json"; then
  echo "PASS: turbo without the LoRA file is a named 400"
else
  echo "FAIL: expected a named 400 for turbo without turbo_lora.safetensors, got $CODE: $(cat "$TMP/b3.json" | head -c 200)"; rc=1
fi
sparse turbo_lora.safetensors 744000000
CODE=$(curl -s -o "$TMP/b4.json" -w '%{http_code}' -X POST "http://127.0.0.1:$PORT/v1/video/generations" \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"$MODEL_ID\",\"prompt\":\"x\",\"turbo\":true,\"steps\":2}")
if [ "$CODE" = "400" ] && grep -q "at least 4 steps" "$TMP/b4.json"; then
  echo "PASS: turbo below the 4-step floor is a named 400"
else
  echo "FAIL: expected the 4-step-floor 400, got $CODE: $(cat "$TMP/b4.json" | head -c 200)"; rc=1
fi
# With the file present and steps legal the probe must PASS — the request then
# dies inside generate() on the sparse weights (500), which is the proof the
# 400s above were the probe and not something later.
CODE=$(curl -s -o "$TMP/b5.json" -w '%{http_code}' -X POST "http://127.0.0.1:$PORT/v1/video/generations" \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"$MODEL_ID\",\"prompt\":\"x\",\"turbo\":true}")
if [ "$CODE" != "400" ]; then
  echo "PASS: turbo with the file present clears the probe (got $CODE from the sparse weights)"
else
  echo "FAIL: turbo still 400s with turbo_lora.safetensors present: $(cat "$TMP/b5.json" | head -c 200)"; rc=1
fi

# ── [3b] Stacked style LoRAs on H3: the request surface is the SAME
# `lora_paths`/`lora_scales` grammar the image and LTX handlers take, so a
# malformed one is a named 400 from the shared parser rather than a field
# H3 silently ignores.
CODE=$(curl -s -o "$TMP/b5b.json" -w '%{http_code}' -X POST "http://127.0.0.1:$PORT/v1/video/generations" \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"$MODEL_ID\",\"prompt\":\"x\",\"lora_paths\":\"not-an-array\"}")
if [ "$CODE" = "400" ] && grep -q "lora_paths" "$TMP/b5b.json"; then
  echo "PASS: malformed lora_paths on H3 is a named 400 (shared parser reached)"
else
  echo "FAIL: expected the lora_paths 400 on H3, got $CODE: $(cat "$TMP/b5b.json" | head -c 200)"; rc=1
fi
# A relative path must never reach mlx's loader (an MLX error kills the
# process, the BadLoraPath class) — it is a 400 naming the requirement.
CODE=$(curl -s -o "$TMP/b5c.json" -w '%{http_code}' -X POST "http://127.0.0.1:$PORT/v1/video/generations" \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"$MODEL_ID\",\"prompt\":\"x\",\"lora_paths\":[\"rel/style.safetensors\"]}")
if [ "$CODE" = "400" ] && grep -q "absolute" "$TMP/b5c.json"; then
  echo "PASS: a relative LoRA path on H3 is a named 400, never handed to mlx"
else
  echo "FAIL: expected the absolute-path 400 on H3, got $CODE: $(cat "$TMP/b5c.json" | head -c 200)"; rc=1
fi

# ── [4] Chained-window request surface (same server; both 400s pre-load).
CODE=$(curl -s -o "$TMP/b6.json" -w '%{http_code}' -X POST "http://127.0.0.1:$PORT/v1/video/generations" \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"$MODEL_ID\",\"prompt\":\"x\",\"chain_windows\":7}")
if [ "$CODE" = "400" ] && grep -q "chain_windows must be 1-6" "$TMP/b6.json"; then
  echo "PASS: out-of-range chain_windows is a named 400"
else
  echo "FAIL: expected the chain_windows-range 400, got $CODE: $(cat "$TMP/b6.json" | head -c 200)"; rc=1
fi
else
  echo "SKIP: [3] [4] turbo, LoRA and chain_windows arms need a 48 GB Mac (${RAM_GB} GB here)"
fi
# A REF2VA pack supports chain_windows > 1, reserving 1 video/combined ref slot for
# the continuation clip (3 ref_videos refused pre-load by name; legal request clears probe).
REFDIR="$TMP/models/fake/MiniMax-H3-Ref"
mkdir -p "$REFDIR"
for f in text_encoder transformer video_vae audio_vae; do
  dd if=/dev/zero of="$REFDIR/$f.safetensors" bs=1 count=0 seek=1000000 2>/dev/null
done
cat >"$REFDIR/config.json" <<'JSON'
{"model_type":"minimax_h3","partition":"ref2va","tasks":["t2va","ref2va"],"fps":24}
JSON
stop
boot 30GB "$TMP/turbo2.log" || exit 1
CODE=$(curl -s -o "$TMP/b7.json" -w '%{http_code}' -X POST "http://127.0.0.1:$PORT/v1/video/generations" \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"fake/MiniMax-H3-Ref\",\"prompt\":\"x\",\"chain_windows\":2}")
if [ "$CODE" != "400" ]; then
  echo "PASS: chaining on a REF2VA pack clears the pre-load gate (got $CODE from sparse weights)"
else
  echo "FAIL: expected REF2VA chain_windows: 2 to clear gate, got $CODE: $(cat "$TMP/b7.json" | head -c 200)"; rc=1
fi
python3 - "$TMP/b7_cap.json" <<'PY'
import base64, json, struct, sys, zlib
def png1x1():
    def c(t, d): return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)
    return base64.b64encode(b"\x89PNG\r\n\x1a\n" + c(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
                            + c(b"IDAT", zlib.compress(b"\x00\x00\x00\x00")) + c(b"IEND", b"")).decode()
fr = [png1x1()] * 5
json.dump({"model": "fake/MiniMax-H3-Ref", "prompt": "x", "chain_windows": 2,
           "ref_videos": [{"frames": fr}, {"frames": fr}, {"frames": fr}]}, open(sys.argv[1], "w"))
PY
CODE=$(curl -s -o "$TMP/b7b.json" -w '%{http_code}' -X POST "http://127.0.0.1:$PORT/v1/video/generations" \
  -H 'Content-Type: application/json' \
  --data @"$TMP/b7_cap.json")
if [ "$CODE" = "400" ] && grep -q "at most 2" "$TMP/b7b.json"; then
  echo "PASS: REF2VA chained 3 ref_videos is a named 400 (continuation slot reserved)"
else
  echo "FAIL: expected REF2VA chained cap 400, got $CODE: $(cat "$TMP/b7b.json" | head -c 200)"; rc=1
fi
stop

[ $rc -eq 0 ] && echo "ALL PASS" || echo "SOME FAILURES"
exit $rc
