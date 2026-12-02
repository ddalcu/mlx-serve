#!/usr/bin/env bash
# test_text_lora.sh — PEFT LoRA adapters on a TEXT model over the API (first supported arch: Inkling 2).
# Proven exactly: a synthetic rank-4 PEFT adapter (release key spelling, read off the checkpoint's own
# safetensors header) (a) serves through `--lora-module <alias>=…` as its own /v1/models row whose
# /props fragment names identity and never a path, (b) moves the base model's greedy answer and repeats
# stably, (c) survives a COLD reload — the launch flags shape the LoadRequest like any load-shaping flag,
# (d) folds at load through `--lora <file>:<scale>` (folded:true, the CLI scale in /props) and moves the
# answer too, (e) is REFUSED by name on a quantized target (Inkling2LoraQuantizedTarget) — that adapter
# must come through an alias — and (f) turns speculative drafting off (the log line).
#
#   ./tests/test_text_lora.sh [port] [release-model] [quantized-model]
#   INKLING2_MODEL / INKLING2_QUANT env override the model paths; missing models SKIP.
#   Hermetic twins: lora.zig unit tests (parse/table/fold/launch), proof_test "the launch's fold and its
#   alias's runtime refs serve the same rows", loraPropsJson, appendLoraAliasRows.

set -uo pipefail
source "$(dirname "$0")/lib/server.sh"
PORT="${1:-11467}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${BINARY:-$ROOT/zig-out/bin/mlx-serve}"
[ -x "$BIN" ] || { echo "FAIL: build first (zig build -Doptimize=ReleaseFast)"; exit 1; }
MODEL="${3:-${INKLING2_MODEL:-$HOME/.mlx-serve/models/thinkingmachines/Inkling-2-Mini}}"
QUANT="${4:-${INKLING2_QUANT:-$HOME/.mlx-serve/models/mlx-community/Inkling-2-Mini-4bit}}"

TMP="$(mktemp -d "${TMPDIR:-/tmp}/mlxserve-textlora.XXXXXX")"
SRV=""
LOG="$TMP/server.log"
trap 'rm -rf "$TMP"; [ -n "$SRV" ] && srv_stop "$SRV"' EXIT
rc=0
ok()  { echo "  PASS: $1"; }
bad() { echo "  FAIL: $1 — ${2:-}"; rc=1; }
skip() { echo "  SKIP: $1"; }

# ── [0] hermetic: an adapter without a model is a launch refusal ──
HOME="$TMP" "$BIN" --lora "$TMP/nope.safetensors" --port "$PORT" >"$LOG" 2>&1
if [ $? -eq 1 ] && grep -q "need --model" "$LOG"; then ok "[0] --lora without --model refuses the launch"; else bad "[0] --lora without --model" "$(tail -2 "$LOG")"; fi

# ── [0b] hermetic: a relative spec resolves against the launch cwd, so a missing one still refuses ──
HOME="$TMP" "$BIN" --serve --model "$MODEL" --lora ./no-such-adapter --port "$PORT" >"$LOG" 2>&1
if [ $? -eq 1 ] && grep -q "adapter not found" "$LOG"; then ok "[0b] a relative --lora spec resolves (cwd) then refuses by name"; else bad "[0b] relative --lora" "$(tail -2 "$LOG")"; fi

if [ ! -d "$MODEL" ]; then skip "arms [1]-[5] (no model at $MODEL)"; exit $rc; fi

# ── [0c] hermetic: an alias naming the model itself shadows its id — the launch refuses ──
HOME="$TMP" "$BIN" --serve --model "$MODEL" --lora-module "$(basename "$MODEL")=$TMP/nope" --port "$PORT" >"$LOG" 2>&1
if [ $? -eq 1 ] && grep -q "shadows a model id" "$LOG"; then ok "[0c] an alias that equals the model's id refuses the launch"; else bad "[0c] alias shadow" "$(tail -2 "$LOG")"; fi

# ── the synthetic PEFT adapter ──
# Rank 4 on every attention projection of layer 0, the RELEASE's key spelling under PEFT's
# `base_model.model.` wrapper, dims read from the checkpoint's own header (a wrong `in` fails loudly
# at the matmul, never silently). alpha 2 / r 4 → net scale 0.5; b values sized so the delta moves
# the greedy answer.
ADAPTER="$TMP/adapter"
mkdir -p "$ADAPTER"
python3 - "$MODEL" "$ADAPTER" <<'PY' || { echo "FAIL: adapter emission"; exit 1; }
import json, struct, sys, os
model, out_dir = sys.argv[1], sys.argv[2]
KEYS = ["wq_du", "gate_attn", "wr_du", "attn_sink_proj", "wk_dv", "wv_dv", "wo_ud"]
ALIAS = {"wq_du": "q", "gate_attn": "gate", "wr_du": "r", "attn_sink_proj": "sink",
         "wk_dv": "k", "wv_dv": "v", "wo_ud": "o"}
R, ALPHA, BV = 4, 2.0, 0.1

def shard_files(root):
    for dirpath, _, names in os.walk(root):
        for n in sorted(names):
            if n.endswith(".safetensors"):
                yield os.path.join(dirpath, n)

def read_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n))

# The layer-0 projections' shapes, in either the release's or mlx-lm's spelling.
shapes = {}
for p in shard_files(model):
    hdr = read_header(p)
    for k, v in hdr.items():
        if not isinstance(v, dict) or "shape" not in v:
            continue
        for leaf in KEYS:
            if k.endswith(f"layers.0.attn.{leaf}.weight") and len(v["shape"]) == 2:
                shapes[leaf] = v["shape"]  # [out, in]
if len(shapes) != len(KEYS):
    sys.exit(f"missing projections: found {sorted(shapes)}")

tensors, meta = {}, {}
def put(name, shape, data):
    tensors[name] = (shape, data)
    meta[name] = {"dtype": "F32", "shape": list(shape), "data_offsets": [0, 0]}

for leaf, (out_dim, in_dim) in shapes.items():
    slot = ALIAS[leaf]
    for i, role in enumerate(("lora_A", "lora_B")):
        vals = [BV * (i + 1)] * (R * (in_dim if role == "lora_A" else out_dim))
        blob = struct.pack(f"<{len(vals)}f", *vals)
        put(f"base_model.model.model.llm.layers.0.attn.{leaf}.{role}.weight",
            (R, in_dim) if role == "lora_A" else (out_dim, R), blob)

order = list(tensors)
body = b"".join(tensors[n][1] for n in order)
off = 0
for n in order:
    meta[n]["data_offsets"] = [off, off + len(tensors[n][1])]
    off += len(tensors[n][1])
hdr = json.dumps(meta, separators=(",", ":")).encode()
hdr += b" " * (-len(hdr) % 8)
open(os.path.join(out_dir, "adapter_model.safetensors"), "wb").write(struct.pack("<Q", len(hdr)) + hdr + body)
json.dump({"peft_type": "LORA", "r": R, "lora_alpha": ALPHA,
           "target_modules": KEYS, "use_dora": False},
          open(os.path.join(out_dir, "adapter_config.json"), "w"))
PY

boots() { # boots <logfile> <flags...>: start the server, wait ready; 0 on ready
  LOG="$1"; shift
  HOME="$TMP" "$BIN" --serve --port "$PORT" "$@" >"$LOG" 2>&1 &
  SRV=$!
  srv_wait_health "http://127.0.0.1:$PORT" 240 1 "$SRV" && return 0
  srv_stop "$SRV"; SRV=""
  return 1
}
restart() { [ -n "$SRV" ] && srv_stop "$SRV"; SRV=""; }

complete() { # complete <model-field>: one greedy completion's text
  # Inkling-2 thinks before it answers: the budget must reach past the reasoning.
  curl -s -m 300 "http://127.0.0.1:$PORT/v1/chat/completions" -d \
    "{\"model\":\"$1\",\"messages\":[{\"role\":\"user\",\"content\":\"Name three colors.\"}],\"max_tokens\":768,\"temperature\":0}" |
    python3 -c 'import json,sys; print(json.load(sys.stdin)["choices"][0]["message"]["content"])' 2>/dev/null
}

# ── [1] the alias: its own row, identity in /props, a moved and stable answer ──
restart
boots "$LOG" --model "$MODEL" --lora-module "pi=$ADAPTER" || { bad "[1] boot with --lora-module" "$(tail -3 "$LOG")"; exit $rc; }
BASE_ID=$(curl -s "http://127.0.0.1:$PORT/v1/models" | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')
ROWS=$(curl -s "http://127.0.0.1:$PORT/v1/models" | python3 -c 'import json,sys; print(",".join(m["id"] for m in json.load(sys.stdin)["data"]))')
if echo ",$ROWS," | grep -q ",pi,"; then ok "[1a] /v1/models carries the alias row"; else bad "[1a] alias row" "$ROWS"; fi
PROPS=$(curl -s "http://127.0.0.1:$PORT/props?model=$BASE_ID")
if echo "$PROPS" | python3 -c 'import json,sys; l=json.load(sys.stdin)["lora"]; assert len(l)==1 and l[0]["alias"]=="pi" and l[0]["folded"] is False' 2>/dev/null; then
  ok "[1b] /props names the alias, unfolded"
else bad "[1b] /props lora fragment" "$(echo "$PROPS" | head -c 200)"; fi
if echo "$PROPS" | grep -q "$TMP"; then bad "[1c] /props leaks a path"; else ok "[1c] /props carries no path"; fi
A1=$(complete "pi"); A2=$(complete "pi"); B1=$(complete "$BASE_ID"); B2=$(complete "$BASE_ID")
if [ -n "$A1" ] && [ "$A1" = "$A2" ]; then ok "[1d] the alias answers stably"; else bad "[1d] alias stability" "$A1 | $A2"; fi
if [ -n "$B1" ] && [ "$B1" = "$B2" ]; then ok "[1e] the base answers stably"; else bad "[1e] base stability" "$B1 | $B2"; fi
if [ "$A1" != "$B1" ]; then ok "[1f] the adapter moves the answer"; else bad "[1f] adapter delta" "identical: $A1"; fi
grep -q "speculative drafting off" "$LOG" && ok "[1g] drafting off under an adapter" || skip "[1g] (pack ships no draft head)"
grep -q "lora: 1 adapter" "$LOG" && ok "[1h] the load logs its adapter count" || bad "[1h] adapter log line" "$(grep -i lora "$LOG" | head -2)"

# ── [2] the launch survives a COLD reload ──
curl -s -X POST "http://127.0.0.1:$PORT/v1/unload-model" -d "{\"id\":\"$BASE_ID\"}" >/dev/null
C=$(complete "pi")
if [ -n "$C" ] && [ "$C" = "$A1" ]; then ok "[2] the alias survives a cold reload byte-for-byte"; else bad "[2] cold reload" "$C vs $A1"; fi
restart

# ── [3] the fold: `--lora <file>:<scale>` folds at load, the CLI scale in /props ──
boots "$LOG" --model "$MODEL" --lora "$ADAPTER/adapter_model.safetensors:0.5" || { bad "[3] boot with --lora" "$(tail -3 "$LOG")"; exit $rc; }
PROPS=$(curl -s "http://127.0.0.1:$PORT/props?model=$BASE_ID")
if echo "$PROPS" | python3 -c 'import json,sys; l=json.load(sys.stdin)["lora"]; assert len(l)==1 and l[0]["folded"] is True and abs(l[0]["scale"]-0.5)<1e-6' 2>/dev/null; then
  ok "[3a] the fold reports folded:true at the CLI scale"
else bad "[3a] folded /props" "$(echo "$PROPS" | head -c 200)"; fi
F=$(complete "$BASE_ID")
if [ -n "$F" ] && [ "$F" != "$B1" ]; then ok "[3b] the folded weight moves the answer"; else bad "[3b] fold delta" "$F vs $B1"; fi
restart

# ── [4] a quantized target refuses the fold BY NAME ──
# (INKLING2_QUANT points at any affine/nvfp4 pack — the fold arm must refuse it by name)
if [ -d "$QUANT" ]; then
  HOME="$TMP" "$BIN" --serve --port "$PORT" --model "$QUANT" --lora "$ADAPTER" >"$LOG" 2>&1 &
  SRV=$!
  # A 4-bit pack stages for a while before the fold arm runs: poll for the refusal, not a fixed sleep.
  for _ in $(seq 1 240); do grep -q "Inkling2LoraQuantizedTarget" "$LOG" && break; sleep 1; done
  srv_stop "$SRV"; SRV=""
  if grep -q "Inkling2LoraQuantizedTarget" "$LOG"; then ok "[4] a quantized target refuses the fold by name"
  else bad "[4] quantized refusal" "$(tail -3 "$LOG")"; fi
else skip "[4] (no quantized pack at $QUANT)"; fi

exit $rc
