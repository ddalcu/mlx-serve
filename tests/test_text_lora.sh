#!/usr/bin/env bash
# test_text_lora.sh — `--text-lora` over the API: one mlx-lm adapter served unfused on a text model's projections.
# Per pack (a plain qwen3_5 one, and a Prism one when TEXT_LORA_PRISM names it):
#   - a ZERO-B adapter on every target attaches and changes no byte of greedy output (the delta adds exactly nothing);
#   - a random adapter changes the output, and a second server over it gives the same bytes (fixed at start);
#   - an adapter tensor naming no projection fails the load instead of serving the model bare;
#   - a relative --text-lora path is refused at start;
#   - a routed-expert (MoE) pack, when TEXT_LORA_MOE names one, is refused by name before its weights load.
# Adapters are SYNTHETIC rank-4 mlx-lm pairs (`<module>.lora_a` [in, r], `.lora_b` [r, out]) sized from each pack's
# safetensors header and its config's per-module bits; no model weights are written. Greedy parity against mlx-lm
# itself needs mlx-lm installed and is a separate check, not this script's.
#
#   ./tests/test_text_lora.sh [port]   # TEXT_LORA_PLAIN (default qwen35-4b), TEXT_LORA_PRISM, TEXT_LORA_MOE (each a
#                                        # name in the models dir or an absolute path); missing packs SKIP

set -uo pipefail
source "$(dirname "$0")/lib/server.sh"
PORT="${1:-11471}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${MLX_SERVE_BIN:-$ROOT/zig-out/bin/mlx-serve}"
MODELS="${MLX_SERVE_MODELS:-$HOME/.mlx-serve/models}"
[ -x "$BIN" ] || { echo "FAIL: build first (zig build -Doptimize=ReleaseFast)"; exit 1; }

TMP="$(mktemp -d "${TMPDIR:-/tmp}/mlxserve-textlora.XXXXXX")"
LOG="$TMP/server.log"
SRV=""
trap 'srv_stop "$SRV"; rm -rf "$TMP"' EXIT
rc=0
ok()   { echo "  PASS: $1"; }
bad()  { echo "  FAIL: $1"; rc=1; }
skip() { echo "  SKIP: $1"; }

# emit_adapter <pack dir> <out dir> <zero|random|stray>: an mlx-lm adapter over every q/k/v/o and GDN
# in_proj_qkv / in_proj_z / out_proj the pack stores; `stray` adds one tensor no projection takes.
emit_adapter() {
  python3 - "$1" "$2" "$3" <<'PY'
import glob, json, os, random, struct, sys
pack, out, mode = sys.argv[1:]
os.makedirs(out, exist_ok=True)
cfg = json.load(open(os.path.join(pack, "config.json")))
quant = cfg.get("quantization") or cfg.get("quantization_config") or {}
targets = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
           "linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.out_proj")
shapes = {}
for f in sorted(glob.glob(os.path.join(pack, "*.safetensors"))):
    with open(f, "rb") as h:
        n = struct.unpack("<Q", h.read(8))[0]
        for k, v in json.loads(h.read(n)).items():
            # The trunk only: an MTP head's layers (`*.mtp.layers.*`) take no adapter.
            trunk = k.startswith(("language_model.model.layers.", "model.layers."))
            if trunk and k.endswith(".weight") and k[:-7].split(".layers.", 1)[1].split(".", 1)[1] in targets:
                shapes[k[:-7]] = v["shape"]
r, rng, header, blob = 4, random.Random(5), {}, bytearray()
def put(name, shape, vals):
    global blob
    data = struct.pack(f"<{len(vals)}f", *vals)
    header[name] = {"dtype": "F32", "shape": shape, "data_offsets": [len(blob), len(blob) + len(data)]}
    blob += data
for m, (rows, cols) in sorted(shapes.items()):
    bits = (quant.get(m) or {}).get("bits", quant.get("bits"))
    d_in = cols * 32 // bits if bits else cols
    put(m + ".lora_a", [d_in, r], [rng.gauss(0, 0.02) for _ in range(d_in * r)])
    put(m + ".lora_b", [r, rows], [0.0] * (r * rows) if mode == "zero" else [rng.gauss(0, 0.02) for _ in range(r * rows)])
if mode == "stray":
    put("language_model.model.layers.0.mlp.not_a_projection.lora_a", [8, r], [0.0] * (8 * r))
hj = json.dumps(header).encode()
open(os.path.join(out, "adapters.safetensors"), "wb").write(struct.pack("<Q", len(hj)) + hj + blob)
json.dump({"fine_tune_type": "lora", "num_layers": -1, "lora_parameters": {"rank": r, "scale": 20.0}},
          open(os.path.join(out, "adapter_config.json"), "w"))
print(len(shapes))
PY
}

# boot <model dir> [args...]: a server on that one model; 1 when it never became healthy.
boot() {
  local dir="$1"; shift
  srv_preclean "$PORT"
  "$BIN" --serve --port "$PORT" --model "$dir" --no-mtp --no-pld --no-drafter --prefix-cache-entries 0 "$@" >"$LOG" 2>&1 &
  SRV=$!
  srv_wait_health "http://127.0.0.1:$PORT" 600 0.5 "$SRV"
}

# greedy <model id>: both prompts' greedy completions, concatenated.
greedy() {
  local p out=""
  for p in "The capital of France is" "Write one sentence about the sea."; do
    out+="$(curl -s -m 300 "http://127.0.0.1:$PORT/v1/completions" -H 'Content-Type: application/json' \
      -d "$(python3 -c 'import json,sys;print(json.dumps({"model":sys.argv[1],"prompt":sys.argv[2],"max_tokens":32,"temperature":0}))' "$1" "$p")" \
      | python3 -c 'import json,sys;print(json.load(sys.stdin)["choices"][0]["text"])')|"
  done
  printf '%s' "$out"
}

one_pack() {
  local name="$1" dir="$MODELS/$1"
  case "$1" in /*) dir="$1"; name="$(basename "$1")" ;; esac
  echo "== $name"
  [ -f "$dir/config.json" ] || { skip "$name not in $MODELS"; return; }
  local id; id="$(basename "$dir")"
  local n; n="$(emit_adapter "$dir" "$TMP/zero" zero)" && emit_adapter "$dir" "$TMP/rand" random >/dev/null &&
    emit_adapter "$dir" "$TMP/stray" stray >/dev/null || { bad "$name: could not write the adapters"; return; }

  boot "$dir" || { bad "$name: bare server did not start"; tail -5 "$LOG"; return; }
  local bare; bare="$(greedy "$id")"; srv_stop "$SRV"; SRV=""

  boot "$dir" --text-lora "$TMP/zero" || { bad "$name: zero-B adapter did not load"; tail -5 "$LOG"; return; }
  grep -q '\[text-lora\] attached' "$LOG" && ok "$name: zero-B adapter attaches ($n projections in the file)" || bad "$name: no attach line"
  [ "$(greedy "$id")" = "$bare" ] && ok "$name: zero-B output is byte-identical to bare" || bad "$name: zero-B output differs from bare"
  srv_stop "$SRV"; SRV=""

  boot "$dir" --text-lora "$TMP/rand" || { bad "$name: random adapter did not load"; tail -5 "$LOG"; return; }
  local r1; r1="$(greedy "$id")"; srv_stop "$SRV"; SRV=""
  [ "$r1" != "$bare" ] && ok "$name: a random adapter changes the output" || bad "$name: a random adapter left the output unchanged"
  boot "$dir" --text-lora "$TMP/rand" || { bad "$name: random adapter did not reload"; return; }
  [ "$(greedy "$id")" = "$r1" ] && ok "$name: a second server over it gives the same bytes" || bad "$name: adapted output not repeatable"
  srv_stop "$SRV"; SRV=""

  boot "$dir" --text-lora "$TMP/stray"
  if curl -sf -m 5 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && \
     curl -s -m 300 "http://127.0.0.1:$PORT/v1/completions" -H 'Content-Type: application/json' \
       -d "{\"model\":\"$id\",\"prompt\":\"hi\",\"max_tokens\":2}" | grep -q '"choices"'; then
    bad "$name: an adapter with a stray tensor was served"
  else
    grep -q 'name no projection' "$LOG" && ok "$name: a stray adapter tensor fails the load" || bad "$name: stray tensor refused without its reason"
  fi
  srv_stop "$SRV"; SRV=""
}

one_pack "${TEXT_LORA_PLAIN:-qwen35-4b}"
[ -n "${TEXT_LORA_PRISM:-}" ] && one_pack "$TEXT_LORA_PRISM" || echo "== Prism: SKIP (set TEXT_LORA_PRISM to a prism_hadamard_qwen35 pack in $MODELS)"

echo "== MoE"
if [ -n "${TEXT_LORA_MOE:-}" ]; then
  moe="$TEXT_LORA_MOE"; case "$moe" in /*) ;; *) moe="$MODELS/$moe" ;; esac
  emit_adapter "$MODELS/${TEXT_LORA_PLAIN:-qwen35-4b}" "$TMP/moe" random >/dev/null
  boot "$moe" --text-lora "$TMP/moe"
  if curl -sf -m 5 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
    bad "a MoE pack came up with --text-lora"
  else
    grep -q 'takes no text adapter' "$LOG" && ! grep -qi 'loaded .* weights\|\[load\] trunk' "$LOG" \
      && ok "a MoE pack is refused by name before its weights load" || bad "MoE refused without its reason"
  fi
  srv_stop "$SRV"; SRV=""
else skip "set TEXT_LORA_MOE to a qwen3_5_moe pack"; fi

echo "== CLI"
"$BIN" --serve --port "$PORT" --model "$MODELS/${TEXT_LORA_PLAIN:-qwen35-4b}" --text-lora relative/dir >"$LOG" 2>&1
[ $? -ne 0 ] && grep -q 'expected an absolute path' "$LOG" && ok "a relative --text-lora path is refused at start" || bad "a relative path was not refused"

[ $rc -eq 0 ] && echo "ALL PASS" || echo "FAILURES"
exit $rc
