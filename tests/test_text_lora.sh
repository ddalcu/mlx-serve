#!/usr/bin/env bash
# test_text_lora.sh — LoRA adapters on a TEXT model over the API: Inkling 2 (PEFT, folded or per-alias),
# qwen3_5 (an mlx-lm adapter served unfused, arms [Q]), bailing_hybrid (Ling 3.0, the same, arms [L]) and
# gemma4 (dense and 26B-A4B shared MLP/PLE, the same, arms [G]).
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

# ── [0d] hermetic: llama.cpp takes no adapter, so a GGUF dir it would serve refuses the launch ──
mkdir "$TMP/gguf"
echo "not a gguf" >"$TMP/gguf/model.gguf"
: >"$TMP/empty.safetensors"
HOME="$TMP" "$BIN" --model "$TMP/gguf" --engine llama --lora "$TMP/empty.safetensors" --prompt hi >"$LOG" 2>&1
if [ $? -eq 1 ] && grep -q "applies no LoRA adapter" "$LOG"; then ok "[0d] --lora on a llama.cpp GGUF refuses the launch"; else bad "[0d] --lora on a llama.cpp GGUF" "$(tail -2 "$LOG")"; fi

# ── [Q] qwen3_5: an mlx-lm adapter through `--lora`, served unfused ──
# Per pack (a plain qwen3_5 one, and a Prism one when TEXT_LORA_PRISM names it): a ZERO-B adapter on every target
# attaches and changes no byte of greedy output; a random one changes it, and a second server over it gives the same
# bytes; a tensor naming no projection fails the load; `--lora-module` is refused by name. A routed-expert pack
# (TEXT_LORA_MOE) is refused by name before its weights load. Adapters are SYNTHETIC rank-4 mlx-lm pairs sized from
# each pack's safetensors header; greedy parity against mlx-lm itself needs mlx-lm and is not this script's.
MODELS="${MLX_SERVE_MODELS:-$HOME/.mlx-serve/models}"
q_stop() { [ -n "$SRV" ] && srv_stop "$SRV"; SRV=""; }
q_emit() { # q_emit <pack dir> <out dir> <zero|random|stray|expert|router|zero-noshared> [qwen|ling|gemma4]
  python3 - "$1" "$2" "$3" "${4:-qwen}" <<'PY'
import glob, json, os, random, struct, sys
pack, out, mode, arch = sys.argv[1:]
os.makedirs(out, exist_ok=True)
cfg = json.load(open(os.path.join(pack, "config.json")))
quant = cfg.get("quantization") or cfg.get("quantization_config") or {}
tc = cfg.get("text_config") or cfg
if arch == "ling":
    # Every projection mlx-lm's LoRA wraps on Ling 3.0: KDA, MLA, the dense first layer's MLP, the shared experts.
    targets = tuple("attention." + t for t in ("q_proj", "k_proj", "v_proj", "g_proj", "f_proj", "b_proj", "o_proj",
                    "q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "kv_b_proj", "dense")) + \
              ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj", "mlp.shared_experts.gate_proj",
               "mlp.shared_experts.up_proj", "mlp.shared_experts.down_proj")
    if mode == "zero-noshared":
        targets = tuple(t for t in targets if "shared_experts" not in t)
elif arch == "gemma4":
    targets = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
               "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj", "per_layer_input_gate", "per_layer_projection")
else:
    targets = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
               "linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.out_proj")
shapes, keys = {}, set()
for f in sorted(glob.glob(os.path.join(pack, "*.safetensors"))):
    with open(f, "rb") as h:
        n = struct.unpack("<Q", h.read(8))[0]
        for k, v in json.loads(h.read(n)).items():
            keys.add(k)
            # The trunk only: an MTP head's layers (`*.mtp.layers.*`) take no adapter.
            trunk = k.startswith(("language_model.model.layers.", "model.layers.", "model.language_model.layers."))
            if trunk and k.endswith(".weight") and k[:-7].split(".layers.", 1)[1].split(".", 1)[1] in targets:
                shapes[k[:-7]] = v["shape"]
r, rng, header, blob = 4, random.Random(5), {}, bytearray()
def put(name, shape, vals):
    global blob
    data = struct.pack(f"<{len(vals)}f", *vals)
    header[name] = {"dtype": "F32", "shape": shape, "data_offsets": [len(blob), len(blob) + len(data)]}
    blob += data
for m, (rows, cols) in sorted(shapes.items()):
    # Quantized only where the pack stores scales: a dense projection's columns are its input width.
    short = "layers." + m.split(".layers.", 1)[1]
    qentry = quant.get(m) or quant.get(short) or {}
    bits = qentry.get("bits", quant.get("bits")) if m + ".scales" in keys else None
    d_in = cols * 32 // bits if bits else cols
    put(m + ".lora_a", [d_in, r], [rng.gauss(0, 0.02) for _ in range(d_in * r)])
    put(m + ".lora_b", [r, rows], [0.0] * (r * rows) if mode.startswith("zero") else [rng.gauss(0, 0.02) for _ in range(r * rows)])
if arch == "gemma4" and mode in ("zero", "random") and shapes:
    # Include unused KV-shared k/v_proj and K=V v_proj pairs (stock mlx-lm adapters carry them even when stripped from the pack).
    pfx = next(iter(shapes)).split(".layers.", 1)[0]
    n_layers = int(tc.get("num_hidden_layers") or 0)
    kv_shared = int(tc.get("num_kv_shared_layers") or 0)
    hidden = int(tc.get("hidden_size") or 8)
    layer_types = tc.get("layer_types") or []
    def kv_out_dim(li):
        is_full = li < len(layer_types) and layer_types[li] == "full_attention"
        n_kv = tc.get("num_global_key_value_heads") if is_full else None
        hd = tc.get("global_head_dim") if is_full else None
        return int(n_kv or tc.get("num_key_value_heads") or 1) * int(hd or tc.get("head_dim") or 8)
    extras = []
    if kv_shared > 0 and n_layers > kv_shared:
        li = n_layers - 1
        kv_dim = kv_out_dim(li)
        for mod in ("self_attn.k_proj", "self_attn.v_proj"):
            extras.append((f"{pfx}.layers.{li}.{mod}", hidden, kv_dim))
    if tc.get("attention_k_eq_v"):
        for li, lt in enumerate(layer_types):
            if lt == "full_attention" and li < n_layers - kv_shared:
                extras.append((f"{pfx}.layers.{li}.self_attn.v_proj", hidden, kv_out_dim(li)))
                break
    for em, ed_in, ed_out in extras:
        if em not in shapes:
            put(em + ".lora_a", [ed_in, r], [rng.gauss(0, 0.02) for _ in range(ed_in * r)])
            put(em + ".lora_b", [r, ed_out], [rng.gauss(0, 0.02) for _ in range(r * ed_out)])
if mode == "expert" and arch == "gemma4":
    put("language_model.model.layers.0.experts.switch_glu.gate_proj.lora_a", [8, r], [0.0] * (8 * r))
    put("language_model.model.layers.0.experts.switch_glu.gate_proj.lora_b", [r, 8], [0.0] * (8 * r))
elif mode == "expert":   # a routed expert: never a target (lora.zig's bailing_hybrid table)
    put("model.layers.1.mlp.switch_mlp.gate_proj.lora_a", [8, r], [0.0] * (8 * r))
    put("model.layers.1.mlp.switch_mlp.gate_proj.lora_b", [r, 8], [0.0] * (8 * r))
if mode == "router" and arch == "gemma4":
    put("language_model.model.layers.0.router.proj.lora_a", [8, r], [0.0] * (8 * r))
    put("language_model.model.layers.0.router.proj.lora_b", [r, 8], [0.0] * (8 * r))
if mode == "stray" and arch == "ling":
    put("model.layers.0.mlp.not_a_projection.lora_a", [8, r], [0.0] * (8 * r))
    put("model.layers.0.mlp.not_a_projection.lora_b", [r, 8], [0.0] * (8 * r))
elif mode == "stray":
    put("language_model.model.layers.0.mlp.not_a_projection.lora_a", [8, r], [0.0] * (8 * r))
    put("language_model.model.layers.0.mlp.not_a_projection.lora_b", [r, 8], [0.0] * (8 * r))
hj = json.dumps(header).encode()
open(os.path.join(out, "adapters.safetensors"), "wb").write(struct.pack("<Q", len(hj)) + hj + blob)
json.dump({"fine_tune_type": "lora", "num_layers": -1, "lora_parameters": {"rank": r, "scale": 20.0}},
          open(os.path.join(out, "adapter_config.json"), "w"))
print(len(shapes))
PY
}
q_boot() { # q_boot <model dir> [args...]: a server on that one model; 1 when it never became healthy
  local dir="$1"; shift
  srv_preclean "$PORT"
  HOME="$TMP" "$BIN" --serve --port "$PORT" --model "$dir" --no-mtp --no-pld --no-drafter --prefix-cache-entries 0 "$@" >"$LOG" 2>&1 &
  SRV=$!
  srv_wait_health "http://127.0.0.1:$PORT" 600 0.5 "$SRV"
}
q_greedy() { # q_greedy <model id>: both prompts' greedy completions, concatenated
  local p out=""
  for p in "The capital of France is" "Write one sentence about the sea."; do
    out+="$(curl -s -m 300 "http://127.0.0.1:$PORT/v1/completions" -H 'Content-Type: application/json' \
      -d "$(python3 -c 'import json,sys;print(json.dumps({"model":sys.argv[1],"prompt":sys.argv[2],"max_tokens":32,"temperature":0}))' "$1" "$p")" \
      | python3 -c 'import json,sys;print(json.load(sys.stdin)["choices"][0]["text"])')|"
  done
  printf '%s' "$out"
}
q_refused() { # q_refused <reason grep>: the server came up and served nothing, and the log names the reason
  local up=0
  curl -sf -m 5 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && \
    curl -s -m 300 "http://127.0.0.1:$PORT/v1/completions" -H 'Content-Type: application/json' \
      -d "{\"model\":\"$Q_ID\",\"prompt\":\"hi\",\"max_tokens\":2}" | grep -q '"choices"' && up=1
  [ $up -eq 0 ] && grep -q "$1" "$LOG"
}
q_pack() {
  local dir="$1" name; name="$(basename "$1")"
  echo "== [Q] $name"
  [ -f "$dir/config.json" ] || { skip "[Q] $name (not at $dir)"; return; }
  Q_ID="$name"
  local n; n="$(q_emit "$dir" "$TMP/qzero" zero)" && q_emit "$dir" "$TMP/qrand" random >/dev/null &&
    q_emit "$dir" "$TMP/qstray" stray >/dev/null || { bad "[Q] $name: could not write the adapters"; return; }
  q_boot "$dir" || { bad "[Q] $name: bare server did not start" "$(tail -3 "$LOG")"; return; }
  local bare; bare="$(q_greedy "$Q_ID")"; q_stop
  q_boot "$dir" --lora "$TMP/qzero" || { bad "[Q] $name: zero-B adapter did not load" "$(tail -3 "$LOG")"; return; }
  grep -q '\[lora\] attached' "$LOG" && ok "[Q] $name: zero-B adapter attaches ($n projections in the file)" || bad "[Q] $name: no attach line"
  [ "$(q_greedy "$Q_ID")" = "$bare" ] && ok "[Q] $name: zero-B output is byte-identical to bare" || bad "[Q] $name: zero-B output differs from bare"
  q_stop
  q_boot "$dir" --lora "$TMP/qrand" || { bad "[Q] $name: random adapter did not load" "$(tail -3 "$LOG")"; return; }
  local r1; r1="$(q_greedy "$Q_ID")"; q_stop
  [ "$r1" != "$bare" ] && ok "[Q] $name: a random adapter changes the output" || bad "[Q] $name: a random adapter left the output unchanged"
  q_boot "$dir" --lora "$TMP/qrand" || { bad "[Q] $name: random adapter did not reload"; return; }
  [ "$(q_greedy "$Q_ID")" = "$r1" ] && ok "[Q] $name: a second server over it gives the same bytes" || bad "[Q] $name: adapted output not repeatable"
  q_stop
  q_boot "$dir" --lora "$TMP/qstray"
  q_refused 'UnknownAdapterModule' && ok "[Q] $name: a tensor naming no projection fails the load by name" || bad "[Q] $name: stray tensor" "$(grep -i lora "$LOG" | tail -2)"
  q_stop
  q_boot "$dir" --lora-module "qa=$TMP/qrand"
  q_refused 'not served on qwen3_5' && ok "[Q] $name: --lora-module is refused by name" || bad "[Q] $name: --lora-module" "$(grep -i lora "$LOG" | tail -2)"
  q_stop
}
Q_PLAIN="${TEXT_LORA_PLAIN:-$MODELS/mlx-community/Qwen3.5-4B-MLX-4bit}"
q_pack "$Q_PLAIN"
[ -n "${TEXT_LORA_PRISM:-}" ] && q_pack "$TEXT_LORA_PRISM" || skip "[Q] Prism (set TEXT_LORA_PRISM to a prism_hadamard_qwen35 pack)"
if [ -n "${TEXT_LORA_MOE:-}" ] && [ -f "$Q_PLAIN/config.json" ]; then
  Q_ID="$(basename "$TEXT_LORA_MOE")"
  q_emit "$Q_PLAIN" "$TMP/qmoe" random >/dev/null
  q_boot "$TEXT_LORA_MOE" --lora "$TMP/qmoe"
  q_refused 'takes no text adapter' && ! grep -qi '\[load\] trunk' "$LOG" \
    && ok "[Q] a routed-expert pack is refused by name before its weights load" || bad "[Q] MoE refusal" "$(tail -3 "$LOG")"
  q_stop
else skip "[Q] MoE (set TEXT_LORA_MOE to a qwen3_5_moe pack)"; fi

# ── [L] bailing_hybrid (Ling 3.0): an mlx-lm adapter through `--lora`, served unfused ──
# [Q]'s bars on a Ling pack. Zero-B is byte-identical only without the shared experts: adapted, they leave the fused
# affine-4 MoE kernel (moe.zig `ungatedA4`), so that arm checks only that it attaches and answers.
l_pack() {
  local dir="$1" name; name="$(basename "$1")"
  echo "== [L] $name"
  [ -f "$dir/config.json" ] || { skip "[L] $name (not at $dir; set TEXT_LORA_LING)"; return; }
  Q_ID="$name"
  local n; n="$(q_emit "$dir" "$TMP/lzero" zero-noshared ling)" && q_emit "$dir" "$TMP/lzall" zero ling >/dev/null &&
    q_emit "$dir" "$TMP/lrand" random ling >/dev/null && q_emit "$dir" "$TMP/lstray" stray ling >/dev/null &&
    q_emit "$dir" "$TMP/lexpert" expert ling >/dev/null || { bad "[L] $name: could not write the adapters"; return; }
  q_boot "$dir" || { bad "[L] $name: bare server did not start" "$(tail -3 "$LOG")"; return; }
  local bare; bare="$(q_greedy "$Q_ID")"; q_stop
  q_boot "$dir" --lora "$TMP/lzero" || { bad "[L] $name: zero-B adapter did not load" "$(tail -3 "$LOG")"; return; }
  grep -q '\[lora\] attached' "$LOG" && ok "[L] $name: zero-B adapter attaches ($n projections in the file, shared experts out)" || bad "[L] $name: no attach line"
  [ "$(q_greedy "$Q_ID")" = "$bare" ] && ok "[L] $name: zero-B output is byte-identical to bare" || bad "[L] $name: zero-B output differs from bare"
  q_stop
  q_boot "$dir" --lora "$TMP/lzall" || { bad "[L] $name: zero-B adapter with the shared experts did not load" "$(tail -3 "$LOG")"; return; }
  [ -n "$(q_greedy "$Q_ID")" ] && ok "[L] $name: zero-B on the shared experts too attaches and answers" || bad "[L] $name: zero-B with shared experts gave no answer"
  q_stop
  q_boot "$dir" --lora "$TMP/lrand" || { bad "[L] $name: random adapter did not load" "$(tail -3 "$LOG")"; return; }
  local r1; r1="$(q_greedy "$Q_ID")"; q_stop
  [ "$r1" != "$bare" ] && ok "[L] $name: a random adapter changes the output" || bad "[L] $name: a random adapter left the output unchanged"
  q_boot "$dir" --lora "$TMP/lrand" || { bad "[L] $name: random adapter did not reload"; return; }
  [ "$(q_greedy "$Q_ID")" = "$r1" ] && ok "[L] $name: a second server over it gives the same bytes" || bad "[L] $name: adapted output not repeatable"
  q_stop
  q_boot "$dir" --lora "$TMP/lstray"
  q_refused 'UnknownAdapterModule' && ok "[L] $name: a tensor naming no projection fails the load by name" || bad "[L] $name: stray tensor" "$(grep -i lora "$LOG" | tail -2)"
  q_stop
  q_boot "$dir" --lora "$TMP/lexpert"
  q_refused 'UnknownAdapterModule' && ok "[L] $name: a routed expert's tensor fails the load by name" || bad "[L] $name: routed expert" "$(grep -i lora "$LOG" | tail -2)"
  q_stop
  q_boot "$dir" --lora-module "la=$TMP/lrand"
  q_refused 'not served on bailing_hybrid' && ok "[L] $name: --lora-module is refused by name" || bad "[L] $name: --lora-module" "$(grep -i lora "$LOG" | tail -2)"
  q_stop
}
l_pack "${TEXT_LORA_LING:-$MODELS/rapid-mlx/Ling-3.0-tiny-MLX-4bit}"

# ── [G] gemma4: an mlx-lm adapter through `--lora`, served unfused ──
g_pack() {
  local dir="$1" name; name="$(basename "$1")"
  echo "== [G] $name"
  [ -f "$dir/config.json" ] || { skip "[G] $name (not at $dir; set TEXT_LORA_GEMMA4)"; return; }
  Q_ID="$name"
  local has_moe has_noop
  has_moe=$(python3 - "$dir/config.json" <<'PY'
import json, sys
cfg = json.load(open(sys.argv[1]))
tc = cfg.get("text_config") or cfg
print(1 if (tc.get("num_experts") or 0) > 0 else 0)
PY
)
  has_noop=$(python3 - "$dir/config.json" <<'PY'
import json, sys
cfg = json.load(open(sys.argv[1]))
tc = cfg.get("text_config") or cfg
print(1 if (tc.get("num_kv_shared_layers") or 0) > 0 or tc.get("attention_k_eq_v") else 0)
PY
)
  local n; n="$(q_emit "$dir" "$TMP/gzero" zero gemma4)" && q_emit "$dir" "$TMP/grand" random gemma4 >/dev/null &&
    q_emit "$dir" "$TMP/gstray" stray gemma4 >/dev/null && q_emit "$dir" "$TMP/gexpert" expert gemma4 >/dev/null &&
    q_emit "$dir" "$TMP/grouter" router gemma4 >/dev/null || { bad "[G] $name: could not write the adapters"; return; }
  q_boot "$dir" || { bad "[G] $name: bare server did not start" "$(tail -3 "$LOG")"; return; }
  Q_ID=$(curl -s "http://127.0.0.1:$PORT/v1/models" | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')
  local bare; bare="$(q_greedy "$Q_ID")"; q_stop
  q_boot "$dir" --lora "$TMP/gzero" || { bad "[G] $name: zero-B adapter did not load" "$(tail -3 "$LOG")"; return; }
  grep -q '\[lora\] attached' "$LOG" && ok "[G] $name: zero-B adapter attaches ($n projections in the file)" || bad "[G] $name: no attach line"
  if [ "$has_noop" = "1" ]; then
    grep -qE '[1-9][0-9]* skipped as no-ops' "$LOG" && ok "[G] $name: unused KV-shared / K=V entries skipped as no-ops" || bad "[G] $name: expected skipped no-ops log" "$(grep -i lora "$LOG" | tail -2)"
  fi
  local gprops; gprops=$(curl -s "http://127.0.0.1:$PORT/props?model=$Q_ID")
  if echo "$gprops" | python3 -c 'import json,sys; l=json.load(sys.stdin)["lora"]; assert len(l)==1 and l[0]["name"]=="adapters.safetensors" and "alias" not in l[0] and l[0]["folded"] is False and abs(l[0]["scale"]-20.0)<1e-3' 2>/dev/null &&
     ! echo "$gprops" | grep -q "$TMP"; then
    ok "[G] $name: /props carries unfolded identity and no path"
  else
    bad "[G] $name: /props lora fragment" "$(echo "$gprops" | head -c 200)"
  fi
  [ "$(q_greedy "$Q_ID")" = "$bare" ] && ok "[G] $name: zero-B output is byte-identical to bare" || bad "[G] $name: zero-B output differs from bare"
  q_stop
  q_boot "$dir" --lora "$TMP/grand" || { bad "[G] $name: random adapter did not load" "$(tail -3 "$LOG")"; return; }
  local r1; r1="$(q_greedy "$Q_ID")"; q_stop
  [ "$r1" != "$bare" ] && ok "[G] $name: a random adapter changes the output" || bad "[G] $name: a random adapter left the output unchanged"
  q_boot "$dir" --lora "$TMP/grand" || { bad "[G] $name: random adapter did not reload"; return; }
  [ "$(q_greedy "$Q_ID")" = "$r1" ] && ok "[G] $name: a second server over it gives the same bytes" || bad "[G] $name: adapted output not repeatable"
  q_stop
  q_boot "$dir" --lora "$TMP/gstray"
  q_refused 'UnknownAdapterModule' && ok "[G] $name: a tensor naming no projection fails the load by name" || bad "[G] $name: stray tensor" "$(grep -i lora "$LOG" | tail -2)"
  q_stop
  if [ "$has_moe" = "1" ]; then
    q_boot "$dir" --lora "$TMP/gexpert"
    q_refused 'UnknownAdapterModule' && ok "[G] $name: a routed expert tensor fails the load by name" || bad "[G] $name: routed expert" "$(grep -i lora "$LOG" | tail -2)"
    q_stop
    q_boot "$dir" --lora "$TMP/grouter"
    q_refused 'UnknownAdapterModule' && ok "[G] $name: a router tensor fails the load by name" || bad "[G] $name: router tensor" "$(grep -i lora "$LOG" | tail -2)"
    q_stop
  fi
  q_boot "$dir" --lora-module "ga=$TMP/grand"
  q_refused 'not served on gemma4' && ok "[G] $name: --lora-module is refused by name" || bad "[G] $name: --lora-module" "$(grep -i lora "$LOG" | tail -2)"
  q_stop
}
g_pack "${TEXT_LORA_GEMMA4:-$MODELS/mlx-community/gemma-4-e4b-it-4bit}"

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
