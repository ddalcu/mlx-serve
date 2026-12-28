#!/bin/bash
# Integration test: /v1/models advertises capabilities, input_modalities, and
# uses the loaded model's full name (directory basename) as the `id`.
#
# Currently /v1/models returns architecture metadata only (vocab/layers/etc)
# and uses the bare architecture family (e.g. "gemma4") as the id. Clients
# have no way to tell which specific quantization/variant is loaded, or
# whether the model supports tools/vision/etc.
#
# Conventions followed:
#   • id        → directory basename (LM Studio / HF style: "gemma-4-e4b-it-8bit")
#   • capabilities[] → Ollama / LM Studio (chat, tool_use, vision, ...)
#   • input_modalities[] → Anthropic (text, image)
#   • meta.architecture → architecture family string (was id before)

set -u

MODEL_DIR=${1:-~/.mlx-serve/models/mlx-community/gemma-4-e4b-it-8bit}
PORT=${2:-8099}
BASE="http://127.0.0.1:$PORT"
PASS=0
FAIL=0
TOTAL=0

if [ ! -d "$MODEL_DIR" ]; then
    echo "SKIP: Model not found at $MODEL_DIR"
    exit 0
fi

if [ ! -x "./zig-out/bin/mlx-serve" ]; then
    echo "FAIL: mlx-serve not built — run 'zig build -Doptimize=ReleaseFast' first"
    exit 1
fi

echo "=== /v1/models capabilities test ==="
echo "Model: $MODEL_DIR"
echo ""

echo "Starting server..."
./zig-out/bin/mlx-serve \
    --model "$MODEL_DIR" --serve --host 127.0.0.1 --port $PORT --log-level info \
    >/tmp/mlx-serve-models-test.log 2>&1 &
SERVER_PID=$!
sleep 2

for i in $(seq 1 30); do
    if curl -sf "$BASE/health" > /dev/null 2>&1; then
        echo "Server ready (PID $SERVER_PID)"
        break
    fi
    if [ $i -eq 30 ]; then
        echo "FAIL: Server did not start within 30s"
        kill $SERVER_PID 2>/dev/null
        exit 1
    fi
    sleep 1
done
echo ""

cleanup() {
    echo ""
    echo "Stopping server (PID $SERVER_PID)..."
    kill $SERVER_PID 2>/dev/null
    wait $SERVER_PID 2>/dev/null
    if [ -n "${PIN_PID:-}" ]; then
        kill $PIN_PID 2>/dev/null
        wait $PIN_PID 2>/dev/null
    fi
    if [ -n "${PIN_HOME:-}" ]; then rm -rf "$PIN_HOME"; fi
}
trap cleanup EXIT

run_test() {
    local name="$1"
    local result="$2"
    local detail="$3"
    TOTAL=$((TOTAL + 1))
    if [ "$result" = "PASS" ]; then
        PASS=$((PASS + 1))
        echo "  PASS: $name"
    else
        FAIL=$((FAIL + 1))
        echo "  FAIL: $name — $detail"
    fi
}

EXPECTED_ID=$(basename "$MODEL_DIR")
RESULT=$(curl -sf "$BASE/v1/models")
echo "raw: $RESULT"
echo ""

# ── Test 1: response shape unchanged (object, data[]) ──
SHAPE=$(echo "$RESULT" | python3 -c '
import sys, json
r = json.loads(sys.stdin.read())
assert r.get("object") == "list", "object=" + repr(r.get("object"))
assert isinstance(r.get("data"), list) and len(r["data"]) >= 1, "data[] missing or empty"
m = r["data"][0]
for k in ("id","object","created","owned_by"):
    assert k in m, "missing " + k
print("ok")
' 2>&1)
run_test "shape unchanged: list/data/id" "$( [ "$SHAPE" = ok ] && echo PASS || echo FAIL )" "$SHAPE"

# ── Test 1b: id is the full model directory basename ──
ID_OK=$(echo "$RESULT" | python3 -c "
import sys, json
r = json.loads(sys.stdin.read())
got = r['data'][0]['id']
expected = '$EXPECTED_ID'
print('ok' if got == expected else 'fail:got=' + repr(got) + ',want=' + repr(expected))
" 2>&1)
run_test "id is full model name (basename)" \
    "$( [ "$ID_OK" = ok ] && echo PASS || echo FAIL )" "$ID_OK"

# ── Test 1c: meta.architecture exposes architecture family ──
ARCH_OK=$(echo "$RESULT" | python3 -c '
import sys, json
r = json.loads(sys.stdin.read())
arch = r["data"][0].get("meta",{}).get("architecture")
assert isinstance(arch, str) and len(arch) > 0, "meta.architecture missing or empty: " + repr(arch)
print("ok:" + arch)
' 2>&1)
run_test "meta.architecture present" \
    "$( [[ "$ARCH_OK" == ok:* ]] && echo PASS || echo FAIL )" "$ARCH_OK"

# ── Test 2: capabilities array present and includes core capabilities ──
CAPS=$(echo "$RESULT" | python3 -c '
import sys, json
r = json.loads(sys.stdin.read())
m = r["data"][0]
caps = m.get("capabilities")
assert isinstance(caps, list), f"capabilities missing or not list: {caps!r}"
# Every chat-able model must advertise at least these:
for required in ("chat","tool_use","streaming"):
    assert required in caps, f"missing capability {required!r} in {caps!r}"
print("ok:" + ",".join(caps))
' 2>&1)
run_test "capabilities[] includes chat/tool_use/streaming" \
    "$( [[ "$CAPS" == ok:* ]] && echo PASS || echo FAIL )" "$CAPS"

# ── Test 3: input_modalities array present and includes text ──
MODS=$(echo "$RESULT" | python3 -c '
import sys, json
r = json.loads(sys.stdin.read())
m = r["data"][0]
mods = m.get("input_modalities")
assert isinstance(mods, list), f"input_modalities missing or not list: {mods!r}"
assert "text" in mods, f"text not in input_modalities {mods!r}"
print("ok:" + ",".join(mods))
' 2>&1)
run_test "input_modalities[] includes text" \
    "$( [[ "$MODS" == ok:* ]] && echo PASS || echo FAIL )" "$MODS"

# ── Test 4: vision model advertises vision + image ──
# Gemma 4 has a vision encoder; if it loaded, both should appear.
VIS=$(echo "$RESULT" | python3 -c '
import sys, json
r = json.loads(sys.stdin.read())
m = r["data"][0]
caps = m.get("capabilities") or []
mods = m.get("input_modalities") or []
mid = m.get("id","")
# This test only asserts when a vision-capable model is loaded.
if "gemma4" not in mid and "gemma-4" not in mid:
    print("skip:not_vision_model")
    sys.exit()
if "vision" not in caps:
    print(f"fail:vision_missing_from_caps:{caps}")
    sys.exit()
if "image" not in mods:
    print(f"fail:image_missing_from_modalities:{mods}")
    sys.exit()
print("ok")
' 2>&1)
case "$VIS" in
    ok) run_test "vision model advertises vision+image" "PASS" "" ;;
    skip:*) echo "  SKIP: vision case (non-vision model)" ;;
    *) run_test "vision model advertises vision+image" "FAIL" "$VIS" ;;
esac

# ── Test 4b: context advertised at the ROW top level, not just meta ──
# openai-models-list discovery clients (oh-my-pi, vLLM-shaped readers) look for
# top-level `max_model_len` / `context_length` on each /v1/models row and fall
# back to their own defaults (omp: 128k) when absent — issue #188. Both must
# mirror meta.context_length.
TOPCTX=$(echo "$RESULT" | python3 -c '
import sys, json
r = json.loads(sys.stdin.read())
for m in r["data"]:
    meta_ctx = (m.get("meta") or {}).get("context_length")
    if meta_ctx is None:
        continue  # rows with no readable config advertise nothing
    mid = m.get("id")
    top = m.get("context_length")
    mml = m.get("max_model_len")
    if top != meta_ctx:
        print("fail:top_level_context_length:%s:%r!=%r" % (mid, top, meta_ctx))
        sys.exit()
    if mml != meta_ctx:
        print("fail:top_level_max_model_len:%s:%r!=%r" % (mid, mml, meta_ctx))
        sys.exit()
print("ok")
' 2>&1)
run_test "top-level context_length/max_model_len mirror meta" \
    "$( [ "$TOPCTX" = ok ] && echo PASS || echo FAIL )" "$TOPCTX"

# ── Test 4c: chat rows carry the agent budget the CLIs declare ──
# The app, the pi extension and `mlx-serve launch` read `agent_budget` instead of
# deriving it (src/host/launch/budget.zig): the context verbatim, output = half,
# reserve = a quarter capped at 20000, `too_small_for` = the agent floors missed.
BUDGET=$(echo "$RESULT" | python3 -c '
import sys, json
r = json.loads(sys.stdin.read())
floors = {"claude": 65536, "opencode": 32768, "default": 16384}
for m in r["data"]:
    if m.get("lan_peer") or m.get("provider"):
        continue
    caps = m.get("capabilities") or []
    b = m.get("agent_budget")
    if "chat" not in caps:
        if b is not None:
            print("fail:budget_on_non_chat_row:%s" % m.get("id")); sys.exit()
        continue
    if not isinstance(b, dict):
        print("fail:no_agent_budget:%s" % m.get("id")); sys.exit()
    ctx = (m.get("meta") or {}).get("context_length") or 32768
    want = {"context": ctx, "output": min(65536, max(1024, ctx // 2)),
            "compaction_reserve": min(20000, max(1024, ctx // 4)),
            "too_small_for": {k: v for k, v in floors.items() if ctx < v}}
    if b != want:
        print("fail:%s:%r!=%r" % (m.get("id"), b, want)); sys.exit()
print("ok")
' 2>&1)
run_test "chat rows carry agent_budget from their advertised context" \
    "$( [ "$BUDGET" = ok ] && echo PASS || echo FAIL )" "$BUDGET"

# ── Test 4d: media rows name their modality, language models none ──
MODALITY=$(echo "$RESULT" | python3 -c '
import sys, json
r = json.loads(sys.stdin.read())
media = {"image", "speech", "music", "sound", "video", "3d", "decisions", "diarization", "motion"}
for m in r["data"]:
    if m.get("lan_peer") or m.get("provider"):
        continue
    caps = set(m.get("capabilities") or [])
    mod = m.get("modality")
    if "chat" in caps or "embeddings" in caps:
        if mod is not None:
            print("fail:modality_on_lm_row:%s:%r" % (m.get("id"), mod)); sys.exit()
    elif mod is not None and mod not in media:
        print("fail:unknown_modality:%s:%r" % (m.get("id"), mod)); sys.exit()
print("ok")
' 2>&1)
run_test "modality only on media rows, in the capability vocabulary" \
    "$( [ "$MODALITY" = ok ] && echo PASS || echo FAIL )" "$MODALITY"

# ── Test 4e: every local row lists the engines that can serve it ──
# The Model Settings engine picker offers exactly these; a ready MLX row lists mlx.
ENGINES=$(echo "$RESULT" | python3 -c '
import sys, json
r = json.loads(sys.stdin.read())
known = {"mlx", "ane", "llama"}
for m in r["data"]:
    if m.get("lan_peer") or m.get("provider"):
        continue
    e = m.get("engines")
    if not isinstance(e, list) or not set(e) <= known or len(set(e)) != len(e):
        print("fail:engines:%s:%r" % (m.get("id"), e)); sys.exit()
    if m.get("state") == "ready" and (m.get("meta") or {}).get("engine") == "mlx" and "mlx" not in e:
        print("fail:ready_mlx_row_without_mlx:%s:%r" % (m.get("id"), e)); sys.exit()
print("ok")
' 2>&1)
run_test "engines list what can serve each row" \
    "$( [ "$ENGINES" = ok ] && echo PASS || echo FAIL )" "$ENGINES"

# ── Test 4f: chat rows carry OpenRouter-style supported_parameters, from their capabilities ──
PARAMS=$(echo "$RESULT" | python3 -c '
import sys, json
r = json.loads(sys.stdin.read())
for m in r["data"]:
    if m.get("lan_peer") or m.get("provider"):
        continue
    caps = m.get("capabilities") or []
    p = m.get("supported_parameters")
    if "chat" not in caps:
        if p is not None:
            print("fail:params_on_non_chat_row:%s" % m.get("id")); sys.exit()
        continue
    want = {"max_tokens", "temperature", "stop"}
    if "tool_use" in caps: want |= {"tools"}
    # An engine without a grammar (llama.cpp, the Neural Engine, Splash) has no tool gate either.
    if "json_schema" in caps: want |= {"tool_choice", "response_format"}
    if "reasoning" in caps: want |= {"reasoning_effort"}
    if not isinstance(p, list) or not want <= set(p):
        print("fail:%s:%r missing %r" % (m.get("id"), p, sorted(want - set(p or [])))); sys.exit()
print("ok")
' 2>&1)
run_test "chat rows list supported_parameters derived from capabilities" \
    "$( [ "$PARAMS" = ok ] && echo PASS || echo FAIL )" "$PARAMS"

# ── Test 4g: reasoning rows carry distinct effort levels and the resolved default ──
EFFORTS=$(echo "$RESULT" | python3 -c '
import sys, json
r = json.loads(sys.stdin.read())
for m in r["data"]:
    if m.get("lan_peer") or m.get("provider"):
        continue
    caps = m.get("capabilities") or []
    efforts = m.get("reasoning_efforts")
    default = m.get("reasoning_default")
    if "reasoning" not in caps:
        if efforts is not None or default is not None:
            print("fail:efforts_on_non_reasoning_row:%s" % m.get("id")); sys.exit()
        continue
    if efforts is None and default is None:
        continue  # a template that never reads reasoning_effort (Gemma 4, Qwen3.5) takes no level
    if not isinstance(efforts, list) or not efforts or len(set(efforts)) != len(efforts):
        print("fail:bad_efforts:%s:%r" % (m.get("id"), efforts)); sys.exit()
    vocab = {"minimal", "low", "medium", "high", "xhigh", "max"}
    if not set(efforts) <= vocab:
        print("fail:unknown_effort_word:%s:%r" % (m.get("id"), efforts)); sys.exit()
    if default is None and not m.get("loaded"):
        continue  # the template vocabulary is known, but its on/off default may depend on the loaded engine
    if not isinstance(default, str) or not default:
        print("fail:bad_default:%s:%r" % (m.get("id"), default)); sys.exit()
    if default != "none" and default not in efforts:
        print("fail:default_not_advertised:%s:%r not in %r" % (m.get("id"), default, efforts)); sys.exit()
print("ok")
' 2>&1)
run_test "reasoning rows list distinct effort levels and the default" \
    "$( [ "$EFFORTS" = ok ] && echo PASS || echo FAIL )" "$EFFORTS"

# ── Test 5: existing meta block still present (no regression) ──
META=$(echo "$RESULT" | python3 -c '
import sys, json
r = json.loads(sys.stdin.read())
m = r["data"][0]
meta = m.get("meta")
assert isinstance(meta, dict), f"meta missing: {meta!r}"
for k in ("vocab_size","hidden_size","num_layers","quantization","context_length"):
    assert k in meta, f"meta.{k} missing"
print("ok")
' 2>&1)
run_test "existing meta block preserved" \
    "$( [ "$META" = ok ] && echo PASS || echo FAIL )" "$META"

# ── Test 6: an unloaded stub advertises its model-settings ctx_size pin ──
# The stub must carry the window a load serves at (manualContext), not the native
# max: launch bakes the advertised context once. Isolated HOME: the user's settings stay untouched.
PIN_HOME=$(cd "$(mktemp -d)" && pwd -P)
PACK="$PIN_HOME/.mlx-serve/models/pinned-stub"
mkdir -p "$PACK"
cat > "$PACK/config.json" <<EOF
{"model_type":"llama","max_position_embeddings":1048576}
EOF
echo '{{ messages }}' > "$PACK/chat_template.jinja"
# A second pack with no pin: it advertises the launch --ctx-size.
cp -R "$PACK" "$PIN_HOME/.mlx-serve/models/flag-stub"
REASONING_PACK="$PIN_HOME/.mlx-serve/models/reasoning-stub"
cp -R "$PACK" "$REASONING_PACK"
cp src/fixtures/qwen38_chat_template.jinja "$REASONING_PACK/chat_template.jinja"
echo '{}' > "$REASONING_PACK/tokenizer_config.json"
echo '{"default_chat_template_kwargs":{"enable_thinking":true}}' > "$REASONING_PACK/generation_config.json"
cp -R "$REASONING_PACK" "$PIN_HOME/.mlx-serve/models/reasoning-global-stub"
INKLING_PACK="$PIN_HOME/.mlx-serve/models/inkling-stub"
cp -R "$REASONING_PACK" "$INKLING_PACK"
cp src/fixtures/inkling2_chat_template.jinja "$INKLING_PACK/chat_template.jinja"
echo '{"reasoning_effort":{"value":"medium"}}' > "$PIN_HOME/.mlx-serve/generation-settings.json"
cat > "$PIN_HOME/.mlx-serve/model-settings.json" <<EOF
{"$PACK": {"ctx_size": 262144}, "$REASONING_PACK": {"generation_defaults":{"reasoning_effort":{"value":"high"}}}, "$INKLING_PACK": {"generation_defaults":{"reasoning_effort":{"value":"xhigh"}}}}
EOF
PIN_PORT=$((PORT + 1))
HOME="$PIN_HOME" ./zig-out/bin/mlx-serve --serve --host 127.0.0.1 --port $PIN_PORT --ctx-size 131072 --log-level info \
    >/tmp/mlx-serve-models-test-pin.log 2>&1 &
PIN_PID=$!
PIN_OK="fail:pin-server-did-not-start"
for i in $(seq 1 30); do
    if curl -sf "http://127.0.0.1:$PIN_PORT/health" > /dev/null 2>&1; then
        PIN_OK=$(curl -sf "http://127.0.0.1:$PIN_PORT/v1/models" | python3 -c '
import sys, json
rows = json.loads(sys.stdin.read())["data"]
m = next((r for r in rows if r["id"].endswith("pinned-stub")), None)
if m is None:
    print("fail:no_stub_row:" + repr([r["id"] for r in rows]))
    sys.exit()
meta = m.get("meta") or {}
checks = {
    "context_length": (m.get("context_length"), 262144),
    "max_model_len": (m.get("max_model_len"), 262144),
    "meta.context_length": (meta.get("context_length"), 262144),
    "meta.model_max_tokens": (meta.get("model_max_tokens"), 1048576),
    "agent_budget.context": ((m.get("agent_budget") or {}).get("context"), 262144),
}
f = next((r for r in rows if r["id"].endswith("flag-stub")), None) or {}
checks["flag.context_length"] = (f.get("context_length"), 131072)
checks["flag.meta.model_max_tokens"] = ((f.get("meta") or {}).get("model_max_tokens"), 1048576)
bad = {k: v for k, v in checks.items() if v[0] != v[1]}
print("ok" if not bad else "fail:" + repr(bad))
' 2>&1)
        break
    fi
    sleep 1
done
run_test "unloaded stub advertises the ctx_size pin, else --ctx-size; model_max_tokens stays native" \
    "$( [ "$PIN_OK" = ok ] && echo PASS || echo FAIL )" "$PIN_OK"

STUB_REASONING=$(curl -sf "http://127.0.0.1:$PIN_PORT/v1/models" | python3 -c '
import json, sys
rows = {m["id"].split("/")[-1]: m for m in json.load(sys.stdin)["data"]}
qwen = ["low", "medium", "xhigh"]
inkling = ["minimal", "low", "medium", "high", "max"]
for name, levels, default in [("reasoning-stub", qwen, "xhigh"), ("reasoning-global-stub", qwen, "medium"), ("inkling-stub", inkling, "max")]:
    m = rows[name]
    assert m["loaded"] is False, m
    assert m["reasoning_efforts"] == levels, m
    assert m["reasoning_default"] == default, m
    assert "reasoning_effort" in m["supported_parameters"], m
    assert "reasoning" in m["capabilities"], m
assert "reasoning_efforts" not in rows["flag-stub"]
assert "reasoning_default" not in rows["flag-stub"]
print("ok")
' 2>&1)
run_test "unloaded rows expose distinct effort levels and resolved defaults without loading weights" \
    "$( [ "$STUB_REASONING" = ok ] && echo PASS || echo FAIL )" "$STUB_REASONING"

echo ""
echo "=== Result: $PASS/$TOTAL passed ==="
[ "$FAIL" -eq 0 ]
