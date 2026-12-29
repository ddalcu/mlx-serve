#!/bin/bash
# test_glp.sh — a GLP control vector steers a qwen4_exp pack (`--glp`, api.md "GLP control vector").
# [1] a file the reader cannot apply as written stops the launch by name, and so do `--glp` without `--model` and
# `--glp-alpha` without `--glp`; [2] a vector of another width is refused at the load, and so is a model an engine
# beside MLX serves; [3] /props and the log name what got armed; [4] `--glp-alpha 0` answers as the stock model,
# tokens and logprobs alike; [5] the vector moves the logits; [6] the model's saved vector arms at load and one that
# does not fit is refused. SKIPs without the pack. Without GLP_TEST_VECTOR the script writes its own vector for
# layers 1..8.
#
#   GLP_TEST_MODEL=<dir> GLP_TEST_VECTOR=<file.gguf> BINARY=./zig-out/bin/mlx-serve ./tests/test_glp.sh [port]
source "$(dirname "$0")/_lib_models.sh"

set -u
source "$(dirname "$0")/lib/server.sh"

PORT="${1:-11497}"
BINARY="${BINARY:-./zig-out/bin/mlx-serve}"
MODEL="${GLP_TEST_MODEL:-$(find_model mlx-community/Qwen4-35B-A3B-oQ4e-mtp || echo "$HOME/.mlx-serve/models/mlx-community/Qwen4-35B-A3B-oQ4e-mtp")}"
WORK="$(mktemp -d)"
SERVER_PID=""
fails=0
cleanup() {
    srv_stop "$SERVER_PID"
    rm -rf "$WORK"
}
trap cleanup EXIT

if [ ! -x "$BINARY" ]; then
    echo "[fail] $BINARY not found — build first: zig build -Doptimize=ReleaseFast"
    exit 1
fi
if [ ! -d "$MODEL" ]; then
    echo "[skip] no model at $MODEL (set GLP_TEST_MODEL)"
    exit 0
fi
srv_preclean "$PORT"

cat > "$WORK/glp.py" <<'PYEOF'
"""GLP control vectors from the stdlib: rank-1 projective files of unit directions."""
import hashlib, json, math, random, struct, sys


def write_glp(path, config, layers, width=None, with_mode=True):
    text = config.get("text_config", config)
    width = width or text["hc_count"] * text["hidden_size"]
    rnd = random.Random(7)
    rows = []
    for _ in layers:
        v = [rnd.gauss(0, 1) for _ in range(width)]
        n = math.sqrt(sum(x * x for x in v))
        rows.append([x / n for x in v])
    data = b"".join(struct.pack(f"<{width}f", *row) for row in rows)

    def s(x):
        b = x.encode()
        return struct.pack("<Q", len(b)) + b

    kv = [("general.architecture", (8, s("controlvector"))), ("general.name", (8, s("test-glp"))),
          ("glp.spec_version", (4, struct.pack("<I", 1)))]
    if with_mode:
        kv.append(("glp.mode", (8, s("project"))))
    kv += [("glp.alpha_default", (6, struct.pack("<f", 1.0))), ("glp.rank", (4, struct.pack("<I", 1))),
           ("glp.orthonormal", (7, b"\x01")), ("glp.hook_point", (8, s("residual_stream_post_layer"))),
           ("glp.layer_ids_zero_based", (8, s(",".join(map(str, layers))))),
           ("glp.content_sha256", (8, s(hashlib.sha256(data).hexdigest())))]
    out = b"GGUF" + struct.pack("<I", 3) + struct.pack("<QQ", len(rows), len(kv))
    for key, (typ, val) in kv:
        out += s(key) + struct.pack("<I", typ) + val
    for i, layer in enumerate(layers):
        out += s(f"direction.{layer}") + struct.pack("<I", 1) + struct.pack("<Q", width) + struct.pack("<I", 0)
        out += struct.pack("<Q", i * 4 * width)
    out += b"\0" * (-len(out) % 32) + data
    with open(path, "wb") as f:
        f.write(out)


if __name__ == "__main__":
    config = json.load(open(sys.argv[1]))
    write_glp(sys.argv[2], config, list(range(1, 9)))
    write_glp(sys.argv[3], config, list(range(1, 9)), with_mode=False)
    write_glp(sys.argv[4], config, [1], width=64)
PYEOF

cat > "$WORK/probe.py" <<'PYEOF'
import json, sys, urllib.request

BASE = f"http://127.0.0.1:{sys.argv[1]}"
PROMPTS = ["Write two sentences about the sea.", "List three prime numbers."]


def props():
    with urllib.request.urlopen(BASE + "/props", timeout=60) as r:
        return json.loads(r.read())


def ask(prompt, model):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 0, "max_tokens": 24, "stream": False,
            "logprobs": True, "top_logprobs": 5, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        choice = json.loads(r.read())["choices"][0]
    top = choice["logprobs"]["content"][0]["top_logprobs"]
    return {"text": choice["message"]["content"], "top": {t["token"]: t["logprob"] for t in top}}


if sys.argv[2] == "props":
    print(json.dumps(props().get("glp")))
else:
    with urllib.request.urlopen(BASE + "/v1/models", timeout=60) as r:
        ids = {m["id"] for m in json.load(r)["data"] if m["loaded"]}
    base, = [mid for mid in ids if not mid.endswith("+glp")]
    model = base + "+glp" if sys.argv[2] == "steer" else base
    assert model in ids, (model, ids)
    print(json.dumps([ask(p, model) for p in PROMPTS]))
PYEOF

# start <log> <flags...>: this script's server on $PORT, up to a 600 s load; 1 when it never gets healthy.
start() {
    local log="$1"
    shift
    HOME="$WORK" "$BINARY" --serve --model "$MODEL" --host 127.0.0.1 --port "$PORT" "$@" >"$log" 2>&1 &
    SERVER_PID=$!
    srv_wait_health "http://127.0.0.1:$PORT" 1200 0.5 "$SERVER_PID"
}

# refuses <log> <pattern> <flags...>: the launch stops by itself and its log says why.
refuses() {
    local log="$1" pattern="$2" pid _
    shift 2
    HOME="$WORK" "$BINARY" --serve --host 127.0.0.1 --port "$PORT" "$@" >"$log" 2>&1 &
    pid=$!
    for _ in $(seq 1 600); do
        kill -0 "$pid" 2>/dev/null || break
        sleep 0.5
    done
    if kill -0 "$pid" 2>/dev/null; then
        kill "$pid" 2>/dev/null; wait "$pid" 2>/dev/null
        echo "[fail] still running: $pattern"; tail -3 "$log"; return 1
    fi
    wait "$pid" 2>/dev/null && { echo "[fail] exited 0: $pattern"; return 1; }
    if grep -qiE "$pattern" "$log"; then
        echo "[ok] refused: $(grep -im1 -E "$pattern" "$log" | cut -c1-150)"
    else
        echo "[fail] no '$pattern' in:"; tail -5 "$log"; return 1
    fi
}

python3 -I "$WORK/glp.py" "$MODEL/config.json" "$WORK/vector.gguf" "$WORK/modeless.gguf" "$WORK/wide.gguf" || { echo "[fail] could not write a vector"; exit 1; }
VECTOR="${GLP_TEST_VECTOR:-$WORK/vector.gguf}"
[ -f "$VECTOR" ] || { echo "[fail] no vector at $VECTOR"; exit 1; }

# [1] The launch refuses by name.
refuses "$WORK/r1.log" "glp\.mode is missing" --model "$MODEL" --glp "$WORK/modeless.gguf" || fails=$((fails + 1))
refuses "$WORK/r2.log" "\-\-glp needs \-\-model" --glp "$VECTOR" || fails=$((fails + 1))
refuses "$WORK/r3.log" "\-\-glp-alpha needs \-\-glp" --model "$MODEL" --glp-alpha 1 || fails=$((fails + 1))

# [2] A direction wider than the model's post-layer stream never loads.
if start "$WORK/wide.log" --glp "$WORK/wide.gguf"; then
    echo "[fail] a 64-wide vector was served"; fails=$((fails + 1)); srv_stop "$SERVER_PID"; SERVER_PID=""
else
    grep -q "GlpWidth" "$WORK/wide.log" && echo "[ok] refused at the load: $(grep -m1 -o '\[glp\].*does not fit\|GlpWidth' "$WORK/wide.log" | head -1)" || { echo "[fail] no GlpWidth in:"; tail -5 "$WORK/wide.log"; fails=$((fails + 1)); }
    srv_stop "$SERVER_PID"; SERVER_PID=""
fi

# A model an engine beside MLX serves takes no vector: refused by name, never served unsteered.
echo "not a gguf" >"$WORK/junk.gguf"
refuses "$WORK/engine.log" "applies no GLP vector" --model "$WORK/junk.gguf" --glp "$VECTOR" || fails=$((fails + 1))
mkdir "$WORK/ggdir" && cp "$WORK/junk.gguf" "$WORK/ggdir/"
refuses "$WORK/engine-dir.log" "applies no GLP vector" --model "$WORK/ggdir" --glp "$VECTOR" || fails=$((fails + 1))

# [3][4] /props and the log name what is armed; alpha 0 is the stock model.
start "$WORK/stock.log" || { echo "[fail] stock server did not start"; tail -5 "$WORK/stock.log"; exit 1; }
python3 -I "$WORK/probe.py" "$PORT" props >"$WORK/stock.props" || fails=$((fails + 1))
python3 -I "$WORK/probe.py" "$PORT" answer >"$WORK/stock.json" || fails=$((fails + 1))
srv_stop "$SERVER_PID"; SERVER_PID=""

start "$WORK/zero.log" --glp "$VECTOR" --glp-alpha 0 || { echo "[fail] alpha-0 server did not start"; tail -5 "$WORK/zero.log"; exit 1; }
python3 -I "$WORK/probe.py" "$PORT" props >"$WORK/zero.props" || fails=$((fails + 1))
python3 -I "$WORK/probe.py" "$PORT" steer >"$WORK/zero.json" || fails=$((fails + 1))
srv_stop "$SERVER_PID"; SERVER_PID=""

start "$WORK/steered.log" --glp "$VECTOR" --glp-alpha 1 || { echo "[fail] steered server did not start"; tail -5 "$WORK/steered.log"; exit 1; }
python3 -I "$WORK/probe.py" "$PORT" props >"$WORK/steered.props" || fails=$((fails + 1))
python3 -I "$WORK/probe.py" "$PORT" answer >"$WORK/plain.json" || fails=$((fails + 1))
python3 -I "$WORK/probe.py" "$PORT" steer >"$WORK/steered.json" || fails=$((fails + 1))
srv_stop "$SERVER_PID"; SERVER_PID=""

python3 -I - "$WORK" <<'PYEOF'
import json, os, sys

work = sys.argv[1]
fails = 0


def load(name):
    with open(os.path.join(work, name)) as f:
        return json.load(f)


stock, zero, steered = load("stock.json"), load("zero.json"), load("steered.json")
armed = load("steered.props")
assert load("plain.json") == stock, "the plain model id must stay unsteered with a vector armed"
same = zero == stock
print(f"[{'ok' if same else 'fail'}] --glp-alpha 0: tokens and logprobs equal the stock model's")
fails += 0 if same else 1
if load("stock.props") is None and armed and armed["alpha"] == 1 and armed["layers"] > 0:
    print(f"[ok] /props names the armed vector: {armed['name']} steering {armed['layers']} layers")
else:
    print("[fail] /props: stock " + json.dumps(load("stock.props")) + ", steered " + json.dumps(armed))
    fails += 1
moved = [max(abs(a - b) for a, b in zip(s["top"].values(), t["top"].values())) if s["top"].keys() == t["top"].keys() else 1.0
         for s, t in zip(stock, steered)]
if min(moved) > 0.05 or any(s["text"] != t["text"] for s, t in zip(stock, steered)):
    print(f"[ok] the vector moves the logits: max logprob shift {max(moved):.3f}")
else:
    print("[fail] the steered logits equal the stock ones")
    fails += 1
sys.exit(1 if fails else 0)
PYEOF
[ $? -eq 0 ] || fails=$((fails + 1))

if grep -q "\[glp\] qwen4_exp: .* steers .* at residual_stream_post_layer" "$WORK/steered.log"; then
    echo "[ok] $(grep -m1 -o '\[glp\] qwen4_exp:.*' "$WORK/steered.log")"
else
    echo "[fail] no engagement line in:"; grep -i glp "$WORK/steered.log" | tail -5; fails=$((fails + 1))
fi

# [6] The model's saved vector arms it at load, with no --glp flag and no request field. An empty value is the stock model.
mkdir -p "$WORK/.mlx-serve"
python3 -I - "$MODEL" "$VECTOR" "$WORK/.mlx-serve/model-settings.json" <<'PYEOF'
import json, sys
model, vector, path = sys.argv[1:]
json.dump({model: {"glp": {"path": vector, "alpha": 1}}}, open(path, "w"))
PYEOF
start "$WORK/settings.log" || { echo "[fail] saved-vector server did not start"; tail -5 "$WORK/settings.log"; exit 1; }
python3 -I "$WORK/probe.py" "$PORT" props >"$WORK/settings.props" || fails=$((fails + 1))
python3 -I "$WORK/probe.py" "$PORT" steer >"$WORK/settings.json" || fails=$((fails + 1))
srv_stop "$SERVER_PID"; SERVER_PID=""

printf '%s\n' "{\"$MODEL\":{}}" >"$WORK/.mlx-serve/model-settings.json"
start "$WORK/settings-empty.log" || { echo "[fail] no-vector server did not start"; tail -5 "$WORK/settings-empty.log"; exit 1; }
python3 -I "$WORK/probe.py" "$PORT" props >"$WORK/settings-empty.props" || fails=$((fails + 1))
python3 -I "$WORK/probe.py" "$PORT" answer >"$WORK/settings-empty.json" || fails=$((fails + 1))
srv_stop "$SERVER_PID"; SERVER_PID=""

python3 -I - "$WORK" <<'PYEOF'
import json, sys
w = sys.argv[1]
settings = json.load(open(w + "/settings.props"))
empty = json.load(open(w + "/settings-empty.props"))
assert settings and settings["alpha"] == 1.0, settings
assert empty is None, empty
assert json.load(open(w + "/settings.json")) == json.load(open(w + "/steered.json")), "saved vector differs from --glp"
assert json.load(open(w + "/settings-empty.json")) == json.load(open(w + "/stock.json")), "no vector differs from stock"
print("[ok] model-settings.json GLP vector arms at load; without one the model is stock")
PYEOF
[ $? -eq 0 ] || fails=$((fails + 1))

# A saved vector that cannot apply is refused at the load, never served bare.
printf '%s\n' "{\"$MODEL\":{\"glp\":{\"path\":\"$WORK/wide.gguf\"}}}" >"$WORK/.mlx-serve/model-settings.json"
if start "$WORK/settings-refused.log"; then
    echo "[fail] an incompatible saved vector loaded"
    fails=$((fails + 1))
elif grep -q "GlpWidth" "$WORK/settings-refused.log"; then
    echo "[ok] incompatible saved vector refused by name"
else
    echo "[fail] saved-vector refusal has no named reason"
    fails=$((fails + 1))
fi

[ "$fails" -eq 0 ] && echo "PASS test_glp" || echo "FAIL test_glp ($fails)"
exit "$([ "$fails" -eq 0 ] && echo 0 || echo 1)"
