#!/bin/bash
# test_glp.sh — a GLP control vector steers a qwen4_exp pack (`--glp`, api.md "GLP control vector").
# [1] a file the reader cannot apply as written stops the launch by name, and so do `--glp` without `--model` and
# `--glp-alpha` without `--glp`; [2] a vector of another width is refused at the load, and so is a model an engine
# beside MLX serves, and a media pack at the launch; [3] /props and the log name what got armed; [4] `--glp-alpha 0`
# answers as the stock model, tokens and logprobs alike; [5] the vector moves the logits; [6] a request's `glp` field
# steers that request alone:
# `false` and alpha 0 are the stock model, another alpha or another loaded vector moves the logits, a malformed or
# unknown one is a 400, and so is a vector of another width; [7] `/v1/glp` lists what is loaded
# and adds a vector at runtime, by path. SKIPs without the pack. Without GLP_TEST_VECTOR the script writes its own
# vector for layers 1..8.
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
    write_glp(sys.argv[5], config, list(range(9, 13)))
PYEOF

cat > "$WORK/probe.py" <<'PYEOF'
import json, sys, urllib.error, urllib.request

BASE = f"http://127.0.0.1:{sys.argv[1]}"
PROMPTS = ["Write two sentences about the sea.", "List three prime numbers."]


def call(method, path, body=None):
    """(status, parsed body, headers): an error status is returned, not raised."""
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(BASE + path, data=data, method=method, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            return r.status, json.loads(r.read()), r.headers
    except urllib.error.HTTPError as e:
        raw = e.read()
        try:
            return e.code, json.loads(raw), e.headers
        except json.JSONDecodeError:
            return e.code, {"raw": raw.decode(errors="replace")}, e.headers


def ask(prompt, glp):
    """One greedy answer; `glp` is the request's field, or None to leave it out."""
    body = {"messages": [{"role": "user", "content": prompt}], "temperature": 0, "max_tokens": 24, "stream": False,
            "logprobs": True, "top_logprobs": 5, "chat_template_kwargs": {"enable_thinking": False}}
    if glp is not None:
        body["glp"] = glp
    status, parsed, headers = call("POST", "/v1/chat/completions", body)
    if status != 200:
        return {"error": status, "message": json.dumps(parsed)[:300]}
    choice = parsed["choices"][0]
    top = choice["logprobs"]["content"][0]["top_logprobs"]
    return {"text": choice["message"]["content"], "top": {t["token"]: t["logprob"] for t in top},
            "x_glp": headers.get("X-Glp")}


def field(spec):
    """`absent`, `false`, or JSON."""
    return None if spec == "absent" else (False if spec == "false" else json.loads(spec))


if sys.argv[2] == "props":
    print(json.dumps(call("GET", "/props")[1].get("glp")))
elif sys.argv[2] == "answer":
    print(json.dumps([ask(p, field(sys.argv[3]) if len(sys.argv) > 3 else None) for p in PROMPTS]))
elif sys.argv[2] == "list":
    print(json.dumps(call("GET", "/v1/glp")[1]))
elif sys.argv[2] == "add":
    status, parsed, _ = call("POST", "/v1/glp", {"path": sys.argv[3]})
    print(json.dumps({"status": status, "row": parsed, "message": (parsed.get("error") or {}).get("message", "")}))
elif sys.argv[2] == "bad":
    # The field as written, sent verbatim: the server's answer, whatever its shape.
    status, parsed, _ = call("POST", "/v1/chat/completions", {
        "messages": [{"role": "user", "content": PROMPTS[0]}], "max_tokens": 4, "stream": False, "glp": json.loads(sys.argv[3])})
    print(json.dumps({"status": status, "message": json.dumps(parsed)[:300]}))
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

# id_of <add-output.json>: the id of the row an add answered with.
id_of() {
    python3 -I -c "import json,sys; print(json.load(open(sys.argv[1]))['row']['id'])" "$1"
}

python3 -I "$WORK/glp.py" "$MODEL/config.json" "$WORK/vector.gguf" "$WORK/modeless.gguf" "$WORK/wide.gguf" "$WORK/other.gguf" || { echo "[fail] could not write a vector"; exit 1; }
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

# A media pack is served by no plugin that steers: refused at the launch, where the gen serve path would drop it.
mkdir -p "$WORK/media" && echo '{"model_type": "flux2-klein-4b"}' >"$WORK/media/config.json"
refuses "$WORK/media.log" "takes no GLP vector" --model "$WORK/media" --glp "$VECTOR" || fails=$((fails + 1))

# [3][4] /props and the log name what got armed; alpha 0 is the stock model.
start "$WORK/stock.log" || { echo "[fail] stock server did not start"; tail -5 "$WORK/stock.log"; exit 1; }
python3 -I "$WORK/probe.py" "$PORT" props >"$WORK/stock.props" || fails=$((fails + 1))
python3 -I "$WORK/probe.py" "$PORT" answer >"$WORK/stock.json" || fails=$((fails + 1))
# [6][7] A server launched without a vector: nothing is listed, a path adds one, and a request may name it.
python3 -I "$WORK/probe.py" "$PORT" list >"$WORK/stock.list" || fails=$((fails + 1))
python3 -I "$WORK/probe.py" "$PORT" add "$WORK/other.gguf" >"$WORK/add_other.json" || fails=$((fails + 1))
OTHER_ID="$(id_of "$WORK/add_other.json")"
python3 -I "$WORK/probe.py" "$PORT" answer "{\"id\": \"$OTHER_ID\", \"alpha\": 1}" >"$WORK/stock_named.json" || fails=$((fails + 1))
python3 -I "$WORK/probe.py" "$PORT" add "$WORK/modeless.gguf" >"$WORK/add_bad.json" || fails=$((fails + 1))
python3 -I "$WORK/probe.py" "$PORT" add "$WORK/other.gguf" >"$WORK/add_again.json" || fails=$((fails + 1))
python3 -I "$WORK/probe.py" "$PORT" bad '{"alpha": 1}' >"$WORK/bad_nolaunch.json" || fails=$((fails + 1))
srv_stop "$SERVER_PID"; SERVER_PID=""

start "$WORK/zero.log" --glp "$VECTOR" --glp-alpha 0 || { echo "[fail] alpha-0 server did not start"; tail -5 "$WORK/zero.log"; exit 1; }
python3 -I "$WORK/probe.py" "$PORT" props >"$WORK/zero.props" || fails=$((fails + 1))
python3 -I "$WORK/probe.py" "$PORT" answer >"$WORK/zero.json" || fails=$((fails + 1))
srv_stop "$SERVER_PID"; SERVER_PID=""

start "$WORK/steered.log" --glp "$VECTOR" --glp-alpha 1 || { echo "[fail] steered server did not start"; tail -5 "$WORK/steered.log"; exit 1; }
python3 -I "$WORK/probe.py" "$PORT" props >"$WORK/steered.props" || fails=$((fails + 1))
python3 -I "$WORK/probe.py" "$PORT" list >"$WORK/steered.list" || fails=$((fails + 1))
python3 -I "$WORK/probe.py" "$PORT" answer >"$WORK/steered.json" || fails=$((fails + 1))
# [6] The same server, request by request: off, zero, another alpha, another vector, one that does not fit.
python3 -I "$WORK/probe.py" "$PORT" answer false >"$WORK/steered_off.json" || fails=$((fails + 1))
python3 -I "$WORK/probe.py" "$PORT" answer '{"alpha": 0}' >"$WORK/steered_zero.json" || fails=$((fails + 1))
python3 -I "$WORK/probe.py" "$PORT" answer '{"alpha": 0.5}' >"$WORK/steered_half.json" || fails=$((fails + 1))
python3 -I "$WORK/probe.py" "$PORT" add "$WORK/other.gguf" >"$WORK/add_other2.json" || fails=$((fails + 1))
python3 -I "$WORK/probe.py" "$PORT" answer "{\"id\": \"$OTHER_ID\", \"alpha\": 1}" >"$WORK/steered_other.json" || fails=$((fails + 1))
python3 -I "$WORK/probe.py" "$PORT" add "$WORK/wide.gguf" >"$WORK/add_wide.json" || fails=$((fails + 1))
WIDE_ID="$(id_of "$WORK/add_wide.json")"
python3 -I "$WORK/probe.py" "$PORT" answer "{\"id\": \"$WIDE_ID\", \"alpha\": 1}" >"$WORK/steered_wide.json" || fails=$((fails + 1))
python3 -I "$WORK/probe.py" "$PORT" bad 'true' >"$WORK/bad_true.json" || fails=$((fails + 1))
python3 -I "$WORK/probe.py" "$PORT" bad '{"id": "000000000000dead"}' >"$WORK/bad_unknown.json" || fails=$((fails + 1))
srv_stop "$SERVER_PID"; SERVER_PID=""

python3 -I - "$WORK" <<'PYEOF'
import json, os, sys

work = sys.argv[1]
fails = 0


def load(name):
    with open(os.path.join(work, name)) as f:
        return json.load(f)


def ok(name, cond, detail=""):
    global fails
    print(f"[{'ok' if cond else 'fail'}] {name}{(' : ' + detail) if detail and not cond else ''}")
    fails += 0 if cond else 1


def moved(a, b):
    """How far b's first-token logprobs sit from a's; 1.0 when the tokens differ, so a shift is never missed."""
    out = []
    for x, y in zip(a, b):
        if "top" not in x or "top" not in y:
            out.append(0.0)
        elif x["top"].keys() == y["top"].keys():
            out.append(max(abs(p - q) for p, q in zip(x["top"].values(), y["top"].values())))
        else:
            out.append(1.0)
        if x.get("text") != y.get("text"):
            out[-1] = max(out[-1], 1.0)
    return out


def answers(name):
    return all("text" in a for a in load(name))


stock, zero, steered = load("stock.json"), load("zero.json"), load("steered.json")


def plain(name):
    """The answers without the response header, which only a request that set the field carries."""
    return [{k: v for k, v in a.items() if k != "x_glp"} for a in load(name)]

armed = load("steered.props")
same = plain("zero.json") == plain("stock.json")
ok("--glp-alpha 0: tokens and logprobs equal the stock model's", same)
ok("/props names the armed vector", load("stock.props") is None and armed and armed["alpha"] == 1 and armed["layers"] > 0
   and armed["hook"] == "residual_stream_post_layer", json.dumps(armed))
m = moved(stock, steered)
ok("the vector moves the logits", min(m) > 0.05, f"max shift {max(m):.3f}")
launch_id = next(r["id"] for r in load("steered.list")["data"] if r["launch"]) if load("steered.list") else None

# [6] One server, request by request.
off, zero_r, half, other, wide = (load(n) for n in ("steered_off.json", "steered_zero.json", "steered_half.json", "steered_other.json", "steered_wide.json"))
ok("glp: false is the stock model, tokens and logprobs alike", answers("steered_off.json") and
   plain("steered_off.json") == plain("stock.json"))
ok("glp: false answers with `X-Glp: off`", all(a.get("x_glp") == "off" for a in off))
ok("glp: {alpha: 0} is the stock model", answers("steered_zero.json") and plain("steered_zero.json") == plain("stock.json"))
ok("glp: {alpha: 0.5} is neither stock nor alpha 1", answers("steered_half.json") and min(moved(stock, half)) > 0.05 and min(moved(steered, half)) > 0.05,
   f"vs stock {min(moved(stock, half)):.3f}, vs alpha 1 {min(moved(steered, half)):.3f}")
ok("glp: {alpha: 0.5} answers with the vector's id and alpha",
   all(a.get("x_glp") == f"vector={launch_id}; alpha=0.5000" for a in half), json.dumps([a.get("x_glp") for a in half]))
ok("glp: another loaded vector steers differently from the launch one", answers("steered_other.json") and min(moved(steered, other)) > 0.05,
   f"{min(moved(steered, other)):.3f}")
ok("glp: a vector of another width is a 400 that names the mismatch",
   all("error" in a and a["error"] == 400 and "is for another model" in a["message"] for a in wide), json.dumps(wide)[:300])
for name, says in (("bad_true.json", "glp must be false or an object"), ("bad_unknown.json", "unknown GLP vector"), ("bad_nolaunch.json", "glp.id is required")):
    r = load(name)
    ok(f"{name[4:-5].replace('_', ' ')} is a 400 naming the field", r["status"] == 400 and says in r["message"], json.dumps(r)[:200])

# [7] The loaded set.
ok("a server launched without a vector lists none", load("stock.list") == {"data": []}, json.dumps(load("stock.list")))
added = load("add_other.json")
ok("POST /v1/glp adds a vector by path and answers with its row", added["status"] == 200 and added["row"].get("layers") == 4 and not added["row"].get("launch"), json.dumps(added)[:200])
again = load("add_again.json")
ok("the same file again is the same vector", again["status"] == 200 and again["row"].get("id") == added["row"].get("id"))
bad = load("add_bad.json")
ok("a file the reader refuses is a 400 that says why", bad["status"] == 400 and "glp.mode" in bad["message"], json.dumps(bad)[:200])
rows = load("steered.list")["data"]
ok("/v1/glp lists the launch's vector first, marked launch at the launch alpha",
   rows and rows[0].get("launch") is True and rows[0].get("alpha_default") == 1 and rows[0].get("layers") == armed["layers"] and rows[0].get("name") == armed["name"],
   json.dumps(rows)[:300])
ok("the vector added on the stock server steers a request there too", answers("stock_named.json") and min(moved(stock, load("stock_named.json"))) > 0.05,
   f"{min(moved(stock, load('stock_named.json'))):.3f}")
sys.exit(1 if fails else 0)
PYEOF
[ $? -eq 0 ] || fails=$((fails + 1))

if grep -q "\[glp\] qwen4_exp: .* steers .* at residual_stream_post_layer" "$WORK/steered.log"; then
    echo "[ok] $(grep -m1 -o '\[glp\] qwen4_exp:.*' "$WORK/steered.log")"
else
    echo "[fail] no engagement line in:"; grep -i glp "$WORK/steered.log" | tail -5; fails=$((fails + 1))
fi

[ "$fails" -eq 0 ] && echo "PASS test_glp" || echo "FAIL test_glp ($fails)"
exit "$([ "$fails" -eq 0 ] && echo 0 || echo 1)"
