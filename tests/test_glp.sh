#!/bin/bash
# test_glp.sh — a GLP control vector steers a qwen4_exp pack (`--glp`, and a model's own list; api.md "GLP control vector").
# [1] a file the reader cannot apply as written stops the launch by name, and so do `--glp` without `--model` and
# `--glp-alpha` without `--glp`; [2] a vector of another width is refused at the load, and so is a model an engine
# beside MLX serves, and a media pack at the launch; [3] /props and the log name what got armed; [4] `--glp-alpha 0`
# answers as the stock model, tokens and logprobs alike; [5] the vector moves the logits; [6] a request's `glp` field
# steers that request alone, with no reload: `false` and alpha 0 are the stock model, another alpha or another listed
# vector moves the logits, a malformed or unknown one is a 400; [7] `POST /v1/glp` replaces a model's own list, its
# first entry the default: a vector that does not read or fit is a 400 naming it and nothing is saved, a changed
# default reloads the resident model by itself (after the reply in flight, when there is one), the list steers
# exactly as the launch's vector does, and an empty list is the stock model again; [8] the list outlives the server:
# the next process arms the model from `~/.mlx-serve/glp.json`; [9] a default that cannot apply stops the load by
# name. SKIPs without the pack. Without GLP_TEST_VECTOR the script writes its own vector for layers 1..8.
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
import json, sys, urllib.error, urllib.parse, urllib.request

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
        except urllib.JSONDecodeError:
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


def ask_stream(prompt, glp):
    """The same greedy answer over SSE; the request's GLP state must not depend on the response mode."""
    body = {"messages": [{"role": "user", "content": prompt}], "temperature": 0, "max_tokens": 24, "stream": True,
            "chat_template_kwargs": {"enable_thinking": False}}
    if glp is not None:
        body["glp"] = glp
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    text = ""
    with urllib.request.urlopen(req, timeout=600) as r:
        for raw in r:
            if not raw.startswith(b"data: "):
                continue
            payload = raw[6:].strip()
            if payload == b"[DONE]":
                break
            event = json.loads(payload)
            for choice in event.get("choices", []):
                text += choice.get("delta", {}).get("content") or ""
        return {"text": text, "x_glp": r.headers.get("X-Glp")}


def ask_legacy_stream(prompt, glp):
    """The same off answer through the legacy completions SSE path."""
    body = {"prompt": prompt, "temperature": 0, "max_tokens": 24, "stream": True}
    if glp is not None:
        body["glp"] = glp
    req = urllib.request.Request(BASE + "/v1/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    text = ""
    with urllib.request.urlopen(req, timeout=600) as r:
        for raw in r:
            if not raw.startswith(b"data: "):
                continue
            payload = raw[6:].strip()
            if payload == b"[DONE]":
                break
            for choice in json.loads(payload).get("choices", []):
                text += choice.get("text") or ""
        return {"text": text, "x_glp": r.headers.get("X-Glp")}


if sys.argv[2] == "props":
    print(json.dumps(call("GET", "/props")[1].get("glp")))
elif sys.argv[2] == "answer":
    print(json.dumps([ask(p, field(sys.argv[3]) if len(sys.argv) > 3 else None) for p in PROMPTS]))
elif sys.argv[2] == "stream":
    print(json.dumps([ask_stream(p, field(sys.argv[3]) if len(sys.argv) > 3 else None) for p in PROMPTS]))
elif sys.argv[2] == "legacy_stream":
    print(json.dumps([ask_legacy_stream(p, field(sys.argv[3]) if len(sys.argv) > 3 else None) for p in PROMPTS]))
elif sys.argv[2] == "list":
    query = "" if len(sys.argv) < 4 else "?model=" + urllib.parse.quote(sys.argv[3], safe="")
    print(json.dumps(call("GET", "/v1/glp" + query)[1]))
elif sys.argv[2] == "save":
    # save <model> <vectors-json>: the status, the body, and an error's message.
    status, body, _ = call("POST", "/v1/glp", {"model": sys.argv[3], "vectors": json.loads(sys.argv[4])})
    print(json.dumps({"status": status, "body": body,
                      "message": "" if status == 200 else (body.get("error") or {}).get("message", "")}))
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

# vlist <path[:alpha]>...: the `vectors` of a save, an optional strength after a colon.
vlist() {
    python3 -I -c '
import json, sys
out = []
for spec in sys.argv[1:]:
    path, _, alpha = spec.rpartition(":")
    if "/" in alpha or not alpha:
        path, alpha = spec, ""
    entry = {"path": path}
    if alpha:
        entry["alpha"] = float(alpha)
    out.append(entry)
print(json.dumps(out))' "$@"
}

# save <out.json> <vectors-json>: replaces the pack's list; the file holds the status and the body.
save() {
    python3 -I "$WORK/probe.py" "$PORT" save "$MODEL_ID" "$2" >"$1"
}

python3 -I "$WORK/glp.py" "$MODEL/config.json" "$WORK/vector.gguf" "$WORK/modeless.gguf" "$WORK/wide.gguf" "$WORK/other.gguf" || { echo "[fail] could not write a vector"; exit 1; }
VECTOR="${GLP_TEST_VECTOR:-$WORK/vector.gguf}"
[ -f "$VECTOR" ] || { echo "[fail] no vector at $VECTOR"; exit 1; }
VECTOR="$(cd "$(dirname "$VECTOR")" && pwd)/$(basename "$VECTOR")"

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

# settled <out.json>: the model's view once the reload a save started has ended, resident with the default its list
# names; 1 when that takes more than 300 s.
settled() {
    local i
    for i in $(seq 1 150); do
        python3 -I "$WORK/probe.py" "$PORT" list >"$1" || return 1
        python3 -I -c 'import json,sys; v = json.load(open(sys.argv[1])); want = v["vectors"][0]["id"] if v["vectors"] else None; alpha = v["vectors"][0]["alpha"] if v["vectors"] else None; sys.exit(0 if v["loaded"] and (v["default"] or {}).get("id") == want and (v["default"] or {}).get("alpha") == alpha else 1)' "$1" && return 0
        sleep 2
    done
    return 1
}

# A model an engine beside MLX serves takes no vector: refused by name, never served unsteered.
echo "not a gguf" >"$WORK/junk.gguf"
refuses "$WORK/engine.log" "applies no GLP vector" --model "$WORK/junk.gguf" --glp "$VECTOR" || fails=$((fails + 1))

# A media pack is served by no plugin that steers: refused at the launch, where the gen serve path would drop it.
mkdir -p "$WORK/media" && echo '{"model_type": "flux2-klein-4b"}' >"$WORK/media/config.json"
refuses "$WORK/media.log" "takes no GLP vector" --model "$WORK/media" --glp "$VECTOR" || fails=$((fails + 1))

# [3][4] /props and the log name what got armed; alpha 0 is the stock model.
start "$WORK/stock.log" || { echo "[fail] stock server did not start"; tail -5 "$WORK/stock.log"; exit 1; }
MODEL_ID="$(curl -s -m 20 "http://127.0.0.1:$PORT/v1/models" | python3 -I -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')"
python3 -I "$WORK/probe.py" "$PORT" props >"$WORK/stock.props" || fails=$((fails + 1))
python3 -I "$WORK/probe.py" "$PORT" answer >"$WORK/stock.json" || fails=$((fails + 1))
python3 -I "$WORK/probe.py" "$PORT" stream absent >"$WORK/stock.stream" || fails=$((fails + 1))
python3 -I "$WORK/probe.py" "$PORT" legacy_stream false >"$WORK/stock.legacy" || fails=$((fails + 1))
python3 -I "$WORK/probe.py" "$PORT" bad '{"alpha": 1}' >"$WORK/bad_nolaunch.json" || fails=$((fails + 1))
# [7] A model with no list: nothing to steer with, and no way to save one that does not read or fit.
python3 -I "$WORK/probe.py" "$PORT" list >"$WORK/stock.list" || fails=$((fails + 1))
python3 -I "$WORK/probe.py" "$PORT" list "$MODEL_ID" >"$WORK/stock.named.list" || fails=$((fails + 1))
python3 -I "$WORK/probe.py" "$PORT" list "$MODEL" >"$WORK/stock.path.list" || fails=$((fails + 1))
save "$WORK/save_wide.json" "$(vlist "$WORK/wide.gguf")"
save "$WORK/save_modeless.json" "$(vlist "$WORK/modeless.gguf")"
save "$WORK/save_gone.json" "$(vlist "$WORK/gone.gguf")"
python3 -I "$WORK/probe.py" "$PORT" list >"$WORK/stock.list2" || fails=$((fails + 1))
srv_stop "$SERVER_PID"; SERVER_PID=""

start "$WORK/zero.log" --glp "$VECTOR" --glp-alpha 0 || { echo "[fail] alpha-0 server did not start"; tail -5 "$WORK/zero.log"; exit 1; }
python3 -I "$WORK/probe.py" "$PORT" props >"$WORK/zero.props" || fails=$((fails + 1))
python3 -I "$WORK/probe.py" "$PORT" answer >"$WORK/zero.json" || fails=$((fails + 1))
srv_stop "$SERVER_PID"; SERVER_PID=""

start "$WORK/steered.log" --glp "$VECTOR" --glp-alpha 1 || { echo "[fail] steered server did not start"; tail -5 "$WORK/steered.log"; exit 1; }
python3 -I "$WORK/probe.py" "$PORT" props >"$WORK/steered.props" || fails=$((fails + 1))
python3 -I "$WORK/probe.py" "$PORT" answer >"$WORK/steered.json" || fails=$((fails + 1))
# [6] The same server, request by request: off, zero, another alpha, another vector, one that does not exist.
python3 -I "$WORK/probe.py" "$PORT" answer false >"$WORK/steered_off.json" || fails=$((fails + 1))
python3 -I "$WORK/probe.py" "$PORT" answer '{"alpha": 0}' >"$WORK/steered_zero.json" || fails=$((fails + 1))
python3 -I "$WORK/probe.py" "$PORT" stream false >"$WORK/steered_off_stream.json" || fails=$((fails + 1))
python3 -I "$WORK/probe.py" "$PORT" legacy_stream false >"$WORK/steered_off_legacy.json" || fails=$((fails + 1))
python3 -I "$WORK/probe.py" "$PORT" stream '{"alpha": 0}' >"$WORK/steered_zero_stream.json" || fails=$((fails + 1))
python3 -I "$WORK/probe.py" "$PORT" stream absent >"$WORK/steered_on_stream.json" || fails=$((fails + 1))
python3 -I "$WORK/probe.py" "$PORT" answer '{"alpha": 0.5}' >"$WORK/steered_half.json" || fails=$((fails + 1))
# [7] Another vector joins the model's list for requests to name; the launch's default stands, so nothing reloads.
save "$WORK/save_other.json" "$(vlist "$WORK/other.gguf")"
OTHER_ID="$(python3 -I -c 'import json,sys; rows = json.load(open(sys.argv[1]))["body"]["vectors"]; print(next(r["id"] for r in rows if r["path"].endswith("other.gguf")))' "$WORK/save_other.json")"
python3 -I "$WORK/probe.py" "$PORT" answer "{\"id\": \"$OTHER_ID\", \"alpha\": 1}" >"$WORK/steered_other.json" || fails=$((fails + 1))
python3 -I "$WORK/probe.py" "$PORT" bad 'true' >"$WORK/bad_true.json" || fails=$((fails + 1))
python3 -I "$WORK/probe.py" "$PORT" bad '{"id": "000000000000dead"}' >"$WORK/bad_unknown.json" || fails=$((fails + 1))
# The servers below start without a launch vector: the list they read is this script's own, from empty.
save "$WORK/save_none.json" "$(vlist)"
srv_stop "$SERVER_PID"; SERVER_PID=""

# [7] The model's own list, with no launch flag. A changed default reloads the resident model by itself: no request
# is needed for the load that takes it.
start "$WORK/list.log" || { echo "[fail] list server did not start"; tail -5 "$WORK/list.log"; exit 1; }
python3 -I "$WORK/probe.py" "$PORT" list >"$WORK/list.start" || fails=$((fails + 1))
save "$WORK/save_vector.json" "$(vlist "$VECTOR:1")"
settled "$WORK/list.loaded" || { echo "[fail] the model did not reload for its new default"; fails=$((fails + 1)); }
python3 -I "$WORK/probe.py" "$PORT" answer >"$WORK/list.json" || fails=$((fails + 1))
python3 -I "$WORK/probe.py" "$PORT" props >"$WORK/list.props" || fails=$((fails + 1))
# Another vector first, at another strength, is the new default; both stay listed and either steers a request.
save "$WORK/save_two.json" "$(vlist "$WORK/other.gguf:2" "$VECTOR:1")"
settled "$WORK/two.settled" || { echo "[fail] the model did not reload for its second default"; fails=$((fails + 1)); }
VEC_ID="$(python3 -I -c 'import json,sys; rows = json.load(open(sys.argv[1]))["body"]["vectors"]; print(next(r["id"] for r in rows if r["path"].endswith(sys.argv[2])))' "$WORK/save_two.json" "$(basename "$VECTOR")")"
python3 -I "$WORK/probe.py" "$PORT" answer >"$WORK/list_other.json" || fails=$((fails + 1))
python3 -I "$WORK/probe.py" "$PORT" answer "{\"id\": \"$VEC_ID\", \"alpha\": 1}" >"$WORK/list_named.json" || fails=$((fails + 1))
python3 -I "$WORK/probe.py" "$PORT" answer '{"alpha": 0.5}' >"$WORK/list_half.json" || fails=$((fails + 1))
python3 -I "$WORK/probe.py" "$PORT" answer false >"$WORK/list_off.json" || fails=$((fails + 1))
# A default saved while the model is generating: that reply finishes on the old one, and the model reloads after it.
curl -sN -m 600 -X POST -H 'Content-Type: application/json' -d '{"messages":[{"role":"user","content":"Count from 1 to 400, one number per line."}],"temperature":0,"max_tokens":1500,"stream":true,"chat_template_kwargs":{"enable_thinking":false}}' "http://127.0.0.1:$PORT/v1/chat/completions" >"$WORK/busy.sse" &
BUSY_PID=$!
for _ in $(seq 1 300); do grep -q '"content"' "$WORK/busy.sse" 2>/dev/null && break; sleep 0.1; done
save "$WORK/save_busy.json" "$(vlist "$WORK/other.gguf:0.5" "$VECTOR:1")"
wait "$BUSY_PID" 2>/dev/null
settled "$WORK/busy.settled" || { echo "[fail] the model did not reload after its reply"; fails=$((fails + 1)); }
python3 -I "$WORK/probe.py" "$PORT" answer >"$WORK/list_busy.json" || fails=$((fails + 1))
# An empty list is the stock model again; then one vector, left for the next process.
save "$WORK/save_empty.json" "$(vlist)"
settled "$WORK/none.settled" || { echo "[fail] the model did not reload for an empty list"; fails=$((fails + 1)); }
python3 -I "$WORK/probe.py" "$PORT" answer >"$WORK/list_none.json" || fails=$((fails + 1))
python3 -I "$WORK/probe.py" "$PORT" props >"$WORK/list_none.props" || fails=$((fails + 1))
save "$WORK/save_again.json" "$(vlist "$VECTOR:1")"
cp "$WORK/.mlx-serve/glp.json" "$WORK/glp.saved.json"
srv_stop "$SERVER_PID"; SERVER_PID=""

# [8] A new process, nothing posted to it: the saved list arms the model at its load.
start "$WORK/persist.log" || { echo "[fail] persist server did not start"; tail -5 "$WORK/persist.log"; exit 1; }
python3 -I "$WORK/probe.py" "$PORT" props >"$WORK/persist.props" || fails=$((fails + 1))
python3 -I "$WORK/probe.py" "$PORT" answer >"$WORK/persist.json" || fails=$((fails + 1))
srv_stop "$SERVER_PID"; SERVER_PID=""

# [9] A default that cannot apply stops the load by name: the model is never served bare.
python3 -I - "$WORK" <<'PYEOF'
import json, sys

work = sys.argv[1]
path = work + "/.mlx-serve/glp.json"
lists = json.load(open(path))
for entries in lists.values():
    entries[0]["path"] = work + "/gone.gguf"
json.dump(lists, open(path, "w"))
PYEOF
refuses "$WORK/broken.log" "cannot apply.*remove it from the model's list" --model "$MODEL" || fails=$((fails + 1))

python3 -I - "$WORK" "$VECTOR" <<'PYEOF'
import json, os, re, sys

work, vector_path = sys.argv[1], sys.argv[2]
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


def plain(name):
    """The answers without the response header, which only a request that set the field carries."""
    return [{k: v for k, v in a.items() if k != "x_glp"} for a in load(name)]


stock, zero, steered = load("stock.json"), load("zero.json"), load("steered.json")
ok("--glp-alpha 0: tokens and logprobs equal the stock model's", plain("zero.json") == plain("stock.json"))
armed = load("steered.props")["default"]
ok("/props names the armed vector", load("stock.props") is None and armed and armed["alpha"] == 1 and armed["layers"] > 0
   and armed["hook"] == "residual_stream_post_layer", json.dumps(armed))
m = moved(stock, steered)
ok("the vector moves the logits", min(m) > 0.05, f"max shift {max(m):.3f}")

# [6] One server, request by request.
off, zero_r, half, other = (load(n) for n in ("steered_off.json", "steered_zero.json", "steered_half.json", "steered_other.json"))
ok("glp: false is the stock model, tokens and logprobs alike", answers("steered_off.json") and
   plain("steered_off.json") == plain("stock.json"))
ok("glp: false answers with `X-Glp: off`", all(a.get("x_glp") == "off" for a in off))
ok("glp: false is the stock model in SSE streams too", [a["text"] for a in load("steered_off_stream.json")] == [a["text"] for a in load("stock.stream")]
   and all(a.get("x_glp") == "off" for a in load("steered_off_stream.json")), json.dumps(load("steered_off_stream.json"))[:500])
ok("glp: {alpha: 0} is the stock model in SSE streams too", [a["text"] for a in load("steered_zero_stream.json")] == [a["text"] for a in load("stock.stream")])
ok("glp: false is the stock model in legacy SSE completions too", [a["text"] for a in load("steered_off_legacy.json")] == [a["text"] for a in load("stock.legacy")]
   and all(a.get("x_glp") == "off" for a in load("steered_off_legacy.json")), json.dumps(load("steered_off_legacy.json"))[:500])
ok("SSE with no field uses the model's default, not the stock model", [a["text"] for a in load("steered_on_stream.json")] != [a["text"] for a in load("stock.stream")])
ok("glp: {alpha: 0} is the stock model", answers("steered_zero.json") and plain("steered_zero.json") == plain("stock.json"))
ok("glp: {alpha: 0.5} is neither stock nor alpha 1", answers("steered_half.json") and min(moved(stock, half)) > 0.05 and min(moved(steered, half)) > 0.05,
   f"vs stock {min(moved(stock, half)):.3f}, vs alpha 1 {min(moved(steered, half)):.3f}")
launch_id = next(r["id"] for r in load("save_other.json")["body"]["vectors"] if r["default"])
ok("glp: {alpha: 0.5} answers with the vector's id and alpha",
   all(a.get("x_glp") == f"vector={launch_id}; alpha=0.5000" for a in half), json.dumps([a.get("x_glp") for a in half]))
ok("glp: another vector of the model's list steers differently from the launch's", answers("steered_other.json") and min(moved(steered, other)) > 0.05,
   f"{min(moved(steered, other)):.3f}")
for name, says in (("bad_true.json", "glp must be false or an object"), ("bad_unknown.json", "unknown GLP vector"), ("bad_nolaunch.json", "glp.id is required")):
    r = load(name)
    ok(f"{name[4:-5].replace('_', ' ')} is a 400 naming the field", r["status"] == 400 and says in r["message"], json.dumps(r)[:200])

# [7] A model's own list.


def refused(name, says):
    r = load(name)
    return r["status"] == 400 and says in r["message"]


def names(view):
    return [r["path"].rsplit("/", 1)[-1] for r in view["vectors"]]


start_view = load("stock.list")
ok("a model with no list has nothing to steer with", start_view["vectors"] == [] and start_view["default"] is None
   and start_view["takes_vectors"] and start_view["loaded"] and start_view["reload"] == "none"
   and re.fullmatch(r"\w+:\d+x\d+", start_view["key"]), json.dumps(start_view))
ok("GET /v1/glp?model=<percent-encoded id> is the same model's list", load("stock.named.list") == start_view,
   json.dumps(load("stock.named.list")))
ok("GET /v1/glp?model=<percent-encoded path> is the same model's list", load("stock.path.list") == start_view,
   json.dumps(load("stock.path.list")))
ok("a vector of another width is a 400 naming the mismatch, and nothing is saved", refused("save_wide.json", "is for another model")
   and load("stock.list2")["vectors"] == [], json.dumps(load("save_wide.json"))[:300])
ok("a file the reader refuses is a 400 that says why", refused("save_modeless.json", "glp.mode"), json.dumps(load("save_modeless.json"))[:300])
ok("a missing file is a 400 that names it", refused("save_gone.json", "gone.gguf"), json.dumps(load("save_gone.json"))[:300])
saved = load("save_vector.json")
ok("POST /v1/glp saves the list and reloads an idle model for its new default, with no request", saved["status"] == 200
   and saved["body"]["reload"] == "reloading" and not saved["body"]["loaded"] and names(saved["body"]) == [os.path.basename(vector_path)]
   and (saved["body"]["default"] or {}).get("alpha") == 1, json.dumps(saved)[:300])
vec_id = saved["body"]["vectors"][0]["id"]
now = load("list.loaded")
props_default = (load("list.props") or {}).get("default")
ok("the model reloaded by itself, armed by the list: /props names the vector and the list marks it the default",
   answers("list.json") and (props_default or {}).get("id") == vec_id and (props_default or {}).get("alpha") == 1
   and now["loaded"] and (now.get("default") or {}).get("id") == vec_id and [r["default"] for r in now["vectors"]] == [True],
   json.dumps(now)[:300])
ok("the list steers exactly as the launch's vector does, tokens and logprobs alike", plain("list.json") == plain("steered.json"))
other = load("list_other.json")
ok("another vector first, at another strength, is the new default; both stay listed", load("save_two.json")["status"] == 200
   and load("save_two.json")["body"]["reload"] == "reloading" and load("two.settled")["loaded"]
   and load("two.settled")["default"]["alpha"] == 2
   and names(load("save_two.json")["body"]) == ["other.gguf", os.path.basename(vector_path)] and answers("list_other.json")
   and min(moved(steered, other)) > 0.05, f"{min(moved(steered, other)):.3f}")
ok("the new default steers with its own strength", min(moved(load("list_half.json"), other)) > 0.05)
named = load("list_named.json")
ok("a listed vector steers a request by name with no reload: the tokens and logprobs of the launch's vector",
   answers("list_named.json") and plain("list_named.json") == plain("steered.json")
   and all(a.get("x_glp") == f"vector={vec_id}; alpha=1.0000" for a in named), json.dumps([a.get("x_glp") for a in named]))
half_l = load("list_half.json")
other_id = load("save_two.json")["body"]["vectors"][0]["id"]
ok("glp: {alpha} alone is the list's default at that strength", answers("list_half.json")
   and all(a.get("x_glp") == f"vector={other_id}; alpha=0.5000" for a in half_l), json.dumps([a.get("x_glp") for a in half_l]))
ok("glp: false is the stock model on a list-armed model too", answers("list_off.json") and plain("list_off.json") == plain("stock.json"))
busy = load("save_busy.json")
with open(os.path.join(work, "busy.sse")) as f:
    reply_ended = re.search(r'"finish_reason":\s*"(stop|length)"', f.read()) is not None
after = load("busy.settled")
ok("a default saved while the model is generating leaves that reply on the old one, and the model reloads after it",
   busy["status"] == 200 and busy["body"]["reload"] == "reloading" and busy["body"]["loaded"] and busy["body"]["default"]["alpha"] == 2
   and reply_ended and after["loaded"] and after["default"]["alpha"] == 0.5
   and answers("list_busy.json") and min(moved(other, load("list_busy.json"))) > 0.05, json.dumps(busy)[:300])
ok("an empty list reloads the model to the stock one, and /props says nothing", load("save_empty.json")["body"]["reload"] == "reloading"
   and load("none.settled")["loaded"] and load("none.settled")["default"] is None and load("none.settled")["vectors"] == []
   and answers("list_none.json") and plain("list_none.json") == plain("stock.json") and load("list_none.props") is None)

# [8] The list outlives the server.
persist = (load("persist.props") or {}).get("default")
ok("the next process arms the model from its saved list, with nothing posted to it", persist and persist["id"] == vec_id
   and persist["alpha"] == 1 and answers("persist.json") and plain("persist.json") == plain("steered.json"), json.dumps(persist)[:300])
file = load("glp.saved.json")
ok("~/.mlx-serve/glp.json keeps the list under the model's shape", list(file) == [start_view["key"]]
   and [e["path"] for e in file[start_view["key"]]] == [vector_path] and file[start_view["key"]][0]["alpha"] == 1, json.dumps(file)[:300])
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
