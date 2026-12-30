#!/usr/bin/env bash
# Exercise each available speech-mlx pack with its release weights and frozen reference scores.
# MLX_SERVE_MODEL_ROOTS=<directory containing zealerx/...> ./tests/test_voice_assessment.sh [port]
set -euo pipefail
cd "$(dirname "$0")/.."
source tests/lib/server.sh
source tests/_lib_models.sh
PORT="${1:-11398}"
BASE="http://127.0.0.1:$PORT"
BIN="${BIN:-./zig-out/bin/mlx-serve}"
mkdir -p "$HOME/claude-tmp"
TMP="$(mktemp -d "$HOME/claude-tmp/voice-assessment.XXXXXX")"
mkdir -p "$TMP/home" "$TMP/models/zealerx"
PID=""
cleanup() {
    if [[ -n "$PID" ]]; then srv_stop "$PID"; fi
    rm -rf "$TMP"
}
trap cleanup EXIT
for name in campplus-mlx emotion2vec_plus_large-mlx UTMOS22-strong-mlx; do
    if ! folder=$(find_fitting_model "zealerx/$name"); then
        echo "SKIP: missing or oversized zealerx/$name"
        continue
    fi
    mkdir -p "$TMP/models/zealerx/$name"
    for file in "$folder/config.json" "$folder"/*.safetensors; do
        ln -s "$file" "$TMP/models/zealerx/$name/"
    done
done
[[ -n "$(ls -A "$TMP/models/zealerx")" ]] || exit 0
HOME="$TMP/home" "$BIN" --model-dir "$TMP/models" --serve --port "$PORT" --log-file off >"$TMP/server.log" 2>&1 &
PID=$!
trap 'tail -40 "$TMP/server.log"' ERR
srv_wait_health "$BASE" 180 0.5 "$PID"
python3 - "$BASE" "$TMP/models/zealerx" <<'PY'
import base64, io, json, math, pathlib, struct, sys, urllib.error, urllib.request, wave

base, folder = sys.argv[1:]
route = "/v1/audio/assessments"
def post(payload, path=route, expected=200):
    request = urllib.request.Request(base + path, data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=90) as r:
            status, result = r.status, json.load(r)
    except urllib.error.HTTPError as e:
        status, result = e.code, json.load(e)
    assert status == expected, (path, status, str(result)[:240])
    return result

def rows():
    with urllib.request.urlopen(base + "/v1/models") as r:
        return {v["id"]: v for v in json.load(r)["data"]}

def clip(count):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as stream:
        stream.setparams((1, 2, 24000, 0, "NONE", "NONE"))
        samples = [((i * 44243) ^ (i * i * 17)) % 32768 - 16384 for i in range(count)]
        stream.writeframes(struct.pack(f"<{count}h", *samples))
    return base64.b64encode(buf.getvalue()).decode()

def unpack(result, key, reference):
    if key == "campplus":
        got = result["embedding"]
        assert len(got) == 192
    elif key == "emotion2vec":
        assert set(result["scores"]) == set(reference)
        got = [result["scores"][label] for label in reference]
        assert all(0 <= x <= 1 for x in got) and abs(sum(got) - 1) < 1e-5
    else:
        got = [result["mos"]]
    assert len(got) == len(reference) and all(math.isfinite(x) for x in got)
    return got

# One second of deterministic broadband PCM at a rate that exercises the HQ resampler.
audio = clip(24000)
oracle = json.loads(pathlib.Path("src/plugins/voice_assessment/fixtures/assessments.json").read_text())
for f in sorted(pathlib.Path(folder).iterdir()):
    name = "zealerx/" + f.name
    row = rows()[name]
    assert row["modality"] == "assessment", row
    req = {"model": name}
    for bad in ({}, {"audio": "bad!"}, {"audio": "b29wcw=="}, {"audio": audio, "stream": True}):
        assert "error" in post(dict(req, **bad), expected=400)
    assert rows()[name]["state"] == "unloaded", "invalid requests must not trigger a model load"
    key = {"campplus-mlx": "campplus", "emotion2vec_plus_large-mlx": "emotion2vec",
           "UTMOS22-strong-mlx": "UTMOS"}[f.name]
    reference = oracle[key]
    got = unpack(post(dict(req, audio=audio)), key, reference)
    want = list(reference.values()) if key == "emotion2vec" else reference
    error = max(abs(x - y) for x, y in zip(got, want))
    assert error < 0.002, (name, error)
    assert "assessment" in rows()[name]["capabilities"]
    assert "error" in post(dict(req, input="test"), path="/v1/audio/speech", expected=400)
    assert "error" in post(dict(req, audio=clip(1079)), expected=400)
    unpack(post(dict(req, audio=clip(1080))), key, reference)
    post(req, path="/v1/unload-model")
    print(f"PASS: {name} ({len(got)} outputs, maximum absolute error {error:.7g})")
PY
