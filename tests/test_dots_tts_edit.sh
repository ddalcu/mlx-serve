#!/usr/bin/env bash
# DOTS_EDIT_MODEL=<zealerx/dots.tts.edit-mlx snapshot> tests/test_dots_tts_edit.sh [port]
set -euo pipefail
cd "$(dirname "$0")/.."
source tests/lib/server.sh
source tests/_lib_models.sh
MODEL="${DOTS_EDIT_MODEL:-$(find_model zealerx/dots.tts.edit-mlx || true)}"
[[ -n "$MODEL" ]] || { echo "SKIP: set DOTS_EDIT_MODEL to a converted dots.tts.edit pack"; exit 0; }
[[ -d "$MODEL" ]] || { echo "FAIL: missing DOTS_EDIT_MODEL directory" >&2; exit 1; }
model_fits "$MODEL" || { echo "SKIP: dots.tts.edit does not fit"; exit 0; }
PORT="${1:-11592}"
BASE="http://127.0.0.1:$PORT"
mkdir -p "$HOME/claude-tmp"
TMP=$(mktemp -d "$HOME/claude-tmp/test-dots.XXXXXX")
mkdir "$TMP/home"
HOME="$TMP/home" "${BINARY:-./zig-out/bin/mlx-serve}" --model "$MODEL" --serve --port "$PORT" >"$TMP/server.log" 2>&1 &
SRV=$!
trap 'result=$?; srv_stop "$SRV"; if (( result )); then tail -30 "$TMP/server.log"; fi; rm -rf "$TMP"' EXIT
srv_wait_health "$BASE" 300 0.5 "$SRV" || { echo "FAIL: server did not start"; exit 1; }
if command -v say >/dev/null; then
    say -o "$TMP/source.wav" --data-format=LEI16@24000 'Hello!'
    say -o "$TMP/speaker.wav" --data-format=LEI16@24000 'Good morning.'
fi

python3 -u - "$BASE" "$TMP" <<'PY'
import base64, io, json, random, sys, urllib.error, urllib.request, wave
from pathlib import Path

base = sys.argv[1]
models = json.load(urllib.request.urlopen(base + "/v1/models"))["data"]
row = next(m for m in models if m.get("meta", {}).get("architecture") == "dots_tts")
assert row["modality"] == "speech"
model = row["id"]

def audio(name):
    path = Path(sys.argv[2]) / (name + ".wav")
    if not path.exists():
        with wave.open(str(path), "wb") as out:
            out.setparams((1, 2, 24000, 0, "NONE", ""))
            out.writeframes(random.Random(name).randbytes(9600))
    return base64.b64encode(path.read_bytes()).decode()

params = dict(model=model, input="Hello!", instructions='<emo type="happy" level="2">Hello!</emo>',
              source_audio=audio("source"), ref_audio=audio("speaker"), seed=123, max_frames=12)

def request(error=None, capped=None, **fields):
    body = dict(params, **fields)
    req = urllib.request.Request(base + "/v1/audio/speech", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=600) as res:
            assert not error, ("unexpected success", error)
            data = res.read()
            if capped is not None:
                assert res.headers.get("X-Audio-Truncated") == ("true" if capped else None)
            if body.get("stream"):
                events = [json.loads(row[6:]) for row in data.splitlines() if row.startswith(b"data: {")]
                assert events[-1]["type"] == "complete" and events[-1]["truncated"] is True
                return base64.b64decode(events[-1]["data"])
            if body.get("response_format") == "pcm":
                assert res.headers.get_content_type() == "audio/pcm"
                assert len(data) == 7680 and not data.startswith(b"RIFF")
                return data
            assert res.headers.get_content_type() == "audio/wav"
            with wave.open(io.BytesIO(data)) as wav:
                assert (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) == (1, 2, 48000)
                n = wav.getnframes()
                assert 0 < n <= 7680 * body["max_frames"] and n % 7680 == 0
                assert any(wav.readframes(n)), "silent edit"
            return data
    except urllib.error.HTTPError as exc:
        msg = json.load(exc)["error"]["message"]
        assert error and exc.code == 400 and error in msg, (exc.code, msg)

for needle, fields in (("input", dict(input="")), ("source_audio", dict(source_audio="!")),
                       ("ref_audio", dict(ref_audio="")), ("instructions", dict(instructions="<emo>")),
                       ("steps", dict(steps=0)), ("max_frames", dict(max_frames=501)),
                       ("response_format", dict(response_format="mp3"))):
    request(needle, **fields)
for key in ("source_audio", "ref_audio"):
    truncated = base64.b64encode(base64.b64decode(params[key])[:-2]).decode()
    request(key, **{key: truncated})
for key in ("input", "instructions", "source_audio", "ref_audio", "voice", "response_format"):
    value = params.get(key, "pcm" if key == "response_format" else "default")
    request("field names and types", **{key: list(value.encode())})
for key in ("seed", "steps", "max_frames"):
    request("field names and types", **{key: "1"})
request("instructions", instructions="<sub notarg='morning'>evening</sub>")
print("PASS: named 400 refusals for invalid edit fields")
first = request()
print("PASS: seeded 48 kHz speech edit,", (len(first) - 44) // 2, "samples")
short = dict(max_frames=2, steps=4)
a = request(capped=True, **short)
assert request(**short, stream=True) == a
assert request(**short) == a
assert request(**short, ref_audio=params["source_audio"]) != a
assert request(**short, instructions="Goodbye!") != a
request(capped=True, max_frames=1, steps=4, response_format="pcm")
print("PASS: deterministic seed, speaker and instruction conditioning, 24 kHz PCM")
PY

if [[ -n "${DOTS_EDIT_ASR:-}" && -n "${DOTS_EDIT_CAM:-}" && -n "${SPEECH_MLX_PYTHON:-}" ]]; then
    [[ -d "$DOTS_EDIT_ASR" && -d "$DOTS_EDIT_CAM" ]] || { echo "Missing local ASR or CAM++ pack"; exit 1; }
    python3 tests/dots_edit_preservation.py collect "$TMP" "$BASE"
    srv_stop "$SRV"
    trap 'rm -rf "$TMP"' EXIT
    "$SPEECH_MLX_PYTHON" tests/dots_edit_preservation.py reference "$TMP" "$MODEL"
    "$SPEECH_MLX_PYTHON" tests/dots_edit_preservation.py compare "$TMP"
else
    echo "SKIP: paired edits need DOTS_EDIT_ASR, DOTS_EDIT_CAM and SPEECH_MLX_PYTHON"
fi
