#!/usr/bin/env bash
# Run against the local VoxCPM2 checkpoint with VOXCPM2_MODEL=/path/to/model tests/test_voxcpm2.sh [port].
set -euo pipefail
cd "$(dirname "$0")/.."
source tests/lib/server.sh
source tests/_lib_models.sh
PORT="${1:-11487}"
BASE="http://127.0.0.1:$PORT"
MODEL="${VOXCPM2_MODEL:-$(find_model mlx-community/VoxCPM2-bf16 || true)}"
[ -n "$MODEL" ] || { echo "SKIP: no VoxCPM2 pack (set VOXCPM2_MODEL)"; exit 0; }
[ -d "$MODEL" ] || { echo "Missing VOXCPM2_MODEL directory" >&2; exit 1; }
mkdir -p "$HOME/claude-tmp"
TMP=$(mktemp -d "$HOME/claude-tmp/test_voxcpm2.XXXXXX")
mkdir -p "$TMP/home"
HOME="$TMP/home" "${BIN:-./zig-out/bin/mlx-serve}" --model "$MODEL" --serve --port "$PORT" >"$TMP/server.log" 2>&1 &
SRV=$!
trap 'status=$?; srv_stop "$SRV"; if [ "$status" != 0 ]; then tail -30 "$TMP/server.log"; fi; rm -rf "$TMP"' EXIT
srv_wait_health "$BASE" 180 0.5 "$SRV"

python3 - "$BASE" <<'PY'
import base64
import io
import json
import sys
import urllib.error
import urllib.request
import wave

url = sys.argv[1] + '/v1/audio/speech'


def post(status=200, capped=False, **body):
    request = urllib.request.Request(url, data=json.dumps(body).encode(), headers={'Content-Type':'application/json'})
    try:
        with urllib.request.urlopen(request, timeout=300) as response:
            code, data = response.status, response.read()
            if not body.get("stream"):
                assert response.headers.get("X-Audio-Truncated") == ("true" if capped else None)
    except urllib.error.HTTPError as e:
        code, data = e.code, e.read()
    assert code == status, (code, data[:220])
    return data


def check(data):
    with wave.open(io.BytesIO(data)) as clip:
        assert (clip.getframerate(), clip.getnchannels(), clip.getsampwidth()) == (48000, 1, 2)
        assert 4 * 7680 < clip.getnframes() < 600 * 7680, clip.getnframes()
        pcm = clip.readframes(clip.getnframes())
        assert any(pcm)
        return pcm


plain = dict(input="Please close the window before you leave.", seed=73)
first = post(**plain)
check(first)
with wave.open(io.BytesIO(first)) as source:
    frames = source.readframes(source.getnframes())
mono = io.BytesIO()
with wave.open(mono, 'wb') as target:
    target.setparams((1, 2, 24000, 0, 'NONE', ''))
    target.writeframes(b''.join(frames[i:i + 2] for i in range(0, len(frames), 4)))
voice = base64.b64encode(mono.getvalue()).decode('ascii')
clone = dict(input="This is a quiet moment.", instructions="softly, with a smile", ref_audio=voice,
             seed=93, max_tokens=600, response_format="wav")
take = post(**clone)
pcm = check(take)
other = base64.b64encode(take).decode("ascii")
assert take != post(**dict(clone, ref_audio=other))
assert take == post(**clone), "A/B/A reference state leaked across requests"
cut = dict(clone, max_tokens=1)
short = post(capped=True, **cut)
assert post(capped=True, **dict(cut, response_format="pcm")) == short[44:]
stream = post(**dict(cut, stream=True))
events = [json.loads(line[6:]) for line in stream.splitlines() if line.startswith(b"data: {")]
assert events[-1]["type"] == "complete" and events[-1]["truncated"] is True
assert base64.b64decode(events[-1]["data"]) == short
n = len(pcm) // (7680 * 2)
assert take == post(**dict(clone, max_tokens=n)), "a natural stop exactly at the cap takes precedence"
assert pcm == post(**dict(clone, response_format="pcm"))
stream = post(**dict(clone, stream=True))
events = [json.loads(line[6:]) for line in stream.splitlines() if line.startswith(b"data: {")]
assert events[-1]["type"] == "complete" and base64.b64decode(events[-1]["data"]) == take
assert "truncated" not in events[-1]
assert take != post(**dict(clone, seed=94))
assert take != post(**dict(clone, instructions="angry and loud"))
assert take != post(**{k:v for k,v in clone.items() if k != 'ref_audio'})
print("PASS: 48 kHz WAV, reference and direction each condition the voice, repeatable seeds")

truncated = base64.b64encode(mono.getvalue()[:-2]).decode("ascii")
for key, value in (("ref_audio", truncated), ("voice", "alloy"), ("instructions", []), ("ref_text", "hello"),
                   ("ref_audio", "!"), ("ref_audio", "UklG"), ("max_tokens", 601),
                   ("seed", -1), ("steps", 1), ("response_format", "mp3")):
    bad = post(400, input="Hi", **{key: value})
    assert key in json.loads(bad)['error']['message'], (key,bad[:180])
print("PASS: named refusals")
PY
