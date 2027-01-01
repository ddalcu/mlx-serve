#!/usr/bin/env bash
# Live Drama 3 speech, cloning and streaming. Build ReleaseFast first.
# DRAMA3_MODEL=<local fish_drama3 pack> ./tests/test_fish_drama3.sh [port]
set -euo pipefail
cd "$(dirname "$0")/.."
source tests/lib/server.sh
source tests/_lib_models.sh
PORT="${1:-11486}"
BASE="http://127.0.0.1:$PORT"
MODEL="${DRAMA3_MODEL:-$(find_model zealerx/drama-3-mlx-4bit mlx-community/fish-audio-drama-3-4bit || true)}"
[ -n "$MODEL" ] || { echo "SKIP: set DRAMA3_MODEL to a local Drama 3 pack"; exit 0; }
[ -d "$MODEL" ] || { echo "FAIL: missing DRAMA3_MODEL directory $MODEL" >&2; exit 1; }
model_fits "$MODEL" || { echo "SKIP: Drama 3 does not fit the memory budget"; exit 0; }
BIN="${BIN:-./zig-out/bin/mlx-serve}"
mkdir -p "$HOME/claude-tmp"
TMP=$(mktemp -d "$HOME/claude-tmp/test_fish_drama3.XXXXXX")
mkdir "$TMP/home"
HOME="$TMP/home" "$BIN" --model "$MODEL" --serve --port "$PORT" >"$TMP/server.log" 2>&1 &
SRV=$!
trap 'result=$?; srv_stop "$SRV"; if (( result )); then tail -30 "$TMP/server.log"; fi; rm -rf "$TMP"' EXIT
srv_wait_health "$BASE" 360 0.5 "$SRV" || { echo "FAIL: server did not start"; exit 1; }

python3 -u - "$BASE" <<'PY'
import base64, io, json, sys, urllib.error, urllib.request, wave

url = sys.argv[1] + "/v1/audio/speech"

def request(**body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        return urllib.request.urlopen(req, timeout=600)
    except urllib.error.HTTPError as e:
        raise AssertionError((body.keys(), e.code, e.read()[:300])) from e

def wav_samples(data):
    with wave.open(io.BytesIO(data)) as wav:
        assert (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) == (1, 2, 44100)
        n = wav.getnframes()
        pcm = wav.readframes(n)
        assert n > 0 and n % 2048 == 0 and len(pcm) == n * 2 and any(pcm), n
        return n

def speech(**body):
    with request(**body) as res:
        assert res.headers.get_content_type() == "audio/wav", res.headers
        data = res.read()
        assert wav_samples(data) <= body.get("max_frames", 1024) * 2048
        return data

line = "The garden stays open until sunset."
options = dict(input=line, seed=3, max_frames=96)
take = speech(**options)
assert speech(**options) == take, "a repeated seed changed the WAV"
other = speech(input=line, seed=4, max_frames=96)
assert other != take, "changing the seed did not change the WAV"
print("PASS: 44.1 kHz mono WAV and seeded sampling")

ref = base64.b64encode(take).decode()
speech(input="Come back tomorrow.", ref_audio=ref, ref_text=line, seed=3, max_frames=64)
speech(input="<|speaker:0|> Hello!\n<|speaker:1|> [laughs] Hello again!",
       references=[dict(audio=ref, text=line), dict(audio=base64.b64encode(other).decode(), text=line)],
       seed=3, max_frames=96)
print("PASS: reference clip with transcript and two-speaker dialogue")

# Isolate the conditioned speaker. Only the third recording changes between takes.
third = speech(input=line, seed=5, max_frames=96)
bank = [dict(text=f"<|speaker:{i}|> {line}", audio=base64.b64encode(clip).decode())
        for i, clip in enumerate((take, other, third))]
directed = dict(input="<|speaker:2|> [very happy, slow] Come back tomorrow.", max_frames=400)
takes = [speech(**directed, references=bank, seed=seed) for seed in (3, 4, 5)]
assert len(set(takes)) == 3
changed = [*bank[:2], dict(bank[2], audio=ref)]
assert speech(**directed, references=changed, seed=3) != takes[0]
print("PASS: ordered three-speaker bank and isolated third reference at fixed seed")

with request(**options, stream=True, response_format="pcm") as res:
    assert res.chunked and res.headers.get_content_type() == "audio/pcm", res.headers
    raw = res.read()
    assert raw and len(raw) % 2 == 0 and not raw.startswith(b"RIFF")
with request(**options, stream=True, response_format="wav") as res:
    assert res.headers.get_content_type() == "text/event-stream", res.headers
    events = [json.loads(row[6:]) for row in res if row.startswith(b"data: {")]
assert not [e for e in events if e["type"] == "error"]
audio = [e for e in events if e["type"] == "audio"]
assert len(audio) > 1 and all(e["sample_rate"] == 24000 and e["format"] == "pcm16" for e in audio)
assert b"".join(base64.b64decode(e["data"], validate=True) for e in audio) == raw
complete, = [e for e in events if e["type"] == "complete"]
assert complete["format"] == "wav"
samples = wav_samples(base64.b64decode(complete["data"], validate=True))
assert samples == wav_samples(take)
assert abs(len(raw) // 2 - round(samples * 24000 / 44100)) <= 1, (len(raw), samples)
print("PASS: chunked 24 kHz PCM, matching SSE frames and complete 44.1 kHz WAV")

with request(input=line, seed=3, max_frames=1) as res:
    assert res.headers["X-Audio-Truncated"] == "true"
    assert wav_samples(res.read()) == 2048
with request(input=line, stream=True, seed=3, max_frames=1) as res:
    final, = [event for row in res if row.startswith(b"data: {")
              for event in [json.loads(row[6:])] if event["type"] == "complete"]
    assert final["truncated"] is True
print("PASS: frame limit is visible on buffered and SSE responses")

for fields, needle in (
    (dict(input="...", ref_audio=ref, ref_text=line), "input"),
    (dict(input="<|speaker:12|> …", ref_audio=ref, ref_text=line), "input"),
    (dict(ref_audio=base64.b64encode(take[:-2]).decode(), ref_text=line), "ref"),
    (dict(response_format=[112, 99, 109]), "type"),
    (dict(response_format=[112, 99, 109], stream=True), "type"),
    (dict(response_format="pcm", stream=True, top_k="4"), "type"),
    (dict(response_format="wav", stream=True, references=[dict(audio=ref, text=[65])]), "type"),
    (dict(voice="alloy"), "voice"),
    (dict(input="<|speaker:16|> Hello."), "speaker"),
    (dict(ref_text=line), "ref"),
    (dict(ref_audio=ref, ref_text="x" * 4097), "4096"),
    (dict(input="[" + "qz" * 20000 + "]", stream=True, response_format="pcm"), "16384"),
    (dict(input="Hello. [" + "qz" * 20000 + "]", stream=True, response_format="pcm"), "16384"),
    (dict(input="Hello. [" + "qz" * 20000 + "]", stream=True, response_format="wav"), "16384"),
    (dict(ref_audio=ref), "ref"),
    (dict(ref_audio="!!", ref_text=line), "ref"),
    (dict(references=[dict(audio="AAAA", text=line)]), "ref"),
    (dict(max_frames=0), "max_frames"),
    (dict(max_frames=1025), "max_frames"),
    (dict(response_format="mp3"), "response_format"),
):
    body = dict({"input": "Hello."}, **fields)
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as res:
            raise AssertionError(("unexpected success", fields.keys(), res.status))
    except urllib.error.HTTPError as e:
        assert e.headers.get_content_type() == "application/json", e.headers
        message = json.load(e)["error"]["message"]
        assert e.code == 400 and needle in message.lower(), (e.code, message)
print("PASS: named 400 errors")

# Disconnect only once the long take has actually produced live PCM.
with request(input=(line + " ") * 12, seed=1, stream=True, response_format="pcm") as res:
    assert res.chunked and len(res.read(512)) == 512
speech(input="Still here.", seed=3, max_frames=12)
PY
srv_wait_log "$TMP/server.log" "fish_drama3 job cancelled: the client left" 50 0.1 || {
    echo "FAIL: missing cancellation after PCM disconnect"
    exit 1
}
echo "PASS: client disconnect cancelled generation and released the next request"
