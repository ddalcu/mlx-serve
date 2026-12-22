#!/usr/bin/env bash
# REALITA_MODEL=<pack> bash tests/test_realita.sh [port]. Set REALITA_PORTRAIT to exercise a trained pack with a local portrait.
set -euo pipefail
source "$(dirname "$0")/lib/server.sh"
PORT="${1:-11379}"
MODEL="${REALITA_MODEL:-}"
[[ -f "$MODEL/transformer.safetensors" ]] || { echo "SKIP: set REALITA_MODEL to a converted Realita pack"; exit 0; }
URL="http://127.0.0.1:$PORT"
LOG=$(mktemp -t realita)
"${MLX_SERVE_BIN:-./zig-out/bin/mlx-serve}" --model "$MODEL" --serve --port "$PORT" >"$LOG" 2>&1 &
SRV=$!
trap 'srv_stop "$SRV"' EXIT
srv_wait_health "$URL" 90 1 "$SRV" || { tail "$LOG"; exit 1; }
if grep -q 'Metal GPU: true' "$LOG" && [[ "${MLX_SERVE_WIRED:-max}" == max ]]; then
    grep -Eq '\[wired\] mode=max limit=[1-9]' "$LOG" || { echo "Missing initial media residency policy"; exit 1; }
fi
python3 - "$URL" <<'PY'
import base64, io, json, math, os, pathlib, struct, sys, urllib.error, urllib.request, wave, zlib


def chunk(kind, data):
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))


def post(body, refusal=None, stop_at=None, previews=None):
    req = urllib.request.Request(sys.argv[1] + "/v1/video/generations", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=900) as response:
            assert not refusal, refusal
            audio = bytearray()
            count = 0
            steps = body.get("steps", 4)
            progress = 0
            complete = None
            for line in response:
                if not line.startswith(b"data: "):
                    continue
                event = json.loads(line[6:])
                if stop_at and event.get("stage") == stop_at:
                    return
                assert complete is None, "events after completion"
                if event["type"] == "complete":
                    complete = event
                elif event["type"] == "error":
                    raise AssertionError(event)
                elif event.get("stage") == "Animating":
                    progress += 1
                    assert (event["step"], event["total"]) == (progress, 3 * steps)
                elif event.get("stage") == "Avatar audio":
                    assert event["mime"] == "audio/pcm"
                    audio.extend(base64.b64decode(event["preview"]))
                    assert len(audio) == 4 * event["step"] <= 4 * event["total"]
                elif event["type"] == "progress" and event["stage"] == "Avatar":
                    count += 1
                    if count == 1 and body.get("task") in ("ref2va", "refa2va"):
                        assert len(audio) == 28 * 800 * 4, "first stable PCM must accompany the first frames"
                    assert event["step"] == count and event["total"] == 39
                    assert event["mime"] == "image/jpeg" and event["w"] == event["h"] == body["width"]
                    assert base64.b64decode(event["preview"]).startswith(b"\xff\xd8")
                    if previews is not None:
                        previews.append(event["preview"])
            assert not stop_at and complete and count == complete["frames"], count
            assert complete["width"] == complete["height"] == body["width"]
            assert progress == 3 * steps
            if body.get("preview_only"):
                assert complete["format"] == "jpeg" and "data" not in complete and "audio_data" not in complete
                assert len(audio) == (65 * 800 * 4 if body.get("task") in ("ref2va", "refa2va") else 0)
            elif body.get("task") in ("ref2va", "refa2va"):
                assert audio and audio == base64.b64decode(complete["audio_data"])
            else:
                assert not audio
            return complete
    except urllib.error.HTTPError as err:
        reason = err.read().decode()
        assert err.code == 400 and refusal and refusal in reason, reason


png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 128, 128, 8, 2, 0, 0, 0))
       + chunk(b"IDAT", zlib.compress((b"\0" + b"\x33\x55\x88" * 128) * 128)) + chunk(b"IEND", b""))
body = dict(prompt="A person speaking.", width=128, height=128, seed=7)
post(body, "ref_images")
body["ref_images"] = [base64.b64encode(png).decode()]
post(body, "driving_audio")
post(dict(body, steps=8), "4 steps")
post(dict(body, driving_audio="!!!!"), "WAV")
track = io.BytesIO()
samples = [round(6000 * math.sin(i * .1)) for i in range(32000)]
with wave.open(track, "wb") as wav:
    wav.setparams((1, 2, 32000, 0, "NONE", ""))
    wav.writeframes(struct.pack("<32000h", *samples))
data = post(dict(body, stream=True, preview=True, driving_audio=base64.b64encode(track.getvalue()).decode()))
assert data["frames"] == 39 and data["fps"] == 24
frames = base64.b64decode(data["data"])
assert len(frames) == 39 * 128 * 128 * 3 and max(frames) > min(frames)
assert data["audio_channels"] == 2 and data["audio_sample_rate"] == 32000
pcm = base64.b64decode(data["audio_data"])
assert len(pcm) == 52000 * 4
assert max(abs(s - samples[i // 2]) for i, (s,) in enumerate(struct.iter_unpack("<h", pcm[:128000]))) <= 2
assert not any(pcm[128000:])
joint = dict(body, task="ref2va", motion_prompt="A person says <d>[English] Hello.</d>",
             num_frames=39, stream=True, preview=True)
post(dict(joint, driving_audio="bad"), "driving_audio")
post(dict(joint, task="refa2va"), "ref_audios")
post(dict(joint, ref_audios=["bad"]), "ref_audios")
post(dict(joint, fast="yes"), "fast")
native = post(joint)
multi = dict(joint)
del multi["motion_prompt"], multi["num_frames"]
segments = [{"end_frame": 16, "motion_text": joint["motion_prompt"]},
            {"end_frame": 38, "motion_text": "They speak again. <d>[English] Goodbye.</d>"}]
post(dict(multi, segments=segments, steps=3, preview_only=True))
post(dict(joint, segments=segments), "motion_prompt")
post(dict(multi, segments=segments[::-1]), "end_frame")
post(dict(multi, segments=[segments[0], dict(segments[1], end_frame=39)]), "end_frame")
post(dict(multi, segments=[dict(segments[0], motion_text=" ")]), "motion_text")
post(dict(multi, segments=segments, num_frames=56), "num_frames")
post(dict(joint, preview_only=True, stream=False), "preview_only")
post(dict(joint, preview_only=True, fast=True, steps=3))
post(dict(joint, preview_only=True, steps=2))
post(dict(joint, preview_only=True, steps=1), "steps")
reference = post(dict(joint, task="refa2va", ref_audios=[base64.b64encode(track.getvalue()).decode()]))
post(dict(multi, segments=segments, steps=2, preview_only=True), stop_at="Avatar audio")
recovered = post(joint)
assert all(recovered[k] == native[k] for k in ("data", "audio_data")), "stale history after interruption"
for result in (native, reference):
    assert result["audio_channels"] == 2 and result["audio_sample_rate"] == 32000
    audio = base64.b64decode(result["audio_data"])
    assert len(audio) == 65 * 800 * 4 and audio != pcm
if path := os.getenv("REALITA_PORTRAIT"):
    portrait = base64.b64encode(pathlib.Path(path).read_bytes()).decode()
    spoken = dict(joint, width=672, height=672, ref_images=[portrait], preview_max_side=672,
                  ref_image_size="max", steps=2)
    frames = []
    raw = post(spoken, previews=frames)
    pixels = base64.b64decode(raw["data"])
    stride = 672 * 672 * 3
    assert len(pixels) == 39 * stride
    for start in (0, stride - 672 * 120):
        assert pixels[start:start+672*120] != pixels[start+17*stride:start+17*stride+672*120]
    streamed = []
    post(dict(spoken, preview_only=True), previews=streamed)
    assert frames == streamed, "previews must match when the RGB result is omitted"
    print("PASS Realita full-frame 672 motion, raw output and streamed JPEG parity")
print("PASS Realita multi-chunk video, driving WAV and joint speech with and without a voice reference")
PY
