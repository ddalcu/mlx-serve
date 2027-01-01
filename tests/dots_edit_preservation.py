"""Optional paired local edit checks for test_dots_tts_edit.sh.

Set DOTS_EDIT_ASR and DOTS_EDIT_CAM to local Qwen3-ASR and speech-mlx CAM++ directories.
Set SPEECH_MLX_PYTHON to an interpreter with speech-mlx[dots], mlx-audio and soundfile.
The shell script runs the oracle after shutting down its server. No downloads.
"""
import base64
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import urllib.request

line = "Please close the blue door quietly."
edits = {
    "replace": ('<sub targ="red">blue</sub>', "red"),
    "delete": ("<del>blue</del>", ""),
    "emotion": ('<emo type="happy" level="2">blue</emo>', "blue"),
    "background": ("<bg>blue</bg>", "blue"),
}


def collect(base):
    subprocess.run(["say", "-o", str(source), "--data-format=LEI16@24000", line], check=True)
    with urllib.request.urlopen(base + "/v1/models") as res:
        model = next(m["id"] for m in json.load(res)["data"] if m.get("meta", {}).get("architecture") == "dots_tts")
    for name, (tag, _) in edits.items():
        payload = dict(model=model, input=line, instructions=line.replace("blue", tag), seed=123,
                       source_audio=base64.b64encode(source.read_bytes()).decode(),
                       ref_audio=base64.b64encode(speaker.read_bytes()).decode())
        request = urllib.request.Request(base + "/v1/audio/speech", data=json.dumps(payload).encode(),
                                         headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=600) as response:
            assert not response.headers.get("X-Audio-Truncated"), name
            (root / f"{name}.wav").write_bytes(response.read())


def reference(pack):
    import mlx.core as mx
    import soundfile as sf
    from speech_mlx.dots_edit.model import EditModel

    model = EditModel.load(pack, dtype=mx.float32)
    for name, (tag, _) in edits.items():
        inputs = model.prepare(str(source), line.replace("blue", tag), line, True)
        assert inputs["use_xvector"]
        mx.random.seed(123)
        data, _ = model.edit(inputs, speaker_audio=[str(speaker)])
        sf.write(root / f"{name}-oracle.wav", data, 48000, subtype="PCM_16")


def compare():
    import numpy as np
    import soundfile as sf
    from mlx_audio.stt.utils import load_model
    from speech_mlx.funasr.campplus import CAMPPlus

    listener = load_model(os.environ["DOTS_EDIT_ASR"])
    cam = CAMPPlus(Path(os.environ["DOTS_EDIT_CAM"]))
    anchor = cam.embedding(str(speaker))

    def cosine(x, y):
        return float(np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y)))

    def words(text):
        return re.findall("[a-z]+", text.lower())

    def edges(path):
        # Align 10 ms energy envelopes at speech onset and offset independently of edit length.
        x, rate = sf.read(path, dtype="float32")
        hop = rate // 100
        rms = np.sqrt(np.mean(x[:len(x) // hop * hop].reshape(-1, hop)**2, axis=1))
        active = np.flatnonzero(rms > rms.max() * .03)
        assert active.size and active[-1] - active[0] >= 60, path
        return rms[active[0]:active[0] + 30], rms[active[-1] - 29:active[-1] + 1]

    original = edges(source)
    for name, (_, new) in edits.items():
        native, oracle = root / f"{name}.wav", root / f"{name}-oracle.wav"
        heard = words(listener.generate(str(native), language="English").text)
        assert heard[:3] == ["please", "close", "the"] and heard[-2:] == ["door", "quietly"], (name, heard)
        assert heard[3:-2] == words(new), (name, heard)
        assert sf.info(native).frames == sf.info(oracle).frames, name
        for side, src, got, ref in zip(("start", "end"), original, edges(native), edges(oracle)):
            assert cosine(src, got) >= cosine(src, ref) - .02, (name, side)
        native_sim = cosine(anchor, cam.embedding(str(native)))
        oracle_sim = cosine(anchor, cam.embedding(str(oracle)))
        assert native_sim >= oracle_sim - .01, (name, native_sim, oracle_sim)
        print(f"PASS: {name}, unchanged words and edges, speaker cosine {native_sim:.4f} vs {oracle_sim:.4f}")


if __name__ == "__main__":
    root = Path(sys.argv[2])
    source, speaker = root / "phrase.wav", root / "speaker.wav"
    if sys.argv[1] == "collect":
        collect(sys.argv[3])
    elif sys.argv[1] == "reference":
        reference(sys.argv[3])
    else:
        compare()
