"""Record an oracle for the native edit test. Requires speech-mlx[dots] and a local conversion.
Use absolute paths for PACK and DIRECTORY.

say -o hello.wav --data-format=LEI16@24000 'Hello!'
say -o reference.wav --data-format=LEI16@24000 'Good morning.'
say -v Milena -o privet.wav --data-format=LEI16@24000 'Привет!'
python tests/dump_dots_tts_edit.py PACK hello.wav reference.wav DIRECTORY privet.wav
# Omit the last argument and DOTS_EDIT_NATURAL to record only the two-patch comparison.
DOTS_EDIT_MODEL=PACK DOTS_EDIT_FIXTURE=DIRECTORY DOTS_EDIT_NATURAL=DIRECTORY zig build test -Dtest-filter=dots_tts_edit
"""

import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
import soundfile as sf
from speech_mlx.dots_edit.model import EditModel

pack, source, reference, folder = sys.argv[1:5]
mx.set_cache_limit(512 << 20)
mx.set_memory_limit(10 << 30)
model = EditModel.load(pack, dtype=mx.float32)


def record(filename, path, transcript, mood, *, truncate=False):
    instruction = f'<emo type="{mood}" level="2">{transcript}</emo>'
    inputs = model.prepare(path, instruction, transcript, True)
    mx.random.seed(123)
    trace = {}
    if truncate:
        inputs["schedule"] = inputs["schedule"][: -1 - (500 - inputs["n_src"]) + 2]
    audio, gen = model.edit(inputs, speaker_audio=[reference], trace=trace)
    patches = len(audio) // 7680
    if truncate:
        assert patches == 2
    else:
        assert 2 < patches < 500 - inputs["n_src"], "reference did not stop naturally"
    data = {k: v.astype(mx.float32) for k, v in trace.items() if k != "dit_inputs"}
    for key, clip in (("source", path), ("speaker", reference)):
        samples, rate = sf.read(clip, dtype="float32")
        assert rate == 24000 and samples.ndim == 1
        data[key] = mx.array(np.frombuffer(Path(clip).read_bytes(), dtype=np.uint8))
    data.update(prepared=mx.array(inputs["audio"]), gen=gen, waveform=mx.array(audio))
    mx.save_safetensors(str(Path(folder) / filename), data)
    print(filename, "patches", patches, "peak MiB", mx.get_peak_memory() // 2**20)


Path(folder).mkdir(parents=True, exist_ok=True)
record("oracle.safetensors", source, "Hello!", "happy", truncate=True)
if len(sys.argv) == 6:
    record("english.safetensors", source, "Hello!", "happy")
    record("russian.safetensors", sys.argv[5], "Привет!", "sad")
