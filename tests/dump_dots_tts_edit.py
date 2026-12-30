"""Record an oracle for the native edit test. Requires speech-mlx[dots] and a local conversion.
Use absolute paths for PACK and DIRECTORY.

say -o hello.wav --data-format=LEI16@24000 'Hello!'
say -o reference.wav --data-format=LEI16@24000 'Good morning.'
python tests/dump_dots_tts_edit.py PACK hello.wav reference.wav DIRECTORY
DOTS_EDIT_MODEL=PACK DOTS_EDIT_FIXTURE=DIRECTORY zig build test -Dtest-filter=dots_tts_edit
"""

import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
import soundfile as sf
from speech_mlx.dots_edit.model import EditModel

pack, source, reference, folder = sys.argv[1:]
mx.set_cache_limit(512 << 20)
mx.set_memory_limit(10 << 30)
model = EditModel.load(pack, dtype=mx.float32)
inputs = model.prepare(source, '<emo type="happy" level="2">Hello!</emo>', "Hello!", True)
mx.random.seed(123)
trace = {}
# Exercise the second, cached step without waiting for the full utterance.
inputs["schedule"] = inputs["schedule"][: -1 - (500 - inputs["n_src"]) + 2]
audio, gen = model.edit(inputs, speaker_audio=[reference], trace=trace)
data = {k: v.astype(mx.float32) for k, v in trace.items() if k != "dit_inputs"}
for key, path in (("source", source), ("speaker", reference)):
    samples, rate = sf.read(path, dtype="float32")
    assert rate == 24000 and samples.ndim == 1
    data[key] = mx.array(np.frombuffer(Path(path).read_bytes(), dtype=np.uint8))
data.update(prepared=mx.array(inputs["audio"]), gen=gen, waveform=mx.array(audio))
Path(folder).mkdir(parents=True, exist_ok=True)
mx.save_safetensors(str(Path(folder) / "oracle.safetensors"), data)
print("Peak MiB", mx.get_peak_memory() // 2**20)
for name, value in data.items():
    print(name, value.shape, np.linalg.norm(np.asarray(value)))
