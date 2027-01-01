"""Generate VoxCPM2 parity data from a local mlx-audio installation. No downloads."""
import os
import sys
import tempfile
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_audio.tts.utils import load_model
from scipy.io import wavfile

model = load_model(os.environ["VOXCPM2_MODEL"])
text = "Hello, can you hear me?"
direction = "quiet, thoughtful"
samples = (np.sin(np.arange(12185) * (2 * np.pi * 220 / 24000)) * 6000).astype(np.int16)
data = dict(
    ids=mx.array(model._tokenize(f"({direction}){text}"), dtype=mx.uint32),
    samples=mx.array(samples.astype(np.float32) / 32768),
)
original_sample = model.feat_decoder.sample
patches = []


def sample(**kwargs):
    if "mu" not in data:
        data["mu"] = kwargs["mu"]
    patch = original_sample(**kwargs)
    patches.append(patch.transpose(0, 2, 1))
    return patch


model.feat_decoder.sample = sample
with tempfile.TemporaryDirectory() as folder:
    path = str(Path(folder) / "reference.wav")
    wavfile.write(path, 24000, samples)
    data["reference"] = model._encode_wav(path)
    mx.random.seed(73)
    data["audio"] = next(model.generate(text, instruct=direction, ref_audio=path, max_tokens=3)).audio

data["patches"] = mx.concatenate(patches, axis=0)
long_patches = mx.concatenate(patches * 6, axis=1)
data["long_audio"] = model.audio_vae.decode(long_patches).flatten()
for length in (1, 15, 16, 17):
    data[f"tail_{length}"] = model.audio_vae.decode(long_patches[:, :4 * length, :]).flatten()

# Cross the 16-patch encode boundary with a partial final patch, then let the stop head end the take.
long_samples = (np.sin(np.arange(72013) * (2 * np.pi * 220 / 24000)) * 6000).astype(np.int16)
data["long_samples"] = mx.array(long_samples.astype(np.float32) / 32768)
patches.clear()
with tempfile.TemporaryDirectory() as folder:
    path = str(Path(folder) / "long-reference.wav")
    wavfile.write(path, 24000, long_samples)
    data["long_reference"] = model._encode_wav(path)
    mx.random.seed(73)
    data["natural_audio"] = next(model.generate(text, instruct=direction, ref_audio=path, max_tokens=600)).audio
assert 4 <= len(patches) < 600, "stop head did not end the take"
data["natural_patches"] = mx.concatenate(patches, axis=0)
mx.save_safetensors(sys.argv[1], {k: v if k == "ids" else v.astype(mx.float32) for k, v in data.items()})
print({k: v.shape for k, v in data.items()})
print(data["ids"])
