"""Dump a Fish S1 DAC oracle using mlx-audio 0.6.5.

    python tests/dump_drama3_codec.py "$DRAMA3_MODEL" "$DRAMA3_CODEC_FIXTURE"
    zig build test -Dtest-filter="fish_drama3 codec"
"""
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_audio.codec.models.fish_s1_dac.fish_s1_dac import DAC

pack, out = sys.argv[1:]
codec = DAC.from_pretrained(pack)
# Non-aligned length exercises right padding and crosses the 128-frame attention window.
t = np.arange(131 * codec.frame_length - 173) / codec.sample_rate
x = mx.array((0.3 * np.sin(2 * np.pi * t * (145 + t * 22)) * np.cos(3 * t)).astype("f"))
codes, lengths = codec.encode(x[None, :])
pcm, _ = codec.decode(codes, lengths)
path = Path(out)
path.mkdir(parents=True, exist_ok=True)
mx.save_safetensors(str(path / "codec_oracle.safetensors"), {
    "audio": x,
    "frames": codes[0].T.astype(mx.int32),
    "pcm": pcm.reshape(-1),
})
