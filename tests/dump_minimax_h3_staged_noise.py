"""Oracle for 'minimax_h3 staged MLX conditioning' (no weights required).

Use the staged minimax_h3_mlx Python package and Pillow, NumPy and mlx.
python tests/dump_minimax_h3_staged_noise.py /tmp/h3-noise.safetensors
MINIMAX_H3_NOISE_FIXTURE=/tmp/h3-noise.safetensors zig build test -Dtest-filter='minimax_h3 staged'

Fixed encoder moments and a fixed model velocity isolate posterior sampling,
condition augmentation, packed noise and the first Euler update from weights.
"""

import sys
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
from minimax_h3_mlx.conditioning import encode_video_rows
from PIL import Image
from minimax_h3_mlx.packing import KEYFRAME_NOISE_AUG, patchify_video_latents
from minimax_h3_mlx.pipeline import encode_keyframe_rows
from minimax_h3_mlx.scheduler import MiniMaxH3Scheduler


def dump(path):
    mx.set_default_device(mx.cpu)
    patch = (1, 2, 2)
    # Distinct spatial sites catch a mistaken channels-first posterior draw.
    mean = mx.arange(96, dtype=mx.float32).reshape(1, 1, 2, 2, 24) / 256
    moments = mx.concatenate([mean, -mean], axis=-1)
    vae = SimpleNamespace(
        config=SimpleNamespace(latent_channels=24, latents_mean=[0.] * 24, latents_std=[1.] * 24),
        _encode_clip=lambda _: moments,
    )
    anchors = encode_keyframe_rows(vae, [Image.new("RGB", (32, 32))] * 2, 32, 32, patch)
    vae._encode_clip = lambda _: mx.repeat(moments, 5, axis=1)
    history = encode_video_rows(vae, np.zeros((17, 32, 32, 3), np.uint8), patch, sample=True)
    sched = MiniMaxH3Scheduler(shift=12)
    sched.set_timesteps(16)
    mx.random.seed(37)
    condition = sched.scale_noise(anchors, KEYFRAME_NOISE_AUG, mx.random.normal(anchors.shape))
    video = patchify_video_latents(mx.random.normal((1, 24, 2, 2, 2)), patch)
    audio = mx.random.normal((16, 32))
    first = sched.step(anchors, float(sched.timesteps[0].item()), video)
    mx.save_safetensors(path, dict(moments=moments.transpose(0, 4, 1, 2, 3),
                                   anchors=anchors, condition=condition, video=video,
                                   audio=audio, first=first, history=history))


if __name__ == "__main__":
    dump(sys.argv[1])
