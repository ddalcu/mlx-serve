#!/usr/bin/env python3
"""Dump ACE-Music-V1-Flash parity fixtures (.raw f32 / i32) for the Zig oracle tests in `src/plugins/acemusic/`.

USER-RUN (needs the reference's Python deps: mlx, mlx-lm, transformers, numpy). Runs the upstream MLX reference
(github.com/ACE-Music/ace-music-v1-flash, `acemusic/backend/mlx/*`) over the SAME published pack the engine loads
(huggingface.co/ACE-Music/ACE-Music-V1-Flash, unconverted).

Oracle taps (env prefix ACEMUSIC_*):
  DEC_LAT / DEC_AUDIO      : 300 seeded latent frames [300,128] (three decode chunks, the last end-aligned)
                             -> the FP16 reference decode, stereo [samples,2]
  DEC_LAT32 / DEC_AUDIO32  : one 128-frame chunk decoded in FP32 (the op-order check, no FP16 rounding)

Usage:
    python3 tests/dump_acemusic_fixtures.py --ref <ace-music-v1-flash checkout> --model <pack dir> [--out DIR] [--only dec]
"""

import argparse
import os
import sys
from pathlib import Path

# The reference decodes with direct convolutions (its docstring: faster and closer on these shapes).
os.environ.setdefault("MLX_CONV_WINOGRAD", "0")

import mlx.core as mx  # noqa: E402
import numpy as np  # noqa: E402

SEED = 7


def dump(out: Path, name: str, arr, dtype):
    np.asarray(arr).astype(dtype).tofile(out / name)
    print(f"export ACEMUSIC_{name.split('.')[0].upper()}={out / name}")


def decoder(out: Path, model: Path):
    from acemusic.backend.mlx.audio_decoder import AceMusicFlashAudioDecoder

    lat = mx.random.normal((300, 128), key=mx.random.key(SEED)).astype(mx.float32)
    dec = AceMusicFlashAudioDecoder(model / "decoder")
    dump(out, "dec_lat.f32", lat, np.float32)
    dump(out, "dec_audio.f32", dec.decode(lat), np.float32)
    del dec
    dec32 = AceMusicFlashAudioDecoder(model / "decoder", dtype=mx.float32)
    lat32 = lat[:128]
    dump(out, "dec_lat32.f32", lat32, np.float32)
    dump(out, "dec_audio32.f32", dec32.decode(lat32), np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("/tmp/acemusic_fixtures"))
    ap.add_argument("--only", choices=["dec"], default=None)
    args = ap.parse_args()
    sys.path.insert(0, str(args.ref))
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"export ACEMUSIC_TEST_MODEL={args.model}")
    if args.only in (None, "dec"):
        decoder(args.out, args.model)


if __name__ == "__main__":
    main()
