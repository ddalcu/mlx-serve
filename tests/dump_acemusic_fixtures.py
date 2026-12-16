#!/usr/bin/env python3
"""Dump ACE-Music-V1-Flash parity fixtures (.raw f32 / i32) for the Zig oracle tests in `src/plugins/acemusic/`.

USER-RUN (needs the reference's Python deps: mlx, mlx-lm, transformers, numpy). Runs the upstream MLX reference
(github.com/ACE-Music/ace-music-v1-flash, `acemusic/backend/mlx/*`) over the SAME published pack the engine loads
(huggingface.co/ACE-Music/ACE-Music-V1-Flash, unconverted).

Oracle taps (env prefix ACEMUSIC_*):
  DEC_LAT / DEC_AUDIO      : 300 seeded latent frames [300,128] (three decode chunks, the last end-aligned)
                             -> the FP16 reference decode, stereo [samples,2]
  DEC_LAT32 / DEC_AUDIO32  : one 128-frame chunk decoded in FP32 (the op-order check, no FP16 rounding)
  LM_TEXT / LM_IDS / LM_LOGITS : a chat prompt plus a teacher-forced plan prefix, its token ids, and the full-vocabulary
                             logits of its last 4 rows, 4-bit, loop depth 2 (`lm_runtime.load_models`)
  DIT_CAPTION / DIT_LYRICS / DIT_CODES / DIT_LATENTS : `format_condition` of a fixed request, 125 seeded music codes,
                             and the whole-song latents [125,128] after 4 AB3 steps, seed 7 (text towers 4-bit)

Usage:
    python3 tests/dump_acemusic_fixtures.py --ref <ace-music-v1-flash checkout> --model <pack dir> [--out DIR] [--only dec|lm|dit]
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


CAPTION = "lofi piano with soft drums"
LYRICS = "[Instrumental]"
PLAN_PREFIX = "<think>\nbpm: 80\ncaption: lofi piano"
LM_ROWS = 4


def write_text(out: Path, name: str, text: str):
    (out / name).write_text(text, encoding="utf-8")
    print(f"export ACEMUSIC_{name.split('.')[0].upper()}={out / name}")


def lm(out: Path, model: Path, ref: Path):
    import mlx.nn as nn
    from mlx_lm import load

    from acemusic.lm import contract

    os.environ.setdefault("ACEMUSIC_LOOP_DEPTH", "2")
    path = str(model / "lm")
    net, tokenizer = load(
        path,
        trust_remote_code=True,
        model_config={"model_file": str(ref / "acemusic" / "lm" / "flash_loop.py"), "checkpoint": path},
    )
    nn.quantize(net, group_size=64, bits=4, mode="affine")
    mx.eval(net.parameters())
    user = contract.prepare_user_prompt(CAPTION, LYRICS)
    chat = contract.build_chat_prompt(user + "\n\n# Reference\nnone\nuse_abc: false")
    text = chat + PLAN_PREFIX
    ids = tokenizer.encode(text, add_special_tokens=False)
    write_text(out, "lm_chat.txt", chat)
    write_text(out, "lm_text.txt", text)
    dump(out, "lm_ids.i32", np.array(ids), np.int32)
    logits = net(mx.array(ids)[None])[0, -LM_ROWS:].astype(mx.float32)
    dump(out, "lm_logits.f32", logits, np.float32)


def dit(out: Path, model: Path):
    from acemusic.backend.mlx.dit import AceMusicFlashDiT
    from acemusic.lm.conditions import Condition, format_condition

    request = dict(
        caption=CAPTION,
        lyrics=LYRICS,
        duration_seconds=5.0,
        bpm=80,
        timesignature="4",
        keyscale="C major",
        vocal_language="en",
    )
    caption, lyrics = format_condition(Condition(**request))
    write_text(out, "dit_caption.txt", caption)
    write_text(out, "dit_lyrics.txt", lyrics)
    codes = np.random.default_rng(SEED).integers(0, 32768, size=125).tolist()
    dump(out, "dit_codes.i32", np.array(codes), np.int32)
    net = AceMusicFlashDiT(model / "dit")
    latents, _ = net.generate(codes, request, mx.zeros((0, 128)), seed=SEED, redo=0, steps=4, scale=1.0, full_context=True)
    dump(out, "dit_latents.f32", latents.astype(mx.float32), np.float32)


def abc_cover(out: Path, ref: Path):
    from acemusic.lm import contract
    from acemusic.options import score_metas

    score = "X:1\nT:\nM:4/4\nL:1/16\nQ:1/4=120\nK:Bb\nV: Vocal\n\"Bb\"B2c2c2c2c4E2F2-|\n"
    user = contract.prepare_user_prompt(CAPTION, LYRICS)
    write_text(out, "lm_chat_abc.txt", contract.build_chat_prompt(user + "\n\n# Reference\nnone\nuse_abc: true"))
    write_text(out, "abc_metas.txt", str(score_metas(score)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("/tmp/acemusic_fixtures"))
    ap.add_argument("--only", choices=["dec", "lm", "dit", "abc"], default=None)
    args = ap.parse_args()
    sys.path.insert(0, str(args.ref))
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"export ACEMUSIC_TEST_MODEL={args.model}")
    if args.only in (None, "dec"):
        decoder(args.out, args.model)
    if args.only in (None, "lm"):
        lm(args.out, args.model, args.ref)
    if args.only in (None, "dit"):
        dit(args.out, args.model)
    if args.only in (None, "abc"):
        abc_cover(args.out, args.ref)


if __name__ == "__main__":
    main()
