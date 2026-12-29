#!/usr/bin/env python3
"""Dump a Qwen3-TTS transcript-clone (ICL) fixture: Qwen's own `qwen_tts` package EXECUTES, f32 on the CPU.

Writes, as raw little-endian files in --out:
  ref.f32        the reference clip, 24 kHz mono
  ref_text.txt   its transcript
  text.txt       the text to speak
  ref_codes.i32  the clip's codes [T, 16] (the speech tokenizer's encoder)
  prefill.f32    the talker's first input [L, hidden]
  trailing.f32   the text still to feed, one position a frame [N, hidden]
  codes.i32      greedy codes [frames, 16] (temperature 0, no repetition penalty)
  audio.f32      those codes decoded behind the clip's, the clip cut off

`src/plugins/qwen3_tts/tts.zig` "a transcript clone matches the reference" reads them:
    TTS_ICL_MODEL=<Base pack> TTS_ICL_FIXTURE=<out> zig build test -Dtest-filter="a transcript clone matches"

Usage:
    venv/bin/python -I tests/dump_qwen3_tts_icl_fixture.py --model <Qwen/Qwen3-TTS-12Hz-0.6B-Base> \
        --ref clip.wav --ref-text "What the clip says." --out ~/claude-tmp/qwen3-tts/icl
"""

import argparse
import os

import numpy as np
import soundfile as sf
import torch
from qwen_tts import Qwen3TTSModel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--ref", required=True, help="a 24 kHz mono WAV")
    ap.add_argument("--ref-text", required=True)
    ap.add_argument("--text", default="The quick brown fox jumps over the lazy dog.")
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", type=int, default=80)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    wav, sr = sf.read(args.ref, dtype="float32")
    assert sr == 24000 and wav.ndim == 1, "the clip must be 24 kHz mono"
    tts = Qwen3TTSModel.from_pretrained(args.model, device_map="cpu", dtype=torch.float32)
    prompt = tts.create_voice_clone_prompt(ref_audio=(wav, sr), ref_text=args.ref_text)

    seen = {}
    talker_generate = tts.model.talker.generate

    def spy(**kw):
        seen["prefill"], seen["trailing"] = kw["inputs_embeds"][0], kw["trailing_text_hidden"][0]
        out = talker_generate(**kw)
        seen["codes"] = torch.stack([h[-1] for h in out.hidden_states if h[-1] is not None], dim=1)[0]
        return out

    tts.model.talker.generate = spy
    wavs, _ = tts.generate_voice_clone(
        text=args.text, language="Auto", voice_clone_prompt=prompt, max_new_tokens=args.frames,
        do_sample=False, subtalker_dosample=False, repetition_penalty=1.0,
    )

    eos = tts.model.config.talker_config.codec_eos_token_id
    codes = seen["codes"].numpy()
    stop = np.flatnonzero(codes[:, 0] == eos)
    codes = codes[: stop[0]] if len(stop) else codes
    for name, x in {"ref": wav, "prefill": seen["prefill"], "trailing": seen["trailing"], "audio": wavs[0]}.items():
        np.asarray(x, dtype="<f4").tofile(f"{args.out}/{name}.f32")
    ref_codes = prompt[0].ref_code.numpy()
    ref_codes.astype("<i4").tofile(f"{args.out}/ref_codes.i32")
    codes.astype("<i4").tofile(f"{args.out}/codes.i32")
    for name, s in {"ref_text": args.ref_text, "text": args.text}.items():
        with open(f"{args.out}/{name}.txt", "w") as f:
            f.write(s)
    print(f"{args.out}: {len(wav) / sr:.2f} s clip -> {ref_codes.shape} codes; prefill {tuple(seen['prefill'].shape)}, "
          f"trailing {tuple(seen['trailing'].shape)}, {len(codes)} greedy frames, audio {len(wavs[0])} samples")


if __name__ == "__main__":
    main()
