"""Regenerate the 24 kHz oracle from local speech-mlx packs. Run from the repo root.

python tests/dump_voice_assessment_fixture.py <directory containing zealerx/...> > src/plugins/voice_assessment/fixtures/assessments.json
Reference: xiaozealer/speech-mlx db515bc9273a195e92934eae7d37cb1fbc7dcab0.
"""
import json
import pathlib
import sys
import tempfile

import numpy as np
import soundfile as sf

from speech_mlx.funasr.campplus import CAMPPlus
from speech_mlx.funasr.emotion2vec import Emotion2vec
from speech_mlx.utmos import UTMOS


def main(root):
    i = np.arange(24000, dtype=np.int64)
    samples = (((i * 44243) ^ (i * i * 17)) % 32768 - 16384).astype(np.int16)
    with tempfile.TemporaryDirectory() as folder:
        audio = str(pathlib.Path(folder) / "broadband.wav")
        sf.write(audio, samples, 24000, subtype="PCM_16")
        embedding = CAMPPlus(root / "campplus-mlx").embedding(audio)
        scores = Emotion2vec(root / "emotion2vec_plus_large-mlx").scores(audio)
        mos = UTMOS(root / "UTMOS22-strong-mlx").score(audio)
    print(json.dumps({"campplus": embedding.tolist(), "emotion2vec": scores, "UTMOS": [mos]},
                     indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main(pathlib.Path(sys.argv[1]) / "zealerx")
