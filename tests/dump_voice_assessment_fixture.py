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


def reference(root, count, rate):
    i = np.arange(count, dtype=np.int64)
    samples = (((i * 44243) ^ (i * i * 17)) % 32768 - 16384).astype(np.int16)
    with tempfile.TemporaryDirectory() as folder:
        audio = str(pathlib.Path(folder) / "broadband.wav")
        sf.write(audio, samples, rate, subtype="PCM_16")
        embedding = CAMPPlus(root / "campplus-mlx").embedding(audio)
        scores = Emotion2vec(root / "emotion2vec_plus_large-mlx").scores(audio)
        mos = UTMOS(root / "UTMOS22-strong-mlx").score(audio)
    return {"campplus": embedding.tolist(), "emotion2vec": scores, "UTMOS": [mos]}


if __name__ == "__main__":
    root = pathlib.Path(sys.argv[1]) / "zealerx"
    if "--extended" in sys.argv:
        # 49 and 2 transformer frames, then 249 and 250. Both long clips cross two CAM++ segment boundaries.
        result = [dict(samples=n, **reference(root, n, 16000)) for n in (16000, 720, 80000, 80320)]
    else:
        result = reference(root, 24000, 24000)
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
