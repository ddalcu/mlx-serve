"""Dump teacher-forced logits from mlx-audio 0.6.5 for the Zig fish_drama3 parity test.

Run with a local MLX pack and an output .safetensors path. No model download.
"""
import sys

import mlx.core as mx
from mlx_audio.tts.utils import load_model

mx.random.seed(123)
model = load_model(sys.argv[1])
prompt, system = model.build_frames([], [], "The garden stays open until sunset.")
cache = model.backbone.make_cache(), model.tower.make_cache()
model._prefill(prompt, cache, 0, system)
hidden = model._prefill(prompt, cache, system, len(prompt))
result = {"prompt": prompt}
frame = prompt[None, -1:]
for step in range(4):
    result[f"hidden{step}"] = hidden.astype(mx.float32)
    logits = model.semantic_head(hidden[:, 0]).astype(mx.float32)
    result[f"semantic{step}"] = logits
    c0 = mx.argmax(logits[:, :4096], axis=-1)[:, None].astype(mx.int32)
    heads = []

    def sample(scores):
        heads.append(scores.astype(mx.float32))
        return mx.argmax(scores[:, 0], axis=-1)[:, None].astype(mx.int32)

    codes = model.tower.residual_codes(hidden, c0, mx.ones((1, 1), mx.bool_),
                                       frame, cache[1], sample)
    frame = mx.concatenate([c0 + model.semantic_begin, *codes], axis=-1)[:, None, :]
    result[f"frame{step}"] = frame
    result[f"heads{step}"] = mx.concatenate(heads, axis=1)
    hidden = model.backbone.model(None, cache=cache[0], input_embeddings=model._embed(frame))
    mx.eval(result, hidden)
    print(step, frame.tolist(), flush=True)
# Cross the server's prefill window with a voice reference followed by a prior turn.
codes = (mx.arange(2630, dtype=mx.int32) * 317 % 4096).reshape(263, 10).T
prompt, system = model.build_frames([("A recording.", codes)], [("Hello.", codes[:, :3])],
                                     "<|speaker:1|> [laughs] Hello again!")
cache = model.backbone.make_cache(), model.tower.make_cache()
model._prefill(prompt, cache, 0, system)
hidden = model._prefill(prompt, cache, system, len(prompt))
result["context"] = prompt
result["conditioned"] = model.semantic_head(hidden[:, 0]).astype(mx.float32)
# Three independent reference segments, including a transcript completed by the caller.
bank = [(f"<|speaker:{i}|> {words}", codes[:, i:i+3])
        for i, words in enumerate(("Ready.", "Here we are.", "Good evening."))]
result["bank"], _ = model.build_frames(bank, [], "<|speaker:2|> [very happy, slow] Hello!")
mx.save_safetensors(sys.argv[2], result)
