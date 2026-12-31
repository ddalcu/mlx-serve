# /// script
# dependencies = ["mlx", "numpy", "onnx"]
# ///
"""Convert the official Supertonic 3 ONNX *weights* to native MLX safetensors.

hf download supertone-oss-archive/supertonic-3 --revision aafc6e32416a594460b32413efc49d7fe4ce6d46 --include 'onnx/*' --include 'voice_styles/*.json' --include LICENSE --local-dir /tmp/s3
uv run tests/convert_supertonic_weights.py /tmp/s3 ~/.mlx-serve/models/local/Supertonic-3-8bit
"""
import argparse
import json
import shutil
import unicodedata
from pathlib import Path

import mlx.core as mx
import numpy as np
import onnx
from onnx import numpy_helper


def extract(path):
    graph = onnx.load(path).graph
    # The exporter transposes linear weights and assigns generated MatMul
    # names. Recover their original names from the corresponding bias.
    bias = {key: value for n in graph.node if n.op_type == "Add"
            for key, value in (n.input, n.input[::-1]) if value.endswith(".bias")}
    linear = {n.input[1]: bias[n.output[0]][:-4] + "weight" for n in graph.node
              if n.op_type == "MatMul" and n.output[0] in bias}
    aliases = {
        "onnx::Conv_1441": "tts.ae.decoder.embed.weight",
        "onnx::Conv_1442": "tts.ae.decoder.embed.bias",
        "onnx::PRelu_1506": "tts.ae.decoder.head.slope",
        "/vector_estimator/vector_field/time_encoder/sinusoidal/Constant_3_output_0": "tts.ttl.vector_field.freq",
    }
    for t in graph.initializer:
        name = aliases.get(t.name, linear.get(t.name, t.name)).removeprefix("vector_estimator.")
        if not name.startswith("tts.") or name.endswith((".increments", ".normalizer.scale")):
            continue
        w = numpy_helper.to_array(t)
        if t.name in linear:
            w = w.T
        elif name.endswith(".weight") and w.ndim == 3:
            # Pointwise convolutions and the causal three-tap head become
            # quantized linears. Depthwise kernels stay channels-last.
            w = w.transpose(0, 2, 1)
            if w.shape[1] == 1 or name.endswith(".layer1.net.weight"):
                w = w.reshape(w.shape[0], -1)
        elif name.endswith((".gamma", ".latent_std", ".latent_mean", ".text_special_token", ".sentence_token")):
            w = w.transpose(0, 2, 1)
        yield name.removeprefix("tts."), w


def tokenizer(source):
    # Collapse NFKD plus the published Unicode index into a single lookup.
    # Each BMP entry stores its offset into the flat token vector below.
    index = json.loads(source.read_text())
    offsets, tokens = [0], []
    for cp in range(65536):
        normalized = unicodedata.normalize("NFKD", chr(cp))
        ids = [index[ord(c)] for c in normalized if ord(c) < len(index)]
        if ids and min(ids) >= 0:
            tokens.extend(ids)
        offsets.append(len(tokens))
    return np.array(offsets, "<u4").tobytes() + np.array(tokens, "<u2").tobytes()


def convert(src, dest, precision):
    if (dest / "model.safetensors").exists():
        raise FileExistsError(f"Pack already exists: {dest}")
    weights = {}
    for part in ("duration_predictor", "text_encoder", "vector_estimator", "vocoder"):
        for name, w in extract(src / "onnx" / f"{part}.onnx"):
            x = mx.array(np.ascontiguousarray(w))
            if precision == "8bit" and w.ndim == 2 and name.endswith(".weight") and w.shape[1] % 64 == 0 and "char_embedder" not in name:
                q, s, b = mx.quantize(x, group_size=64, bits=8)
                weights[name] = q
                weights[name[:-6] + "scales"] = s.astype(mx.float16)
                weights[name[:-6] + "biases"] = b.astype(mx.float16)
            elif (precision == "bf16" and w.ndim >= 2) or (precision == "8bit" and "char_embedder" in name):
                weights[name] = x.astype(mx.bfloat16)
            else:
                weights[name] = x
    for p in sorted((src / "voice_styles").glob("[FM][1-5].json")):
        style = json.loads(p.read_text())
        for key in ("style_dp", "style_ttl"):
            weights[f"voices.{p.stem}.{key}"] = mx.array(style[key]["data"], mx.float32).reshape(style[key]["dims"])
    if "voices.F1.style_dp" not in weights:
        raise ValueError("Missing voice_styles/F1.json")
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src / "LICENSE", dest / "LICENSE")
    (dest / "tokenizer.bin").write_bytes(tokenizer(src / "onnx/unicode_indexer.json"))
    (dest / "config.json").write_text(json.dumps({
        "model_type": "supertonic", "version": 3, "sample_rate": 44100,
        "precision": precision, "source": "supertone-oss-archive/supertonic-3",
        "modifications": "Converted to channels-last MLX with fused head weights and precomputed Unicode mapping.",
        **({"quantization": {"bits": 8, "group_size": 64}} if precision == "8bit" else {}),
    }, indent=2) + "\n")
    mx.save_safetensors(str(dest / "model.partial.safetensors"), weights)
    (dest / "model.partial.safetensors").replace(dest / "model.safetensors")
    print(dest, len(weights), (dest / "model.safetensors").stat().st_size, "bytes")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument("--precision", choices=("8bit", "bf16", "fp32"), default="8bit")
    args = p.parse_args()
    convert(args.source, args.destination, args.precision)
