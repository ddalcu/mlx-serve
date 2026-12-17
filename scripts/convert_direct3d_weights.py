#!/usr/bin/env python3
"""Convert wushuang98/Direct3D-V3-1.1 (+ its DINOv3 ViT-H+/16) into the pack mlx-serve's `direct3d` plugin loads.

USER-RUN (needs mlx + the upstream checkpoints). Not run in CI.

Source: the Hugging Face repo (`shape_transformers_{512,1024,1536}/{config.json,model.safetensors}`, F32,
`model_index.json`) and `facebook/dinov3-vith16plus-pretrain-lvd1689m` (`--dino`).

Produces the same layout with the encoder bundled, so the reference pipeline loads the bf16 pack as is:

    <out>/model_index.json                     image_encoder "./dinov3"
    <out>/shape_transformers_<res>/config.json + model.safetensors
    <out>/dinov3/config.json + model.safetensors (bf16)
    <out>/LICENSE (MIT, Direct3D-V3), <out>/dinov3/LICENSE.md (DINOv3 License)

Presets (`--bits`): 16 = every float bf16 (the reference's `inference_dtype`); 8 = the DiT blocks' and decoder's
linears affine 8-bit g64 (the patch, time and output layers and DINOv3 stay bf16).

Usage:
    python3 scripts/convert_direct3d_weights.py <d3v3> <dinov3> <out> --bits {16,8}
"""

import argparse
import json
import os
import shutil

import mlx.core as mx

GROUP_SIZE = 64
KEEP = ("x_embedder.", "t_embedder.", "decoder.input_proj.", "decoder.final_layer.")


def quantizable(name, w):
    return (name.endswith(".weight") and w.ndim == 2 and not name.startswith(KEEP)
            and w.shape[1] % GROUP_SIZE == 0 and w.shape[0] >= GROUP_SIZE)


def convert(src, dst, bits):
    out = {}
    for name, w in mx.load(src).items():
        w = w.astype(mx.bfloat16) if mx.issubdtype(w.dtype, mx.floating) else w
        if bits == 8 and quantizable(name, w):
            q, s, b = mx.quantize(w, group_size=GROUP_SIZE, bits=8)
            stem = name[: -len("weight")]
            out[stem + "weight"], out[stem + "scales"], out[stem + "biases"] = q, s, b
        else:
            out[name] = w
    mx.save_safetensors(dst, out, metadata={"format": "mlx"})
    return len(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dino")
    ap.add_argument("out")
    ap.add_argument("--bits", type=int, choices=(16, 8), default=16)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    index = json.load(open(os.path.join(a.src, "model_index.json")))
    for key, folder in index.items():
        if not key.startswith("shape_transformers_"):
            continue
        os.makedirs(os.path.join(a.out, folder), exist_ok=True)
        shutil.copy(os.path.join(a.src, folder, "config.json"), os.path.join(a.out, folder, "config.json"))
        n = convert(os.path.join(a.src, folder, "model.safetensors"), os.path.join(a.out, folder, "model.safetensors"), a.bits)
        print(f"{folder}: {n} tensors", flush=True)
    os.makedirs(os.path.join(a.out, "dinov3"), exist_ok=True)
    for f in ("config.json", "LICENSE.md"):
        shutil.copy(os.path.join(a.dino, f), os.path.join(a.out, "dinov3", f))
    convert(os.path.join(a.dino, "model.safetensors"), os.path.join(a.out, "dinov3", "model.safetensors"), 16)
    index["image_encoder"] = "./dinov3"
    json.dump(index, open(os.path.join(a.out, "model_index.json"), "w"), indent=2)
    shutil.copy(os.path.join(a.src, "LICENSE"), os.path.join(a.out, "LICENSE"))
    shutil.copy(os.path.join(a.src, "config.json"), os.path.join(a.out, "config.json"))
    print(f"wrote {a.out}", flush=True)


if __name__ == "__main__":
    main()
