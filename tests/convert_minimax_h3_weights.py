#!/usr/bin/env python3
"""Convert MiniMax-H3 bf16 releases into an mlx-serve 8-bit model directory.

Produces the layout `minimax_h3.GenPaths` wants, as ONE self-contained model
dir — which also fixes the upstream split where the weights live in
`Comfy-Org/MiniMax-H3` but the tokenizer only exists in `MiniMaxAI/MiniMax-H3`:

    <out>/
      config.json                 model_type minimax_h3, so discovery can
                                  classify it WITHOUT a configless-repo probe
      transformer.safetensors     8-bit affine
      text_encoder.safetensors    8-bit affine
      video_vae.safetensors       copied verbatim (fp16, ~5 GB)
      audio_vae.safetensors       copied verbatim (fp32, ~0.6 GB)
      tokenizer.json / vocab.json / merges.txt / tokenizer_config.json
      README.md                   card with base_model_relation: quantized

Quantization is MLX affine (group_size 64), i.e. exactly what `MfLinear`
already solves geometry for, so the output loads through the SAME path as the
bf16 files with no loader change.

WHAT IS NOT QUANTIZED, and why it is an explicit list rather than a shape rule:
a shape-based "is this a linear?" test happily packs `embed_tokens.weight` and
`visual.pos_embed.weight`, which are read with `take_axis` — the gather then
returns packed uint32 garbage. Lookup tables are the one case shape cannot
decide. The checkpoint's fp32 islands (patch projections, output heads, time
embedder, rope inv_freq) are also kept dense: they are small, and narrowing a
distilled model's conditioning path is the MageFlow precision class.

Memory: source tensors are read LAZILY one at a time, so the 62 GB DiT never
lands in RAM; peak is roughly the size of the output being accumulated.

MiniMax ships TWO checkpoints — FL2VA (first/last-frame conditioning) and
REF2VA (reference images / videos / audio). They share this layout and differ
only in the DiT file and what `config.json` declares, so `--partition` selects
which one is being built; nothing downstream branches on the file NAME.

Usage:
    uv run --with mlx --with safetensors --with numpy \
        tests/convert_minimax_h3_weights.py \
        --src ~/claude-tmp/h3-build/src \
        --tokenizer ~/claude-tmp/h3-build/src_orig/FL2VA/processor \
        --out ~/.mlx-serve/models/ddalcu/MiniMax-H3-FL2VA-MLX-Serve-8bit

    # MiniMax-H3-Image: the `MiniMaxAI/MiniMax-H3-Image` snapshot (transformer/, vae/,
    # pdd_*, tokenizer/, LICENSE; its text_encoder/ is H3's, cloned from an H3 pack)
    uv run --with mlx tests/convert_minimax_h3_weights.py --partition image --bits 4 \\
        --src <MiniMax-H3-Image snapshot> \\
        --reuse-from ~/.mlx-serve/models/ddalcu/MiniMax-H3-FL2VA-MLX-Serve-4bit \\
        --out ~/.mlx-serve/models/ddalcu/MiniMax-H3-Image-MLX-Serve-4bit

    # the reference-conditioning checkpoint
    uv run --with mlx --with safetensors --with numpy \
        tests/convert_minimax_h3_weights.py --partition ref2va \
        --src ~/claude-tmp/h3-build/src \
        --tokenizer ~/claude-tmp/h3-build/src_orig/REF2VA/processor \
        --out ~/.mlx-serve/models/ddalcu/MiniMax-H3-REF2VA-MLX-Serve-8bit

    # Realita: put MiniMaxAI/MiniMax-H3 LICENSE in the snapshot root, or use
    # --reuse-from <converted H3 pack> with only transformer_realita/ downloaded.
    uv run --with mlx tests/convert_minimax_h3_weights.py --partition realita \
        --src <sensenova/SenseNova-Realita-V1.0 snapshot> --out <pack>

    # FastH3 Omni: FastVideo's 8-step PDD student of the REF2VA DiT, read from
    # its diffusers release; everything else is cloned from an H3 pack
    uv run --with mlx tests/convert_minimax_h3_weights.py --partition omni \
        --src <FastVideo/FastVideo-FastH3-Omni-8-Step-V1 snapshot> \
        --reuse-from ~/.mlx-serve/models/ddalcu/MiniMax-H3-REF2VA-MLX-Serve-8bit \
        --out ~/.mlx-serve/models/ddalcu/FastH3-Omni-MLX-Serve-8bit

    # HyperFlow H3 Flash REF2VA: Video Rebirth's pruned, low-rank, two-time
    # 6-step derivative, read from its Q8_0 GGUF; everything else is cloned
    uv run --with mlx --with numpy --with gguf tests/convert_minimax_h3_weights.py \
        --partition flash-ref2va \
        --src <VideoRebirthAI/hyperflow-h3-flash>/ref2va_gguf/minimax_h3_ref2va_hyperflow_flash_14b-Q8_0.gguf \
        --reuse-from ~/.mlx-serve/models/ddalcu/MiniMax-H3-REF2VA-MLX-Serve-8bit \
        --out ~/.mlx-serve/models/ddalcu/HyperFlow-H3-Flash-REF2VA-MLX-Serve-8bit

    # HyperFlow H3 Flash FL2VA (first/last keyframes): the same, from fl2va_gguf/
    uv run --with mlx --with numpy --with gguf tests/convert_minimax_h3_weights.py \
        --partition flash-fl2va \
        --src <VideoRebirthAI/hyperflow-h3-flash>/fl2va_gguf/minimax_h3_fl2va_hyperflow_flash_14b-Q8_0.gguf \
        --reuse-from ~/.mlx-serve/models/ddalcu/MiniMax-H3-FL2VA-MLX-Serve-8bit \
        --out ~/.mlx-serve/models/ddalcu/HyperFlow-H3-Flash-FL2VA-MLX-Serve-8bit
"""

import argparse
import glob
import json
import os
import shutil
import subprocess
import time

import mlx.core as mx

GROUP_SIZE = 64
BITS = 8  # default; --bits 4 builds the small pack (compute-neutral under
          # dq-gemm — the DiT is GEMM-bound — so 4-bit buys FOOTPRINT: DiT
          # resident ~11 GB after AdaLN precompute, pack ~38 GB vs 69)

# Substrings that must NEVER be quantized. Two classes:
#   * GATHERED tables (read with take_axis, not a matmul) — packing them is
#     silent garbage, and shape cannot tell them from a linear.
#   * the checkpoint's own fp32 islands and learned token buffers.
NEVER_QUANTIZE = (
    "embed_tokens",          # gathered
    "pos_embed",             # gathered
    "register_tokens",       # learned buffer
    "mask_token",            # learned buffer
    "rope.inv_freq",         # fp32 island
    "time_embedder",         # fp32 island
    "video_patch_proj",      # fp32 island
    "audio_patch_proj",      # fp32 island
    "final_layer.video_out",  # fp32 island
    "final_layer.audio_out",  # fp32 island
    "latents_mean",
    "latents_std",
)


def should_quantize(name, shape, dtype_str):
    if any(k in name for k in NEVER_QUANTIZE):
        return False
    if len(shape) != 2:
        return False
    if dtype_str not in ("BF16", "F16", "F32"):
        return False
    out_f, in_f = shape
    # group_size must divide the contraction dim, and a tiny matrix is not
    # worth the scale/bias overhead.
    if in_f % GROUP_SIZE != 0:
        return False
    return in_f >= 256 and out_f >= 256


DTYPE_NAME = {
    mx.bfloat16: "BF16", mx.float16: "F16", mx.float32: "F32",
}


# diffusers -> ComfyUI module roots, as FastVideo's own Comfy export renames them
# (FastVideo/FastH3-Omni-Comfy `conversion/convert_omniref_comfy.py`).
FASTVIDEO_ROOTS = {
    "proj_in": "video_patch_proj", "audio_proj_in": "audio_patch_proj",
    "context_embedder": "condition_proj", "proj_out": "final_layer.video_out",
    "audio_proj_out": "final_layer.audio_out", "norm_out.linear": "final_layer.adaln_proj.linear",
    "norm_out.norm": "final_layer.norm", "time_embedder.linear_1": "time_embedder.proj_in",
    "time_embedder.linear_2": "time_embedder.proj_out",
}


def comfy_name(name):
    for before in sorted(FASTVIDEO_ROOTS, key=len, reverse=True):
        if name.startswith(before + "."):
            return FASTVIDEO_ROOTS[before] + name[len(before):]
    name = name.replace("token_refiner.refiner_blocks.", "token_refiner.blocks.")
    if name.startswith("transformer_blocks."):
        name = "blocks." + name[len("transformer_blocks."):]
    return (name.replace(".attn.norm_q.", ".attn.q_norm.").replace(".attn.norm_k.", ".attn.k_norm.")
            .replace(".attn.to_out.0.", ".attn.out_proj.").replace(".ff.net.2.", ".mlp.fc2.")
            .replace(".ff.net.0.proj.", ".mlp.fc1."))


def load_shards(directory):
    paths = sorted(glob.glob(os.path.join(directory, "*.safetensors")))
    for index in glob.glob(os.path.join(directory, "*.safetensors.index.json")):
        with open(index) as f:
            expected = set(json.load(f)["weight_map"].values())
        actual = {os.path.basename(path) for path in paths}
        if actual != expected:
            raise SystemExit(f"unexpected or missing shards in {directory}: {sorted(expected ^ actual)}")
    if not paths:
        raise SystemExit(f"no safetensors in {directory}")
    tensors = {}
    for path in paths:
        shard = mx.load(path)
        if tensors.keys() & shard.keys():
            raise SystemExit(f"duplicate tensors in {path}")
        tensors.update(shard)
    return tensors


def realita_text_encoder(directory):
    # Realita reads hidden_states[50], before the final norm, exactly where H3 stops.
    out = {}
    for key, tensor in load_shards(directory).items():
        name = key.replace("model.visual.", "visual.").replace("model.language_model.", "model.")
        if name in ("lm_head.weight", "model.norm.weight"):
            continue
        if name.startswith("model.layers.") and int(name.split(".")[2]) >= CONFIG["text_encoder"]["layers"]:
            continue
        out[name] = tensor
    return out


def realita_vae(directory, audio):
    with open(os.path.join(directory, "config.json")) as f:
        cfg = json.load(f)
    src = load_shards(directory)
    out = {name: mx.array(cfg[name], dtype=mx.float32) for name in ("latents_mean", "latents_std")}
    for k, v in src.items():
        if audio:
            if k.endswith(".weight_g"):
                continue
            if k.endswith(".weight_v"):
                k = k[:-2]
                v = v * (src[k + "_g"] / mx.sqrt(mx.sum(v * v, axis=tuple(range(1, v.ndim)), keepdims=True)))
        else:
            k = (k.replace("decoder.proj_in.", "decoder.x_embedder.").replace(".attn.to_out.0.", ".attn.to_out.")
                 .replace("encoder.down_blocks.", "encoder.down.").replace(".resnets.", ".block.")
                 .replace(".downsamplers.0.", ".downsample.").replace(".conv_shortcut.", ".nin_shortcut.")
                 .replace(".ff.net.0.proj.", ".ff.w1.").replace(".ff.net.2.", ".ff.w2."))
            if ".attn.to_k." in k or ".attn.to_v." in k:
                continue
            if ".attn.to_q." in k:
                # The video decoder interleaves QKV per head, unlike the DiT.
                heads = cfg["decoder_num_attention_heads"]
                qkv = [src[k.replace(".to_q.", f".to_{p}.")].reshape(heads, -1) for p in "qkv"]
                v = mx.concatenate(qkv, axis=1).reshape(-1, *v.shape[1:])
                k = k.replace(".to_q.", ".to_qkv.")
            if ".ff.w1." in k:
                v = mx.concatenate(mx.split(v, 2)[::-1])
        out[k] = v
    return out


def fastvideo_dit(dit_dir, *, realita=False):
    """A FastVideo diffusers DiT as the lazy Comfy-named tensors this engine
    reads: Q/K/V fused in that order, SwiGLU halves swapped from (value, gate)
    to (gate, value) and RoPE inverse frequencies generated. Every other tensor
    is consumed, the PDD head banks and the VSA `to_gate_compress` projections
    included."""
    cfg = json.load(open(os.path.join(dit_dir, "config.json")))
    src = load_shards(dit_dir)
    out = {}
    for k in sorted(src):
        if ".attn.to_k." in k or ".attn.to_v." in k:
            continue
        if ".attn.to_q." in k:
            qkv = [src[k.replace(".to_q.", f".to_{p}.")] for p in "qkv"]
            out[comfy_name(k).replace(".attn.to_q.", ".attn.qkv_proj.")] = mx.concatenate(qkv, axis=0)
        elif ".ff.net.0.proj." in k:
            half = src[k].shape[0] // 2
            out[comfy_name(k)] = mx.concatenate([src[k][half:], src[k][:half]], axis=0)
        else:
            out[comfy_name(k)] = src[k]
    gates = sum(".to_gate_compress." in k for k in src)
    fused_away = 2 * (cfg["num_layers"] + cfg["num_refiner_layers"])  # to_k, to_v
    if gates != (0 if realita else cfg["num_layers"]) or len(src) != len(out) + fused_away:
        raise SystemExit(f"unexpected diffusers DiT key set ({len(src)} source, {len(out)} mapped)")
    half = cfg["rope_freq_dim"]
    out["rope.inv_freq"] = 1.0 / (cfg["rope_theta"] ** (mx.arange(0, 2 * half, 2, dtype=mx.float32) / (2 * half)))
    return out


# HyperFlow H3 Flash (`hyperflow_h3_flash/schedule.py`): the raw sigma grids by step count, shifted per modality at
# sampling time; the GGUF stores only the 6-step grid, already shifted by the video shift.
FLASH_GRIDS = {
    "4": [1.0, 0.681872, 0.205019, 0.036496, 0.0],
    "6": [1.0, 0.825217, 0.471725, 0.147401, 0.049626, 0.015517, 0.0],
    "8": [1.0, 0.931506, 0.839236, 0.703462, 0.5, 0.296538, 0.160764, 0.068494, 0.0],
}
# Low-rank ranks are kept at multiples of this (the release's own `RANK_MULTIPLE`), so `up` quantizes at group 64.
RANK_MULTIPLE = 64


class FlashGguf:
    """A HyperFlow H3 Flash GGUF (stable-diffusion.cpp layout, ComfyUI names) as the lazy name -> mx.array map
    `convert_file` drains: each tensor is dequantized when popped, low-rank factors are trimmed of the zero rank
    padding the GGUF adds (to multiples of `RANK_MULTIPLE`), and the schedule and gate scalars move to config.json."""

    def __init__(self, path):
        import numpy as np
        from gguf import GGUFReader
        from gguf.quants import dequantize
        self.np, self.dequantize = np, dequantize
        self.reader = GGUFReader(path)
        self.tensors = {t.name: t for t in self.reader.tensors}
        self.gate = float(self._f32("hyperflow_gate")[0])
        stored = self._f32("hyperflow_sigmas")
        shifted = [12.0 * s / (1.0 + 11.0 * s) for s in FLASH_GRIDS["6"]]
        if len(stored) != len(shifted) or max(abs(a - b) for a, b in zip(stored, shifted)) > 1e-6:
            raise SystemExit(f"GGUF hyperflow_sigmas {list(stored)} is not the 6-step grid at shift 12")
        self.ranks = {}
        for name in self.tensors:
            if name.endswith(".down.weight"):
                base = name[: -len(".down.weight")]
                self.ranks[base] = self._rank(base)
        self.time_embed_dim = int(self.tensors["time_embedder.proj_out.weight"].shape[1])
        self.layers = 1 + max(int(n.split(".")[1]) for n in self.tensors if n.startswith("blocks."))

    def _f32(self, name):
        t = self.tensors[name]
        return self.dequantize(t.data, t.tensor_type).reshape(-1)

    def _full(self, name):
        t = self.tensors[name]
        return self.dequantize(t.data, t.tensor_type).reshape([int(d) for d in reversed(t.shape)])

    def _rank(self, base):
        down, up = self._full(base + ".down.weight"), self._full(base + ".up.weight")
        used = self.np.flatnonzero(self.np.any(down != 0, axis=1) | self.np.any(up != 0, axis=0))
        rank = -(-(int(used[-1]) + 1) // RANK_MULTIPLE) * RANK_MULTIPLE
        if self.np.any(down[rank:] != 0) or self.np.any(up[:, rank:] != 0):
            raise SystemExit(f"{base}: padding past rank {rank} is not zero")
        return rank

    def keys(self):
        return [n for n in self.tensors if not n.startswith("hyperflow_")]

    def pop(self, name):
        arr = self._full(name)
        t = self.tensors.pop(name)
        base = name.rsplit(".", 1)[0]
        if name.endswith(".down.weight"):
            arr = arr[: self.ranks[base[: -len(".down")]]]
        elif name.endswith(".up.weight"):
            arr = arr[:, : self.ranks[base[: -len(".up")]]]
        out = mx.array(self.np.ascontiguousarray(arr))
        # Q8_0 dequantizes to fp32 and is requantized from it; the GGUF's dense tensors keep their own dtype.
        return out.astype(mx.float32 if t.tensor_type.name == "F32" else mx.bfloat16)


def convert_file(src_path, dst_path, label, tensors=None):
    t0 = time.time()
    out = {}
    n_q = n_d = 0
    q_bytes = d_bytes = 0
    # mx.load mmaps and returns LAZY arrays, so the 62 GB source never lands in
    # RAM as a whole. (safetensors' numpy framework cannot represent bfloat16 at
    # all — `data type 'bfloat16' not understood` — so this is not just faster,
    # it is the only path that reads these files.)
    if tensors is not None:
        src = tensors
    else:
        src = fastvideo_dit(src_path) if os.path.isdir(src_path) else mx.load(src_path)
    keys = list(src.keys())
    for i, k in enumerate(keys):
        arr = src.pop(k)
        dtype_str = DTYPE_NAME.get(arr.dtype, str(arr.dtype))
        if should_quantize(k, list(arr.shape), dtype_str):
            # mx.quantize returns (packed uint32, scales, biases) — the exact
            # affine triple MfLinear solves bits/group_size from.
            w, scales, biases = mx.quantize(arr, group_size=GROUP_SIZE, bits=BITS)
            mx.eval(w, scales, biases)
            base = k.rsplit(".", 1)[0]
            out[k] = w
            out[base + ".scales"] = scales
            out[base + ".biases"] = biases
            n_q += 1
            q_bytes += w.nbytes + scales.nbytes + biases.nbytes
        else:
            mx.eval(arr)
            out[k] = arr
            n_d += 1
            d_bytes += arr.nbytes
        del arr
        if (i + 1) % 100 == 0:
            print(f"  [{label}] {i+1}/{len(keys)}  "
                  f"{(q_bytes+d_bytes)/1e9:.1f} GB so far", flush=True)
    mx.save_safetensors(dst_path, out, metadata={
        "quantization": f"affine {BITS}-bit g{GROUP_SIZE}",
        "quantized_tensors": str(n_q),
        "dense_tensors": str(n_d),
        # Section III.2 of the MiniMax H3 Community License: modified files must
        # carry a prominent notice that they were modified. The sidecar
        # MODIFICATIONS.md is the human-readable copy; this travels INSIDE the
        # file, so it survives being moved out of the directory.
        "modified_from": PARTITIONS[CONFIG["partition"]]["upstream"],
        "modified_by": "mlx-serve tests/convert_minimax_h3_weights.py",
        "modification": f"quantized to MLX affine {BITS}-bit group size {GROUP_SIZE}",
        "license": PARTITIONS[CONFIG["partition"]].get("license", "MiniMax H3 Community License Agreement"),
    })
    total = (q_bytes + d_bytes) / 1e9
    print(f"  [{label}] {n_q} quantized / {n_d} dense -> {total:.1f} GB "
          f"in {time.time()-t0:.0f}s", flush=True)
    return total


# Per-partition facts. The DiT filename and the declared task list are the ONLY
# things that differ; the text encoder, both VAEs and every geometry number are
# shared, which is why one converter builds both.
PARTITIONS = {
    "fl2va": {
        "dit_file": "minimax_h3_fl2va_bf16.safetensors",
        "tasks": ["t2va", "fl2va"],
        "upstream": "MiniMaxAI/MiniMax-H3 (FL2VA)",
        "title": "MiniMax-H3 FL2VA",
        "blurb": "Text-to-audio-video with optional first/last-frame conditioning.",
    },
    "ref2va": {
        "dit_file": "minimax_h3_ref2va_bf16.safetensors",
        "tasks": ["t2va", "ref2va"],
        "upstream": "MiniMaxAI/MiniMax-H3 (REF2VA)",
        "title": "MiniMax-H3 REF2VA",
        "blurb": ("Text-to-audio-video conditioned on reference images, videos "
                  "and audio, for character / style / scene continuity."),
    },
    "realita": {
        "dit_file": "transformer_realita",
        "tasks": ["refa2v", "ref2va", "refa2va"],
        "upstream": "sensenova/SenseNova-Realita-V1.0",
        "base_model": "sensenova/SenseNova-Realita-V1.0",
        "title": "SenseNova-Realita V1.0",
        "blurb": "Four-step portrait animation with native speech, a reference voice or a driving soundtrack.",
        "tags": "- image-text-to-video",
    },
    "omni": {
        "dit_file": "transformer_ref",
        "tasks": ["ref2va"],
        "upstream": "FastVideo/FastVideo-FastH3-Omni-8-Step-V1",
        "base_model": "FastVideo/FastVideo-FastH3-Omni-8-Step-V1",
        "title": "FastH3 Omni",
        "blurb": ("FastVideo's 8-step distillation of MiniMax-H3 REF2VA: video with "
                  "a matching stereo soundtrack from a prompt and ordered image, "
                  "video and audio references, in eight transformer forwards. It needs "
                  "at least one image or video reference and runs exactly 8 steps."),
        "tags": "- image-text-to-video",
        "extra": ("* The DiT is read from FastVideo's diffusers release: modules "
                  "renamed to ComfyUI's MiniMax-H3 names, Q/K/V fused and the SwiGLU "
                  "input halves reordered to (gate, value). All 32 PDD output heads "
                  "and the sparse-attention `to_gate_compress` projections are kept.\n"),
    },
    # MiniMax-H3-Image: the H3 DiT without its audio stream, a 6-step PDD student, its own 2D image VAE, and the H3
    # text encoder unchanged (cloned from an H3 pack). Built by `build_image`, not the video flow below.
    "image": {
        "tasks": ["t2i", "edit"],
        "upstream": "MiniMaxAI/MiniMax-H3-Image",
        "license": "MiniMax-H3-Image Community License Agreement",
    },
    "flash-ref2va": {
        "dit_file": None,
        "tasks": ["t2va", "ref2va"],
        "upstream": "VideoRebirthAI/hyperflow-h3-flash (ref2va_gguf, Q8_0)",
        "base_model": "VideoRebirthAI/hyperflow-h3-flash",
        "quantized": ("* `transformer.safetensors` is QUANTIZED to MLX affine {bits}-bit, group size 64, from Video\n"
                      "  Rebirth's Q8_0 GGUF (dequantized first); its fp32 islands are left dense.\n"
                      "* `text_encoder.safetensors` is the `--reuse-from` pack's, quantized there from the original\n"
                      "  bfloat16 release at that pack's bits.\n"),
        "title": "HyperFlow H3 Flash REF2VA",
        "blurb": ("Video Rebirth's compressed few-step derivative of MiniMax-H3 REF2VA: one of 50 "
                  "blocks dropped, 114 linears low-rank factored, conditioned on the step's two "
                  "times (t, r). It samples 4, 6 (default) or 8 steps without guidance."),
        "extra": ("* The DiT is read from Video Rebirth's Q8_0 GGUF (stable-diffusion.cpp layout, "
                  "ComfyUI names): dequantized and requantized, the low-rank factors trimmed of the "
                  "GGUF's zero rank padding to multiples of 64, and the schedule and two-time gate "
                  "moved into `config.json`. The text encoder, VAEs and tokenizer are cloned from the `--reuse-from` H3 pack (the VAEs are byte-identical to the release's).\n"),
    },
    "flash-fl2va": {
        "dit_file": None,
        "tasks": ["t2va", "fl2va"],
        "upstream": "VideoRebirthAI/hyperflow-h3-flash (fl2va_gguf, Q8_0)",
        "base_model": "VideoRebirthAI/hyperflow-h3-flash",
        "title": "HyperFlow H3 Flash FL2VA",
        "blurb": ("Video Rebirth's compressed few-step derivative of MiniMax-H3 FL2VA: three of 50 "
                  "blocks dropped, 102 linears low-rank factored, conditioned on the step's two "
                  "times (t, r). Text-to-audio-video with optional first/last keyframes, 4, 6 "
                  "(default) or 8 steps without guidance."),
    },
}
PARTITIONS["flash-fl2va"].update({k: PARTITIONS["flash-ref2va"][k] for k in ("extra", "quantized")})

# Video Rebirth's compression: the base blocks it removed (the GGUF numbers the rest from 0).
FLASH_DROPPED = {"flash-ref2va": [9], "flash-fl2va": [6, 21, 22]}
BASE_LAYERS = 50

IMAGE_NOTICE = (
    "MiniMax-H3-Image is licensed under the MiniMax-H3-Image Community License Agreement, "
    "Copyright © 2026 MiniMax. All Rights Reserved.\n"
)

IMAGE_MODIFICATIONS = """# Modifications to MiniMax-H3-Image

These files are MODIFIED versions of the MiniMax-H3-Image Works
(MiniMaxAI/MiniMax-H3-Image), redistributed under the MiniMax-H3-Image Community
License Agreement (see LICENSE and NOTICE).

Modified by: mlx-serve (https://github.com/ddalcu/mlx-serve)

What changed:

* `transformer.safetensors` is QUANTIZED from the original `transformer/`
  release to MLX affine {bits}-bit, group size 64. Each attention's fused
  Q/K/V rows are reordered from per-head interleaved to [q | k | v]. Its output
  head is replaced by the six per-step heads of `pdd_fused_heads.safetensors`,
  stacked as `final_layer.video_out` ([6 x 96, 5376]). Embeddings, the time embedder, the
  patch projection, the heads and the rope frequencies stay dense.
* `text_encoder.safetensors` is the MiniMax-H3 text encoder (which
  MiniMax-H3-Image uses unchanged), quantized to MLX affine and truncated to
  the 50 layers the DiT reads.
* `image_vae.safetensors` holds the original `vae/` tensors unmodified, plus
  `latents_mean` / `latents_std` copied from `vae/config.json`.
* The tokenizer files are byte-for-byte copies of `tokenizer/`.
* `config.json` is new, written by mlx-serve's converter; it carries the
  sampling grid of `pdd_config.json`.

No weights were retrained, distilled, pruned or otherwise altered beyond the
row reordering and numeric quantization described above.
"""

IMAGE_README = """---
license: other
license_name: minimax-h3-image-community-license-agreement
license_link: https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/blob/main/LICENSE
base_model: MiniMaxAI/MiniMax-H3-Image
base_model_relation: quantized
library_name: mlx
tags:
- mlx-serve
- text-to-image
- image-to-image
- image-editing
---

# MiniMax-H3-Image — MLX-Serve {bits}-bit

{bits}-bit affine (group size 64) conversion of MiniMaxAI/MiniMax-H3-Image for
[mlx-serve](https://github.com/ddalcu/mlx-serve), running natively on Apple
Silicon: text-to-image and editing with up to 16 reference images, in six
transformer forwards and no classifier-free guidance.

Self-contained: the DiT with its six per-step output heads, the MiniMax-H3 text
encoder (which the upstream release loads from MiniMaxAI/MiniMax-H3), the image
VAE and the tokenizer in one directory.

## Modifications

These are MODIFIED files: see MODIFICATIONS.md.

## License

Powered by MiniMax-H3-Image. Licensed under the MiniMax-H3-Image Community
License Agreement -- see LICENSE and NOTICE, both included here.

**Territorial restriction.** The Agreement defines the Applicable Territory as
worldwide EXCLUDING the European Union, the United Kingdom, the Republic of
Korea and the United States of America, and prohibits use, reproduction,
modification, distribution and display outside it. Check whether your
jurisdiction permits you to use these files before downloading them.
"""


def image_dit(src):
    """The MiniMax-H3-Image DiT as lazy tensors under the names this engine reads: the release's `transformer/` is
    in ComfyUI's MiniMax-H3 names but interleaves Q/K/V per head, which become the [q | k | v] blocks the engine
    splits; its single output head gives way to the six PDD heads, stacked."""
    out = {}
    for shard in sorted(glob.glob(os.path.join(src, "transformer", "*.safetensors"))):
        out.update(mx.load(shard))
    if any(k.startswith(("audio_patch_proj.", "final_layer.audio_out.")) for k in out):
        raise SystemExit("an image DiT with an audio stream: not the MiniMax-H3-Image release")
    cfg = json.load(open(os.path.join(src, "transformer", "config.json")))
    heads, hd = cfg["num_attention_heads"], cfg["attention_head_dim"]
    for k in [k for k in out if k.endswith(".attn.qkv_proj.weight")]:
        w = out[k]
        out[k] = w.reshape(heads, 3, hd, w.shape[-1]).transpose(1, 0, 2, 3).reshape(3 * heads * hd, w.shape[-1])
    heads = mx.load(os.path.join(src, "pdd_fused_heads.safetensors"))
    w, b = heads["video_out.weight"], heads["video_out.bias"]
    steps = len(json.load(open(os.path.join(src, "pdd_config.json")))["sigmas"]) - 1
    if w.shape[0] != steps or w.shape[1:] != out["final_layer.video_out.weight"].shape:
        raise SystemExit(f"PDD heads {w.shape} do not fit a {steps}-step grid on this DiT")
    out["final_layer.video_out.weight"] = w.reshape(-1, w.shape[-1])
    out["final_layer.video_out.bias"] = b.reshape(-1)
    return out


def build_image(args):
    """MiniMax-H3-Image -> `<out>/` with transformer, text_encoder (cloned from `--reuse-from`, an H3 pack: the image
    model uses the H3 encoder unchanged), image_vae, tokenizer, LICENSE, NOTICE, MODIFICATIONS.md, config.json."""
    src, out = os.path.expanduser(args.src), os.path.expanduser(args.out)
    if not args.reuse_from:
        raise SystemExit("--partition image needs --reuse-from <an H3 pack> for its text encoder")
    os.makedirs(out, exist_ok=True)
    te = os.path.join(out, "text_encoder.safetensors")
    if not os.path.exists(te):
        reuse = os.path.join(os.path.expanduser(args.reuse_from), "text_encoder.safetensors")
        print(f"[text_encoder] cloning from {reuse}", flush=True)
        if subprocess.run(["cp", "-c", reuse, te]).returncode != 0:
            shutil.copyfile(reuse, te)

    dit = os.path.join(out, "transformer.safetensors")
    if os.path.exists(dit):
        print("[transformer] exists, skipping", flush=True)
    else:
        convert_file(None, dit, "transformer", tensors=image_dit(src))

    vae = os.path.join(out, "image_vae.safetensors")
    if not os.path.exists(vae):
        vcfg = json.load(open(os.path.join(src, "vae", "config.json")))
        tensors = mx.load(os.path.join(src, "vae", "diffusion_pytorch_model.safetensors"))
        tensors["latents_mean"] = mx.array(vcfg["latents_mean"], dtype=mx.float32)
        tensors["latents_std"] = mx.array(vcfg["latents_std"], dtype=mx.float32)
        mx.save_safetensors(vae, tensors, metadata={
            "modified_from": "MiniMaxAI/MiniMax-H3-Image (vae/)",
            "modification": "latents_mean / latents_std added from vae/config.json",
            "license": PARTITIONS["image"]["license"],
        })
        print("[image_vae] written", flush=True)

    for fn in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"):
        shutil.copyfile(os.path.join(src, "tokenizer", fn), os.path.join(out, fn))
    shutil.copyfile(os.path.join(src, "LICENSE"), os.path.join(out, "LICENSE"))
    with open(os.path.join(out, "NOTICE"), "w") as f:
        f.write(IMAGE_NOTICE)
    with open(os.path.join(out, "MODIFICATIONS.md"), "w") as f:
        f.write(IMAGE_MODIFICATIONS.replace("{bits}", str(BITS)))
    with open(os.path.join(out, "README.md"), "w") as f:
        f.write(IMAGE_README.replace("{bits}", str(BITS)))
    cfg = {k: v for k, v in CONFIG.items() if k not in ("sigma_shift_scales", "fps")}
    cfg.update(model_type="minimax_h3_image", partition="image", tasks=PARTITIONS["image"]["tasks"],
               pdd_sigmas=json.load(open(os.path.join(src, "pdd_config.json")))["sigmas"])
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    print(f"\nDONE -> {out}", flush=True)
    return 0

CONFIG = {
    "model_type": "minimax_h3",
    "partition": "fl2va",
    "tasks": ["t2va", "fl2va"],
    "sigma_shift_scales": {"video": 12.0, "audio": 3.0},
    "fps": 24,
    "quantization": {"group_size": GROUP_SIZE, "bits": BITS, "mode": "affine"},
    # Geometry the engine asserts against; recorded so a future release with
    # different dims fails loudly at load instead of half-loading.
    "transformer": {
        "hidden_size": 5376, "num_layers": 50, "num_attention_heads": 56,
        "attention_head_dim": 128, "ffn_hidden_size": 14336,
        "latents_dim": 24, "audio_latents_dim": 32, "text_dim": 5120,
        "time_embed_dim": 2688, "rope_inv_freq_len": 16,
    },
    "text_encoder": {"hidden": 5120, "layers": 50, "heads": 64, "kv_heads": 8,
                     "head_dim": 128, "intermediate": 25600, "theta": 5000000.0},
}

NOTICE = (
    "MiniMax H3 is licensed under the MiniMax H3 Community License Agreement, "
    "Copyright \u00a9 2026 MiniMax. All Rights Reserved.\n"
)

QUANTIZED = """* `transformer.safetensors` and `text_encoder.safetensors` are QUANTIZED from
  the original bfloat16 releases to MLX affine {bits}-bit, group size 64. Gathered
  embedding tables and the checkpoint's fp32 islands (patch projections, output
  heads, time embedder, rope inverse frequencies) are left dense.
"""

# Section III.2 requires modified files to carry PROMINENT notices saying so.
# Quantizing the weights modifies them, so this ships alongside them and the
# same statement goes into each safetensors file's own metadata.
MODIFICATIONS = """# Modifications to MiniMax H3

These files are MODIFIED versions of the MiniMax H3 Works ({upstream}),
redistributed under the MiniMax H3 Community License Agreement (see LICENSE and
NOTICE).

Modified by: mlx-serve (https://github.com/ddalcu/mlx-serve)

What changed:

{quantized}{components}{extra}* `config.json` is new, written by mlx-serve's converter to describe the
  layout above. It is not from the original release.

No weights were retrained or distilled by the converter.
"""

COMPONENTS = """* `video_vae.safetensors` and `audio_vae.safetensors` are byte-for-byte copies
  of the originals, unmodified.
* The tokenizer files are byte-for-byte copies from `MiniMaxAI/MiniMax-H3`
  (`FL2VA/processor/`), relocated into this directory so the model is
  self-contained.
"""

REALITA_COMPONENTS = """* The DiT uses H3 tensor names, fused QKV and reordered SwiGLU halves.
* The text encoder retains the vision tower and layers 0–49 through the requested hidden state.
* The VAEs use the H3 layout with latent statistics and folded audio weight norms.
* The tokenizer is copied unchanged.
"""

README = """---
license: other
license_name: minimax-h3-community-license-agreement
license_link: https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE
base_model: {base_model}
base_model_relation: quantized
library_name: mlx
tags:
- mlx-serve
{tags}
- audio-video-generation
---

# {title} — MLX-Serve {bits}-bit

{bits}-bit affine (group size 64) conversion of {upstream} for
[mlx-serve](https://github.com/ddalcu/mlx-serve), running natively on Apple
Silicon.

{blurb}

{description}

{license}
"""

DESCRIPTION = """Self-contained: weights, both VAEs and the tokenizer in one directory. Upstream
splits these across `Comfy-Org/MiniMax-H3` (weights, no tokenizer) and
`MiniMaxAI/MiniMax-H3` (tokenizer).

Quantized: the DiT and text-encoder matmul weights. Kept dense: gathered
embedding tables, the checkpoint's fp32 islands (patch projections, output
heads, time embedder) and both VAEs.

Note that quantization here buys FOOTPRINT, not speed — the workload is
compute-bound at roughly 192,000 FLOPs per weight byte.

## Modifications

These are MODIFIED files. The transformer and text encoder are quantized to
{bits}-bit; see MODIFICATIONS.md for the full list. The VAEs and tokenizer are
unmodified copies."""

VIDEO_LICENSE = """## License

Powered by MiniMax H3. Licensed under the MiniMax H3 Community License
Agreement -- see LICENSE and NOTICE, both included here.

**Territorial restriction.** The Agreement defines the Applicable Territory as
worldwide EXCLUDING the European Union, the United Kingdom, the Republic of
Korea and the United States of America, and Section V.4 prohibits use,
reproduction, modification, distribution and display outside it. Check whether
your jurisdiction permits you to use these files before downloading them.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--partition", default="fl2va", choices=tuple(PARTITIONS),
                    help="which MiniMax checkpoint is being converted (default fl2va)")
    ap.add_argument("--bits", type=int, default=8, choices=(4, 8),
                    help="affine bits for every quantized linear (default 8)")
    ap.add_argument("--cpu", action="store_true",
                    help="quantize on the CPU stream (lets a conversion run while the GPU is busy)")
    ap.add_argument("--src", required=True, help="dir holding the Comfy-Org bf16 files (omni: the FastVideo snapshot)")
    ap.add_argument("--tokenizer", help="dir holding tokenizer.json (default: --reuse-from)")
    ap.add_argument("--reuse-from", help="an H3 pack to clone the text encoder, VAEs, tokenizer and LICENSE from")
    ap.add_argument("--out", required=True)
    ap.add_argument("--skip-existing", action="store_true", default=True)
    args = ap.parse_args()

    global BITS
    BITS = args.bits
    CONFIG["quantization"]["bits"] = BITS
    part = PARTITIONS[args.partition]
    CONFIG["partition"] = args.partition
    CONFIG["tasks"] = part["tasks"]
    if args.cpu:
        mx.set_default_device(mx.cpu)
    if args.partition == "image":
        return build_image(args)

    src = os.path.expanduser(args.src)
    out = os.path.expanduser(args.out)
    os.makedirs(out, exist_ok=True)
    if args.reuse_from:
        reuse = os.path.expanduser(args.reuse_from)
        for fn in ("text_encoder.safetensors", "video_vae.safetensors", "audio_vae.safetensors"):
            if not os.path.exists(os.path.join(out, fn)):
                print(f"[{fn}] cloning from {reuse}", flush=True)
                # APFS copy-on-write clone: instant, no space; a real copy elsewhere.
                if subprocess.run(["cp", "-c", os.path.join(reuse, fn), os.path.join(out, fn)]).returncode != 0:
                    shutil.copyfile(os.path.join(reuse, fn), os.path.join(out, fn))
    realita = args.partition == "realita"
    if realita:
        CONFIG["sigma_shift_scales"]["video"] = 5.0
    if realita and not args.reuse_from:
        args.tokenizer = args.tokenizer or os.path.join(src, "processor")
    if not (args.tokenizer or args.reuse_from):
        raise SystemExit("--tokenizer or --reuse-from is required")
    if args.partition == "omni":
        contract = json.load(open(os.path.join(src, "fastvideo_inference.json")))
        if (contract.get("video_scheduler_shift"), contract.get("audio_scheduler_shift")) != (12.0, 3.0):
            raise SystemExit("contract shifts differ from H3's 12/3; the engine samples on those")
        for key in ("pdd_steps", "pdd_step_indices", "grid_max_t", "attention_backend",
                    "vsa_sparsity", "vsa_tile_size", "vsa_ref_policy", "vsa_ref_keep_rate"):
            CONFIG[key] = contract[key]

    flash = None
    if args.partition.startswith("flash"):
        if not args.reuse_from:
            raise SystemExit("--reuse-from is required: Flash ships only its DiT")
        flash = FlashGguf(src)
        if flash.layers != BASE_LAYERS - len(FLASH_DROPPED[args.partition]):
            raise SystemExit(f"GGUF has {flash.layers} blocks; {args.partition} drops "
                             f"{FLASH_DROPPED[args.partition]} of {BASE_LAYERS}: wrong partition's GGUF?")
        CONFIG["transformer"].update(num_layers=flash.layers, time_embed_dim=flash.time_embed_dim)
        CONFIG["two_time"] = {"gate": flash.gate, "default_steps": 6, "sigma_grids": FLASH_GRIDS}
        CONFIG["dropped_blocks"] = FLASH_DROPPED[args.partition]
        CONFIG["lowrank_ranks"] = flash.ranks

    jobs = [
        ("transformer", src if flash else os.path.join(src, part["dit_file"]) if args.partition in ("omni", "realita")
         else f"{src}/diffusion_models/{part['dit_file']}",
         f"{out}/transformer.safetensors"),
        ("text_encoder", f"{src}/text_encoder" if realita else f"{src}/text_encoders/qwen3vl_32b_minimax_h3_bf16.safetensors",
         f"{out}/text_encoder.safetensors"),
    ]
    total = 0.0
    for label, s, d in jobs:
        # Destination first: the fetch driver DELETES each source once it has
        # been converted, so demanding a source for an output that already
        # exists makes every resumed run fail on the work it already finished.
        if args.skip_existing and os.path.exists(d):
            print(f"[{label}] exists, skipping", flush=True)
            total += os.path.getsize(d) / 1e9
            continue
        if not os.path.exists(s):
            raise SystemExit(f"missing source: {s}")
        print(f"[{label}] {s} -> {d}", flush=True)
        tensors = flash if label == "transformer" else None
        if realita:
            if label == "transformer":
                tensors = fastvideo_dit(s, realita=True)
            else:
                tensors = realita_text_encoder(s)
        total += convert_file(s, d, label, tensors)

    # VAEs are copied verbatim: 5.8 GB combined, and the visual decoder is the
    # component whose output IS the image — not where to spend quality.
    for label, s, d in (
        ("video_vae", f"{src}/vae/minimax_h3_video_vae_fp16.safetensors", f"{out}/video_vae.safetensors"),
        ("audio_vae", f"{src}/vae/minimax_h3_audio_vae_fp32.safetensors", f"{out}/audio_vae.safetensors"),
    ):
        if os.path.exists(d):
            print(f"[{label}] exists, skipping", flush=True)
        elif realita:
            directory = os.path.join(src, "vae" if label == "video_vae" else label)
            mx.save_safetensors(d, realita_vae(directory, label == "audio_vae"),
                                metadata={"modification": "converted to mlx-serve H3 layout"})
        else:
            print(f"[{label}] copying", flush=True)
            shutil.copyfile(s, d)
        total += os.path.getsize(d) / 1e9

    tok = os.path.expanduser(args.tokenizer or args.reuse_from)
    for fn in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"):
        p = os.path.join(tok, fn)
        if os.path.exists(p):
            shutil.copyfile(p, os.path.join(out, fn))
    lic_src = os.path.join(src if realita and not args.reuse_from else tok, "LICENSE")
    if not os.path.exists(lic_src):
        lic_src = os.path.normpath(os.path.join(os.path.dirname(tok.rstrip("/")), "..", "LICENSE"))
    if not os.path.exists(lic_src):
        lic_src = os.path.join(os.path.dirname(os.path.dirname(tok.rstrip("/"))), "LICENSE")
    if not os.path.exists(lic_src):
        raise SystemExit(
            "LICENSE not found next to the tokenizer. Section III.1 of the MiniMax H3 "
            "Community License requires a copy of the Agreement to accompany any "
            "distribution, so refusing to write a directory that cannot legally be "
            "shared.\n  Fetch it with: hf download MiniMaxAI/MiniMax-H3 LICENSE "
            "--local-dir <staging>"
        )
    shutil.copyfile(lic_src, os.path.join(out, "LICENSE"))
    with open(os.path.join(out, "NOTICE"), "w") as f:
        f.write(NOTICE)
    def fill(t):
        return (t.replace("{quantized}", part.get("quantized", QUANTIZED))
                 .replace("{components}", REALITA_COMPONENTS if realita else COMPONENTS)
                 .replace("{description}", "See MODIFICATIONS.md for conversion details." if realita else DESCRIPTION)
                 .replace("{license}", VIDEO_LICENSE)
                 .replace("{bits}", str(BITS))
                 .replace("{extra}", part.get("extra", ""))

                 .replace("{base_model}", part.get("base_model", "MiniMaxAI/MiniMax-H3"))
                 .replace("{upstream}", part["upstream"])
                 .replace("{title}", part["title"])
                 .replace("{blurb}", part["blurb"])
                 .replace("{tags}", part.get("tags", "- text-to-video\n- image-text-to-video")))

    with open(os.path.join(out, "MODIFICATIONS.md"), "w") as f:
        f.write(fill(MODIFICATIONS))
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(CONFIG, f, indent=2)
    with open(os.path.join(out, "README.md"), "w") as f:
        f.write(fill(README))

    print(f"\nDONE -> {out}  ({total:.1f} GB)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
