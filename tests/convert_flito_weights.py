#!/usr/bin/env python3
"""Convert Apple FLiTo checkpoints into an mlx-serve safetensors pack.

Inputs:
  --ckpt <flito_1step.ckpt | flito_4step_mfinit.ckpt | flito_4step_dmdinit.ckpt>
  --dinov2 <dinov2_vitl14_reg4_pretrain.pth>
  --ss-dec <ss_dec_conv3d_16l8_fp16.safetensors>
  --decoders <lito_new.ckpt>
  --ft-voxel <lito_new_ft_voxel.ckpt>     (optional, for mesh_decoder.safetensors)
  --out <pack_dir>
  --self-test                             (hermetic, no downloads required)

Outputs:
  config.json                # model_type: "flito", arch, structural dims, latent stats
  generator.safetensors      # EMA velocity_estimator_ema.module.* + patch_encoder.* (fp16 dit_imf / bf16 dit)
  dinov2.safetensors         # fp32 Meta dinov2_vitl14_reg (Conv2d OHWI)
  gs_decoder.safetensors     # fp16 voxel_decoder.* + ss_dec.* (ODHWI) + gs_decoder.* (split w1/w2)
  mesh_decoder.safetensors   # optional fp16 ft_voxel_decoder.* + mesh_decoder.* (split w1/w2, SubMConv3d, skip)
  NOTICE                     # license attribution for downloaded weights
"""

import argparse
import json
import os
import re
import sys

import numpy as np

# ---------------------------------------------------------------------------
# Key remapping helpers (match ml-flito/src/lito/mlx/convert*.py)
# ---------------------------------------------------------------------------

_IMF_TIME_EMBED_MLP_RE = re.compile(r"^(time_embedder_dict\.[^.]+\.mlp)\.(\d+)\.(weight|bias)$")
_IMF_ADALN_RE = re.compile(r"^(adaln_mlp_dict\.[^.]+)\.(\d+)\.(weight|bias)$")

_DIT_SEQ_MAP = {
    "t_proj.0.": "t_proj_linear1.",
    "t_proj.2.": "t_proj_linear2.",
    "t0_proj.1.": "t0_proj_linear.",
}
_DIT_FINAL_SEQ_MAP = {
    "adaLN_modulation.0.": "adaLN_linear1.",
    "adaLN_modulation.2.": "adaLN_linear2.",
}

_SEQ_MLP_PREFIXES = ("point_mlp", "gs_output_shape_mlp", "gs_output_color_mlp")


def _to_numpy(t):
    if isinstance(t, np.ndarray):
        return t
    # torch.Tensor path (avoid importing torch when running --self-test)
    if hasattr(t, "detach"):
        return t.detach().cpu().float().numpy()
    return np.asarray(t)


def _cast_np(arr, dtype_str):
    if dtype_str == "float32":
        return np.asarray(arr, dtype=np.float32)
    if dtype_str == "float16":
        return np.asarray(arr, dtype=np.float16)
    if dtype_str == "bfloat16":
        # Kept as float32 in numpy; converted via mlx/torch when saving safetensors.
        return np.asarray(arr, dtype=np.float32)
    raise ValueError(f"unsupported dtype: {dtype_str}")


def remap_key_imf(key):
    """Remap a PyTorch dit_imf key to the mlx-serve pack key, or None to drop."""
    m = _IMF_TIME_EMBED_MLP_RE.match(key)
    if m:
        prefix, idx, suffix = m.group(1), int(m.group(2)), m.group(3)
        if idx == 0:
            return f"{prefix}_linear1.{suffix}"
        if idx == 2:
            return f"{prefix}_linear2.{suffix}"
        return None
    m = _IMF_ADALN_RE.match(key)
    if m:
        prefix, idx, suffix = m.group(1), int(m.group(2)), m.group(3)
        if idx == 1:
            return f"{prefix}.{suffix}"
        return None
    return key


def remap_key_dit(key):
    """Remap a PyTorch dit key to the mlx-serve pack key, or None to drop."""
    for skip in ("t_proj.1.", "t0_proj.0.", "adaLN_modulation.1."):
        if skip in key:
            return None
    for norm_pat in (".norm1.weight", ".norm1.bias", ".norm2.weight", ".norm2.bias"):
        if norm_pat in key and "final_layer" not in key:
            return None
    for pt_prefix, dst_prefix in _DIT_SEQ_MAP.items():
        if key.startswith(pt_prefix):
            return dst_prefix + key[len(pt_prefix):]
    if key.startswith("final_layer.adaLN_modulation."):
        for pt_prefix, dst_prefix in _DIT_FINAL_SEQ_MAP.items():
            full = "final_layer." + pt_prefix
            if key.startswith(full):
                return "final_layer." + dst_prefix + key[len(full):]
        return None
    if key in ("final_layer.norm_final.weight", "final_layer.norm_final.bias"):
        return None
    return key


def _count_output_mlp_layers(sd, prefix):
    """Count (LayerNorm, MLP) pairs in a get_output_mlp Sequential by max index."""
    max_idx = -1
    head = prefix + "."
    for k in sd:
        if k.startswith(head):
            rest = k[len(head):]
            dot = rest.find(".")
            if dot > 0 and rest[:dot].isdigit():
                max_idx = max(max_idx, int(rest[:dot]))
    if max_idx < 0:
        return 0
    return max_idx // 2


def _remap_sequential_key(key, prefix, num_mlp_layers):
    head = prefix + "."
    if not key.startswith(head):
        return None
    suffix = key[len(head):]
    dot = suffix.find(".")
    if dot == -1 or not suffix[:dot].isdigit():
        return None
    idx = int(suffix[:dot])
    rest = suffix[dot + 1:]
    final_idx = 2 * num_mlp_layers
    if idx == final_idx:
        return f"{prefix}.final_layer.{rest}"
    if idx < final_idx and idx % 2 == 0:
        return f"{prefix}.norms.{idx // 2}.{rest}"
    if idx < final_idx and idx % 2 == 1:
        return f"{prefix}.mlps.{idx // 2}.{rest}"
    return None


def _split_w12_into(out, dst_key, arr, dtype_str):
    """Split fused xformers w12 (2*H, ...) into w1 and w2."""
    half = arr.shape[0] // 2
    out[dst_key] = _cast_np(arr[:half], dtype_str)
    out[dst_key.replace(".w1.", ".w2.")] = _cast_np(arr[half:], dtype_str)


# ---------------------------------------------------------------------------
# Section converters (pure numpy; work without torch or mlx for --self-test)
# ---------------------------------------------------------------------------

def convert_dinov2(sd):
    """Convert Meta dinov2_vitl14_reg4_pretrain state_dict to fp32 MLX keys."""
    out = {}
    for k, v in sd.items():
        if k == "mask_token":
            continue
        arr = _to_numpy(v).astype(np.float32)
        if k == "patch_embed.proj.weight":
            arr = np.transpose(arr, (0, 2, 3, 1)).copy()  # OIHW -> OHWI
            out[k] = arr
        elif ".attn.qkv." in k:
            out[k.replace(".attn.qkv.", ".attn.linear_qkv.")] = arr
        elif ".attn.proj." in k:
            out[k.replace(".attn.proj.", ".attn.linear_out.")] = arr
        else:
            out[k] = arr
    return out


def convert_generator(sd, arch):
    """Extract EMA generator weights + patch_encoder RGBA branch."""
    if arch not in ("dit_imf", "dit"):
        raise ValueError(f"unsupported arch: {arch}")
    dtype_str = "float16" if arch == "dit_imf" else "bfloat16"
    ema_prefix = "velocity_estimator_ema.module."
    patch_prefix = "patch_encoder."
    out = {}
    has_ema = any(k.startswith(ema_prefix) for k in sd)
    if not has_ema:
        raise ValueError(f"checkpoint is missing EMA weights ({ema_prefix}*)")

    for k, v in sd.items():
        if k.startswith(ema_prefix):
            sub = k[len(ema_prefix):]
            dst = remap_key_imf(sub) if arch == "dit_imf" else remap_key_dit(sub)
            if dst is None:
                continue
            out[dst] = _cast_np(_to_numpy(v), dtype_str)
        elif k.startswith(patch_prefix):
            arr = _to_numpy(v)
            if k == "patch_encoder.learnable_model.weight" and arr.ndim == 4:
                arr = np.transpose(arr, (0, 2, 3, 1)).copy()  # OIHW -> OHWI
            # Keep learnable RGBA branch in fp32 to match float32 DINOv2 concat.
            out[k] = np.asarray(arr, dtype=np.float32)
    return out, dtype_str


def convert_voxel_decoder(sd, out_prefix, src_prefix="voxel_decoder.", dtype_str="float16"):
    """Convert SSLatentDecoder weights, omitting deterministic FourierEmbed buffers."""
    out = {}
    for k, v in sd.items():
        if not k.startswith(src_prefix):
            continue
        sub = k[len(src_prefix):]
        if sub.endswith("zyx_pos_encoder.freq_bands"):
            continue
        out[out_prefix + sub] = _cast_np(_to_numpy(v), dtype_str)
    return out


def convert_ss_dec(sd, out_prefix="ss_dec.", dtype_str="float16"):
    """Convert TRELLIS v1 SparseStructureDecoder; Conv3d OIDHW -> ODHWI."""
    out = {}
    for k, v in sd.items():
        arr = _to_numpy(v)
        if k.endswith(".weight") and arr.ndim == 5:
            arr = np.transpose(arr, (0, 2, 3, 4, 1)).copy()  # OIDHW -> ODHWI
        out[out_prefix + k] = _cast_np(arr, dtype_str)
    return out


def _convert_point_decoder_common(sd, src_prefix, out_prefix, dtype_str="float16"):
    """Shared conversion for GaussianDecoderXv and MeshDecoder_v2."""
    sub_sd = {k[len(src_prefix):]: v for k, v in sd.items() if k.startswith(src_prefix)}
    seq_counts = {}
    for p in _SEQ_MLP_PREFIXES:
        c = _count_output_mlp_layers(sub_sd, p)
        if c > 0:
            seq_counts[p] = c

    out = {}
    for sub, v in sub_sd.items():
        if sub == "xyz_encoding.freq_bands":
            continue
        arr = _to_numpy(v)

        # SubdivideBlock3d 1x1x1 skip connection: spconv conv1x1 computes x @ w.reshape(ci, co) + b
        if ".skip_connection.conv.weight" in sub and arr.ndim == 5 and arr.shape[1:4] == (1, 1, 1):
            co, ci = arr.shape[0], arr.shape[4]
            out[out_prefix + sub] = _cast_np(arr.reshape(ci, co).T.copy(), dtype_str)
            continue

        # SubMConv3d 3x3x3: keep native (Co, 3, 3, 3, Ci) layout matching sdk/mesh/sparse.zig:Conv3
        if ".out_layers." in sub and sub.endswith(".conv.weight") and arr.ndim == 5:
            out[out_prefix + sub] = _cast_np(arr.copy(), dtype_str)
            continue

        # Remap xformers fused w12 -> split w1 + w2
        if ".w12." in sub:
            head, suffix = sub.split(".w12.", 1)
            test_w1 = f"{head}.w1.{suffix}"
            remapped = None
            for p, n in seq_counts.items():
                r = _remap_sequential_key(test_w1, p, n)
                if r is not None:
                    remapped = r
                    break
            if remapped is None:
                remapped = test_w1
            _split_w12_into(out, out_prefix + remapped, arr, dtype_str)
            continue

        remapped = None
        for p, n in seq_counts.items():
            r = _remap_sequential_key(sub, p, n)
            if r is not None:
                remapped = r
                break
        if remapped is None:
            remapped = sub
        out[out_prefix + remapped] = _cast_np(arr, dtype_str)
    return out


def convert_gs_decoder(sd, dtype_str="float16"):
    return _convert_point_decoder_common(sd, "gs_decoder.", "gs_decoder.", dtype_str)


def convert_mesh_decoder(sd, dtype_str="float16"):
    return _convert_point_decoder_common(sd, "mesh_decoder.", "mesh_decoder.", dtype_str)


# ---------------------------------------------------------------------------
# Arch detection & config emission
# ---------------------------------------------------------------------------

def detect_arch(gen_sd):
    ema_prefix = "velocity_estimator_ema.module."
    keys = [k[len(ema_prefix):] for k in gen_sd if k.startswith(ema_prefix)]
    if any(k.startswith("shared_blocks.") for k in keys):
        return "dit_imf"
    if any(k.startswith("blocks.") for k in keys):
        return "dit"
    raise ValueError("cannot detect FLiTo generator arch (expected shared_blocks.* or blocks.*)")


def build_config(arch, gen_tensors, dino_tensors, gs_tensors, has_mesh_decoder, has_ft_voxel, steps_override=None):
    is_imf = arch == "dit_imf"
    default_steps = 1 if is_imf else 4
    t_eps = 0.0 if is_imf else 1e-4

    # Structural dims inferred directly from converted tensors
    dino_blocks = 1 + max(int(k.split(".")[1]) for k in dino_tensors if k.startswith("blocks."))
    dino_dim = int(dino_tensors["cls_token"].shape[-1])
    patch_size = int(dino_tensors["patch_embed.proj.weight"].shape[1])
    dino_n_reg = int(dino_tensors["register_tokens"].shape[1]) if "register_tokens" in dino_tensors else 0

    if is_imf:
        gen_blocks = 1 + max(int(k.split(".")[1]) for k in gen_tensors if k.startswith("shared_blocks."))
        gen_dim = int(gen_tensors["z_proj.weight"].shape[0]) if "z_proj.weight" in gen_tensors else int(gen_tensors["shared_blocks.0.norm1.scale"].shape[0])
        gen_mlp_hidden = int(gen_tensors["shared_blocks.0.mlp.w1.weight"].shape[0]) if "shared_blocks.0.mlp.w1.weight" in gen_tensors else int(gen_tensors["shared_blocks.0.mlp.fc1.weight"].shape[0])
        gen_heads = gen_dim // 64
        gen_num_latent = int(gen_tensors["pos_mtx"].shape[0]) if "pos_mtx" in gen_tensors else 8192
        gen_dim_latent = int(gen_tensors["z_proj.weight"].shape[1]) if "z_proj.weight" in gen_tensors else 32
    else:
        gen_blocks = 1 + max(int(k.split(".")[1]) for k in gen_tensors if k.startswith("blocks."))
        gen_dim = int(gen_tensors["z_proj.weight"].shape[0]) if "z_proj.weight" in gen_tensors else 1152
        gen_mlp_hidden = int(gen_tensors["blocks.0.mlp.w1.weight"].shape[0]) if "blocks.0.mlp.w1.weight" in gen_tensors else 3072
        gen_heads = gen_dim // 72 if gen_dim % 72 == 0 else max(1, gen_dim // 64)
        gen_num_latent = int(gen_tensors["pos_mtx"].shape[0]) if "pos_mtx" in gen_tensors else 8192
        gen_dim_latent = int(gen_tensors["z_proj.weight"].shape[1]) if "z_proj.weight" in gen_tensors else 32

    voxel_grid = int(gs_tensors["voxel_decoder.net.init_query"].shape[0])
    gs_dim = int(gs_tensors["gs_decoder.point_linear.weight"].shape[0])
    gs_blocks = 1 + max(int(k.split(".")[3]) for k in gs_tensors if k.startswith("gs_decoder.perceiver.blocks."))
    gs_shape_out = int(gs_tensors["gs_decoder.gs_output_shape_mlp.final_layer.linear.weight"].shape[0])
    gs_expansion = gs_shape_out // 10
    has_pos_proj = "pos_proj.weight" in gen_tensors

    # Real lito_new.ckpt uses voxel_heads=8 (dim_qkv=1024, head_dim=128), gs_heads=8, mesh_heads=16.
    return {
        "model_type": "flito",
        "arch": arch,
        "steps": int(steps_override) if steps_override is not None else default_steps,
        "t_eps": t_eps,
        "latent_mean": 0.0661,
        "latent_std": 1.6464,
        "has_mesh_decoder": bool(has_mesh_decoder),
        "has_ft_voxel": bool(has_ft_voxel),
        "has_pos_proj": bool(has_pos_proj),
        "dino_embed_dim": dino_dim,
        "dino_heads": dino_dim // 64,
        "dino_blocks": dino_blocks,
        "dino_num_registers": dino_n_reg,
        "dino_mlp_ratio": 4.0,
        "dino_patch_size": patch_size,
        "dino_image_size": 518,
        "dino_layer_indices": [4, 11, 17, 23],
        "num_latents": gen_num_latent,
        "latent_dim": gen_dim_latent,
        "dit_hidden_size": gen_dim,
        "dit_heads": gen_heads,
        "dit_blocks": gen_blocks,
        "dit_cond_dim": dino_dim * 4 + int(gen_tensors["patch_encoder.learnable_paddings"].shape[-1]) if "patch_encoder.learnable_paddings" in gen_tensors else 5120,
        "dit_learnable_dim": int(gen_tensors["patch_encoder.learnable_paddings"].shape[-1]) if "patch_encoder.learnable_paddings" in gen_tensors else 1024,
        "voxel_res": voxel_grid * 4,
        "voxel_hidden_dim": 512,
        "voxel_heads": 8,
        "voxel_blocks": 4,
        "gs_hidden_dim": gs_dim,
        "gs_heads": 8,
        "gs_blocks": gs_blocks,
        "gs_per_voxel": gs_expansion,
        "gs_sh_degree": 3,
        "mesh_heads": 16,
    }


# ---------------------------------------------------------------------------
# I/O helpers (mlx.core preferred; falls back to safetensors.numpy)
# ---------------------------------------------------------------------------

def should_cast_bf16(key):
    """Return True if a float32 generator tensor should be cast to bf16 for `dit`."""
    if key.startswith("patch_encoder.") or key.endswith("t_embedder.freq_bands"):
        return False
    return True


def save_safetensors(path, tensors, bf16_keys=False):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    try:
        import mlx.core as mx
        mx_map = {}
        for k, v in tensors.items():
            a = mx.array(v)
            if bf16_keys and a.dtype == mx.float32 and should_cast_bf16(k):
                a = a.astype(mx.bfloat16)
            mx_map[k] = a
        mx.save_safetensors(path, mx_map, metadata={"format": "mlx"})
    except ImportError:
        from safetensors.numpy import save_file
        save_file(tensors, path, metadata={"format": "mlx"})


def load_safetensors(path):
    try:
        import mlx.core as mx
        return {k: np.asarray(v.astype(mx.float32) if v.dtype == mx.bfloat16 else v) for k, v in mx.load(path).items()}
    except ImportError:
        from safetensors.numpy import load_file
        return load_file(path)


def load_torch_state_dict(path):
    import torch
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        return ckpt["state_dict"]
    if isinstance(ckpt, dict):
        return ckpt
    raise ValueError(f"unexpected checkpoint format in {path}: {type(ckpt)}")


NOTICE = """\
Apple Machine Learning Research Model is licensed under the Apple Machine Learning Research Model License Agreement.

This pack is a Model Derivative of apple/FLiTo (https://huggingface.co/apple/FLiTo), for non-commercial research
use only: converted to safetensors, EMA generator weights only, tensor keys and layouts changed, fp16.

Bundled component weights:
- DINOv2 ViT-L/14 with registers (facebook/dinov2_vitl14_reg4_pretrain.pth): Apache License 2.0.
- TRELLIS v1 sparse structure decoder (ss_dec_conv3d_16l8_fp16.safetensors): MIT License.
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", help="FLiTo generator checkpoint (.ckpt)")
    ap.add_argument("--dinov2", help="Meta dinov2_vitl14_reg4_pretrain.pth")
    ap.add_argument("--ss-dec", help="TRELLIS v1 ss_dec_conv3d_16l8_fp16.safetensors")
    ap.add_argument("--decoders", help="lito_new.ckpt (voxel_decoder, gs_decoder, mesh_decoder)")
    ap.add_argument("--ft-voxel", help="optional lito_new_ft_voxel.ckpt (ft_voxel_decoder)")
    ap.add_argument("--steps", type=int, default=None, help="override default steps in config.json")
    ap.add_argument("--out", help="output pack directory")
    ap.add_argument("--self-test", action="store_true", help="run hermetic converter self-test")
    a = ap.parse_args()

    if a.self_test:
        return self_test()

    if not (a.ckpt and a.dinov2 and a.ss_dec and a.decoders and a.out):
        ap.error("--ckpt, --dinov2, --ss-dec, --decoders and --out are required")

    print("loading generator:", a.ckpt)
    gen_sd = load_torch_state_dict(a.ckpt)
    arch = detect_arch(gen_sd)
    gen_tensors, gen_dtype = convert_generator(gen_sd, arch)
    save_safetensors(os.path.join(a.out, "generator.safetensors"), gen_tensors, bf16_keys=(gen_dtype == "bfloat16"))
    print(f"wrote generator.safetensors ({len(gen_tensors)} tensors, arch={arch}, dtype={gen_dtype})")

    print("loading dinov2:", a.dinov2)
    dino_sd = load_torch_state_dict(a.dinov2)
    dino_tensors = convert_dinov2(dino_sd)
    save_safetensors(os.path.join(a.out, "dinov2.safetensors"), dino_tensors)
    print(f"wrote dinov2.safetensors ({len(dino_tensors)} tensors, fp32)")

    print("loading decoders:", a.decoders)
    dec_sd = load_torch_state_dict(a.decoders)
    ss_sd = load_safetensors(a.ss_dec)

    gs_tensors = {}
    gs_tensors.update(convert_voxel_decoder(dec_sd, "voxel_decoder."))
    gs_tensors.update(convert_ss_dec(ss_sd, "ss_dec."))
    gs_tensors.update(convert_gs_decoder(dec_sd))
    save_safetensors(os.path.join(a.out, "gs_decoder.safetensors"), gs_tensors)
    print(f"wrote gs_decoder.safetensors ({len(gs_tensors)} tensors, fp16)")

    has_mesh = any(k.startswith("mesh_decoder.") for k in dec_sd)
    has_ft = bool(a.ft_voxel)
    if has_mesh:
        mesh_tensors = {}
        if has_ft:
            print("loading ft_voxel:", a.ft_voxel)
            ft_sd = load_torch_state_dict(a.ft_voxel)
            mesh_tensors.update(convert_voxel_decoder(ft_sd, "ft_voxel_decoder."))
        mesh_tensors.update(convert_mesh_decoder(dec_sd))
        save_safetensors(os.path.join(a.out, "mesh_decoder.safetensors"), mesh_tensors)
        print(f"wrote mesh_decoder.safetensors ({len(mesh_tensors)} tensors, fp16)")

    cfg = build_config(arch, gen_tensors, dino_tensors, gs_tensors, has_mesh, has_ft, steps_override=a.steps)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    with open(os.path.join(a.out, "NOTICE"), "w") as f:
        f.write(NOTICE)
    print("pack ready:", a.out)


def self_test():
    rng = np.random.default_rng(0)

    # 1. DINOv2 Conv2d transpose + qkv/proj rename + mask_token drop
    dino_sd = {
        "mask_token": np.zeros((1, 1, 8), dtype=np.float32),
        "cls_token": np.ones((1, 1, 8), dtype=np.float32),
        "register_tokens": np.ones((1, 4, 8), dtype=np.float32),
        "patch_embed.proj.weight": rng.standard_normal((8, 3, 2, 2)).astype(np.float32),
        "blocks.0.attn.qkv.weight": rng.standard_normal((24, 8)).astype(np.float32),
        "blocks.0.attn.proj.weight": rng.standard_normal((8, 8)).astype(np.float32),
    }
    d = convert_dinov2(dino_sd)
    assert "mask_token" not in d
    assert d["patch_embed.proj.weight"].shape == (8, 2, 2, 3)
    assert "blocks.0.attn.linear_qkv.weight" in d and "blocks.0.attn.linear_out.weight" in d
    assert d["cls_token"].dtype == np.float32

    # 2. dit_imf EMA extraction + sequential remap + patch_encoder OHWI
    gen_imf_sd = {
        "velocity_estimator.module.shared_blocks.0.norm1.scale": np.zeros((16,), dtype=np.float32),
        "velocity_estimator_ema.module.shared_blocks.0.norm1.scale": np.ones((16,), dtype=np.float32),
        "velocity_estimator_ema.module.time_embedder_dict.time_start.mlp.0.weight": np.ones((16, 8), dtype=np.float32),
        "velocity_estimator_ema.module.time_embedder_dict.time_start.mlp.1.weight": np.ones((16,), dtype=np.float32),
        "velocity_estimator_ema.module.time_embedder_dict.time_start.mlp.2.weight": np.ones((16, 16), dtype=np.float32),
        "velocity_estimator_ema.module.adaln_mlp_dict.time_start.0.weight": np.ones((16,), dtype=np.float32),
        "velocity_estimator_ema.module.adaln_mlp_dict.time_start.1.weight": np.ones((96, 16), dtype=np.float32),
        "velocity_estimator_ema.module.z_proj.weight": np.ones((16, 4), dtype=np.float32),
        "velocity_estimator_ema.module.shared_blocks.0.mlp.w1.weight": np.ones((32, 16), dtype=np.float32),
        "patch_encoder.learnable_model.weight": rng.standard_normal((8, 4, 2, 2)).astype(np.float32),
        "patch_encoder.learnable_paddings": np.zeros((5, 8), dtype=np.float32),
    }
    assert detect_arch(gen_imf_sd) == "dit_imf"
    g_imf, dt = convert_generator(gen_imf_sd, "dit_imf")
    assert dt == "float16"
    assert np.allclose(g_imf["shared_blocks.0.norm1.scale"], 1.0)
    assert "time_embedder_dict.time_start.mlp_linear1.weight" in g_imf
    assert "time_embedder_dict.time_start.mlp_linear2.weight" in g_imf
    assert "adaln_mlp_dict.time_start.weight" in g_imf
    assert g_imf["patch_encoder.learnable_model.weight"].shape == (8, 2, 2, 4)

    # 3. dit EMA extraction + sequential remap + norm skip
    gen_dit_sd = {
        "velocity_estimator_ema.module.blocks.0.norm1.weight": np.ones((16,), dtype=np.float32),
        "velocity_estimator_ema.module.t_proj.0.weight": np.ones((16, 8), dtype=np.float32),
        "velocity_estimator_ema.module.t_proj.2.weight": np.ones((16, 16), dtype=np.float32),
        "velocity_estimator_ema.module.t0_proj.1.weight": np.ones((96, 16), dtype=np.float32),
        "velocity_estimator_ema.module.final_layer.adaLN_modulation.0.weight": np.ones((16,), dtype=np.float32),
        "velocity_estimator_ema.module.final_layer.adaLN_modulation.2.weight": np.ones((32, 16), dtype=np.float32),
        "velocity_estimator_ema.module.final_layer.norm_final.weight": np.ones((16,), dtype=np.float32),
    }
    assert detect_arch(gen_dit_sd) == "dit"
    g_dit, dt = convert_generator(gen_dit_sd, "dit")
    assert dt == "bfloat16"
    assert "blocks.0.norm1.weight" not in g_dit
    assert "final_layer.norm_final.weight" not in g_dit
    assert "t_proj_linear1.weight" in g_dit and "t_proj_linear2.weight" in g_dit
    assert "t0_proj_linear.weight" in g_dit
    assert "final_layer.adaLN_linear1.weight" in g_dit and "final_layer.adaLN_linear2.weight" in g_dit
    assert not should_cast_bf16("patch_encoder.learnable_model.weight")
    assert not should_cast_bf16("patch_encoder.learnable_paddings")
    assert not should_cast_bf16("t_embedder.freq_bands")
    assert should_cast_bf16("blocks.0.attn.qkv.weight")

    # 4. ss_dec Conv3d OIDHW -> ODHWI
    ss = convert_ss_dec({"input_layer.weight": rng.standard_normal((8, 4, 3, 3, 3)).astype(np.float32)})
    assert ss["ss_dec.input_layer.weight"].shape == (8, 3, 3, 3, 4)

    # 5. gs_decoder w12 split + Sequential remap + voxel freq_bands drop
    gs_sd = {
        "voxel_decoder.net.init_query": np.zeros((4, 4, 4, 8), dtype=np.float32),
        "voxel_decoder.net.zyx_pos_encoder.freq_bands": np.zeros((16,), dtype=np.float32),
        "gs_decoder.xyz_encoding.freq_bands": np.zeros((16,), dtype=np.float32),
        "gs_decoder.point_linear.weight": np.zeros((8, 6), dtype=np.float32),
        "gs_decoder.perceiver.blocks.0.ca_mlp.w12.weight": np.concatenate(
            [np.full((16, 8), 1.0), np.full((16, 8), 2.0)], axis=0
        ).astype(np.float32),
        "gs_decoder.gs_output_shape_mlp.0.weight": np.ones((8,), dtype=np.float32),
        "gs_decoder.gs_output_shape_mlp.1.w12.weight": np.ones((16, 8), dtype=np.float32),
        "gs_decoder.gs_output_shape_mlp.2.linear.weight": np.ones((640, 8), dtype=np.float32),
    }
    vd = convert_voxel_decoder(gs_sd, "voxel_decoder.")
    assert "voxel_decoder.net.init_query" in vd
    assert "voxel_decoder.net.zyx_pos_encoder.freq_bands" not in vd
    gd = convert_gs_decoder(gs_sd)
    assert "gs_decoder.xyz_encoding.freq_bands" not in gd
    assert np.allclose(gd["gs_decoder.perceiver.blocks.0.ca_mlp.w1.weight"], 1.0)
    assert np.allclose(gd["gs_decoder.perceiver.blocks.0.ca_mlp.w2.weight"], 2.0)
    assert "gs_decoder.gs_output_shape_mlp.norms.0.weight" in gd
    assert "gs_decoder.gs_output_shape_mlp.mlps.0.w1.weight" in gd
    assert "gs_decoder.gs_output_shape_mlp.mlps.0.w2.weight" in gd
    assert "gs_decoder.gs_output_shape_mlp.final_layer.linear.weight" in gd

    # 6. mesh_decoder SubMConv3d (Co, 3, 3, 3, Ci) + skip_connection matmul equivalence
    w_conv = rng.standard_normal((12, 3, 3, 3, 8)).astype(np.float32)
    w_skip = rng.standard_normal((12, 1, 1, 1, 8)).astype(np.float32)
    x = rng.standard_normal((5, 8)).astype(np.float32)
    md = convert_mesh_decoder({
        "mesh_decoder.upsample.0.out_layers.0.conv.weight": w_conv,
        "mesh_decoder.upsample.0.skip_connection.conv.weight": w_skip,
    })
    assert md["mesh_decoder.upsample.0.out_layers.0.conv.weight"].shape == (12, 3, 3, 3, 8)
    w_skip_lin = md["mesh_decoder.upsample.0.skip_connection.conv.weight"].astype(np.float32)
    assert w_skip_lin.shape == (12, 8)
    ref_skip = x @ w_skip.reshape(8, 12)
    got_skip = x @ w_skip_lin.T
    assert np.allclose(ref_skip, got_skip, atol=1e-2, rtol=1e-2)

    cfg = build_config("dit_imf", g_imf, d, {**vd, **gd}, True, True)
    assert cfg["model_type"] == "flito" and cfg["arch"] == "dit_imf" and cfg["steps"] == 1
    assert cfg["voxel_res"] == 16 and cfg["gs_per_voxel"] == 64

    print("convert_flito_weights self-test: PASS")


if __name__ == "__main__":
    main()
