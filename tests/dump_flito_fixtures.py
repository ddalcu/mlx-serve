#!/usr/bin/env python3
"""Parity oracle fixture dumper for src/plugins/flito using Apple's MLX reference in ml-flito.

Usage:
  python3 tests/dump_flito_fixtures.py \
      --pack <converted FLiTo mlx-serve pack dir> \
      --ml-flito <path/to/ml-flito> \
      [--image <rgba.png>] [--seed 0] [--steps 1] [--with-mesh] \
      --out <fixtures dir>

Then run Zig oracle parity tests:
  FLITO_ORACLE_PACK=<pack> FLITO_ORACLE_DIR=<fixtures dir> \
      zig build test-media -Doptimize=ReleaseFast -Dtest-filter="flito oracle"

Writes <out>/input.png and <out>/fixtures.safetensors containing:
  image_premul, image_alpha, x0, cond_tokens, latents, occ_ijk,
  gs_xyz, gs_rot, gs_scale, gs_opacity, gs_dc.
(`mesh_decoder` feature parity is deferred to follow-up; end-to-end mesh GLB
validity, vertex count, and bounds are verified by `tests/test_flito_3d.sh`.)
"""

import argparse
import json
import os
import sys

import numpy as np


def make_synthetic_rgba(path, size=256):
    """Create a deterministic RGBA cutout PNG (shaded sphere on transparent background)."""
    from PIL import Image

    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    cx = cy = size * 0.5
    r = size * 0.34
    dx = (xx - cx) / r
    dy = (yy - cy) / r
    d2 = dx * dx + dy * dy
    mask = d2 <= 1.0
    dz = np.sqrt(np.clip(1.0 - d2, 0.0, 1.0))

    # Directional lighting so front/back/top/bottom are distinguishable in 3D.
    light = np.clip(0.35 + 0.65 * (0.4 * dx - 0.5 * dy + 0.75 * dz), 0.0, 1.0)
    rgb = np.zeros((size, size, 3), dtype=np.uint8)
    rgb[..., 0] = np.clip((0.85 * light + 0.1 * (dx + 1.0) * 0.5) * 255.0, 0, 255).astype(np.uint8)
    rgb[..., 1] = np.clip((0.45 * light + 0.3 * (1.0 - dy) * 0.5) * 255.0, 0, 255).astype(np.uint8)
    rgb[..., 2] = np.clip((0.30 * light + 0.5 * dz) * 255.0, 0, 255).astype(np.uint8)

    alpha = np.where(mask, 255, 0).astype(np.uint8)
    rgba = np.concatenate([rgb, alpha[..., None]], axis=-1)
    Image.fromarray(rgba, mode="RGBA").save(path)
    return rgba


def preprocess_rgba(rgba_u8, target=518, fill_ratio=0.8, th_alpha=0.8):
    """Match FLiTo determine_crop_and_pad (keep_optical_axis=True) + alpha-weighted area resize."""
    import cv2

    h, w = rgba_u8.shape[:2]
    alpha = rgba_u8[..., 3].astype(np.float32) / 255.0
    ys, xs = np.where(alpha > th_alpha)
    if len(xs) == 0:
        cx, cy, bbox = w / 2.0, h / 2.0, float(max(w, h))
    else:
        cx, cy = w / 2.0, h / 2.0
        bbox = 2.0 * max(
            abs(float(xs.max()) - cx),
            abs(float(xs.min()) - cx),
            abs(float(ys.max()) - cy),
            abs(float(ys.min()) - cy),
        )
    crop_size = max(1, int(bbox / fill_ratio))
    pad = crop_size - bbox
    x1 = int(cx - bbox / 2.0 - pad * 0.5)
    y1 = int(cy - bbox / 2.0 - pad * 0.5)

    canvas = np.zeros((crop_size, crop_size, 4), dtype=np.float32)
    sx0, sy0 = max(0, x1), max(0, y1)
    sx1, sy1 = min(w, x1 + crop_size), min(h, y1 + crop_size)
    if sx1 > sx0 and sy1 > sy0:
        canvas[sy0 - y1:sy1 - y1, sx0 - x1:sx1 - x1] = rgba_u8[sy0:sy1, sx0:sx1].astype(np.float32) / 255.0

    premul = canvas[..., :3] * canvas[..., 3:4]
    a_ch = canvas[..., 3]
    premul_ds = cv2.resize(premul, (target, target), interpolation=cv2.INTER_AREA).astype(np.float32)
    a_ds = np.clip(cv2.resize(a_ch, (target, target), interpolation=cv2.INTER_AREA), 0.0, 1.0).astype(np.float32)
    return premul_ds, a_ds[..., None]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack", required=True, help="Converted FLiTo mlx-serve pack directory")
    ap.add_argument("--ml-flito", required=True, help="Path to apple/ml-flito clone")
    ap.add_argument("--image", default=None, help="Optional input RGBA PNG (synthetic sphere if omitted)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--with-mesh", action="store_true")
    ap.add_argument("--out", required=True, help="Output fixture directory")
    args = ap.parse_args()

    sys.path.insert(0, os.path.join(args.ml_flito, "src"))
    os.makedirs(args.out, exist_ok=True)

    import mlx.core as mx
    from PIL import Image

    cfg = json.load(open(os.path.join(args.pack, "config.json")))
    steps = args.steps if args.steps is not None else int(cfg.get("steps", 1))
    latent_mean = float(cfg.get("latent_mean", 0.0661))
    latent_std = float(cfg.get("latent_std", 1.6464))

    input_png = os.path.join(args.out, "input.png")
    if args.image:
        img = Image.open(args.image).convert("RGBA")
        img.save(input_png)
        rgba = np.asarray(img)
    else:
        rgba = make_synthetic_rgba(input_png, size=256)

    premul, alpha = preprocess_rgba(rgba, target=int(cfg.get("dino_image_size", 518)))

    # Fixed noise x0 saved in fixture so Zig compares against identical initial noise.
    rng = np.random.default_rng(args.seed)
    num_latent = int(cfg.get("num_latents", 8192))
    dim_latent = int(cfg.get("latent_dim", 32))
    x0_np = rng.standard_normal((1, num_latent, dim_latent)).astype(np.float32)

    out_tensors = {
        "image_premul": mx.array(premul),
        "image_alpha": mx.array(alpha),
        "x0": mx.array(x0_np),
    }

    # Build and run MLX reference modules from ml-flito using the converted pack weights.
    from lito.mlx.models.dino import MLXDinoViT
    from lito.mlx.models.spatial_dino import MLXSpatialDinov2
    from lito.mlx.models.dit_imf import MultiHeadFullSelfDiffusionTransformer
    from lito.mlx.models.dit import DiffusionTransformer

    dino_weights = mx.load(os.path.join(args.pack, "dinov2.safetensors"))
    gen_weights = mx.load(os.path.join(args.pack, "generator.safetensors"))

    ph = int(cfg["dino_image_size"]) // int(cfg["dino_patch_size"])
    dino = MLXDinoViT(
        embed_dim=int(cfg["dino_embed_dim"]),
        patch_size=int(cfg["dino_patch_size"]),
        num_heads=int(cfg["dino_heads"]),
        num_blocks=int(cfg["dino_blocks"]),
        num_register_tokens=int(cfg["dino_num_registers"]),
        target_ph=ph,
        target_pw=ph,
    )
    dino.load_weights(list(dino_weights.items()), strict=True)
    mx.eval(dino.parameters())

    # ImageNet norm on premultiplied RGB
    mean = mx.array([0.485, 0.456, 0.406], dtype=mx.float32)
    std = mx.array([0.229, 0.224, 0.225], dtype=mx.float32)
    rgb_norm = (mx.array(premul) - mean) / std
    rgb_nchw = rgb_norm[None].transpose(0, 3, 1, 2)  # (1, 3, H, W)
    x_d = dino.patch_embed(rgb_nchw)
    cls_tok = mx.broadcast_to(dino.cls_token, (1, 1, int(cfg["dino_embed_dim"])))
    reg_tok = mx.broadcast_to(dino.register_tokens, (1, int(cfg["dino_num_registers"]), int(cfg["dino_embed_dim"])))
    x_d = mx.concatenate([cls_tok + dino.pos_embed[:, :1], reg_tok, x_d + dino.pos_embed[:, 1:]], axis=1)
    taps = []
    for idx, blk in enumerate(dino.blocks):
        x_d = blk(x_d)
        if idx in (4, 11, 17, 23):
            taps.append(x_d)
    dino_cat = mx.concatenate(taps, axis=-1)
    # Non-affine LayerNorm eps=1e-5
    mu = mx.mean(dino_cat, axis=-1, keepdims=True)
    var = mx.mean((dino_cat - mu) ** 2, axis=-1, keepdims=True)
    dino_4096 = (dino_cat - mu) / mx.sqrt(var + 1e-5)

    # Learnable RGBA branch
    rgba_in = mx.concatenate([rgb_norm[None], mx.array(alpha)[None]], axis=-1)  # (1, H, W, 4)
    lm_w = gen_weights["patch_encoder.learnable_model.weight"].astype(mx.float32)
    lm_b = gen_weights["patch_encoder.learnable_model.bias"].astype(mx.float32)
    lm_pad = gen_weights["patch_encoder.learnable_paddings"].astype(mx.float32)
    ps = int(cfg["dino_patch_size"])
    patches = mx.conv2d(rgba_in, lm_w, stride=ps) + lm_b
    patches = patches.reshape(1, -1, patches.shape[-1])
    pad_b = mx.broadcast_to(lm_pad[None], (1, lm_pad.shape[0], lm_pad.shape[1]))
    learn_1024 = mx.concatenate([pad_b, patches], axis=1)
    cond = mx.concatenate([dino_4096, learn_1024], axis=-1).astype(mx.float32)
    mx.eval(cond)
    out_tensors["cond_tokens"] = cond

    # Generator forward
    arch = cfg["arch"]
    dit_weights = [(k, v) for k, v in gen_weights.items() if not k.startswith("patch_encoder.")]
    if arch == "dit_imf":
        gen = MultiHeadFullSelfDiffusionTransformer(
            num_latent=num_latent,
            dim_latent=dim_latent,
            dim_hidden=int(cfg["dit_hidden_size"]),
            dim_cond_token=cond.shape[-1],
            patch_size=1,
            num_shared_blocks=int(cfg["dit_blocks"]),
            num_self_heads=int(cfg["dit_heads"]),
            mlp_ratio=3.0,
            use_rmsnorm=True,
            use_swiglu=True,
            norm_type="rmsnorm",
            num_time_start_tokens=32,
            num_time_end_tokens=32,
            num_time_delta_tokens=32,
            use_adaln_time_start=False,
            use_adaln_time_end=False,
            use_adaln_time_delta=False,
            dim_output=dim_latent,
        )
        gen.load_weights(dit_weights, strict=False)
        mx.eval(gen.parameters())
        x = mx.array(x0_np)
        dt = 1.0 / float(steps)
        for s in range(steps):
            t_start = mx.array([s * dt], dtype=mx.float32)
            t_end = mx.array([(s + 1) * dt], dtype=mx.float32)
            v = gen(x.astype(mx.float16), t_start=t_start, t_end=t_end, cond=cond.astype(mx.float16))[0]
            x = x + v.astype(mx.float32) * dt
            mx.eval(x)
    else:
        gen = DiffusionTransformer(
            num_latent=num_latent,
            dim_latent=dim_latent,
            dim_hidden=int(cfg["dit_hidden_size"]),
            dim_cond_token=cond.shape[-1],
            patch_size=1,
            num_blocks=int(cfg["dit_blocks"]),
            num_self_heads=int(cfg["dit_heads"]),
            dim_output=dim_latent,
        )
        gen.load_weights(dit_weights, strict=False)
        mx.eval(gen.parameters())
        x = mx.array(x0_np)
        t_eps = float(cfg.get("t_eps", 1e-4))
        ts = np.linspace(t_eps, 1.0, steps + 1, dtype=np.float32)
        for s in range(steps):
            t_cur = mx.array([ts[s]], dtype=mx.float32)
            dt = float(ts[s + 1] - ts[s])
            v = gen(x.astype(mx.bfloat16), t_cur, cond.astype(mx.bfloat16))
            x = x + v.astype(mx.float32) * dt
            mx.eval(x)

    latents = x * latent_std + latent_mean
    mx.eval(latents)
    out_tensors["latents"] = latents

    # ── Stage 3: voxel_decoder -> ss_dec -> occ_ijk (in fp32 MLX) ──
    gs_w = mx.load(os.path.join(args.pack, "gs_decoder.safetensors"))

    def _ln(t, w, b, eps=1e-6):
        t32 = t.astype(mx.float32)
        mu = mx.mean(t32, axis=-1, keepdims=True)
        var = mx.mean((t32 - mu) ** 2, axis=-1, keepdims=True)
        return (t32 - mu) * mx.rsqrt(var + eps) * w.astype(mx.float32) + b.astype(mx.float32)

    def _rms(t, s, eps=1e-8):
        t32 = t.astype(mx.float32)
        return t32 * mx.rsqrt(mx.mean(t32 * t32, axis=-1, keepdims=True) + eps) * s.astype(mx.float32)

    def _lin(t, prefix, bias=True):
        out = t @ gs_w[prefix + ".weight"].astype(mx.float32).T
        if bias and (prefix + ".bias") in gs_w:
            out = out + gs_w[prefix + ".bias"].astype(mx.float32)
        return out

    def _gelu_tanh(t):
        return 0.5 * t * (1.0 + mx.tanh(np.sqrt(2.0 / np.pi) * (t + 0.044715 * t * t * t)))

    def _fourier(pos, include_input, max_log2, n_freqs):
        freqs = 2.0 ** mx.linspace(0.0, max_log2, n_freqs, dtype=mx.float32)
        ang = pos[..., None] * freqs  # (..., 3, F)
        ang = ang.reshape(*pos.shape[:-1], -1)
        parts = ([pos] if include_input else []) + [mx.sin(ang), mx.cos(ang)]
        return mx.concatenate(parts, axis=-1)

    def _run_voxel_decoder(pfx, lat_in, g, n_blocks, n_heads):
        kv = _lin(lat_in.astype(mx.float32), pfx + ".input_linear")
        step = 2.0 / float(g)
        axis = (np.arange(g, dtype=np.float32) + 0.5) * step - 1.0
        zz, yy, xx = np.meshgrid(axis, axis, axis, indexing="ij")
        coords = mx.array(np.stack([zz, yy, xx], axis=-1).reshape(1, g * g * g, 3))
        dim_p = int(gs_w[pfx + ".net.init_query"].shape[-1])
        pe = _fourier(coords, True, np.log2(g) + 1.0, dim_p // 4)
        q = gs_w[pfx + ".net.init_query"].astype(mx.float32).reshape(1, g * g * g, dim_p)
        q = q + _lin(pe, pfx + ".net.init_query_linear")
        for bi in range(n_blocks):
            bp = f"{pfx}.net.encoder.blocks.{bi}"
            ca = bp + ".ca_layer"
            qn = _ln(q, gs_w[ca + ".layernorm_q.weight"], gs_w[ca + ".layernorm_q.bias"], 1e-5)
            kvn = _ln(kv, gs_w[ca + ".layernorm_kv.weight"], gs_w[ca + ".layernorm_kv.bias"], 1e-5)
            qh = _rms(_lin(qn, ca + ".linear_q"), gs_w[ca + ".rmsnorm_q.scale"])
            kvh = _lin(kvn, ca + ".linear_kv")
            dq = qh.shape[-1]
            kh = _rms(kvh[..., :dq], gs_w[ca + ".rmsnorm_k.scale"])
            vh = kvh[..., dq:]
            hd = dq // n_heads
            qh = qh.reshape(1, -1, n_heads, hd).transpose(0, 2, 1, 3)
            kh = kh.reshape(1, -1, n_heads, hd).transpose(0, 2, 1, 3)
            vh = vh.reshape(1, -1, n_heads, hd).transpose(0, 2, 1, 3)
            attn = mx.fast.scaled_dot_product_attention(qh, kh, vh, scale=hd ** -0.5)
            attn = attn.transpose(0, 2, 1, 3).reshape(1, -1, dq)
            q = q + _lin(attn, ca + ".linear_out")
            cn = _ln(q, gs_w[bp + ".ca_ln.weight"], gs_w[bp + ".ca_ln.bias"], 1e-6)
            q = q + _lin(_gelu_tanh(_lin(cn, bp + ".ca_mlp.fc1")), bp + ".ca_mlp.fc2")
            for si in range(2):
                n1 = _ln(q, gs_w[f"{bp}.ln1_layers.{si}.weight"], gs_w[f"{bp}.ln1_layers.{si}.bias"], 1e-6)
                qkv = _lin(n1, f"{bp}.sa_layers.{si}.linear_qkv")
                sq = _rms(qkv[..., :dq], gs_w[f"{bp}.sa_layers.{si}.rmsnorm_q.scale"])
                sk = _rms(qkv[..., dq:2 * dq], gs_w[f"{bp}.sa_layers.{si}.rmsnorm_k.scale"])
                sv = qkv[..., 2 * dq:]
                sq = sq.reshape(1, -1, n_heads, hd).transpose(0, 2, 1, 3)
                sk = sk.reshape(1, -1, n_heads, hd).transpose(0, 2, 1, 3)
                sv = sv.reshape(1, -1, n_heads, hd).transpose(0, 2, 1, 3)
                sa = mx.fast.scaled_dot_product_attention(sq, sk, sv, scale=hd ** -0.5)
                sa = sa.transpose(0, 2, 1, 3).reshape(1, -1, dq)
                q = q + _lin(sa, f"{bp}.sa_layers.{si}.linear_out")
                n2 = _ln(q, gs_w[f"{bp}.ln2_layers.{si}.weight"], gs_w[f"{bp}.ln2_layers.{si}.bias"], 1e-6)
                q = q + _lin(_gelu_tanh(_lin(n2, f"{bp}.mlp_layers.{si}.fc1")), f"{bp}.mlp_layers.{si}.fc2")
            mx.eval(q)
        qf = _ln(q, gs_w[pfx + ".final_layer.norm_final.weight"], gs_w[pfx + ".final_layer.norm_final.bias"], 1e-6)
        out = _lin(qf, pfx + ".final_layer.linear")
        return out.reshape(1, g, g, g, -1)

    def _silu(t):
        return t * mx.sigmoid(t)

    def _conv3d(t, pfx):
        w = gs_w[pfx + ".weight"].astype(mx.float32)
        b = gs_w[pfx + ".bias"].astype(mx.float32)
        return mx.conv3d(t, w, stride=1, padding=1) + b

    def _res3d(t, pfx):
        h = _conv3d(_silu(_ln(t, gs_w[pfx + ".norm1.weight"], gs_w[pfx + ".norm1.bias"], 1e-5)), pfx + ".conv1")
        h = _conv3d(_silu(_ln(h, gs_w[pfx + ".norm2.weight"], gs_w[pfx + ".norm2.bias"], 1e-5)), pfx + ".conv2")
        return t + h

    def _up3d(t, pfx):
        h = _conv3d(t, pfx + ".conv")
        b, d, hh, w, c8 = h.shape
        c = c8 // 8
        h = h.reshape(b, d, hh, w, c, 2, 2, 2).transpose(0, 1, 5, 2, 6, 3, 7, 4).reshape(b, d * 2, hh * 2, w * 2, c)
        return h

    g_vox = int(cfg["voxel_res"]) // 4
    ss_lat = _run_voxel_decoder("voxel_decoder", latents, g_vox, int(cfg["voxel_blocks"]), int(cfg["voxel_heads"]))
    h = _conv3d(ss_lat, "ss_dec.input_layer")
    h = _res3d(h, "ss_dec.middle_block.0")
    h = _res3d(h, "ss_dec.middle_block.1")
    h = _res3d(h, "ss_dec.blocks.0")
    h = _res3d(h, "ss_dec.blocks.1")
    h = _up3d(h, "ss_dec.blocks.2")
    h = _res3d(h, "ss_dec.blocks.3")
    h = _res3d(h, "ss_dec.blocks.4")
    h = _up3d(h, "ss_dec.blocks.5")
    h = _res3d(h, "ss_dec.blocks.6")
    h = _res3d(h, "ss_dec.blocks.7")
    h = _conv3d(_silu(_ln(h, gs_w["ss_dec.out_layer.0.weight"], gs_w["ss_dec.out_layer.0.bias"], 1e-5)), "ss_dec.out_layer.2")
    mx.eval(h)

    logits_np = np.asarray(h[0, ..., 0])  # (Z, Y, X)
    res_occ = logits_np.shape[0]
    occ_zyx = np.argwhere(logits_np >= 0.0)  # (M, 3) in (z, y, x)
    occ_xyz = occ_zyx[:, [2, 1, 0]].astype(np.int32)
    order = np.lexsort((occ_xyz[:, 2], occ_xyz[:, 1], occ_xyz[:, 0]))
    occ_xyz = occ_xyz[order]
    out_tensors["occ_ijk"] = mx.array(occ_xyz)
    occ_xyz_w = ((occ_xyz.astype(np.float32) + 0.5) * (2.0 / float(res_occ)) - 1.0).astype(np.float32)

    # ── Stage 4: GaussianDecoderXv via Apple's MLXGaussianDecoderXv ──
    from lito.mlx.models.gaussian_decoder import (
        MLXGaussianDecoderXv,
        MLXOutputMLP,
        MLXSPointPerceiverEncoder,
        MLXSPointPerceiverEncoderBlock,
    )
    from lito.mlx.models.layers import FourierEmbed as MLXFourierEmbed

    def _build_voxel_info(coords_np, cell_width=0.25, shift=0.0):
        cell = np.floor((coords_np + shift) / cell_width).astype(np.int64)
        keys = (cell[:, 0] + 1024) * (2048 * 2048) + (cell[:, 1] + 1024) * 2048 + (cell[:, 2] + 1024)
        order = np.argsort(keys, kind="stable")
        back = np.empty_like(order)
        back[order] = np.arange(len(order))
        sk = keys[order]
        _, counts = np.unique(sk, return_counts=True)
        cu = np.concatenate([[0], np.cumsum(counts)]).astype(np.int32)
        return {
            "forward_idxs": mx.array(order.astype(np.int32)),
            "backward_idxs": mx.array(back.astype(np.int32)),
            "cu_seq_lens": [mx.array(cu)],
            "max_seq_lens": [int(counts.max())],
            "chunk_start_idxs": [0, int(len(order))],
        }

    gs_dim = int(cfg["gs_hidden_dim"])
    gs_heads = int(cfg["gs_heads"])
    gs_blocks = int(cfg["gs_blocks"])
    gs_exp = int(cfg["gs_per_voxel"])
    gs_xyz_enc = MLXFourierEmbed(dim_pos=3, include_input=False, min_freq_log2=0.0, max_freq_log2=12.0, num_freqs=32, log_sampling=True)
    gs_pl = __import__("mlx.nn", fromlist=["Linear"]).Linear(3 + 192, gs_dim)
    gs_pm = MLXOutputMLP(num_layers=1, dim_in=gs_dim, dim_hidden=gs_dim, dim_out=gs_dim, mlp_type="swiglu", mlp_add_bias=False, contract=False)
    gs_blks = [
        MLXSPointPerceiverEncoderBlock(
            dim_latent=gs_dim, dim_token=dim_latent, dim_qkv=gs_dim,
            cross_attn_type="full", self_attn_type="localized_voxel",
            num_self_attn=2, num_self_heads=gs_heads, num_cross_heads=gs_heads,
            use_rmsnorm=True, mlp_ratio=4.0, mlp_type="swiglu",
            linear_in_attn_add_bias=True, mlp_add_bias=False, add_kv_linear=True,
        )
        for _ in range(gs_blocks)
    ]
    gs_shape_mlp = MLXOutputMLP(num_layers=1, dim_in=gs_dim, dim_hidden=gs_dim, dim_out=gs_exp * 10, mlp_type="swiglu", mlp_add_bias=False, contract=False)
    gs_color_mlp = MLXOutputMLP(num_layers=1, dim_in=gs_dim, dim_hidden=gs_dim, dim_out=gs_exp * 49, mlp_type="swiglu", mlp_add_bias=False, contract=False)
    gs_model = MLXGaussianDecoderXv(
        xyz_encoding=gs_xyz_enc, point_linear=gs_pl, point_mlp=gs_pm,
        perceiver=MLXSPointPerceiverEncoder(blocks=gs_blks),
        gs_output_shape_mlp=gs_shape_mlp, gs_output_color_mlp=gs_color_mlp,
        gs_expansion_ratio=gs_exp, given_point_inputs=["xyz", "xyz_encoded"],
    )
    gs_weights = [(k[len("gs_decoder."):], v.astype(mx.float32)) for k, v in gs_w.items() if k.startswith("gs_decoder.")]
    gs_model.load_weights(gs_weights, strict=False)
    mx.eval(gs_model.parameters())

    m_occ = occ_xyz_w.shape[0]
    coords_mx = mx.array(occ_xyz_w)
    vi0 = _build_voxel_info(occ_xyz_w, cell_width=0.25, shift=0.0)
    vi1 = _build_voxel_info(occ_xyz_w, cell_width=0.25, shift=0.125)
    vi_per_block = [[vi0, vi1] for _ in range(gs_blocks)]
    shape_raw, color_raw = gs_model(latents.reshape(num_latent, dim_latent), coords_mx, [m_occ], [num_latent], vi_per_block)
    mx.eval(shape_raw, color_raw)
    sr = np.asarray(shape_raw).reshape(m_occ, gs_exp, 10)
    cr = np.asarray(color_raw).reshape(m_occ, gs_exp, 49)
    sig = lambda z: 1.0 / (1.0 + np.exp(-z))
    gs_xyz = ((sig(sr[..., 0:3]) * 2.0 - 1.0) * 0.05 + occ_xyz_w[:, None, :]).reshape(-1, 3).astype(np.float32)
    q_raw = sr[..., 3:7]
    gs_rot = (q_raw / np.maximum(np.linalg.norm(q_raw, axis=-1, keepdims=True), 1e-12)).reshape(-1, 4).astype(np.float32)
    gs_scale = np.sqrt((sig(sr[..., 7:10]) * 0.01) ** 2 + 0.001 ** 2).reshape(-1, 3).astype(np.float32)
    gs_opacity = sig(cr[..., 0] + 0.1).reshape(-1).astype(np.float32)
    gs_dc = cr[..., 1:4].reshape(-1, 3).astype(np.float32)
    out_tensors["gs_xyz"] = mx.array(gs_xyz)
    out_tensors["gs_rot"] = mx.array(gs_rot)
    out_tensors["gs_scale"] = mx.array(gs_scale)
    out_tensors["gs_opacity"] = mx.array(gs_opacity)
    out_tensors["gs_dc"] = mx.array(gs_dc)

    out_path = os.path.join(args.out, "fixtures.safetensors")
    mx.save_safetensors(out_path, out_tensors, metadata={"format": "mlx", "seed": str(args.seed), "steps": str(steps)})
    print(f"wrote {out_path} ({len(out_tensors)} tensors, occ={m_occ}, gs={gs_xyz.shape[0]}) and {input_png}")


if __name__ == "__main__":
    main()
