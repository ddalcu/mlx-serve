#!/usr/bin/env python3
"""Reference parity oracle and synthetic checkpoint generator for Mistral 5 / NemoChonk.

Matches the exact forward-pass math and consolidated checkpoint layout of
`vllm/models/mistral/mistral_large5/nvidia/` (Mistral5-NemoChonk-Preview) in pure
PyTorch + NumPy + safetensors (no CUDA or vLLM dependency required).

Generates four tiny, deterministic synthetic checkpoints in Mistral consolidated format
(`params.json` + `consolidated-00001-of-00001.safetensors` +
`consolidated.safetensors.index.json`) plus golden reference outputs
(`fixture.safetensors`) covering Nano, Flash, Pixtral Vision, and MTP regimes:

  <out>/nano/
    pack/params.json
    pack/consolidated-00001-of-00001.safetensors
    pack/consolidated.safetensors.index.json
    fixture.safetensors
      - hybrid_layer_pattern = "M-M*EMEM-" (9 sublayers -> 5 blocks: GDP+Dense,
        GDP-only, DSA(full)+ShortcutMoE, GDP+ShortcutMoE, GDP+Dense)
      - residual_in_fp32 = False, router_bias_space = "score",
        decay_lower_bound = None, unemb_logits_in_fp32 = True
      - Packed OCP MXFP4 routed experts (uint8 nibbles + uint8 E8M0 scales)
      - Mixed BF16 + MXFP8-scaled trunk (BF16 weights + FP32 qscale_weight on
        dense FFN, DSA attn/indexer.wq_b, shared_experts; unscaled BF16 on GDP,
        latent projections, gate, embeddings, lm_head) matching the real
        NemoChonk-Nano-95B-A7B-Preview checkpoint headers.
      - Includes dummy vision/MTP/qscale_act keys to test text-only v1 ignoring.

  <out>/flash/
    pack/params.json
    pack/consolidated-00001-of-00001.safetensors
    pack/consolidated.safetensors.index.json
    fixture.safetensors
      - hybrid_layer_pattern = "M-*E*EM-" (8 sublayers -> 4 blocks: GDP+Dense,
        DSA(full)+ShortcutMoE, DSA(shared)+ShortcutMoE, GDP+Dense)
      - residual_in_fp32 = True, router_bias_space = "logit",
        decay_lower_bound = -20.0 (actively triggered), unemb_logits_in_fp32 = True
      - index_topk = 4 with seq_len = 12 -> exercises genuine sparse DSA top-k
        selection AND shared indexer reuse across consecutive DSA blocks!
      - Pure BF16 trunk (no qscale_weight) + packed OCP MXFP4 routed experts.

  <out>/vision/
    pack/params.json
    pack/consolidated-00001-of-00001.safetensors
    pack/consolidated.safetensors.index.json
    fixture.safetensors
      - Multimodal NemoChonk pack (text pattern "M-M*E" + 2-layer Pixtral ViT,
        patch_size=14, spatial_merge_size=2, 2D interleaved RoPE, channel-major
        2x2 patch_merger, GELU(tanh) vision_language_adapter, ALL vision weights
        pure BF16 with OIHW patch_conv matching real NemoChonk-Nano headers).
      - Two non-square test images of different sizes: (56, 84) -> merged (2, 3)
        and (84, 28) -> merged (3, 1), embedded in one multi-image prompt with
        [IMG]=10, [IMG_BREAK]=12, [IMG_END]=13 tokens.
      - Golden normalized pixels, per-stage vision outputs (vision_encoder_out,
        pre_norm_out, patch_merger_out, projected_image_embeds), merged
        inputs_embeds, and full multimodal logits_full + logits_step.

  <out>/mtp/
    pack/params.json
    pack/consolidated-00001-of-00001.safetensors
    pack/consolidated.safetensors.index.json
    fixture.safetensors
      - Nano-style trunk ("M-M*E") + sequential MTP drafter (n_layers=1,
        depth=3, norm_strategy="megatron", is_moe=True, shortcut_moe=True,
        DSA + packed OCP MXFP4 routed experts + MXFP8-snapped BF16/qscale_weight
        matching exact real NemoChonk-Nano-95B-A7B-Preview mtp_* headers).
      - Golden Round 0 (target prefill + MTP prefill sync + depth=3 sequential
        draft hidden states & logits + sub-stage debug tensors), Round 1 (4-token
        target verify + partial-accept a=1 rollback + target-grounded MTP sync +
        next depth=3 draft), and non-speculative greedy rollout reference.

Usage:
  /Users/ifioravanti/.venv/bin/python tests/dump_nemochonk_fixtures.py \\
      --out /tmp/nemochonk-fixtures
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

# OCP FP4 E2M1 LUT indexed by 4-bit code (sign in bit 3, exp in bits 2..1, mantissa bit 0).
_E2M1_VALUES = np.array(
    [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ],
    dtype=np.float32,
)
_E2M1_POS = _E2M1_VALUES[:8]
_E2M1_MIDS = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=np.float32)


def parse_hybrid_layer_pattern(pattern: str) -> tuple[list[str], list[str]]:
    """Mirror `vllm/models/mistral/common/layer_pattern.py:parse_hybrid_layer_pattern`."""
    mixers: list[str] = []
    ffns: list[str] = []
    for idx, ch in enumerate(pattern):
        if ch == "M":
            mixers.append("linear_attention")
            ffns.append("none")
        elif ch == "*":
            mixers.append("full_attention")
            ffns.append("none")
        elif ch in ("-", "E") and ffns and ffns[-1] == "none":
            ffns[-1] = "dense" if ch == "-" else "moe"
        else:
            raise ValueError(f"Invalid symbol {ch!r} at {idx} in {pattern!r}")
    return mixers, ffns


def blocks_of_sublayers(pattern: str) -> list[int]:
    """Mirror `vllm/models/mistral/common/layer_pattern.py:blocks_of_sublayers`."""
    blocks: list[int] = []
    block = -1
    for ch in pattern:
        if ch in ("M", "*"):
            block += 1
        blocks.append(block)
    return blocks


def quantize_mxfp4_e8m0(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize 2D tensor `[N, K]` (K % 32 == 0) to OCP MXFP4 (uint8 [N, K/2], uint8 [N, K/32]).

    Even element in low nibble (`raw & 0xF`), odd element in high nibble (`raw >> 4`).
    E8M0 scale = 2^(scale_u8 - 127). Matches `mxfp4_utils.py` and MLX `mode="mxfp4"`.
    """
    assert weight.ndim == 2 and weight.shape[1] % 32 == 0
    n, k = weight.shape
    w = weight.float().numpy().reshape(n, k // 32, 32)
    max_abs = np.max(np.abs(w), axis=-1)  # [N, K/32]

    # Round-to-nearest-even OCP E8M0 exponent: floor(log2(round_pow2(max_abs))) - 2.
    bits = max_abs.astype(np.float32).view(np.uint32)
    rounded_bits = (bits + np.uint32(0x200000)) & np.uint32(0x7F800000)
    rounded = rounded_bits.view(np.float32)
    eps = np.where(rounded == 0.0, np.float32(2.0 ** -126), np.float32(0.0))
    unbiased = np.floor(np.log2(rounded + eps)).astype(np.int32) - 2
    unbiased = np.clip(unbiased, -127, 127)
    scale_u8 = np.where(max_abs == 0.0, 0, unbiased + 127).astype(np.uint8)
    scale_f32 = np.where(
        scale_u8 == 0, 0.0, np.ldexp(np.float32(1.0), scale_u8.astype(np.int32) - 127)
    ).astype(np.float32)
    inv_scale = np.where(scale_f32 == 0.0, 0.0, 1.0 / scale_f32).astype(np.float32)

    scaled = w * inv_scale[..., None]
    signs = (scaled < 0).astype(np.uint8) << 3
    abs_s = np.abs(scaled)
    # Round-to-nearest-even on midpoints.
    mag = np.zeros_like(abs_s, dtype=np.uint8)
    for code_idx, mid in enumerate(_E2M1_MIDS):
        # Ties to even code: if code_idx is even, strictly greater rounds up;
        # if code_idx is odd, >= rounds up to the even code_idx + 1.
        if code_idx % 2 == 0:
            mag = np.where(abs_s > mid, code_idx + 1, mag)
        else:
            mag = np.where(abs_s >= mid, code_idx + 1, mag)
    codes = (signs | mag).reshape(n, k // 2, 2)
    packed = (codes[..., 0] | (codes[..., 1] << 4)).astype(np.uint8)
    return torch.from_numpy(packed), torch.from_numpy(scale_u8)


def dequantize_mxfp4_e8m0(packed: torch.Tensor, scale_u8: torch.Tensor) -> torch.Tensor:
    """Exact OCP MXFP4 dequantization to BF16 (`mxfp4_utils.py:L256-268`)."""
    raw = packed.numpy()
    low = _E2M1_VALUES[raw & 0xF]
    high = _E2M1_VALUES[(raw >> 4) & 0xF]
    vals = np.stack((low, high), axis=-1).reshape(*scale_u8.shape, 32)
    sc = scale_u8.numpy()
    scale_f32 = np.where(
        sc == 0, 0.0, np.ldexp(np.float32(1.0), sc.astype(np.int32) - 127)
    ).astype(np.float32)
    deq = (vals * scale_f32[..., None]).reshape(raw.shape[0], -1)
    return torch.from_numpy(deq).to(torch.bfloat16)


def quantize_mxfp8_scale_and_snap_bf16(
    weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute power-of-two FP32 `qscale_weight` [N, K/32] and snap BF16 weight.

    Snapping `weight` to `dequant(quant_fp8(w, scale), scale).to(bfloat16)` ensures
    zero discrepancy whether a loader uses the BF16 `.weight` directly (like a pure
    BF16 trunk loader) OR quantizes `.weight` with `.qscale_weight` into MXFP8 on load
    (like vLLM's `quantize_weight_to_mxfp8`).
    """
    assert weight.ndim == 2 and weight.shape[1] % 32 == 0
    n, k = weight.shape
    w = weight.float().reshape(n, k // 32, 32)
    amax = w.abs().amax(dim=-1)  # [N, K/32]
    # Upward power-of-two scale >= amax / 448.0.
    raw_scale = torch.clamp(amax / 448.0, min=2.0 ** -126)
    bits = raw_scale.view(torch.int32)
    # Round up to next power of 2 in IEEE-754 float32.
    pow2_bits = (bits + 0x007FFFFF) & 0x7F800000
    qscale_f32 = pow2_bits.view(torch.float32)
    q_fp8 = torch.clamp(w / qscale_f32.unsqueeze(-1), -448.0, 448.0).to(
        torch.float8_e4m3fn
    )
    snapped_bf16 = (q_fp8.float() * qscale_f32.unsqueeze(-1)).reshape(n, k).to(
        torch.bfloat16
    )
    return snapped_bf16, qscale_f32.contiguous()


def verify_mlx_mxfp4_parity(packed: torch.Tensor, scale_u8: torch.Tensor) -> None:
    """If MLX is available, assert our MXFP4 packing matches MLX bit-for-bit."""
    try:
        import mlx.core as mx
    except ImportError:
        return
    u8_np = np.ascontiguousarray(packed.numpy())
    if u8_np.shape[1] % 4 != 0:
        return
    u32_mx = mx.array(u8_np.view(np.uint32))
    sc_mx = mx.array(np.ascontiguousarray(scale_u8.numpy()))
    dq_mx = np.array(
        mx.dequantize(u32_mx, sc_mx, group_size=32, bits=4, mode="mxfp4", dtype=mx.float32)
    )
    dq_pt = dequantize_mxfp4_e8m0(packed, scale_u8).float().numpy()
    max_diff = float(np.max(np.abs(dq_mx - dq_pt)))
    assert max_diff == 0.0, f"MXFP4 MLX mismatch: {max_diff}"


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    x_f = x.float()
    var = (x_f * x_f).mean(dim=-1, keepdim=True)
    out = x_f * torch.rsqrt(var + eps) * weight.float()
    return out.to(weight.dtype)


def layer_norm(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float
) -> torch.Tensor:
    x_f = x.float()
    mean = x_f.mean(dim=-1, keepdim=True)
    var = ((x_f - mean) ** 2).mean(dim=-1, keepdim=True)
    out = (x_f - mean) * torch.rsqrt(var + eps) * weight.float() + bias.float()
    return out.to(weight.dtype)


def clamped_relu2(x: torch.Tensor, clamp_scale: float) -> torch.Tensor:
    """`relu((C * tanh(x.float() / C)).to(x.dtype)).square()` (`moe.py:L195-199`)."""
    clamped = (clamp_scale * torch.tanh(x.float() / clamp_scale)).to(x.dtype)
    return torch.relu(clamped).square()


def wide_read_normed(
    streams: torch.Tensor,
    read_logit: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """`WideResidualReadout.read_normed` (`wide_residual.py:L176-203,L441-447`)."""
    # streams: [T, S, H]
    factors = torch.sigmoid(read_logit.float()).to(streams.dtype).float()  # [S]
    mix = torch.einsum("s,tsh->th", factors, streams.float()).to(norm_weight.dtype)
    return rms_norm(mix, norm_weight, eps)


def wide_write(
    streams: torch.Tensor,
    update: torch.Tensor,
    write_logit: torch.Tensor,
    retention_logit: torch.Tensor,
    max_forget: float,
) -> torch.Tensor:
    """`WideResidualConnection.write` (`wide_residual.py:L179-183,L473-484`)."""
    w = (2.0 * torch.sigmoid(write_logit.float())).view(1, -1, 1)
    ret = (1.0 - max_forget * torch.sigmoid(-retention_logit.float())).view(1, -1, 1)
    out = streams.float() * ret + update.float().unsqueeze(1) * w
    return out.to(streams.dtype)


def linear_bf16(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return F.linear(x.to(torch.bfloat16), w.to(torch.bfloat16))


@dataclass
class BlockSpec:
    block_idx: int
    mixer_sublayer: int
    ffn_sublayer: int | None
    mixer_type: str  # "linear_attention" | "full_attention"
    ffn_type: str  # "none" | "dense" | "moe"
    dsa_mode: str  # "F" | "S" | "D"


def resolve_block_specs(params: dict[str, Any]) -> list[BlockSpec]:
    pattern = params["hybrid_layer_pattern"]
    layer_types, ffn_types = parse_hybrid_layer_pattern(pattern)
    sublayer_blocks = blocks_of_sublayers(pattern)

    sharing_str = params["dsa"]["sharing"]
    sublayer_sharing = sharing_str.split(",")
    assert len(sublayer_sharing) == len(pattern)

    mixer_sublayers: dict[int, int] = {}
    ffn_sublayers: dict[int, int] = {}
    for s_idx, (ch, b_idx) in enumerate(zip(pattern, sublayer_blocks, strict=True)):
        if ch in ("M", "*"):
            mixer_sublayers[b_idx] = s_idx
        else:
            ffn_sublayers[b_idx] = s_idx

    specs: list[BlockSpec] = []
    for b_idx, (m_type, f_type) in enumerate(zip(layer_types, ffn_types, strict=True)):
        m_sub = mixer_sublayers[b_idx]
        mode = {"full": "F", "shared": "S", "off": "D"}[sublayer_sharing[m_sub]]
        specs.append(
            BlockSpec(
                block_idx=b_idx,
                mixer_sublayer=m_sub,
                ffn_sublayer=ffn_sublayers.get(b_idx),
                mixer_type=m_type,
                ffn_type=f_type,
                dsa_mode=mode,
            )
        )
    return specs


def make_variant_params(variant: str) -> dict[str, Any]:
    if variant == "nano":
        pattern = "M-M*EMEM-"
        # 9 sublayers -> 5 blocks: M-, M, *E, ME, M-
        sharing = ["full" if ch == "*" else "off" for ch in pattern]
        return {
            "dim": 128,
            "n_layers": len(pattern),
            "head_dim": 256,
            "hidden_dim": 256,
            "n_heads": 2,
            "n_kv_heads": 1,
            "rope_theta": 10000.0,
            "norm_eps": 1e-5,
            "vocab_size": 256,
            "tied_embeddings": False,
            "max_position_embeddings": 4096,
            "max_seq_len": 4096,
            "residual_in_fp32": False,
            "unemb_logits_in_fp32": True,
            "hybrid_layer_pattern": pattern,
            "layer_naming_convention": "megatron",
            "nope": "nope",
            "ffn_type": "squared_relu",
            "squared_relu_tanh_clamp_scale": 16.0,
            "gdp": {
                "n_qk_heads": 2,
                "n_v_heads": 2,
                "qk_head_dim": 128,
                "v_head_dim": 64,
                "conv_kernel_size": 4,
                "output_gate": "mamba2",
                "decay": {"activation": "softplus", "lower_bound": None},
                "num_householder": 3,
            },
            "dsa": {
                "topk": 2048,
                "n_heads": 4,
                "head_dim": 128,
                "rope_head_dim": 0,
                "match_nope": True,
                "ssmax_scaling": False,
                "norm_eps": 1e-6,
                "sharing": ",".join(sharing),
                "fp8_indexer": True,
                "fp8_kv_cache": True,
            },
            "residual": {
                "residual_discount": None,
                "wide_residual": {
                    "num_residuals": 3,
                    "wide_embedding": False,
                    "write_init_scale": 0.01,
                    "retention": {"init": 0.999, "max_forget": 0.1},
                },
            },
            "moe": {
                "route_every_n": 1,
                "first_k_dense_replace": 0,
                "num_experts": 8,
                "num_experts_per_tok": 4,
                "num_expert_groups": 1,
                "num_expert_groups_per_tok": 1,
                "routed_scale": 3.16,
                "expert_hidden_dim": 128,
                "num_shared_experts": 1,
                "expert_latent_dim": 64,
                "expert_latent_rms_norm": True,
                "shortcut_moe_pos1": True,
                "experts_fake_quant": "mxfp4",
                "renorm_strategy": "NORMALIZED_SIGMOID",
                "use_load_balancing_bias": True,
                "router_bias_space": "score",
            },
            "quantization": {
                "qscheme_act": "BLOCK",
                "qformat_weight": "fp8_e4m3",
                "qdynamic_act": True,
                "qscheme_weight": "BLOCK",
                "use_ue8m0_for_qscales": True,
                "block_size_out": 1,
                "block_size_in": 32,
                "quantize_kv_a": False,
                "qformat_act": "fp8_e4m3",
                "quantize_attn_projections": True,
                "quantize_indexer_q_projection": True,
            },
            "converted": {"PackMxfp4RoutedExperts": True},
        }

    if variant == "flash":
        pattern = "M-*E*EM-"
        # 8 sublayers -> 4 blocks: M-, *E (full), *E (shared), M-
        sharing = ["off", "off", "full", "off", "shared", "off", "off", "off"]
        return {
            "dim": 128,
            "n_layers": len(pattern),
            "head_dim": 256,
            "hidden_dim": 256,
            "n_heads": 2,
            "n_kv_heads": 1,
            "rope_theta": 10000.0,
            "norm_eps": 1e-5,
            "vocab_size": 256,
            "tied_embeddings": False,
            "max_position_embeddings": 4096,
            "max_seq_len": 4096,
            "residual_in_fp32": True,
            "unemb_logits_in_fp32": True,
            "hybrid_layer_pattern": pattern,
            "layer_naming_convention": "megatron",
            "nope": "nope",
            "ffn_type": "squared_relu",
            "squared_relu_tanh_clamp_scale": 16.0,
            "gdp": {
                "n_qk_heads": 2,
                "n_v_heads": 2,
                "qk_head_dim": 128,
                "v_head_dim": 64,
                "conv_kernel_size": 4,
                "output_gate": "mamba2",
                "decay": {"activation": "softplus", "lower_bound": -20.0},
                "num_householder": 3,
            },
            "dsa": {
                "topk": 4,
                "n_heads": 4,
                "head_dim": 128,
                "rope_head_dim": 0,
                "match_nope": True,
                "ssmax_scaling": False,
                "norm_eps": 1e-6,
                "sharing": ",".join(sharing),
                "fp8_indexer": True,
                "fp8_kv_cache": True,
            },
            "residual": {
                "residual_discount": None,
                "wide_residual": {
                    "num_residuals": 3,
                    "wide_embedding": False,
                    "write_init_scale": 0.01,
                    "retention": {"init": 0.999, "max_forget": 0.1},
                },
            },
            "moe": {
                "route_every_n": 1,
                "first_k_dense_replace": 0,
                "num_experts": 8,
                "num_experts_per_tok": 4,
                "num_expert_groups": 1,
                "num_expert_groups_per_tok": 1,
                "routed_scale": 3.16,
                "expert_hidden_dim": 128,
                "num_shared_experts": 1,
                "expert_latent_dim": 64,
                "expert_latent_rms_norm": True,
                "shortcut_moe_pos1": True,
                "experts_fake_quant": "mxfp4",
                "renorm_strategy": "NORMALIZED_SIGMOID",
                "use_load_balancing_bias": True,
                "router_bias_space": "logit",
            },
            # Flash release layout: params.json may declare quantization or null,
            # while trunk stores pure BF16 without qscale_weight.
            "quantization": None,
            "converted": {"PackMxfp4RoutedExperts": True},
        }

    if variant == "vision":
        pattern = "M-M*E"
        # 5 sublayers -> 3 blocks: M- (GDP+Dense), M (GDP-only), *E (DSA full + MoE)
        sharing = ["full" if ch == "*" else "off" for ch in pattern]
        return {
            "dim": 128,
            "n_layers": len(pattern),
            "head_dim": 256,
            "hidden_dim": 256,
            "n_heads": 2,
            "n_kv_heads": 1,
            "rope_theta": 10000.0,
            "norm_eps": 1e-5,
            "vocab_size": 256,
            "tied_embeddings": False,
            "max_position_embeddings": 4096,
            "max_seq_len": 4096,
            "residual_in_fp32": False,
            "unemb_logits_in_fp32": True,
            "hybrid_layer_pattern": pattern,
            "layer_naming_convention": "megatron",
            "nope": "nope",
            "ffn_type": "squared_relu",
            "squared_relu_tanh_clamp_scale": 16.0,
            "gdp": {
                "n_qk_heads": 2,
                "n_v_heads": 2,
                "qk_head_dim": 128,
                "v_head_dim": 64,
                "conv_kernel_size": 4,
                "output_gate": "mamba2",
                "decay": {"activation": "softplus", "lower_bound": None},
                "num_householder": 3,
            },
            "dsa": {
                "topk": 2048,
                "n_heads": 4,
                "head_dim": 128,
                "rope_head_dim": 0,
                "match_nope": True,
                "ssmax_scaling": False,
                "norm_eps": 1e-6,
                "sharing": ",".join(sharing),
                "fp8_indexer": True,
                "fp8_kv_cache": True,
            },
            "residual": {
                "residual_discount": None,
                "wide_residual": {
                    "num_residuals": 3,
                    "wide_embedding": False,
                    "write_init_scale": 0.01,
                    "retention": {"init": 0.999, "max_forget": 0.1},
                },
            },
            "moe": {
                "route_every_n": 1,
                "first_k_dense_replace": 0,
                "num_experts": 8,
                "num_experts_per_tok": 4,
                "num_expert_groups": 1,
                "num_expert_groups_per_tok": 1,
                "routed_scale": 3.16,
                "expert_hidden_dim": 128,
                "num_shared_experts": 1,
                "expert_latent_dim": 64,
                "expert_latent_rms_norm": True,
                "shortcut_moe_pos1": True,
                "experts_fake_quant": "mxfp4",
                "renorm_strategy": "NORMALIZED_SIGMOID",
                "use_load_balancing_bias": True,
                "router_bias_space": "score",
            },
            "vision_encoder": {
                "image_token_id": 10,
                "image_break_token_id": 12,
                "image_end_token_id": 13,
                "intermediate_size": 128,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "mm_projector_id": "patch_merge",
                "spatial_merge_size": 2,
                "hidden_size": 64,
                "num_channels": 3,
                "image_size": 280,
                "max_image_size": 280,
                "patch_size": 14,
                "rope_theta": 10000.0,
                "add_pre_mm_projector_layer_norm": True,
                "adapter_bias": False,
                "projector_gelu_tanh_approximate": True,
            },
            "quantization": None,
            "converted": {"PackMxfp4RoutedExperts": True},
        }

    if variant == "mtp":
        pattern = "M-M*E"
        sharing = ["full" if ch == "*" else "off" for ch in pattern]
        return {
            "dim": 128,
            "n_layers": len(pattern),
            "head_dim": 256,
            "hidden_dim": 256,
            "n_heads": 2,
            "n_kv_heads": 1,
            "rope_theta": 10000.0,
            "norm_eps": 1e-5,
            "vocab_size": 256,
            "tied_embeddings": False,
            "max_position_embeddings": 4096,
            "max_seq_len": 4096,
            "residual_in_fp32": False,
            "unemb_logits_in_fp32": True,
            "hybrid_layer_pattern": pattern,
            "layer_naming_convention": "megatron",
            "nope": "nope",
            "ffn_type": "squared_relu",
            "squared_relu_tanh_clamp_scale": 16.0,
            "gdp": {
                "n_qk_heads": 2,
                "n_v_heads": 2,
                "qk_head_dim": 128,
                "v_head_dim": 64,
                "conv_kernel_size": 4,
                "output_gate": "mamba2",
                "decay": {"activation": "softplus", "lower_bound": None},
                "num_householder": 3,
            },
            "dsa": {
                "topk": 2048,
                "n_heads": 4,
                "head_dim": 128,
                "rope_head_dim": 0,
                "match_nope": True,
                "ssmax_scaling": False,
                "norm_eps": 1e-6,
                "sharing": ",".join(sharing),
                "fp8_indexer": True,
                "fp8_kv_cache": True,
            },
            "residual": {
                "residual_discount": None,
                "wide_residual": {
                    "num_residuals": 3,
                    "wide_embedding": False,
                    "write_init_scale": 0.01,
                    "retention": {"init": 0.999, "max_forget": 0.1},
                },
            },
            "moe": {
                "route_every_n": 1,
                "first_k_dense_replace": 0,
                "num_experts": 8,
                "num_experts_per_tok": 4,
                "num_expert_groups": 1,
                "num_expert_groups_per_tok": 1,
                "routed_scale": 3.16,
                "expert_hidden_dim": 128,
                "num_shared_experts": 1,
                "expert_latent_dim": 64,
                "expert_latent_rms_norm": True,
                "shortcut_moe_pos1": True,
                "experts_fake_quant": "mxfp4",
                "renorm_strategy": "NORMALIZED_SIGMOID",
                "use_load_balancing_bias": True,
                "router_bias_space": "score",
            },
            "mtp": {
                "n_layers": 1,
                "depth": 3,
                "ragged_attention": None,
                "target_activation_layers": "-1",
                "norm_strategy": "megatron",
                "dspark": None,
                "is_moe": True,
                "nope": "nope",
                "shortcut_moe": True,
                "dsa": {
                    "topk": 2048,
                    "n_heads": 4,
                    "head_dim": 128,
                    "rope_head_dim": 0,
                    "match_nope": True,
                    "ssmax_scaling": False,
                    "norm_eps": 1e-6,
                    "sharing": None,
                    "fp8_indexer": True,
                    "fp8_kv_cache": False,
                },
            },
            "quantization": {
                "qscheme_act": "BLOCK",
                "qformat_weight": "fp8_e4m3",
                "qdynamic_act": True,
                "qscheme_weight": "BLOCK",
                "use_ue8m0_for_qscales": True,
                "block_size_out": 1,
                "block_size_in": 32,
                "quantize_kv_a": False,
                "qformat_act": "fp8_e4m3",
                "quantize_attn_projections": True,
                "quantize_indexer_q_projection": True,
            },
            "converted": {"PackMxfp4RoutedExperts": True},
        }

    raise ValueError(f"Unknown variant: {variant}")


def build_weights(
    params: dict[str, Any],
    specs: list[BlockSpec],
    rng: np.random.Generator,
    *,
    with_mxfp8_scales: bool,
    trigger_decay_clamp: bool,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Build (disk_tensors, runtime_bf16_weights) for a NemoChonk variant.

    `disk_tensors` uses the exact Mistral consolidated key names & dtypes verified
    from the real NemoChonk-Nano-95B-A7B-Preview safetensors headers.
    `runtime_bf16_weights` stores the exact dequantized BF16 matrices used by the
    reference forward pass (for MXFP4 experts and snapped MXFP8 trunk linears).
    """
    H = params["dim"]
    V = params["vocab_size"]
    S = params["residual"]["wide_residual"]["num_residuals"]
    I_dense = params["hidden_dim"]

    n_heads = params["n_heads"]
    n_kv_heads = params["n_kv_heads"]
    head_dim = params["head_dim"]

    gdp = params["gdp"]
    h_k = gdp["n_qk_heads"]
    h_v = gdp["n_v_heads"]
    d_k = gdp["qk_head_dim"]
    d_v = gdp["v_head_dim"]
    k_hh = gdp["num_householder"]
    conv_w = gdp["conv_kernel_size"]

    dsa = params["dsa"]
    idx_h = dsa["n_heads"]
    idx_d = dsa["head_dim"]

    moe = params["moe"]
    n_exp = moe["num_experts"]
    i_moe = moe["expert_hidden_dim"]
    d_lat = moe["expert_latent_dim"]
    n_shared = moe["num_shared_experts"]

    disk: dict[str, torch.Tensor] = {}
    rt: dict[str, torch.Tensor] = {}

    def rand_mat(rows: int, cols: int, gain: float = 0.6) -> torch.Tensor:
        arr = gain * rng.standard_normal((rows, cols)) / math.sqrt(cols)
        return torch.from_numpy(arr.astype(np.float32)).to(torch.bfloat16)

    def rand_norm(dim: int) -> torch.Tensor:
        arr = 1.0 + 0.1 * rng.standard_normal((dim,))
        return torch.from_numpy(arr.astype(np.float32)).to(torch.bfloat16)

    def rand_bias(dim: int, scale: float = 0.1, dtype=torch.bfloat16) -> torch.Tensor:
        arr = scale * rng.standard_normal((dim,))
        return torch.from_numpy(arr.astype(np.float32)).to(dtype)

    def put_bf16(key: str, tensor: torch.Tensor) -> None:
        t = tensor.to(torch.bfloat16).contiguous()
        disk[key] = t
        rt[key] = t

    def put_trunk_linear(key: str, rows: int, cols: int, *, scaled: bool, gain: float = 0.6) -> None:
        w = rand_mat(rows, cols, gain=gain)
        if scaled and with_mxfp8_scales:
            w_snapped, qscale = quantize_mxfp8_scale_and_snap_bf16(w)
            disk[f"{key}.weight"] = w_snapped
            disk[f"{key}.qscale_weight"] = qscale
            rt[f"{key}.weight"] = w_snapped
        else:
            put_bf16(f"{key}.weight", w)

    # Global trunk weights
    put_bf16("tok_embeddings.weight", rand_mat(V, H, gain=1.0))
    put_bf16("wide_residual_readout.read_logit", rand_bias(S, scale=0.5))
    put_bf16("norm.weight", rand_norm(H))
    put_bf16("output.weight", rand_mat(V, H, gain=0.8))

    if with_mxfp8_scales:
        # Dummy ignored keys matching real checkpoint to verify text-only v1 loader skips them.
        disk["vision_encoder.ln_pre.weight"] = rand_norm(32)
        disk["mtp_norm.weight"] = rand_norm(H)

    checked_mlx_mxfp4 = False

    for spec in specs:
        m_pre = f"layers.{spec.mixer_sublayer}"
        put_bf16(f"{m_pre}.attention_norm.weight", rand_norm(H))
        put_bf16(f"{m_pre}.attention_connection.reader.read_logit", rand_bias(S, 0.5))
        put_bf16(f"{m_pre}.attention_connection.writer.write_logit", rand_bias(S, 0.5))
        put_bf16(
            f"{m_pre}.attention_connection.writer.discount.retention_logit",
            rand_bias(S, 0.5),
        )

        if spec.mixer_type == "linear_attention":
            # GDP stays unscaled BF16 in both Nano and Flash real checkpoints.
            put_trunk_linear(f"{m_pre}.attention.wq", h_k * d_k, H, scaled=False)
            put_trunk_linear(f"{m_pre}.attention.wk", h_k * k_hh * d_k, H, scaled=False)
            put_trunk_linear(f"{m_pre}.attention.wv", h_v * k_hh * d_v, H, scaled=False)
            put_trunk_linear(f"{m_pre}.attention.wo_gate", h_v * d_v, H, scaled=False)
            put_trunk_linear(f"{m_pre}.attention.wo", H, h_v * d_v, scaled=False)
            put_trunk_linear(f"{m_pre}.attention.w_decay", h_v, H, scaled=False, gain=1.0)
            put_trunk_linear(f"{m_pre}.attention.w_beta", h_v * k_hh, H, scaled=False, gain=1.0)
            put_bf16(f"{m_pre}.attention.q_conv1d.weight", rand_mat(h_k * d_k, conv_w, gain=0.5))
            put_bf16(f"{m_pre}.attention.k_conv1d.weight", rand_mat(h_k * k_hh * d_k, conv_w, gain=0.5))
            put_bf16(f"{m_pre}.attention.v_conv1d.weight", rand_mat(h_v * k_hh * d_v, conv_w, gain=0.5))
            if trigger_decay_clamp:
                # Head 0 has large A_log + dt_bias so -exp(A_log)*softplus(decay+dt_bias) < -20.0
                # actively exercising decay_lower_bound=-20.0; head 1 stays moderate.
                a_log = np.array([2.8] + [math.log(2.0)] * (h_v - 1), dtype=np.float32)
                dt_bias = np.array([2.5] + [0.1] * (h_v - 1), dtype=np.float32)
            else:
                a_log = np.log(rng.uniform(0.5, 4.0, size=(h_v,))).astype(np.float32)
                dt_bias = (0.2 * rng.standard_normal((h_v,))).astype(np.float32)
            put_bf16(f"{m_pre}.attention.decay.A_log", torch.from_numpy(a_log))
            put_bf16(f"{m_pre}.attention.decay.dt_bias", torch.from_numpy(dt_bias))
            put_bf16(f"{m_pre}.attention.o_norm.weight", rand_norm(h_v * d_v))
            if with_mxfp8_scales and spec.block_idx == 0:
                disk[f"{m_pre}.attention.wq.qscale_act"] = torch.ones(1, dtype=torch.float32)
        else:
            # DSA Sparse MQA
            put_trunk_linear(f"{m_pre}.attention.wq", n_heads * head_dim, H, scaled=True)
            put_trunk_linear(f"{m_pre}.attention.wk", n_kv_heads * head_dim, H, scaled=True)
            put_trunk_linear(f"{m_pre}.attention.wv", n_kv_heads * head_dim, H, scaled=True)
            put_trunk_linear(f"{m_pre}.attention.wo", H, n_heads * head_dim, scaled=True)
            if spec.dsa_mode == "F":
                put_bf16(f"{m_pre}.attention.indexer.q_input_norm.weight", rand_norm(H))
                put_bf16(f"{m_pre}.attention.indexer.q_input_norm.bias", rand_bias(H, 0.1))
                # Larger gain on indexer q/k/weights gives well-separated top-k scores.
                put_trunk_linear(f"{m_pre}.attention.indexer.wq_b", idx_h * idx_d, H, scaled=True, gain=1.4)
                put_trunk_linear(f"{m_pre}.attention.indexer.wk", idx_d, H, scaled=False, gain=1.4)
                put_trunk_linear(f"{m_pre}.attention.indexer.weights_proj", idx_h, H, scaled=False, gain=1.5)
                put_bf16(f"{m_pre}.attention.indexer.k_norm.weight", rand_norm(idx_d))
                put_bf16(f"{m_pre}.attention.indexer.k_norm.bias", rand_bias(idx_d, 0.1))

        if spec.ffn_type == "dense":
            # Standalone dense FFN sits under its own sublayer index (`layers.1.*`, etc.)
            assert spec.ffn_sublayer is not None
            f_pre = f"layers.{spec.ffn_sublayer}"
            put_bf16(f"{f_pre}.ffn_norm.weight", rand_norm(H))
            put_bf16(f"{f_pre}.ffn_connection.reader.read_logit", rand_bias(S, 0.5))
            put_bf16(f"{f_pre}.ffn_connection.writer.write_logit", rand_bias(S, 0.5))
            put_bf16(
                f"{f_pre}.ffn_connection.writer.discount.retention_logit",
                rand_bias(S, 0.5),
            )
            put_trunk_linear(f"{f_pre}.ffn.ffn.w1", I_dense, H, scaled=True)
            put_trunk_linear(f"{f_pre}.ffn.ffn.w2", H, I_dense, scaled=True)
        elif spec.ffn_type == "moe":
            # Matching real NemoChonk-Nano headers: fused mixer + shortcut MoE weights
            # live under the mixer sublayer index (`layers.<m_sub>.*`).
            f_pre = m_pre
            put_bf16(f"{f_pre}.ffn_norm.weight", rand_norm(H))
            put_bf16(f"{f_pre}.ffn_connection.reader.read_logit", rand_bias(S, 0.5))
            put_bf16(f"{f_pre}.ffn_connection.writer.write_logit", rand_bias(S, 0.5))
            put_bf16(
                f"{f_pre}.ffn_connection.writer.discount.retention_logit",
                rand_bias(S, 0.5),
            )
            put_bf16(f"{f_pre}.shortcut_moe_pre_norm.weight", rand_norm(H))
            put_bf16(f"{f_pre}.shortcut_moe_reader.read_logit", rand_bias(S, 0.5))
            put_trunk_linear(f"{f_pre}.gate", n_exp, H, scaled=False, gain=1.5)
            # Well-spaced FP32 router_biases to keep top-k expert routing unambiguous.
            rb = (0.35 * rng.standard_normal((n_exp,))).astype(np.float32)
            rb_t = torch.from_numpy(rb)
            disk[f"{f_pre}.router_biases"] = rb_t
            rt[f"{f_pre}.router_biases"] = rb_t

            put_trunk_linear(f"{f_pre}.routed_expert_down_proj", d_lat, H, scaled=False)
            put_bf16(f"{f_pre}.routed_expert_norm.weight", rand_norm(d_lat))
            put_trunk_linear(f"{f_pre}.routed_expert_up_proj", H, d_lat, scaled=False)
            put_trunk_linear(
                f"{f_pre}.shared_experts.w1", i_moe * n_shared, H, scaled=True
            )
            put_trunk_linear(
                f"{f_pre}.shared_experts.w2", H, i_moe * n_shared, scaled=True
            )

            for e in range(n_exp):
                w1_raw = rand_mat(i_moe, d_lat, gain=0.7)
                w1_q, w1_s = quantize_mxfp4_e8m0(w1_raw)
                w2_raw = rand_mat(d_lat, i_moe, gain=0.7)
                w2_q, w2_s = quantize_mxfp4_e8m0(w2_raw)
                if not checked_mlx_mxfp4:
                    verify_mlx_mxfp4_parity(w1_q, w1_s)
                    verify_mlx_mxfp4_parity(w2_q, w2_s)
                    checked_mlx_mxfp4 = True
                disk[f"{f_pre}.experts.{e}.w1.weight"] = w1_q
                disk[f"{f_pre}.experts.{e}.w1.weight_scale"] = w1_s
                disk[f"{f_pre}.experts.{e}.w2.weight"] = w2_q
                disk[f"{f_pre}.experts.{e}.w2.weight_scale"] = w2_s
                rt[f"{f_pre}.experts.{e}.w1.weight"] = dequantize_mxfp4_e8m0(w1_q, w1_s)
                rt[f"{f_pre}.experts.{e}.w2.weight"] = dequantize_mxfp4_e8m0(w2_q, w2_s)

    return disk, rt


class ReferenceCache:
    """Per-block state cache for prefill + incremental decode verification."""

    def __init__(self, params: dict[str, Any], specs: list[BlockSpec]) -> None:
        gdp = params["gdp"]
        h_k = gdp["n_qk_heads"]
        h_v = gdp["n_v_heads"]
        d_k = gdp["qk_head_dim"]
        d_v = gdp["v_head_dim"]
        k_hh = gdp["num_householder"]
        conv_w = gdp["conv_kernel_size"]
        q_dim = h_k * d_k
        k_dim = h_k * k_hh * d_k
        v_dim = h_v * k_hh * d_v

        self.conv_state: dict[int, torch.Tensor] = {}
        self.ssm_state: dict[int, torch.Tensor] = {}
        self.k_cache: dict[int, torch.Tensor | None] = {}
        self.v_cache: dict[int, torch.Tensor | None] = {}
        self.idx_k_cache: dict[int, torch.Tensor | None] = {}
        for spec in specs:
            if spec.mixer_type == "linear_attention":
                self.conv_state[spec.block_idx] = torch.zeros(
                    q_dim + k_dim + v_dim, conv_w - 1, dtype=torch.bfloat16
                )
                self.ssm_state[spec.block_idx] = torch.zeros(
                    h_v, d_v, d_k, dtype=torch.float32
                )
            else:
                self.k_cache[spec.block_idx] = None
                self.v_cache[spec.block_idx] = None
                if spec.dsa_mode == "F":
                    self.idx_k_cache[spec.block_idx] = None


def forward_nemochonk(
    input_ids: torch.Tensor,
    params: dict[str, Any],
    specs: list[BlockSpec],
    rt: dict[str, torch.Tensor],
    cache: ReferenceCache,
    *,
    inputs_embeds: torch.Tensor | None = None,
    record_debug: bool = False,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Run exact MistralLarge5 forward pass over `input_ids` `[T]` (int32)."""
    T = input_ids.shape[0]
    S = params["residual"]["wide_residual"]["num_residuals"]
    max_forget = float(params["residual"]["wide_residual"]["retention"]["max_forget"])
    eps = float(params["norm_eps"])
    idx_eps = float(params["dsa"]["norm_eps"])
    clamp_scale = float(params["squared_relu_tanh_clamp_scale"])
    residual_in_fp32 = bool(params.get("residual_in_fp32", False))
    unemb_fp32 = bool(params.get("unemb_logits_in_fp32", False))

    gdp = params["gdp"]
    h_k = gdp["n_qk_heads"]
    h_v = gdp["n_v_heads"]
    d_k = gdp["qk_head_dim"]
    d_v = gdp["v_head_dim"]
    k_hh = gdp["num_householder"]
    decay_lb = gdp["decay"]["lower_bound"]
    q_dim = h_k * d_k
    k_dim = h_k * k_hh * d_k
    v_dim = h_v * k_hh * d_v

    n_heads = params["n_heads"]
    head_dim = params["head_dim"]
    dsa = params["dsa"]
    idx_h = dsa["n_heads"]
    idx_d = dsa["head_dim"]
    idx_topk = dsa["topk"]

    moe = params["moe"]
    n_exp = moe["num_experts"]
    top_k_exp = moe["num_experts_per_tok"]
    routed_scale = float(moe["routed_scale"])
    bias_space = moe["router_bias_space"]

    h0 = (
        inputs_embeds.to(torch.bfloat16)
        if inputs_embeds is not None
        else rt["tok_embeddings.weight"][input_ids.long()]
    )  # [T, H] BF16
    if residual_in_fp32:
        h0 = h0.float()
    streams = h0.unsqueeze(1).expand(T, S, -1).clone()  # [T, S, H]

    debug: dict[str, torch.Tensor] = {}
    last_topk_indices: torch.Tensor | None = None
    decay_clamp_hits = 0

    for spec in specs:
        b = spec.block_idx
        m_pre = f"layers.{spec.mixer_sublayer}"

        # 1. Pre-mixer wide-residual reads (both attention and shortcut MoE read pre-mixer!)
        mixer_in = wide_read_normed(
            streams,
            rt[f"{m_pre}.attention_connection.reader.read_logit"],
            rt[f"{m_pre}.attention_norm.weight"],
            eps,
        )
        shortcut_in: torch.Tensor | None = None
        if spec.ffn_type == "moe":
            shortcut_in = wide_read_normed(
                streams,
                rt[f"{m_pre}.shortcut_moe_reader.read_logit"],
                rt[f"{m_pre}.shortcut_moe_pre_norm.weight"],
                eps,
            )

        # 2. Mixer
        if spec.mixer_type == "linear_attention":
            q_raw = linear_bf16(mixer_in, rt[f"{m_pre}.attention.wq.weight"])
            k_raw = linear_bf16(mixer_in, rt[f"{m_pre}.attention.wk.weight"])
            v_raw = linear_bf16(mixer_in, rt[f"{m_pre}.attention.wv.weight"])
            gate = linear_bf16(mixer_in, rt[f"{m_pre}.attention.wo_gate.weight"])
            decay_logits = linear_bf16(mixer_in, rt[f"{m_pre}.attention.w_decay.weight"])
            beta_logits = linear_bf16(mixer_in, rt[f"{m_pre}.attention.w_beta.weight"])

            mixed_qkv = torch.cat([q_raw, k_raw, v_raw], dim=-1)  # [T, C]
            conv_weight = torch.cat(
                [
                    rt[f"{m_pre}.attention.q_conv1d.weight"],
                    rt[f"{m_pre}.attention.k_conv1d.weight"],
                    rt[f"{m_pre}.attention.v_conv1d.weight"],
                ],
                dim=0,
            )  # [C, 4]
            c_state = cache.conv_state[b]  # [C, 3]
            # Depthwise causal conv1d (W=4) + SiLU in FP32 matching `gdp_decode_prep.py:L102-107`
            conv_in = torch.cat([c_state.t(), mixed_qkv], dim=0)  # [3 + T, C]
            cache.conv_state[b] = conv_in[-3:].t().contiguous()
            w_f = conv_weight.float()  # [C, 4]
            conv_out = torch.empty_like(mixed_qkv)
            for t in range(T):
                acc = (
                    conv_in[t].float() * w_f[:, 0]
                    + conv_in[t + 1].float() * w_f[:, 1]
                    + conv_in[t + 2].float() * w_f[:, 2]
                    + conv_in[t + 3].float() * w_f[:, 3]
                )
                conv_out[t] = F.silu(acc).to(torch.bfloat16)

            q, k, v = conv_out.split([q_dim, k_dim, v_dim], dim=-1)
            q = q.view(T, h_k, d_k)
            k = k.view(T, h_k, k_hh, d_k)
            v = v.view(T, h_v, k_hh, d_v)
            beta_l = beta_logits.view(T, h_v, k_hh)

            a_log = rt[f"{m_pre}.attention.decay.A_log"].float()
            dt_bias = rt[f"{m_pre}.attention.decay.dt_bias"].float()
            g = -torch.exp(a_log) * F.softplus(decay_logits.float() + dt_bias)
            if decay_lb is not None:
                decay_clamp_hits += int((g < float(decay_lb)).sum().item())
                g = g.clamp_min(float(decay_lb))
            beta = torch.sigmoid(beta_l.float())  # FP32 sigmoid

            # Gated DeltaProduct recurrence (exact `fused_recurrent.py:L128-150` + `_expand_householder_updates`)
            ssm = cache.ssm_state[b]  # [H_v, D_v, D_k] FP32
            q_scale = d_k ** -0.5
            core_out = torch.empty((T, h_v, d_v), dtype=torch.bfloat16)
            for t in range(T):
                # Apply decay once per token (step 0 only; steps 1..k_hh-1 have g=0)
                ssm = ssm * torch.exp(g[t]).view(h_v, 1, 1)
                for j in range(k_hh):
                    k_j = k[t, :, j, :].float()  # [H_v, D_k]
                    k_j = k_j / torch.sqrt((k_j * k_j).sum(dim=-1, keepdim=True) + 1e-6)
                    v_j = v[t, :, j, :].float()  # [H_v, D_v]
                    # v_err = v_j - S @ k_j
                    proj = torch.einsum("hvk,hk->hv", ssm, k_j)
                    v_err = (v_j - proj) * beta[t, :, j].unsqueeze(-1)
                    ssm = ssm + torch.einsum("hv,hk->hvk", v_err, k_j)
                q_t = q[t].float()  # [H_k, D_k]
                q_t = q_t / torch.sqrt((q_t * q_t).sum(dim=-1, keepdim=True) + 1e-6)
                q_t = q_t * q_scale
                core_out[t] = torch.einsum("hvk,hk->hv", ssm, q_t).to(torch.bfloat16)
            cache.ssm_state[b] = ssm

            # RMSNormGated(norm_before_gate=False, activation="silu", group_size=d_v)
            o_norm_w = rt[f"{m_pre}.attention.o_norm.weight"].view(h_v, d_v).float()
            gated = core_out.float() * F.silu(gate.view(T, h_v, d_v).float())
            var = (gated * gated).mean(dim=-1, keepdim=True)
            normed = (gated * torch.rsqrt(var + eps) * o_norm_w).to(torch.bfloat16)
            mixer_out = linear_bf16(normed.reshape(T, h_v * d_v), rt[f"{m_pre}.attention.wo.weight"])
        else:
            # DSA Sparse MQA (NoPE)
            q = linear_bf16(mixer_in, rt[f"{m_pre}.attention.wq.weight"]).view(T, n_heads, head_dim)
            k_new = linear_bf16(mixer_in, rt[f"{m_pre}.attention.wk.weight"]).view(T, head_dim)
            v_new = linear_bf16(mixer_in, rt[f"{m_pre}.attention.wv.weight"]).view(T, head_dim)

            prev_len = 0 if cache.k_cache[b] is None else cache.k_cache[b].shape[0]
            k_all = k_new if cache.k_cache[b] is None else torch.cat([cache.k_cache[b], k_new], dim=0)
            v_all = v_new if cache.v_cache[b] is None else torch.cat([cache.v_cache[b], v_new], dim=0)
            cache.k_cache[b] = k_all
            cache.v_cache[b] = v_all

            if spec.dsa_mode == "F":
                q_in_idx = layer_norm(
                    mixer_in,
                    rt[f"{m_pre}.attention.indexer.q_input_norm.weight"],
                    rt[f"{m_pre}.attention.indexer.q_input_norm.bias"],
                    idx_eps,
                )
                q_idx = linear_bf16(
                    q_in_idx, rt[f"{m_pre}.attention.indexer.wq_b.weight"]
                ).view(T, idx_h, idx_d)
                k_idx_new = layer_norm(
                    linear_bf16(mixer_in, rt[f"{m_pre}.attention.indexer.wk.weight"]),
                    rt[f"{m_pre}.attention.indexer.k_norm.weight"],
                    rt[f"{m_pre}.attention.indexer.k_norm.bias"],
                    idx_eps,
                )
                w_idx = linear_bf16(
                    mixer_in, rt[f"{m_pre}.attention.indexer.weights_proj.weight"]
                )  # [T, idx_h]
                idx_k_all = (
                    k_idx_new
                    if cache.idx_k_cache[b] is None
                    else torch.cat([cache.idx_k_cache[b], k_idx_new], dim=0)
                )
                cache.idx_k_cache[b] = idx_k_all

                w_scale = (idx_d ** -0.5) * (idx_h ** -0.5)
                topk_indices = torch.full((T, idx_topk), -1, dtype=torch.int32)
                sel_gap = torch.full((T,), float("inf"), dtype=torch.float32)
                for t in range(T):
                    pos = prev_len + t
                    valid_k = idx_k_all[: pos + 1].float()  # [pos+1, idx_d]
                    # scores[s] = sum_h (w_idx[t, h] * w_scale) * relu(q_idx[t, h] . k[s])
                    dots = torch.matmul(q_idx[t].float(), valid_k.t())  # [idx_h, pos+1]
                    sc = (torch.relu(dots) * (w_idx[t].float() * w_scale).unsqueeze(-1)).sum(dim=0)
                    if pos + 1 <= idx_topk:
                        topk_indices[t, : pos + 1] = torch.arange(pos + 1, dtype=torch.int32)
                    else:
                        vals, inds = torch.topk(sc, k=idx_topk, dim=0, largest=True, sorted=True)
                        topk_indices[t] = inds.to(torch.int32)
                        sorted_all = torch.sort(sc, descending=True).values
                        denom = max(float(abs(sorted_all[0].item())), 1e-6)
                        sel_gap[t] = (sorted_all[idx_topk - 1] - sorted_all[idx_topk]) / denom
                last_topk_indices = topk_indices
                if record_debug:
                    debug[f"block_{b}_indexer_topk"] = topk_indices
                    debug[f"block_{b}_indexer_sel_gap"] = sel_gap
            elif spec.dsa_mode == "S":
                assert last_topk_indices is not None, "shared indexer without preceding full indexer"
                topk_indices = last_topk_indices
            else:
                topk_indices = None

            sm_scale = head_dim ** -0.5
            attn_out = torch.empty((T, n_heads, head_dim), dtype=torch.bfloat16)
            for t in range(T):
                pos = prev_len + t
                if topk_indices is None:
                    sel = torch.arange(pos + 1, dtype=torch.long)
                else:
                    row_idx = topk_indices[t]
                    sel = row_idx[row_idx >= 0].long()
                k_sel = k_all[sel].float()  # [M, head_dim]
                v_sel = v_all[sel].float()  # [M, head_dim]
                logits = torch.matmul(q[t].float(), k_sel.t()) * sm_scale  # [n_heads, M]
                probs = torch.softmax(logits, dim=-1)
                attn_out[t] = torch.matmul(probs, v_sel).to(torch.bfloat16)
            mixer_out = linear_bf16(
                attn_out.reshape(T, n_heads * head_dim), rt[f"{m_pre}.attention.wo.weight"]
            )

        if record_debug:
            debug[f"block_{b}_mixer_out"] = mixer_out.float().unsqueeze(0)

        # 3. Mixer write to wide residual streams
        streams = wide_write(
            streams,
            mixer_out,
            rt[f"{m_pre}.attention_connection.writer.write_logit"],
            rt[f"{m_pre}.attention_connection.writer.discount.retention_logit"],
            max_forget,
        )

        # 4. Optional FFN / Shortcut Latent MoE
        if spec.ffn_type != "none":
            f_pre = (
                f"layers.{spec.ffn_sublayer}"
                if spec.ffn_type == "dense"
                else m_pre
            )
            ffn_in = wide_read_normed(
                streams,
                rt[f"{f_pre}.ffn_connection.reader.read_logit"],
                rt[f"{f_pre}.ffn_norm.weight"],
                eps,
            )
            if spec.ffn_type == "dense":
                x1 = linear_bf16(ffn_in, rt[f"{f_pre}.ffn.ffn.w1.weight"])
                x1 = clamped_relu2(x1, clamp_scale)
                ffn_out = linear_bf16(x1, rt[f"{f_pre}.ffn.ffn.w2.weight"])
            else:
                assert shortcut_in is not None
                # Shared expert (post-mixer ffn_in)
                sh1 = linear_bf16(ffn_in, rt[f"{f_pre}.shared_experts.w1.weight"])
                sh1 = clamped_relu2(sh1, clamp_scale)
                shared_out = linear_bf16(sh1, rt[f"{f_pre}.shared_experts.w2.weight"])

                # Router (pre-mixer shortcut_in, FP32 compute)
                router_logits = F.linear(
                    shortcut_in.float(), rt[f"{f_pre}.gate.weight"].float()
                )  # [T, E] FP32
                scores = torch.sigmoid(router_logits)
                rb = rt[f"{f_pre}.router_biases"].float()
                keys = (router_logits + rb) if bias_space == "logit" else (scores + rb)
                topk_ids = torch.topk(keys, k=top_k_exp, dim=-1).indices  # [T, K]
                topk_w = scores.gather(1, topk_ids)
                topk_w = (topk_w / topk_w.sum(dim=-1, keepdim=True)) * routed_scale

                if record_debug:
                    sorted_k = torch.sort(keys, dim=-1, descending=True).values
                    r_gap = (sorted_k[:, top_k_exp - 1] - sorted_k[:, top_k_exp]) / torch.clamp(
                        sorted_k[:, 0].abs(), min=1e-6
                    )
                    debug[f"block_{b}_router_topk_ids"] = topk_ids.to(torch.int32)
                    debug[f"block_{b}_router_sel_gap"] = r_gap.float()

                # Latent down -> routed experts -> norm -> up
                z_lat = linear_bf16(shortcut_in, rt[f"{f_pre}.routed_expert_down_proj.weight"])
                y_lat = torch.zeros_like(z_lat, dtype=torch.float32)
                for t in range(T):
                    for k_slot in range(top_k_exp):
                        e_id = int(topk_ids[t, k_slot].item())
                        w_e = topk_w[t, k_slot]
                        h_e = linear_bf16(z_lat[t : t + 1], rt[f"{f_pre}.experts.{e_id}.w1.weight"])
                        h_e = clamped_relu2(h_e, clamp_scale)
                        o_e = linear_bf16(h_e, rt[f"{f_pre}.experts.{e_id}.w2.weight"])
                        y_lat[t] += w_e * o_e[0].float()
                y_lat_bf16 = rms_norm(
                    y_lat.to(torch.bfloat16),
                    rt[f"{f_pre}.routed_expert_norm.weight"],
                    eps,
                )
                routed_out = linear_bf16(y_lat_bf16, rt[f"{f_pre}.routed_expert_up_proj.weight"])
                ffn_out = (routed_out.float() + shared_out.float()).to(torch.bfloat16)

            if record_debug:
                debug[f"block_{b}_ffn_out"] = ffn_out.float().unsqueeze(0)

            streams = wide_write(
                streams,
                ffn_out,
                rt[f"{f_pre}.ffn_connection.writer.write_logit"],
                rt[f"{f_pre}.ffn_connection.writer.discount.retention_logit"],
                max_forget,
            )

        if record_debug:
            debug[f"block_{b}_streams"] = streams.float().unsqueeze(0)

    # Final readout + norm + LM head
    final_h = wide_read_normed(
        streams,
        rt["wide_residual_readout.read_logit"],
        rt["norm.weight"],
        eps,
    )
    if unemb_fp32:
        logits = F.linear(final_h.float(), rt["output.weight"].float())
    else:
        logits = linear_bf16(final_h, rt["output.weight"]).float()

    if record_debug:
        debug["final_hidden"] = final_h.float().unsqueeze(0)
        debug["decay_clamp_hits"] = torch.tensor([decay_clamp_hits], dtype=torch.int32)
    return logits.unsqueeze(0), debug


def generate_variant(
    out_dir: Path,
    variant: str,
    seq_len: int,
    prefill_len: int,
    seed: int,
) -> None:
    params = make_variant_params(variant)
    specs = resolve_block_specs(params)
    with_mxfp8_scales = variant == "nano"
    trigger_decay_clamp = variant == "flash"

    # Search a small seed neighborhood to guarantee clean top-k gaps (no near-ties).
    chosen_seed = seed
    for attempt in range(32):
        rng = np.random.default_rng(seed + attempt)
        disk, rt = build_weights(
            params,
            specs,
            rng,
            with_mxfp8_scales=with_mxfp8_scales,
            trigger_decay_clamp=trigger_decay_clamp,
        )
        input_ids = torch.from_numpy(
            rng.integers(2, params["vocab_size"], size=(seq_len,), dtype=np.int32)
        )
        cache_full = ReferenceCache(params, specs)
        logits_full, debug = forward_nemochonk(
            input_ids, params, specs, rt, cache_full, record_debug=True
        )
        min_idx_gap = min(
            (
                float(v[torch.isfinite(v)].min().item())
                for k, v in debug.items()
                if k.endswith("_indexer_sel_gap") and torch.isfinite(v).any()
            ),
            default=float("inf"),
        )
        min_r_gap = min(
            (
                float(v.min().item())
                for k, v in debug.items()
                if k.endswith("_router_sel_gap")
            ),
            default=float("inf"),
        )
        if min_idx_gap > 0.05 and min_r_gap > 0.02:
            chosen_seed = seed + attempt
            break
    else:
        raise RuntimeError(
            f"Could not find tie-free seed for {variant}: idx_gap={min_idx_gap:.4f}, r_gap={min_r_gap:.4f}"
        )

    if trigger_decay_clamp:
        hits = int(debug["decay_clamp_hits"].item())
        assert hits > 0, "Expected flash fixture to actively trigger decay_lower_bound=-20.0"

    # Incremental prefill + 1-token decode verification
    cache_step = ReferenceCache(params, specs)
    step_chunks = []
    p_logits, _ = forward_nemochonk(
        input_ids[:prefill_len], params, specs, rt, cache_step, record_debug=False
    )
    step_chunks.append(p_logits)
    for t in range(prefill_len, seq_len):
        d_logits, _ = forward_nemochonk(
            input_ids[t : t + 1], params, specs, rt, cache_step, record_debug=False
        )
        step_chunks.append(d_logits)
    logits_step = torch.cat(step_chunks, dim=1)

    max_step_diff = float((logits_full - logits_step).abs().max().item())
    assert max_step_diff < 1e-5, (
        f"{variant}: full vs prefill+decode mismatch: {max_step_diff}"
    )

    # Save Mistral consolidated checkpoint pack
    pack_dir = out_dir / variant / "pack"
    pack_dir.mkdir(parents=True, exist_ok=True)
    shard_name = "consolidated-00001-of-00001.safetensors"
    save_file(disk, str(pack_dir / shard_name))
    total_size = sum(t.numel() * t.element_size() for t in disk.values())
    index_json = {
        "metadata": {"total_size": total_size},
        "weight_map": {k: shard_name for k in sorted(disk.keys())},
    }
    (pack_dir / "consolidated.safetensors.index.json").write_text(
        json.dumps(index_json, indent=2) + "\n"
    )
    (pack_dir / "params.json").write_text(json.dumps(params, indent=2) + "\n")

    # Save golden fixture tensors
    fixture: dict[str, torch.Tensor] = {
        "input_ids": input_ids.unsqueeze(0),
        "prefill_len": torch.tensor([prefill_len], dtype=torch.int32),
        "logits_full": logits_full.contiguous(),
        "logits_step": logits_step.contiguous(),
    }
    fixture.update({k: v.contiguous() for k, v in debug.items()})
    save_file(fixture, str(out_dir / variant / "fixture.safetensors"))

    print(
        f"[{variant}] seed={chosen_seed} blocks={len(specs)} sublayers={params['n_layers']} "
        f"tensors={len(disk)} seq={seq_len} (prefill={prefill_len}) "
        f"min_idx_gap={min_idx_gap:.4f} min_router_gap={min_r_gap:.4f} "
        f"full_vs_step_max_diff={max_step_diff:.2e} -> {out_dir / variant}"
    )


CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)


def precompute_freqs_cis_2d(
    dim: int, height: int, width: int, theta: float
) -> torch.Tensor:
    """Exact mirror of `vllm/model_executor/models/pixtral.py:precompute_freqs_cis_2d`.

    Returns real cos/sin table of shape `(height, width, dim // 2, 2)` in float32.
    """
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    h = torch.arange(height, dtype=torch.float32)
    w = torch.arange(width, dtype=torch.float32)
    freqs_h = torch.outer(h, freqs[::2])  # [height, dim // 4]
    freqs_w = torch.outer(w, freqs[1::2])  # [width, dim // 4]
    angles = torch.cat(
        [
            freqs_h[:, None, :].expand(height, width, -1),
            freqs_w[None, :, :].expand(height, width, -1),
        ],
        dim=-1,
    )  # [height, width, dim // 2]
    return torch.stack([torch.cos(angles), torch.sin(angles)], dim=-1)


def apply_rotary_emb_vit(
    xq: torch.Tensor, xk: torch.Tensor, freqs_cis: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Interleaved 2D RoPE matching `pixtral.py:_apply_rotary_emb_vit_real`.

    xq, xk: `[N_patches, n_heads, head_dim]`, freqs_cis: `[N_patches, head_dim // 2, 2]`.
    """
    cos = freqs_cis[:, None, :, 0]
    sin = freqs_cis[:, None, :, 1]

    def rotate(x: torch.Tensor) -> torch.Tensor:
        x_ = x.float().reshape(*x.shape[:-1], -1, 2)
        x_re, x_im = x_[..., 0], x_[..., 1]
        out = torch.stack((x_re * cos - x_im * sin, x_re * sin + x_im * cos), dim=-1)
        return out.flatten(-2).to(x.dtype)

    return rotate(xq), rotate(xk)


def patch_merge_channel_major(
    x: torch.Tensor, h_p: int, w_p: int, merge: int
) -> torch.Tensor:
    """Exact mirror of `pixtral.py:PatchMerger.permute` (channel-major `[D, m, m]`).

    x: `[h_p * w_p, D]` -> `[(h_p // m) * (w_p // m), D * m * m]`.
    """
    assert h_p % merge == 0 and w_p % merge == 0
    d = x.shape[-1]
    nrows, ncols = h_p // merge, w_p // merge
    # Verify exact equality with PyTorch F.unfold used in `pixtral.py:get_sub_grids`.
    unfolded = F.unfold(
        x.view(h_p, w_p, d).permute(2, 0, 1).unsqueeze(0),
        kernel_size=merge,
        stride=merge,
    )[0].t()  # [nrows * ncols, d * merge * merge]
    reshaped = (
        x.view(nrows, merge, ncols, merge, d)
        .permute(0, 2, 4, 1, 3)
        .reshape(nrows * ncols, d * merge * merge)
    )
    assert torch.equal(unfolded, reshaped), "PatchMerger unfold vs reshape mismatch!"
    return reshaped


def build_vision_weights(
    params: dict[str, Any],
    rng: np.random.Generator,
    disk: dict[str, torch.Tensor],
    rt: dict[str, torch.Tensor],
) -> None:
    """Populate exact real-checkpoint Pixtral vision weights (all pure BF16)."""
    vis = params["vision_encoder"]
    H_txt = params["dim"]
    D = vis["hidden_size"]
    I = vis["intermediate_size"]
    L = vis["num_hidden_layers"]
    C = vis["num_channels"]
    P = vis["patch_size"]
    m = vis["spatial_merge_size"]

    def put(key: str, arr: np.ndarray) -> None:
        t = torch.from_numpy(arr.astype(np.float32)).to(torch.bfloat16).contiguous()
        disk[key] = t
        rt[key] = t

    def rmat(rows: int, cols: int, gain: float = 0.6) -> np.ndarray:
        return gain * rng.standard_normal((rows, cols)) / math.sqrt(cols)

    def rnorm(dim: int) -> np.ndarray:
        return 1.0 + 0.1 * rng.standard_normal((dim,))

    put(
        "vision_encoder.patch_conv.weight",
        0.5 * rng.standard_normal((D, C, P, P)) / math.sqrt(C * P * P),
    )
    put("vision_encoder.ln_pre.weight", rnorm(D))

    for i in range(L):
        pre = f"vision_encoder.transformer.layers.{i}"
        put(f"{pre}.attention_norm.weight", rnorm(D))
        put(f"{pre}.ffn_norm.weight", rnorm(D))
        for name in ("wq", "wk", "wv", "wo"):
            put(f"{pre}.attention.{name}.weight", rmat(D, D))
        put(f"{pre}.feed_forward.w1.weight", rmat(I, D))
        put(f"{pre}.feed_forward.w3.weight", rmat(I, D))
        put(f"{pre}.feed_forward.w2.weight", rmat(D, I))

    put("pre_mm_projector_norm.weight", rnorm(D))
    put("patch_merger.merging_layer.weight", rmat(D, D * m * m))
    put("vision_language_adapter.w_in.weight", rmat(H_txt, D))
    put("vision_language_adapter.w_out.weight", rmat(H_txt, H_txt))


def forward_pixtral_vision(
    images_chw: list[torch.Tensor],
    params: dict[str, Any],
    rt: dict[str, torch.Tensor],
) -> dict[str, list[torch.Tensor]]:
    """Exact mirror of `PixtralForConditionalGeneration._process_image_input` + ML5 overrides."""
    vis = params["vision_encoder"]
    D = vis["hidden_size"]
    L = vis["num_hidden_layers"]
    n_heads = vis["num_attention_heads"]
    head_dim = D // n_heads
    P = vis["patch_size"]
    m = vis["spatial_merge_size"]
    theta = float(vis["rope_theta"])
    max_patches = vis["image_size"] // P
    text_eps = float(params["norm_eps"])
    use_tanh_gelu = bool(vis.get("projector_gelu_tanh_approximate", False))

    freqs_2d = precompute_freqs_cis_2d(head_dim, max_patches, max_patches, theta)
    conv_w = rt["vision_encoder.patch_conv.weight"]  # [D, 3, P, P] BF16

    vit_outs: list[torch.Tensor] = []
    pre_norm_outs: list[torch.Tensor] = []
    merger_outs: list[torch.Tensor] = []
    proj_outs: list[torch.Tensor] = []

    for img in images_chw:
        # img: [3, H_out, W_out] float32 -> BF16
        c, h_out, w_out = img.shape
        assert h_out % (P * m) == 0 and w_out % (P * m) == 0
        h_p, w_p = h_out // P, w_out // P

        # Patch conv: exact Conv2d(stride=P, bias=False)
        conv_out = F.conv2d(img.to(torch.bfloat16).unsqueeze(0), conv_w, stride=P)
        patches = conv_out[0].flatten(1).t().contiguous()  # [h_p * w_p, D] BF16
        # Cross-check against packed linear form used in `pixtral.py:forward_packed`.
        packed = (
            img.to(torch.bfloat16)
            .reshape(c, h_p, P, w_p, P)
            .permute(1, 3, 0, 2, 4)
            .reshape(h_p * w_p, c * P * P)
        )
        patches_lin = F.linear(packed, conv_w.reshape(D, -1))
        assert float((patches.float() - patches_lin.float()).abs().max().item()) < 5e-2

        x = rms_norm(patches, rt["vision_encoder.ln_pre.weight"], 1e-5)

        # Row-major (row, col) coordinates for 2D RoPE
        rows_idx = torch.arange(h_p).repeat_interleave(w_p)
        cols_idx = torch.arange(w_p).repeat(h_p)
        freqs_cis = freqs_2d[rows_idx, cols_idx]  # [N, head_dim // 2, 2]

        sm_scale = head_dim ** -0.5
        for i in range(L):
            pre = f"vision_encoder.transformer.layers.{i}"
            h_in = rms_norm(x, rt[f"{pre}.attention_norm.weight"], 1e-5)
            q = linear_bf16(h_in, rt[f"{pre}.attention.wq.weight"]).view(-1, n_heads, head_dim)
            k = linear_bf16(h_in, rt[f"{pre}.attention.wk.weight"]).view(-1, n_heads, head_dim)
            v = linear_bf16(h_in, rt[f"{pre}.attention.wv.weight"]).view(-1, n_heads, head_dim)
            q, k = apply_rotary_emb_vit(q, k, freqs_cis)
            # Bidirectional full attention within this image (matches block-diagonal packed attn)
            q_t = q.transpose(0, 1).float()  # [n_heads, N, head_dim]
            k_t = k.transpose(0, 1).float()
            v_t = v.transpose(0, 1).float()
            scores = torch.matmul(q_t, k_t.transpose(-2, -1)) * sm_scale
            probs = torch.softmax(scores, dim=-1)
            attn_out = torch.matmul(probs, v_t).transpose(0, 1).reshape(-1, D).to(torch.bfloat16)
            r = linear_bf16(attn_out, rt[f"{pre}.attention.wo.weight"])
            h = (x.float() + r.float()).to(torch.bfloat16)

            f_in = rms_norm(h, rt[f"{pre}.ffn_norm.weight"], 1e-5)
            g1 = linear_bf16(f_in, rt[f"{pre}.feed_forward.w1.weight"])
            g3 = linear_bf16(f_in, rt[f"{pre}.feed_forward.w3.weight"])
            ff = (F.silu(g1.float()) * g3.float()).to(torch.bfloat16)
            r_ff = linear_bf16(ff, rt[f"{pre}.feed_forward.w2.weight"])
            x = (h.float() + r_ff.float()).to(torch.bfloat16)

        vit_outs.append(x)
        x_norm = rms_norm(x, rt["pre_mm_projector_norm.weight"], text_eps)
        pre_norm_outs.append(x_norm)

        merged_flat = patch_merge_channel_major(x_norm, h_p, w_p, m)
        merged = linear_bf16(merged_flat, rt["patch_merger.merging_layer.weight"])
        merger_outs.append(merged)

        a1 = linear_bf16(merged, rt["vision_language_adapter.w_in.weight"])
        a1 = F.gelu(a1.float(), approximate="tanh" if use_tanh_gelu else "none").to(torch.bfloat16)
        proj = linear_bf16(a1, rt["vision_language_adapter.w_out.weight"])
        proj_outs.append(proj)

    return {
        "vit": vit_outs,
        "pre_norm": pre_norm_outs,
        "merger": merger_outs,
        "proj": proj_outs,
    }


def make_image_tokens(nrows: int, ncols: int, img_id: int = 10, brk_id: int = 12, end_id: int = 13) -> list[int]:
    """Exact mirror of `pixtral.py:_get_prompt_updates` (`L372-373`)."""
    tokens = ([img_id] * ncols + [brk_id]) * nrows
    tokens[-1] = end_id
    return tokens


def generate_vision_variant(out_dir: Path, seed: int) -> None:
    """Generate multimodal Pixtral + NemoChonk fixture with 2 non-square images."""
    params = make_variant_params("vision")
    specs = resolve_block_specs(params)
    vis = params["vision_encoder"]
    P = vis["patch_size"]
    m = vis["spatial_merge_size"]
    stride = P * m  # 28
    img_id = vis["image_token_id"]  # 10
    brk_id = vis["image_break_token_id"]  # 12
    end_id = vis["image_end_token_id"]  # 13

    # Two non-square images of different sizes (exact multiples of stride=28):
    #   Image 0: (H=56, W=84) -> merged (2, 3) -> 6 [IMG] tokens (8 total grid tokens)
    #   Image 1: (H=84, W=28) -> merged (3, 1) -> 3 [IMG] tokens (6 total grid tokens)
    img_shapes = [(56, 84), (84, 28)]
    img_grids = [(h // stride, w // stride) for h, w in img_shapes]
    img_tok_seqs = [make_image_tokens(nr, nc, img_id, brk_id, end_id) for nr, nc in img_grids]

    chosen_seed = seed
    for attempt in range(32):
        rng = np.random.default_rng(seed + attempt)
        disk, rt = build_weights(
            params,
            specs,
            rng,
            with_mxfp8_scales=False,
            trigger_decay_clamp=False,
        )
        build_vision_weights(params, rng, disk, rt)

        # Deterministic synthetic RGB uint8 images with smooth spatial gradients + noise
        imgs_u8: list[np.ndarray] = []
        imgs_chw: list[torch.Tensor] = []
        imgs_hwc: list[torch.Tensor] = []
        for h, w in img_shapes:
            yy = np.linspace(0, 220, h, dtype=np.float32)[:, None]
            xx = np.linspace(0, 220, w, dtype=np.float32)[None, :]
            noise = rng.integers(0, 36, size=(h, w, 3), dtype=np.int32)
            rgb = np.stack(
                [
                    np.clip(yy + noise[..., 0], 0, 255),
                    np.clip(xx + noise[..., 1], 0, 255),
                    np.clip(0.5 * (yy + xx) + noise[..., 2], 0, 255),
                ],
                axis=-1,
            ).astype(np.uint8)
            imgs_u8.append(rgb)
            norm_hwc = ((rgb.astype(np.float32) / 255.0) - CLIP_MEAN) / CLIP_STD
            imgs_hwc.append(torch.from_numpy(norm_hwc.copy()))
            imgs_chw.append(torch.from_numpy(norm_hwc.transpose(2, 0, 1).copy()))

        vis_res = forward_pixtral_vision(imgs_chw, params, rt)
        proj_all = torch.cat(vis_res["proj"], dim=0)  # [9, H] BF16

        # Multi-image prompt: <s>[INST] t0 t1 <img0> t2 t3 <img1> t4 t5 [/INST] + 3 decode tokens
        text_toks = rng.integers(40, params["vocab_size"], size=(9,), dtype=np.int32).tolist()
        prompt_tokens = (
            [1, 3, text_toks[0], text_toks[1]]
            + img_tok_seqs[0]
            + [text_toks[2], text_toks[3]]
            + img_tok_seqs[1]
            + [text_toks[4], text_toks[5], 4]
        )
        prefill_len = len(prompt_tokens)
        decode_tokens = text_toks[6:9]
        all_tokens = prompt_tokens + decode_tokens
        input_ids = torch.tensor(all_tokens, dtype=torch.int32)

        # Merge projected image embeddings into inputs_embeds at [IMG]=10 positions
        merged_embeds = rt["tok_embeddings.weight"][input_ids.long()].clone()
        img_mask = input_ids == img_id
        assert int(img_mask.sum().item()) == proj_all.shape[0]
        merged_embeds[img_mask] = proj_all

        cache_full = ReferenceCache(params, specs)
        logits_full, debug = forward_nemochonk(
            input_ids,
            params,
            specs,
            rt,
            cache_full,
            inputs_embeds=merged_embeds,
            record_debug=True,
        )
        min_r_gap = min(
            (
                float(v.min().item())
                for k, v in debug.items()
                if k.endswith("_router_sel_gap")
            ),
            default=float("inf"),
        )
        if min_r_gap > 0.02:
            chosen_seed = seed + attempt
            break
    else:
        raise RuntimeError(f"Could not find tie-free seed for vision: r_gap={min_r_gap:.4f}")

    # Incremental prefill (with merged image embeddings) + 1-token text decode verification
    cache_step = ReferenceCache(params, specs)
    step_chunks = []
    p_logits, _ = forward_nemochonk(
        input_ids[:prefill_len],
        params,
        specs,
        rt,
        cache_step,
        inputs_embeds=merged_embeds[:prefill_len],
        record_debug=False,
    )
    step_chunks.append(p_logits)
    for t in range(prefill_len, len(all_tokens)):
        d_logits, _ = forward_nemochonk(
            input_ids[t : t + 1],
            params,
            specs,
            rt,
            cache_step,
            record_debug=False,
        )
        step_chunks.append(d_logits)
    logits_step = torch.cat(step_chunks, dim=1)
    max_step_diff = float((logits_full - logits_step).abs().max().item())
    assert max_step_diff < 1e-5, f"vision: full vs prefill+decode mismatch: {max_step_diff}"

    # Save Mistral consolidated multimodal pack
    pack_dir = out_dir / "vision" / "pack"
    pack_dir.mkdir(parents=True, exist_ok=True)
    shard_name = "consolidated-00001-of-00001.safetensors"
    save_file(disk, str(pack_dir / shard_name))
    total_size = sum(t.numel() * t.element_size() for t in disk.values())
    index_json = {
        "metadata": {"total_size": total_size},
        "weight_map": {k: shard_name for k in sorted(disk.keys())},
    }
    (pack_dir / "consolidated.safetensors.index.json").write_text(
        json.dumps(index_json, indent=2) + "\n"
    )
    (pack_dir / "params.json").write_text(json.dumps(params, indent=2) + "\n")

    fixture: dict[str, torch.Tensor] = {
        "input_ids": input_ids.unsqueeze(0),
        "prefill_len": torch.tensor([prefill_len], dtype=torch.int32),
        "logits_full": logits_full.contiguous(),
        "logits_step": logits_step.contiguous(),
        "merged_inputs_embeds": merged_embeds.float().unsqueeze(0).contiguous(),
        "projected_image_embeds": proj_all.float().contiguous(),
    }
    for idx in range(len(img_shapes)):
        fixture[f"image_{idx}_rgb_u8"] = torch.from_numpy(imgs_u8[idx]).contiguous()
        fixture[f"image_{idx}_pixels_chw"] = imgs_chw[idx].float().contiguous()
        fixture[f"image_{idx}_pixels_hwc"] = imgs_hwc[idx].float().contiguous()
        fixture[f"image_{idx}_grid"] = torch.tensor(img_grids[idx], dtype=torch.int32)
        fixture[f"image_{idx}_tokens"] = torch.tensor(img_tok_seqs[idx], dtype=torch.int32)
        fixture[f"vision_encoder_out_{idx}"] = vis_res["vit"][idx].float().contiguous()
        fixture[f"pre_norm_out_{idx}"] = vis_res["pre_norm"][idx].float().contiguous()
        fixture[f"patch_merger_out_{idx}"] = vis_res["merger"][idx].float().contiguous()
        fixture[f"projected_image_embeds_{idx}"] = vis_res["proj"][idx].float().contiguous()
    fixture.update({k: v.contiguous() for k, v in debug.items()})
    save_file(fixture, str(out_dir / "vision" / "fixture.safetensors"))

    print(
        f"[vision] seed={chosen_seed} blocks={len(specs)} sublayers={params['n_layers']} "
        f"tensors={len(disk)} images={img_shapes} grids={img_grids} "
        f"seq={len(all_tokens)} (prefill={prefill_len}) min_router_gap={min_r_gap:.4f} "
        f"full_vs_step_max_diff={max_step_diff:.2e} -> {out_dir / 'vision'}"
    )


def build_mtp_weights(
    params: dict[str, Any],
    rng: np.random.Generator,
    disk: dict[str, torch.Tensor],
    rt: dict[str, torch.Tensor],
    *,
    with_mxfp8_scales: bool = True,
) -> None:
    """Populate exact real-checkpoint `mtp_*` weights matching NemoChonk-Nano headers."""
    H = params["dim"]
    n_heads = params["n_heads"]
    n_kv_heads = params["n_kv_heads"]
    head_dim = params["head_dim"]
    mtp = params["mtp"]
    n_layers = int(mtp["n_layers"])
    norm_strategy = mtp.get("norm_strategy", "eagle")
    is_moe = bool(mtp.get("is_moe", False))
    shortcut_moe = bool(mtp.get("shortcut_moe", False))
    dsa = mtp["dsa"]
    idx_h = dsa["n_heads"]
    idx_d = dsa["head_dim"]
    moe = params["moe"]
    n_exp = moe["num_experts"]
    i_moe = moe["expert_hidden_dim"]
    d_lat = moe["expert_latent_dim"]
    n_shared = moe["num_shared_experts"]

    def rand_mat(rows: int, cols: int, gain: float = 0.6) -> torch.Tensor:
        arr = gain * rng.standard_normal((rows, cols)) / math.sqrt(cols)
        return torch.from_numpy(arr.astype(np.float32)).to(torch.bfloat16)

    def rand_norm(dim: int) -> torch.Tensor:
        arr = 1.0 + 0.1 * rng.standard_normal((dim,))
        return torch.from_numpy(arr.astype(np.float32)).to(torch.bfloat16)

    def rand_bias(dim: int, scale: float = 0.1, dtype=torch.bfloat16) -> torch.Tensor:
        arr = scale * rng.standard_normal((dim,))
        return torch.from_numpy(arr.astype(np.float32)).to(dtype)

    def put_bf16(key: str, tensor: torch.Tensor) -> None:
        t = tensor.to(torch.bfloat16).contiguous()
        disk[key] = t
        rt[key] = t

    def put_lin(key: str, rows: int, cols: int, *, scaled: bool, gain: float = 0.6) -> None:
        w = rand_mat(rows, cols, gain=gain)
        if scaled and with_mxfp8_scales:
            w_snapped, qscale = quantize_mxfp8_scale_and_snap_bf16(w)
            disk[f"{key}.weight"] = w_snapped
            disk[f"{key}.qscale_weight"] = qscale
            rt[f"{key}.weight"] = w_snapped
        else:
            put_bf16(f"{key}.weight", w)

    if norm_strategy == "megatron":
        put_bf16("mtp_norm_e.weight", rand_norm(H))
        put_bf16("mtp_norm_h.weight", rand_norm(H))
    put_lin("mtp_linear", H, 2 * H, scaled=True)
    put_bf16("mtp_norm.weight", rand_norm(H))

    for i in range(n_layers):
        pre = f"mtp_layers.{i}"
        put_bf16(f"{pre}.attention_norm.weight", rand_norm(H))
        put_bf16(f"{pre}.ffn_norm.weight", rand_norm(H))
        put_lin(f"{pre}.attention.wq", n_heads * head_dim, H, scaled=True)
        put_lin(f"{pre}.attention.wk", n_kv_heads * head_dim, H, scaled=True)
        put_lin(f"{pre}.attention.wv", n_kv_heads * head_dim, H, scaled=True)
        put_lin(f"{pre}.attention.wo", H, n_heads * head_dim, scaled=True)
        put_bf16(f"{pre}.attention.indexer.q_input_norm.weight", rand_norm(H))
        put_bf16(f"{pre}.attention.indexer.q_input_norm.bias", rand_bias(H, 0.1))
        put_lin(f"{pre}.attention.indexer.wq_b", idx_h * idx_d, H, scaled=True, gain=1.4)
        put_lin(f"{pre}.attention.indexer.wk", idx_d, H, scaled=False, gain=1.4)
        put_lin(f"{pre}.attention.indexer.weights_proj", idx_h, H, scaled=False, gain=1.5)
        put_bf16(f"{pre}.attention.indexer.k_norm.weight", rand_norm(idx_d))
        put_bf16(f"{pre}.attention.indexer.k_norm.bias", rand_bias(idx_d, 0.1))

        if is_moe:
            if shortcut_moe:
                put_bf16(f"{pre}.shortcut_moe_pre_norm.weight", rand_norm(H))
            put_lin(f"{pre}.gate", n_exp, H, scaled=False, gain=1.5)
            rb = (0.35 * rng.standard_normal((n_exp,))).astype(np.float32)
            rb_t = torch.from_numpy(rb)
            disk[f"{pre}.router_biases"] = rb_t
            rt[f"{pre}.router_biases"] = rb_t
            put_lin(f"{pre}.routed_expert_down_proj", d_lat, H, scaled=False)
            put_bf16(f"{pre}.routed_expert_norm.weight", rand_norm(d_lat))
            put_lin(f"{pre}.routed_expert_up_proj", H, d_lat, scaled=False)
            put_lin(f"{pre}.shared_experts.w1", i_moe * n_shared, H, scaled=True)
            put_lin(f"{pre}.shared_experts.w2", H, i_moe * n_shared, scaled=True)
            for e in range(n_exp):
                w1_q, w1_s = quantize_mxfp4_e8m0(rand_mat(i_moe, d_lat, gain=0.7))
                w2_q, w2_s = quantize_mxfp4_e8m0(rand_mat(d_lat, i_moe, gain=0.7))
                disk[f"{pre}.experts.{e}.w1.weight"] = w1_q
                disk[f"{pre}.experts.{e}.w1.weight_scale"] = w1_s
                disk[f"{pre}.experts.{e}.w2.weight"] = w2_q
                disk[f"{pre}.experts.{e}.w2.weight_scale"] = w2_s
                rt[f"{pre}.experts.{e}.w1.weight"] = dequantize_mxfp4_e8m0(w1_q, w1_s)
                rt[f"{pre}.experts.{e}.w2.weight"] = dequantize_mxfp4_e8m0(w2_q, w2_s)
        else:
            put_lin(f"{pre}.feed_forward.w1", params["hidden_dim"], H, scaled=True)
            put_lin(f"{pre}.feed_forward.w2", H, params["hidden_dim"], scaled=True)


class MTPReferenceCache:
    """Dedicated DSA KV + indexer K cache for `MistralLarge5MTP` with truncation support."""

    def __init__(self, n_layers: int) -> None:
        self.k_cache: list[torch.Tensor | None] = [None] * n_layers
        self.v_cache: list[torch.Tensor | None] = [None] * n_layers
        self.idx_k_cache: list[torch.Tensor | None] = [None] * n_layers

    def seq_len(self) -> int:
        return 0 if self.k_cache[0] is None else int(self.k_cache[0].shape[0])

    def truncate(self, length: int) -> None:
        for i in range(len(self.k_cache)):
            if self.k_cache[i] is not None:
                self.k_cache[i] = self.k_cache[i][:length].clone() if length > 0 else None
                self.v_cache[i] = self.v_cache[i][:length].clone() if length > 0 else None
                self.idx_k_cache[i] = (
                    self.idx_k_cache[i][:length].clone() if length > 0 else None
                )


def forward_nemochonk_mtp(
    input_ids: torch.Tensor,
    hidden_states: torch.Tensor,
    params: dict[str, Any],
    rt: dict[str, torch.Tensor],
    mtp_cache: MTPReferenceCache,
    *,
    record_debug: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """Exact mirror of `vllm/models/mistral/mistral_large5/nvidia/mtp.py` (`MistralLarge5MTP`).

    Args:
        input_ids: `[T]` int32 token IDs (shifted by +1 relative to `hidden_states`).
        hidden_states: `[T, H]` BF16 post-norm target hidden states (step 0) or
            post-`mtp_norm` previous draft hidden states (steps 1..depth-1).

    Returns:
        `(out_hidden [T, H] BF16 post-mtp_norm, logits [T, V] FP32, debug_dict)`.
    """
    T = input_ids.shape[0]
    eps = float(params["norm_eps"])
    clamp_scale = float(params["squared_relu_tanh_clamp_scale"])
    unemb_fp32 = bool(params.get("unemb_logits_in_fp32", False))

    n_heads = params["n_heads"]
    head_dim = params["head_dim"]
    mtp = params["mtp"]
    n_layers = int(mtp["n_layers"])
    norm_strategy = mtp.get("norm_strategy", "eagle")
    is_moe = bool(mtp.get("is_moe", False))
    shortcut_moe = bool(mtp.get("shortcut_moe", False))
    dsa = mtp["dsa"]
    idx_h = dsa["n_heads"]
    idx_d = dsa["head_dim"]
    idx_topk = dsa["topk"]
    idx_eps = float(dsa.get("norm_eps", 1e-6))

    moe = params["moe"]
    top_k_exp = moe["num_experts_per_tok"]
    routed_scale = float(moe["routed_scale"])
    bias_space = moe["router_bias_space"]

    debug: dict[str, torch.Tensor] = {}

    e = rt["tok_embeddings.weight"][input_ids.long()]  # [T, H] BF16
    h = hidden_states.to(torch.bfloat16)
    if norm_strategy == "megatron":
        e = rms_norm(e, rt["mtp_norm_e.weight"], eps)
        h = rms_norm(h, rt["mtp_norm_h.weight"], eps)

    # CRITICAL concat order (`mtp.py:L115`): [inputs_embeds, hidden_states]
    x = linear_bf16(torch.cat([e, h], dim=-1), rt["mtp_linear.weight"])
    if record_debug:
        debug["proj_out"] = x.float().unsqueeze(0)

    residual: torch.Tensor | None = None
    for i in range(n_layers):
        pre = f"mtp_layers.{i}"
        if residual is None:
            residual = x
            normed_attn = rms_norm(x, rt[f"{pre}.attention_norm.weight"], eps)
        else:
            residual = (x.float() + residual.float()).to(torch.bfloat16)
            normed_attn = rms_norm(residual, rt[f"{pre}.attention_norm.weight"], eps)

        shortcut_in = residual if shortcut_moe else None

        # DSA Sparse MQA (NoPE, single KV head)
        q = linear_bf16(normed_attn, rt[f"{pre}.attention.wq.weight"]).view(T, n_heads, head_dim)
        k_new = linear_bf16(normed_attn, rt[f"{pre}.attention.wk.weight"]).view(T, head_dim)
        v_new = linear_bf16(normed_attn, rt[f"{pre}.attention.wv.weight"]).view(T, head_dim)

        prev_len = 0 if mtp_cache.k_cache[i] is None else mtp_cache.k_cache[i].shape[0]
        k_all = k_new if mtp_cache.k_cache[i] is None else torch.cat([mtp_cache.k_cache[i], k_new], dim=0)
        v_all = v_new if mtp_cache.v_cache[i] is None else torch.cat([mtp_cache.v_cache[i], v_new], dim=0)
        mtp_cache.k_cache[i] = k_all
        mtp_cache.v_cache[i] = v_all

        q_in_idx = layer_norm(
            normed_attn,
            rt[f"{pre}.attention.indexer.q_input_norm.weight"],
            rt[f"{pre}.attention.indexer.q_input_norm.bias"],
            idx_eps,
        )
        q_idx = linear_bf16(q_in_idx, rt[f"{pre}.attention.indexer.wq_b.weight"]).view(T, idx_h, idx_d)
        k_idx_new = layer_norm(
            linear_bf16(normed_attn, rt[f"{pre}.attention.indexer.wk.weight"]),
            rt[f"{pre}.attention.indexer.k_norm.weight"],
            rt[f"{pre}.attention.indexer.k_norm.bias"],
            idx_eps,
        )
        w_idx = linear_bf16(normed_attn, rt[f"{pre}.attention.indexer.weights_proj.weight"])
        idx_k_all = (
            k_idx_new
            if mtp_cache.idx_k_cache[i] is None
            else torch.cat([mtp_cache.idx_k_cache[i], k_idx_new], dim=0)
        )
        mtp_cache.idx_k_cache[i] = idx_k_all

        w_scale = (idx_d ** -0.5) * (idx_h ** -0.5)
        sm_scale = head_dim ** -0.5
        attn_out = torch.empty((T, n_heads, head_dim), dtype=torch.bfloat16)
        for t in range(T):
            pos = prev_len + t
            if pos + 1 <= idx_topk:
                sel = torch.arange(pos + 1, dtype=torch.long)
            else:
                dots = torch.matmul(q_idx[t].float(), idx_k_all[: pos + 1].float().t())
                sc = (torch.relu(dots) * (w_idx[t].float() * w_scale).unsqueeze(-1)).sum(dim=0)
                sel = torch.topk(sc, k=idx_topk, dim=0, largest=True, sorted=True).indices
            k_sel = k_all[sel].float()
            v_sel = v_all[sel].float()
            probs = torch.softmax(torch.matmul(q[t].float(), k_sel.t()) * sm_scale, dim=-1)
            attn_out[t] = torch.matmul(probs, v_sel).to(torch.bfloat16)
        attn_out = linear_bf16(
            attn_out.reshape(T, n_heads * head_dim), rt[f"{pre}.attention.wo.weight"]
        )
        if record_debug:
            debug["attn_out"] = attn_out.float().unsqueeze(0)

        residual = (residual.float() + attn_out.float()).to(torch.bfloat16)
        normed_ffn = rms_norm(residual, rt[f"{pre}.ffn_norm.weight"], eps)

        if is_moe:
            if shortcut_moe:
                assert shortcut_in is not None
                routed_in = rms_norm(shortcut_in, rt[f"{pre}.shortcut_moe_pre_norm.weight"], eps)
            else:
                routed_in = normed_ffn

            sh1 = linear_bf16(normed_ffn, rt[f"{pre}.shared_experts.w1.weight"])
            sh1 = clamped_relu2(sh1, clamp_scale)
            shared_out = linear_bf16(sh1, rt[f"{pre}.shared_experts.w2.weight"])

            router_logits = F.linear(routed_in.float(), rt[f"{pre}.gate.weight"].float())
            scores = torch.sigmoid(router_logits)
            rb = rt[f"{pre}.router_biases"].float()
            keys = (router_logits + rb) if bias_space == "logit" else (scores + rb)
            topk_ids = torch.topk(keys, k=top_k_exp, dim=-1).indices
            topk_w = scores.gather(1, topk_ids)
            topk_w = (topk_w / topk_w.sum(dim=-1, keepdim=True)) * routed_scale

            if record_debug:
                sorted_k = torch.sort(keys, dim=-1, descending=True).values
                r_gap = (sorted_k[:, top_k_exp - 1] - sorted_k[:, top_k_exp]) / torch.clamp(
                    sorted_k[:, 0].abs(), min=1e-6
                )
                debug["router_sel_gap"] = r_gap.float()

            z_lat = linear_bf16(routed_in, rt[f"{pre}.routed_expert_down_proj.weight"])
            y_lat = torch.zeros_like(z_lat, dtype=torch.float32)
            for t in range(T):
                for k_slot in range(top_k_exp):
                    e_id = int(topk_ids[t, k_slot].item())
                    w_e = topk_w[t, k_slot]
                    h_e = linear_bf16(z_lat[t : t + 1], rt[f"{pre}.experts.{e_id}.w1.weight"])
                    h_e = clamped_relu2(h_e, clamp_scale)
                    o_e = linear_bf16(h_e, rt[f"{pre}.experts.{e_id}.w2.weight"])
                    y_lat[t] += w_e * o_e[0].float()
            y_lat_bf16 = rms_norm(
                y_lat.to(torch.bfloat16), rt[f"{pre}.routed_expert_norm.weight"], eps
            )
            routed_out = linear_bf16(y_lat_bf16, rt[f"{pre}.routed_expert_up_proj.weight"])
            ffn_out = (routed_out.float() + shared_out.float()).to(torch.bfloat16)
        else:
            x1 = linear_bf16(normed_ffn, rt[f"{pre}.feed_forward.w1.weight"])
            x1 = clamped_relu2(x1, clamp_scale)
            ffn_out = linear_bf16(x1, rt[f"{pre}.feed_forward.w2.weight"])

        if record_debug:
            debug["ffn_out"] = ffn_out.float().unsqueeze(0)
        x = ffn_out

    assert residual is not None
    out_hidden = rms_norm(
        (x.float() + residual.float()).to(torch.bfloat16), rt["mtp_norm.weight"], eps
    )
    if unemb_fp32:
        logits = F.linear(out_hidden.float(), rt["output.weight"].float())
    else:
        logits = linear_bf16(out_hidden, rt["output.weight"]).float()
    return out_hidden, logits, debug


def clone_reference_cache(cache: ReferenceCache) -> ReferenceCache:
    """Deep copy a `ReferenceCache` for rollback verification."""
    out = object.__new__(ReferenceCache)
    out.conv_state = {k: v.clone() for k, v in cache.conv_state.items()}
    out.ssm_state = {k: v.clone() for k, v in cache.ssm_state.items()}
    out.k_cache = {k: None if v is None else v.clone() for k, v in cache.k_cache.items()}
    out.v_cache = {k: None if v is None else v.clone() for k, v in cache.v_cache.items()}
    out.idx_k_cache = {
        k: None if v is None else v.clone() for k, v in cache.idx_k_cache.items()
    }
    return out


def generate_mtp_variant(out_dir: Path, seed: int) -> None:
    """Generate NemoChonk trunk + sequential depth=3 MTP fixture with verify & rollback."""
    params = make_variant_params("mtp")
    specs = resolve_block_specs(params)
    prompt_len = 6
    depth = int(params["mtp"]["depth"])
    n_mtp_layers = int(params["mtp"]["n_layers"])

    chosen_seed = seed
    for attempt in range(48):
        rng = np.random.default_rng(seed + attempt)
        disk, rt = build_weights(
            params,
            specs,
            rng,
            with_mxfp8_scales=True,
            trigger_decay_clamp=False,
        )
        build_mtp_weights(params, rng, disk, rt, with_mxfp8_scales=True)

        prompt_ids = torch.from_numpy(
            rng.integers(2, params["vocab_size"], size=(prompt_len,), dtype=np.int32)
        )
        # Round 0: target prefill
        target_cache = ReferenceCache(params, specs)
        t_prefill_logits, t_prefill_dbg = forward_nemochonk(
            prompt_ids, params, specs, rt, target_cache, record_debug=True
        )
        t_prefill_hidden = t_prefill_dbg["final_hidden"][0].to(torch.bfloat16)  # [L, H]
        y0 = int(torch.argmax(t_prefill_logits[0, -1]).item())

        # Round 0: MTP prefill sync (step 0) + depth-1 sequential draft steps (steps 1, 2)
        mtp_cache = MTPReferenceCache(n_mtp_layers)
        mtp_prefill_ids = torch.cat(
            [prompt_ids[1:], torch.tensor([y0], dtype=torch.int32)], dim=0
        )  # [L]
        mtp_prefill_h, mtp_prefill_logits, mtp_s0_dbg = forward_nemochonk_mtp(
            mtp_prefill_ids, t_prefill_hidden, params, rt, mtp_cache, record_debug=True
        )
        draft_hiddens = [mtp_prefill_h[-1:]]  # [1, H] BF16 (post-mtp_norm)
        draft_logits = [mtp_prefill_logits[-1:]]  # [1, V] FP32
        draft_tokens = [int(torch.argmax(draft_logits[0][0]).item())]
        mtp_gaps = [float(mtp_s0_dbg["router_sel_gap"].min().item())]

        for k in range(1, depth):
            prev_tok = torch.tensor([draft_tokens[-1]], dtype=torch.int32)
            dk_h, dk_logits, dk_dbg = forward_nemochonk_mtp(
                prev_tok, draft_hiddens[-1], params, rt, mtp_cache, record_debug=True
            )
            draft_hiddens.append(dk_h)
            draft_logits.append(dk_logits)
            draft_tokens.append(int(torch.argmax(dk_logits[0]).item()))
            mtp_gaps.append(float(dk_dbg["router_sel_gap"].min().item()))

        # Check tie-free gaps across trunk + MTP routers and clean argmax margin
        trunk_r_gap = min(
            float(v.min().item())
            for k, v in t_prefill_dbg.items()
            if k.endswith("_router_sel_gap")
        )
        min_mtp_gap = min(mtp_gaps)
        argmax_margins = []
        for lg in [t_prefill_logits[0, -1]] + [dl[0] for dl in draft_logits]:
            top2 = torch.topk(lg, k=2).values
            argmax_margins.append(float((top2[0] - top2[1]).item()))
        if trunk_r_gap > 0.02 and min_mtp_gap > 0.02 and min(argmax_margins) > 0.05:
            chosen_seed = seed + attempt
            break
    else:
        raise RuntimeError(
            f"Could not find tie-free seed for mtp: trunk={trunk_r_gap:.4f}, mtp={min_mtp_gap:.4f}"
        )

    # Round 1: 4-token target verify on [y0, draft_0, draft_1, draft_2]
    verify_ids = torch.tensor([y0, *draft_tokens], dtype=torch.int32)
    cache_verify = clone_reference_cache(target_cache)
    t_verify_logits, t_verify_dbg = forward_nemochonk(
        verify_ids, params, specs, rt, cache_verify, record_debug=True
    )
    t_verify_hidden = t_verify_dbg["final_hidden"][0].to(torch.bfloat16)  # [4, H]

    # Simulated partial accept a=1 (commit [y0, draft_0], reject [draft_1, draft_2]):
    # bonus token y1 sampled from target_verify_logits[1].
    accept_count = 1
    y1 = int(torch.argmax(t_verify_logits[0, accept_count]).item())
    # Truncate MTP cache back to committed length `prompt_len` (dropping draft steps 1..2),
    # then sync on the (a+1)=2 committed rows ([draft_0, y1], target_verify_hidden[:2]).
    mtp_cache.truncate(prompt_len)
    r1_sync_ids = torch.tensor([draft_tokens[0], y1], dtype=torch.int32)
    r1_sync_h, r1_sync_logits, _ = forward_nemochonk_mtp(
        r1_sync_ids, t_verify_hidden[: accept_count + 1], params, rt, mtp_cache
    )
    r1_draft_h = [r1_sync_h[-1:]]
    r1_draft_logits = [r1_sync_logits[-1:]]
    r1_draft_tokens = [int(torch.argmax(r1_draft_logits[0][0]).item())]
    for _ in range(1, depth):
        prev_tok = torch.tensor([r1_draft_tokens[-1]], dtype=torch.int32)
        dk_h, dk_logits, _ = forward_nemochonk_mtp(
            prev_tok, r1_draft_h[-1], params, rt, mtp_cache
        )
        r1_draft_h.append(dk_h)
        r1_draft_logits.append(dk_logits)
        r1_draft_tokens.append(int(torch.argmax(dk_logits[0]).item()))

    # Cross-check: single-shot MTP over [prompt_ids[1:], y0, draft_0, y1] paired with
    # [t_prefill_hidden, t_verify_hidden[:2]] must match Round 0 + rollback + Round 1 sync!
    mtp_oneshot_cache = MTPReferenceCache(n_mtp_layers)
    oneshot_ids = torch.cat([mtp_prefill_ids, r1_sync_ids], dim=0)
    oneshot_h_in = torch.cat([t_prefill_hidden, t_verify_hidden[: accept_count + 1]], dim=0)
    oneshot_h_out, oneshot_logits, _ = forward_nemochonk_mtp(
        oneshot_ids, oneshot_h_in, params, rt, mtp_oneshot_cache
    )
    r1_sync_diff = float((oneshot_logits[-1:] - r1_draft_logits[0]).abs().max().item())
    assert r1_sync_diff < 1e-5, f"MTP rollback+sync vs oneshot mismatch: {r1_sync_diff}"

    # Non-speculative greedy rollout reference (prompt + 5 greedy decode tokens)
    greedy_cache = clone_reference_cache(target_cache)
    greedy_tokens = prompt_ids.tolist() + [y0]
    greedy_logits_list = [t_prefill_logits]
    cur_tok = y0
    for _ in range(4):
        step_logits, _ = forward_nemochonk(
            torch.tensor([cur_tok], dtype=torch.int32),
            params,
            specs,
            rt,
            greedy_cache,
        )
        greedy_logits_list.append(step_logits)
        cur_tok = int(torch.argmax(step_logits[0, -1]).item())
        greedy_tokens.append(cur_tok)
    greedy_ref_ids = torch.tensor(greedy_tokens, dtype=torch.int32).unsqueeze(0)  # [1, L+5]
    greedy_ref_logits = torch.cat(greedy_logits_list, dim=1)  # [1, L+4, V]

    # Save Mistral consolidated MTP pack
    pack_dir = out_dir / "mtp" / "pack"
    pack_dir.mkdir(parents=True, exist_ok=True)
    shard_name = "consolidated-00001-of-00001.safetensors"
    save_file(disk, str(pack_dir / shard_name))
    total_size = sum(t.numel() * t.element_size() for t in disk.values())
    index_json = {
        "metadata": {"total_size": total_size},
        "weight_map": {k: shard_name for k in sorted(disk.keys())},
    }
    (pack_dir / "consolidated.safetensors.index.json").write_text(
        json.dumps(index_json, indent=2) + "\n"
    )
    (pack_dir / "params.json").write_text(json.dumps(params, indent=2) + "\n")

    fixture: dict[str, torch.Tensor] = {
        "prompt_ids": prompt_ids.unsqueeze(0).contiguous(),
        "target_prefill_logits": t_prefill_logits.contiguous(),
        "target_prefill_hidden": t_prefill_hidden.float().unsqueeze(0).contiguous(),
        "target_first_token": torch.tensor([y0], dtype=torch.int32),
        "mtp_prefill_ids": mtp_prefill_ids.unsqueeze(0).contiguous(),
        "mtp_prefill_hidden": mtp_prefill_h.float().unsqueeze(0).contiguous(),
        "mtp_prefill_logits": mtp_prefill_logits.unsqueeze(0).contiguous(),
        "mtp_step0_proj_out": mtp_s0_dbg["proj_out"].contiguous(),
        "mtp_step0_attn_out": mtp_s0_dbg["attn_out"].contiguous(),
        "mtp_step0_ffn_out": mtp_s0_dbg["ffn_out"].contiguous(),
        "mtp_draft_tokens": torch.tensor(draft_tokens, dtype=torch.int32),
        "verify_ids": verify_ids.unsqueeze(0).contiguous(),
        "target_verify_logits": t_verify_logits.contiguous(),
        "target_verify_hidden": t_verify_hidden.float().unsqueeze(0).contiguous(),
        "round1_accept_count": torch.tensor([accept_count], dtype=torch.int32),
        "round1_bonus_token": torch.tensor([y1], dtype=torch.int32),
        "round1_sync_ids": r1_sync_ids.unsqueeze(0).contiguous(),
        "round1_sync_hidden": r1_sync_h.float().unsqueeze(0).contiguous(),
        "round1_draft_tokens": torch.tensor(r1_draft_tokens, dtype=torch.int32),
        "greedy_ref_ids": greedy_ref_ids.contiguous(),
        "greedy_ref_logits": greedy_ref_logits.contiguous(),
    }
    for k in range(depth):
        fixture[f"mtp_draft_step{k}_hidden"] = draft_hiddens[k].float().clone()
        fixture[f"mtp_draft_step{k}_logits"] = draft_logits[k].clone()
        fixture[f"round1_draft_step{k}_hidden"] = r1_draft_h[k].float().clone()
        fixture[f"round1_draft_step{k}_logits"] = r1_draft_logits[k].clone()

    save_file(fixture, str(out_dir / "mtp" / "fixture.safetensors"))
    print(
        f"[mtp] seed={chosen_seed} blocks={len(specs)} tensors={len(disk)} "
        f"prompt_len={prompt_len} depth={depth} r0_drafts={draft_tokens} "
        f"r1_drafts={r1_draft_tokens} r1_sync_diff={r1_sync_diff:.2e} -> {out_dir / 'mtp'}"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--out",
        required=True,
        help="Output directory for nano/, flash/, vision/, and mtp/ fixtures",
    )
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    out = Path(args.out).expanduser()
    generate_variant(out, "nano", seq_len=10, prefill_len=6, seed=args.seed)
    generate_variant(out, "flash", seq_len=12, prefill_len=8, seed=args.seed + 100)
    generate_vision_variant(out, seed=args.seed + 200)
    generate_mtp_variant(out, seed=args.seed + 300)


if __name__ == "__main__":
    main()
