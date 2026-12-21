#!/usr/bin/env python3
"""Audit and pre-quantize a dense BF16 DFlash2 drafter safetensors pack for mlx-serve.

Produces a new MLX-affine pack directory (never overwriting --in):
  - high-acc (default): 4-bit/gs64 on MLP/Attn, 8-bit/gs64 on outlier projections (fc, conv kernel_projection, hidden_projection, codebooks), BF16 on norms/base_kernel.
  - balanced:           4-bit/gs64 on all 2D linears, 8-bit/gs64 on selector codebooks, BF16 on norms/base_kernel.
  - q8:                 8-bit/gs64 on all 2D linears and selector codebooks, BF16 on norms/base_kernel.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import mlx.core as mx


HIGH_ACC_8BIT_PREFIXES = (
    "fc",
    "encoder.fc",
    "candidate_selector.hidden_projection",
    "candidate_selector.predecessor_codebook",
    "candidate_selector.successor_codebook",
)


def is_codebook_key(key: str) -> bool:
    return key in (
        "candidate_selector.predecessor_codebook",
        "candidate_selector.successor_codebook",
        "candidate_selector.predecessor_codebook.weight",
        "candidate_selector.successor_codebook.weight",
    )


def base_prefix(key: str) -> str:
    return key[:-len(".weight")] if key.endswith(".weight") else key


FLOAT_DTYPES = (mx.float16, mx.bfloat16, mx.float32)


def target_bits_for(key: str, arr: mx.array, preset: str, group_size: int) -> int:
    if arr.ndim != 2 or arr.dtype not in FLOAT_DTYPES or arr.shape[1] % group_size != 0:
        return 0
    if preset == "q8" or is_codebook_key(key):
        return 8
    if preset == "high-acc":
        pref = base_prefix(key)
        if pref in HIGH_ACC_8BIT_PREFIXES or pref.endswith(".kernel_projection"):
            return 8
    return 4


def quant_rel_rmse(arr: mx.array, bits: int, group_size: int) -> float:
    sample = arr[: min(arr.shape[0], 1024)]
    w_q, scales, biases = mx.quantize(sample, group_size=group_size, bits=bits, mode="affine")
    rec = mx.dequantize(w_q, scales, biases, group_size=group_size, bits=bits, mode="affine")
    s32 = sample.astype(mx.float32)
    diff = rec.astype(mx.float32) - s32
    num = float(mx.sqrt(mx.mean(diff * diff)).item())
    den = float(mx.sqrt(mx.mean(s32 * s32)).item()) + 1e-12
    return num / den


def audit_weights(weights: dict[str, mx.array], group_size: int) -> None:
    print(f"{'tensor':52s} {'shape':16s} {'MB':>7s} {'rms':>8s} {'max/rms':>8s} {'q4g64%':>7s} {'q8g64%':>7s}")
    total_bytes = 0
    for key in sorted(weights.keys()):
        arr = weights[key]
        nbytes = arr.nbytes
        total_bytes += nbytes
        a32 = arr.astype(mx.float32)
        rms = float(mx.sqrt(mx.mean(a32 * a32)).item())
        amax = float(mx.max(mx.abs(a32)).item())
        ratio = amax / (rms + 1e-12)
        if arr.ndim == 2 and arr.shape[1] % group_size == 0:
            e4 = f"{quant_rel_rmse(arr, 4, group_size) * 100:6.2f}%"
            e8 = f"{quant_rel_rmse(arr, 8, group_size) * 100:6.2f}%"
        else:
            e4 = "    n/a"
            e8 = "    n/a"
        print(f"{key:52s} {str(tuple(arr.shape)):16s} {nbytes/1e6:7.2f} {rms:8.4f} {ratio:8.1f} {e4:>7s} {e8:>7s}")
    print(f"TOTAL: {len(weights)} tensors, {total_bytes / 1e6:.2f} MB")


def convert_pack(weights: dict[str, mx.array], in_dir: Path, out_dir: Path, preset: str, group_size: int) -> None:
    if group_size not in (32, 64, 128):
        raise SystemExit(f"ERROR: unsupported --group-size {group_size}; expected 32, 64, or 128")
    if os.path.realpath(in_dir) == os.path.realpath(out_dir):
        raise SystemExit("ERROR: --out must be a different directory from --in")
    if any(k.endswith(".scales") for k in weights):
        raise SystemExit("ERROR: --in appears to be already quantized (.scales present); pass the dense BF16 pack")
    st_in = in_dir / "model.safetensors"
    cfg_in = in_dir / "config.json"
    if not st_in.is_file() or not cfg_in.is_file():
        raise SystemExit(f"ERROR: missing model.safetensors or config.json in {in_dir}")

    out_weights: dict[str, mx.array] = {}
    in_bytes = 0
    out_bytes = 0
    counts = {0: 0, 4: 0, 8: 0}

    for key in sorted(weights.keys()):
        arr = weights[key]
        in_bytes += arr.nbytes
        bits = target_bits_for(key, arr, preset, group_size)
        counts[bits] = counts.get(bits, 0) + 1
        if bits == 0:
            out_weights[key] = arr
            out_bytes += arr.nbytes
            continue
        pref = base_prefix(key)
        w_q, scales, biases = mx.quantize(arr, group_size=group_size, bits=bits, mode="affine")
        mx.eval(w_q, scales, biases)
        out_weights[f"{pref}.weight"] = w_q
        out_weights[f"{pref}.scales"] = scales
        out_weights[f"{pref}.biases"] = biases
        out_bytes += w_q.nbytes + scales.nbytes + biases.nbytes

    out_dir.mkdir(parents=True, exist_ok=True)
    st_out = out_dir / "model.safetensors"
    mx.save_safetensors(str(st_out), out_weights)

    with cfg_in.open("r", encoding="utf-8") as f:
        cfg = json.load(f)
    cfg["quantization"] = {"group_size": group_size, "bits": 8 if preset == "q8" else 4, "mode": "affine"}
    with (out_dir / "config.json").open("w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
        f.write("\n")

    for extra in ("LICENSE.md",):
        src = in_dir / extra
        if src.is_file():
            shutil.copy2(src, out_dir / extra)

    # Round-trip integrity verification (explicit raises so python -O cannot strip checks)
    loaded = mx.load(str(st_out))
    if len(loaded) != len(out_weights):
        raise RuntimeError(f"tensor count mismatch: {len(loaded)} vs {len(out_weights)}")
    for k, v in loaded.items():
        if v.dtype in FLOAT_DTYPES:
            v32 = v.astype(mx.float32)
            if not bool(mx.all(mx.isfinite(v32)).item()):
                raise RuntimeError(f"non-finite value in {k}")
        if k.endswith(".scales"):
            pref = k[:-len(".scales")]
            w = loaded[f"{pref}.weight"]
            b = loaded[f"{pref}.biases"]
            if w.dtype != mx.uint32:
                raise RuntimeError(f"expected uint32 packed weight for {pref}")
            if b.shape != v.shape:
                raise RuntimeError(f"biases/scales shape mismatch for {pref}")
            if w.shape[0] != v.shape[0]:
                raise RuntimeError(f"row mismatch for {pref}")

    disk_in = st_in.stat().st_size / 1e6
    disk_out = st_out.stat().st_size / 1e6
    print(
        f"Wrote {out_dir} (preset={preset}): "
        f"{disk_in:.2f} MB -> {disk_out:.2f} MB ({disk_in / disk_out:.2f}x smaller), "
        f"tensors: {counts[4]} x 4-bit, {counts[8]} x 8-bit, {counts[0]} x BF16; round-trip OK."
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Audit and pre-quantize a DFlash2 drafter safetensors pack.")
    ap.add_argument("--in", dest="in_dir", required=True, help="Source BF16 DFlash2 directory")
    ap.add_argument("--out", dest="out_dir", help="Destination directory for pre-quantized pack")
    ap.add_argument("--preset", choices=("high-acc", "balanced", "q8"), default="high-acc")
    ap.add_argument("--group-size", type=int, default=64)
    ap.add_argument("--audit-only", action="store_true")
    args = ap.parse_args()

    in_dir = Path(args.in_dir)
    weights = mx.load(str(in_dir / "model.safetensors"))
    if args.audit_only:
        audit_weights(weights, args.group_size)
        return 0
    if not args.out_dir:
        raise SystemExit("ERROR: --out is required unless --audit-only is set")
    convert_pack(weights, in_dir, Path(args.out_dir), args.preset, args.group_size)
    return 0


if __name__ == "__main__":
    sys.exit(main())
