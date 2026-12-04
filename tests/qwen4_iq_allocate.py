#!/usr/bin/env python3
"""Expert widths for the Qwen4-35B-A3B iQ packs (tests/convert_qwen4_iq.py `--alloc`).

  measure   tests/qwen38_flash_next_iq_allocate.py's imatrix-weighted relative error per (layer, gate_up|down)
            and candidate width, over the widths our MoE kernels serve: 2/3/4/8-bit (the NAX prefill gather takes
            2, 3, 4, 8; 5/6-bit experts fall back to MLX's gather_qmm).
  layers    WHOLE-LAYER widths: the fused expert decode needs gate, up and down at one width, so a layer is
            upgraded as a unit. Every layer starts at `--base`; the last `--tail` layers go to `--tail-width`
            (default `--high`) and the `--upgrade` layers with the largest measured error at `--base` to `--high`.
  budget    the Flash Next greedy per-group allocator (best error drop per byte until `--budget-gb` of expert
            bytes), for the low-bit packs.
"""

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qwen38_flash_next_iq_allocate as fn  # noqa: E402

fn.CANDIDATES = ((2, 64), (2, 128), (3, 64), (3, 128), (4, 64), (4, 32), (8, 64))


def width(spec):
    b, g = spec.split("x")
    return {"bits": int(b), "group_size": int(g)}


def cmd_layers(args):
    groups = json.loads(Path(args.errors).read_text())["groups"]
    n = 1 + max(int(k.split(".")[1]) for k in groups)
    err = {l: sum(groups[f"layers.{l}.{r}"]["err"][args.base] * groups[f"layers.{l}.{r}"]["params"]
                  for r in ("gate_up", "down")) for l in range(n)}
    pick = {l: args.tail_width or args.high for l in range(n - args.tail, n)}
    pick |= {l: args.high for l in sorted((l for l in range(n) if l not in pick), key=lambda l: -err[l])[:args.upgrade]}
    out = {f"layers.{l}.{r}": width(pick.get(l, args.base)) for l in range(n) for r in ("gate_up", "down")}
    for l in range(n):
        print(f"  layer {l:2d}: err@{args.base} {err[l] / 1e6:8.3f}{'  -> ' + pick[l] if l in pick else ''}")
    Path(args.out).write_text(json.dumps(out, indent=1))


def main():
    if len(sys.argv) > 1 and sys.argv[1] in ("measure", "budget"):
        if sys.argv[1] == "budget":
            sys.argv[1] = "allocate"
        return fn.main()
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["layers"])
    ap.add_argument("--errors", required=True)
    ap.add_argument("--base", default="4x64")
    ap.add_argument("--high", default="8x64")
    ap.add_argument("--tail", type=int, default=2)
    ap.add_argument("--tail-width", default=None)
    ap.add_argument("--upgrade", type=int, default=0)
    ap.add_argument("--out", required=True)
    cmd_layers(ap.parse_args())
    return 0


if __name__ == "__main__":
    sys.exit(main())
