#!/usr/bin/env python3
"""Oracle for src/plugins/direct3d: DreamTechAI's Direct3D-V3 modules on the real 1.1 weights, in fp32.

The reference needs CUDA for flash-attn and two extensions (third_party/voxelization, third_party/fill_holes). The
shims below run flash-attn's calls as torch sdpa per segment and TRANSCRIBE the two extensions to torch / Python, so
the model and pipeline code are DreamTechAI's, unchanged; the voxelizer and the hole filler are transcriptions of
the CUDA sources, not the reference's binaries.

USER-RUN (CUDA or CPU). transformers 4.57 (5.x renamed the DINOv3 rotary module the reference calls):

  git clone https://github.com/DreamTechAI/Direct3D-V3 <ref>
  hf download wushuang98/Direct3D-V3-1.1 --local-dir <weights>
  hf download ddalcu/Idol-MLX-Serve-fp16 --include 'dinov3/*' --local-dir <idol>   # DINOv3 ViT-H+/16, ungated
  python -I tests/dump_direct3d_fixtures.py --ref <ref> --weights <weights> --dino <idol>/dinov3 --out <dir>
  D3V3_FIXTURES=<dir> D3V3_WEIGHTS=<weights> zig build test -Doptimize=ReleaseFast -Dtest-filter=direct3d

Writes one safetensors per stage under --out (f32 / i32, seed 0): prepare, dino, voxel, partition, denoiser,
sampler, mc. `--e2e <res>` also runs the whole reference cascade (bf16, as shipped) on the example's photo and
coarse mesh and writes `ref_<res>.glb` with its stage times.
"""

import argparse
import importlib.machinery
import json
import math
import os
import sys
import time
import types

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

SEED = 0
T_MODEL = 0.4
SAMPLER_STEPS = 3


# ── shims for the CUDA-only imports ───────────────────────────────────────────


def _module(name, **attrs):
    m = types.ModuleType(name)
    m.__spec__ = importlib.machinery.ModuleSpec(name, None)
    m.__dict__.update(attrs)
    sys.modules[name] = m
    return m


def _sdpa(q, k, v):
    """flash-attn's [B, L, H, D] layout through torch's sdpa."""
    o = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
    return o.transpose(1, 2)


def _segments(cu):
    cu = cu.tolist()
    return list(zip(cu[:-1], cu[1:]))


def flash_attn_func(q, k, v):
    return _sdpa(q, k, v)


def flash_attn_qkvpacked_func(qkv):
    q, k, v = qkv.unbind(2)
    return _sdpa(q, k, v)


def flash_attn_varlen_qkvpacked_func(qkv, cu, max_len):
    outs = []
    for a, b in _segments(cu):
        q, k, v = qkv[a:b].unbind(1)
        outs.append(_sdpa(q[None], k[None], v[None])[0])
    return torch.cat(outs)


def flash_attn_varlen_kvpacked_func(q, kv, cu_q, cu_k, max_q, max_k):
    outs = []
    for (a, b), (c, d) in zip(_segments(cu_q), _segments(cu_k)):
        k, v = kv[c:d].unbind(1)
        outs.append(_sdpa(q[a:b][None], k[None], v[None])[0])
    return torch.cat(outs)


def voxelize_cuda(vertices, faces, voxel, num_triangles, dim, threshold):
    """third_party/voxelization/src/voxel_kernel.cu: every voxel cube a triangle touches (13-axis SAT, f32).

    The kernel widens each triangle's box by int(threshold + 1) voxels; the SAT test alone decides, so one voxel
    of margin finds the same set (a touching cube lies within one voxel of the triangle's box)."""
    tri = vertices[faces.long()]  # [F, 3, 3]
    d1 = dim - 1
    lo = torch.floor((tri.amin(1) + 0.5) * d1).long().sub(1).clamp(0, dim - 1)
    hi = torch.floor((tri.amax(1) + 0.5) * d1).long().add(1).clamp(0, dim - 1)
    half = torch.tensor(0.5, dtype=torch.float32, device=vertices.device) / d1
    for s in range(0, len(tri), 32768):
        t, l, h = tri[s:s + 32768], lo[s:s + 32768], hi[s:s + 32768]
        ext = h - l + 1
        counts = ext.prod(1)
        owner = torch.repeat_interleave(torch.arange(len(t), device=t.device), counts)
        local = torch.arange(int(counts.sum()), device=t.device) - torch.repeat_interleave(counts.cumsum(0) - counts, counts)
        e = ext[owner]
        ijk = l[owner] + torch.stack((local // (e[:, 1] * e[:, 2]), local // e[:, 2] % e[:, 1], local % e[:, 2]), 1)
        cube_min = ijk.float() / d1 - 0.5
        center = cube_min + half
        tv = t[owner] - center[:, None, :]
        e0, e1, e2 = tv[:, 1] - tv[:, 0], tv[:, 2] - tv[:, 1], tv[:, 0] - tv[:, 2]
        z = torch.zeros_like(e0[:, 0])
        o = torch.ones_like(z)
        axes = [torch.stack((o, z, z), 1), torch.stack((z, o, z), 1), torch.stack((z, z, o), 1), torch.linalg.cross(e0, e1)]
        for ed in (e0, e1, e2):
            axes.append(torch.stack((z, -ed[:, 2], ed[:, 1]), 1))
        for ed in (e0, e1, e2):
            axes.append(torch.stack((ed[:, 2], z, -ed[:, 0]), 1))
        for ed in (e0, e1, e2):
            axes.append(torch.stack((-ed[:, 1], ed[:, 0], z), 1))
        hit = torch.ones(len(tv), dtype=torch.bool, device=tv.device)
        for ax in axes:
            p = tv[:, :, 0] * ax[:, None, 0] + tv[:, :, 1] * ax[:, None, 1] + tv[:, :, 2] * ax[:, None, 2]
            a = ax.abs()
            r = half * a[:, 0] + half * a[:, 1] + half * a[:, 2]
            zero = (ax == 0).all(1)
            hit &= zero | ~((p.amin(1) > r) | (p.amax(1) < -r))
        ijk = ijk[hit]
        voxel[(ijk[:, 0] * dim + ijk[:, 1]) * dim + ijk[:, 2]] = True


def _loops(boundary_edges):
    """fillhole.cpp build_boundary_loops1, std::map's sorted keys included."""
    edge_map, stat = {}, {}
    for v0, v1 in boundary_edges.tolist():
        edge_map.setdefault(v0, []).append(v1)
        stat[v0] = 0
        stat[v1] = 0
    visited, loops = set(), []
    for start in sorted(edge_map):
        if start in visited:
            continue
        loop, temp = [start], {start}
        curr, prev, next_v = start, -1, -1
        visited.add(curr)
        while True:
            nbrs = edge_map.get(curr, [])
            if not nbrs:
                break
            next_v = nbrs[0] if (len(nbrs) == 1 or prev == -1) else nbrs[stat[curr] % 2]
            if next_v == -1 or next_v in temp:
                break
            loop.append(next_v)
            temp.add(next_v)
            prev, curr = curr, next_v
        if next_v != loop[0]:
            stat[next_v] = stat.get(next_v, 0) + 1
            continue
        if len(loop) >= 3:
            for v in loop:
                stat[v] += 1
                visited.add(v)
            loops.append(loop)
    return loops


def fill_hole_cuda1(vertices, faces, boundary_edges, unique_edges, max_edge_length=math.inf):
    """fillhole.cpp + fillhole_kernel.cu: ear clipping of each complete boundary loop, f32 angles, a loop dropped
    whole when an edge or a needed diagonal passes the limit."""
    loops = _loops(boundary_edges)
    if not loops:
        return torch.empty((0, 3), dtype=torch.int32)
    vs = vertices.numpy().astype(np.float32)
    keys = {(min(u, v), max(u, v)) for u, v in unique_edges.tolist()}
    lim = max_edge_length * max_edge_length
    limited = math.isfinite(lim)

    def within(a, b):
        d = vs[a].astype(np.float64) - vs[b].astype(np.float64)
        return float(d @ d) <= lim

    out = []
    for loop in loops:
        n = len(loop)
        if limited and not all(within(loop[i], loop[(i + 1) % n]) for i in range(n)):
            continue
        normal = np.zeros(3, np.float32)
        for i in range(n):
            normal += np.cross(vs[loop[i]], vs[loop[(i + 1) % n]]).astype(np.float32)
        normal = normal / np.float32(np.sqrt(np.float32(normal @ normal)) + np.float32(1e-12))
        lp, tris, ok = list(loop), [], True
        while len(lp) > 2:
            best, best_i = np.float32(1e9), -1
            m = len(lp)
            for i in range(m):
                a, b, c = lp[(i - 1) % m], lp[i], lp[(i + 1) % m]
                if limited and not within(a, c):
                    continue
                v1, v2 = vs[b] - vs[a], vs[c] - vs[b]
                l1 = np.float32(np.sqrt(np.float32(v1 @ v1))) + np.float32(1e-8)
                l2 = np.float32(np.sqrt(np.float32(v2 @ v2))) + np.float32(1e-8)
                dot = np.float32(np.clip(-(v1 @ v2) / (l1 * l2), -1, 1))
                theta = np.float32(np.arccos(dot))
                if np.float32(np.cross(v1, v2) @ normal) < 0:
                    theta = np.float32(2.0 * math.pi - theta)
                if (min(a, c), max(a, c)) in keys:
                    theta += np.float32(10.0)
                if theta < best:
                    best, best_i = theta, i
            if best_i < 0:
                ok = False
                break
            tris.append((lp[(best_i - 1) % m], lp[best_i], lp[(best_i + 1) % m]))
            del lp[best_i]
        if ok:
            out.extend(tris)
    if not out:
        return torch.empty((0, 3), dtype=torch.int32)
    return torch.tensor(out, dtype=torch.int32)


def install_shims():
    _module("flash_attn", flash_attn_func=flash_attn_func, flash_attn_qkvpacked_func=flash_attn_qkvpacked_func,
            flash_attn_varlen_qkvpacked_func=flash_attn_varlen_qkvpacked_func,
            flash_attn_varlen_kvpacked_func=flash_attn_varlen_kvpacked_func)
    _module("cudavoxelize", voxelize=voxelize_cuda)
    _module("fillhole_cpp", fill_hole_cuda1=fill_hole_cuda1)


# ── stages ────────────────────────────────────────────────────────────────────


def f32(t):
    return t.detach().float().cpu().contiguous()


def i32(t):
    return t.detach().to(torch.int32).cpu().contiguous()


def synthetic_rgba():
    """A 260 x 180 cutout: a colour gradient with noise, an ellipse of soft alpha, a transparent margin."""
    rng = np.random.default_rng(SEED)
    h, w = 180, 260
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    rgb = np.stack((x / w * 255, y / h * 255, (x + y) / (w + h) * 255), -1) + rng.normal(0, 12, (h, w, 3))
    r = ((x - 140) / 90) ** 2 + ((y - 95) / 60) ** 2
    alpha = np.clip((1.0 - r) * 6.0, 0, 1) * 255
    return np.concatenate((np.clip(rgb, 0, 255), alpha[..., None]), -1).round().astype(np.uint8)


def load_obj(path):
    vs, fs = [], []
    with open(path) as f:
        for line in f:
            if line.startswith("v "):
                vs.append([float(c) for c in line.split()[1:4]])
            elif line.startswith("f "):
                fs.append([int(c.split("/")[0]) - 1 for c in line.split()[1:4]])
    return np.asarray(vs, np.float32), np.asarray(fs, np.int64)


def subset_coords(coords, n):
    """The `n` tokens nearest the coarse mesh's centre patch: a compact piece, so its windows stay realistic."""
    c = coords[:, 1:].float()
    d = (c - c.mean(0)).abs().amax(1)
    keep = torch.argsort(d, stable=True)[:n]
    return coords[torch.sort(keep).values]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--dino", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--example", default="6", help="assets/input_imgs/<n>.png + assets/coarse_meshes/<n>.obj")
    ap.add_argument("--tokens", type=int, default=6144, help="denoiser / sampler token count")
    ap.add_argument("--e2e", type=int, default=0, help="also run the reference cascade to this resolution")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    sys.path.insert(0, args.ref)
    install_shims()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    from PIL import Image

    from direct3d.models.checkpoint import load_denoiser
    from direct3d.models.image_encoder import DINOv3FeatureExtractor
    from direct3d.models.sparse_atten import calc_window_partition
    from direct3d.schedulers import x0_prediction_sampler as sampler_mod
    from direct3d.utils import sparse_mc
    from direct3d.utils.image import prepare_image
    from direct3d.utils.voxelization import mesh_patches

    def save(name, tensors):
        save_file(tensors, os.path.join(args.out, name + ".safetensors"))
        print(f"wrote {name}: " + ", ".join(f"{k}{list(v.shape)}" for k, v in tensors.items()), flush=True)

    # prepare: crop to alpha, grey composite, BGR, white pad to square, 1536, then each stage's bicubic.
    rgba = synthetic_rgba()
    pixels = prepare_image(Image.fromarray(rgba))
    s512 = F.interpolate(pixels, size=(512, 512), mode="bicubic", align_corners=False, antialias=True)
    s1024 = F.interpolate(pixels, size=(1024, 1024), mode="bicubic", align_corners=False, antialias=True)
    save("prepare", {"rgba": torch.from_numpy(rgba.astype(np.float32)), "pixels": f32(pixels), "s512": f32(s512), "s1024": f32(s1024)})

    # dino: the four normed block outputs on the example's own cutout.
    photo = Image.open(os.path.join(args.ref, "assets/input_imgs", args.example + ".png")).convert("RGBA")
    photo_px = prepare_image(photo)
    enc = DINOv3FeatureExtractor(args.dino, dtype=torch.float32).to(dev)
    with torch.inference_mode():
        cond = enc(photo_px.to(dev), 512)
    enc.cpu()
    del enc
    save("dino", {"pixels": f32(photo_px), "features": f32(cond)})

    # voxel: the coarse mesh's occupied patches at 512 and 1024.
    verts, faces = load_obj(os.path.join(args.ref, "assets/coarse_meshes", args.example + ".obj"))
    v_t = torch.from_numpy(verts).to(dev)
    f_t = torch.from_numpy(faces).to(dev)
    coords = {r: mesh_patches(v_t, f_t, r, 8, 180_000) for r in (512, 1024)}
    save("voxel", {"vertices": torch.from_numpy(verts), "faces": torch.from_numpy(faces.astype(np.int32)),
                   "coords512": i32(coords[512]), "coords1024": i32(coords[1024])})

    # partition: both window grids of the 512 stage over every token.
    cfg = json.load(open(os.path.join(args.weights, "shape_transformers_512/config.json")))
    dcfg = cfg["denoiser"]
    part = {}
    for name, shift in (("w0", 0), ("w1", dcfg["shift_window"])):
        fwd, bwd, lens = calc_window_partition(coords[512], dcfg["window_size"], shift)
        part[name + "_fwd"] = i32(fwd)
        part[name + "_lens"] = torch.tensor(lens, dtype=torch.int32)
    save("partition", part)

    # denoiser: one forward of the 512 stage on a compact piece of the coarse mesh, cond and uncond, with taps.
    model = load_denoiser(os.path.join(args.weights, "shape_transformers_512/model.safetensors"), dcfg, torch.float32).to(dev)
    sub = subset_coords(coords[512], args.tokens).to(dev)
    n = len(sub)
    gen = torch.Generator(device="cpu").manual_seed(SEED)
    latents = torch.randn((n, 512), generator=gen).to(dev)
    t = torch.tensor([T_MODEL], device=dev)
    taps = {}

    def tap(name):
        def hook(_m, _i, o):
            taps[name] = f32(o)
        return hook

    hooks = [model.t_embedder.register_forward_hook(tap("temb")), model.x_embedder.register_forward_hook(tap("xemb")),
             model.blocks[0].register_forward_hook(tap("blk0")), model.blocks[-1].register_forward_hook(tap("blk_last")),
             model.decoder.res_blocks[0].register_forward_hook(tap("dec0"))]
    layout = [slice(0, n)]
    with torch.inference_mode():
        out = model(latents.clone(), sub, layout, t, cond)
        for h in hooks:
            h.remove()
        out_un = model(latents.clone(), sub, layout, t, torch.zeros_like(cond))
    save("denoiser", {"coords": i32(sub), "latents": f32(latents), "t": f32(t), "cond": f32(cond), "out": f32(out),
                      "out_uncond": f32(out_un), **{k: v for k, v in taps.items()}})

    # sampler: the x0 sampler's few steps with every noise it draws recorded.
    noises = []
    real_randn = torch.randn

    def recording_randn(*a, **k):
        x = real_randn(*a, **k)
        noises.append(f32(x))
        return x

    sampler_mod.torch.randn = recording_randn
    gen_dev = torch.Generator(device=dev).manual_seed(SEED)
    samp = dict(cfg["sampling"], steps=SAMPLER_STEPS)
    with torch.inference_mode():
        sdf = sampler_mod.sample_x0(model, sub, cond, gen_dev, patch_size=8, resolution=512, **samp)
    sampler_mod.torch.randn = real_randn
    save("sampler", {"coords": i32(sub), "noise": torch.stack(noises), "out": f32(sdf),
                     "guidance": torch.tensor([samp["guidance_scale"]]), "cfg_interval": torch.tensor(samp["cfg_interval"])})

    # mc: the sparse marching cubes on that SDF, before and after hole filling.
    fill = sparse_mc.fill_holes_torch
    sparse_mc.fill_holes_torch = lambda v, f, **_: f
    raw_v, raw_f = sparse_mc.sparse_mc_infer(sdf.float(), sub[:, 1:], 512, 8, mc_threshold=cfg["mc_threshold"])
    sparse_mc.fill_holes_torch = fill
    v, f = sparse_mc.sparse_mc_infer(sdf.float(), sub[:, 1:], 512, 8, mc_threshold=cfg["mc_threshold"])
    save("mc", {"raw_vertices": f32(raw_v), "raw_faces": i32(raw_f), "vertices": f32(v), "faces": i32(f)})
    del model

    if args.e2e:
        from direct3d import Direct3DV3Pipeline

        pipe = Direct3DV3Pipeline.from_pretrained(args.weights, image_encoder=args.dino, torch_dtype=torch.bfloat16)
        # Only the stages this resolution runs reach the GPU (all three do not fit 16 GB beside the activations).
        pipe._stages = tuple(s for s in pipe._stages if s <= args.e2e)
        pipe._denoisers = {s: pipe._denoisers[s] for s in pipe._stages}
        pipe.to("cuda")
        coarse = os.path.join(args.ref, "assets/coarse_meshes", args.example + ".obj")
        t0 = time.time()
        stamps = []
        mesh = pipe(photo, coarse, resolution=args.e2e, seed=2026, background_removed=True,
                    on_sampling_step=lambda s, i, n: stamps.append((s, i, n, time.time() - t0)))
        print(f"e2e {args.e2e}: {time.time() - t0:.1f} s, {len(mesh.faces)} faces", flush=True)
        for s, i, n, at in stamps:
            if i == n:
                print(f"  stage {s} done at {at:.1f} s", flush=True)
        mesh.export(os.path.join(args.out, f"ref_{args.e2e}.glb"))


if __name__ == "__main__":
    main()
