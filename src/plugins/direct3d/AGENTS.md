# direct3d — wushuang98/Direct3D-V3-1.1 (MIT): a photo plus a mesh of it to a refined GLB

A geometry REFINER, not a generator: the input mesh (a mesh backend's GLB) picks the 8^3 voxel patches its surface
touches, a sparse windowed DiT conditioned on four DINOv3 layers of the photo predicts their SDF (x0 sampler, CFG),
marching cubes gives the next stage's mesh (512, 1024, 1536). The result goes back into the input's frame, is
decimated and takes the input's textures at its nearest surface point. `model_index.json` names the pipeline.

## Files

| File | Owns |
|---|---|
| `config.zig` | MLX-free: claims (`model_index.json` class), the per-resolution bills |
| `plugin.zig` | the media table: `image` + `mesh` (base64 GLB), the body's fields, the refusals, the tiny pack |
| `direct3d.zig` | the cascade, image prep, the x0 sampler, the CPU finish (decimate, unwrap, texture transfer) |
| `dit.zig` | the sparse DiT, its window `Plan` (both grids + RoPE tables), the per-voxel decoder |
| `geometry.zig` | MLX-free: patches (`mesh_patches`), sparse marching cubes, the hole filler |
| `transfer.zig` | MLX-free: nearest-triangle grid and the texel bake from the input's materials |

## Rules

- The conditioning image is BGR (the reference reverses the channels after compositing on grey 127) and the
  ImageNet mean/std still apply by channel index; `prepareImage` copies that, do not "fix" it.
- RoPE runs BEFORE the q/k RMS norms; heads [0, H/2) attend inside the plain windows, the rest inside the windows
  shifted by `shift_window`. The U-ViT skips push block OUTPUTS below depth/2 and pop them above it.
- An all-zero conditioning makes every cross-attention output exactly `out_proj.bias` (no k/v bias, RMS of zero is
  zero): the unconditional pass skips it, and skips the pass entirely where the guidance interval gives 1.
- Vertices and faces come out in the reference's order (edge by lower sample key, then z, y, x; cells by key):
  the hole filler's loop walk depends on vertex ids, so an order change is an output change.
- The input mesh must be in the frame the model was trained on: y up, front toward +z (VecShape's; our mesh
  backends' GLBs are). The photo may be any view of it.
- A block's attention, cross attention and MLP each build in their own scope and hand back only their result: one
  scope over the block keeps every temporary alive to its end, which doubled the peak at 1024.
- The bill is a token cap (`config.maxTokens`, 180k at 1536 as the reference, tighter below): a stage peaks at its
  weights plus ~120 KB a patch token, and a mesh past the cap shrinks inside the grid as the reference does at its own.

## Proofs

- Reference oracles (env-gated `D3V3_FIXTURES` + `D3V3_WEIGHTS` with `dinov3/` inside; `tests/dump_direct3d_fixtures.py`
  on a CUDA box): image prep, DINOv3 taps, patches, window grids, marching cubes + hole filler (exact), one f32
  denoiser forward with taps, three sampler steps on recorded noise. The voxelizer and hole filler oracles are the
  script's torch/python transcriptions of the reference's CUDA/C++ (no toolkit on the fixture box).
- The f32 DiT oracles run on the CPU stream: on a NAX GPU MLX's f32 matmul rounds like TF32 (rms 0.9993 on one
  linear), which buries a port error under its noise.
- Tiny pack (`conformanceFixture`): a 48-wide DiT and a 32-layer 32-wide DINOv3; the job refines a textured needle
  at 512 to a textured GLB.
