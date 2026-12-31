# flito — apple/FLiTo (non-commercial research license): one image to 3D Gaussian splat or vertex-colored mesh

Single-image 3D reconstruction via DINOv2 ViT-L/14 reg4 (4-layer concat + learnable RGBA conv) and a flow/MeanFlow
DiT generator outputting `(1, 8192, 32)` latents, decoded either to 3D Gaussians (exported via
`src/sdk/mesh/splat.zig`) or a vertex-colored SDF mesh (exported via `src/sdk/mesh/glb.zig`).

## Files

| File | Owns |
|---|---|
| `config.zig` | MLX-free: claims (`model_type: flito`), `PackConfig`, bills |
| `image.zig` | Pure-Zig `determineCropAndPad` + alpha-weighted `INTER_AREA` box downsampler to 518x518 |
| `common.zig` | Shared MLX helpers: Fourier/sinusoidal embeds, RMSNorm/LN, exact/tanh GELU, SwiGLU, attention, RNG |
| `dinov2.zig` | Thin wrapper over `src/sdk/vision/dinov2.zig` (`fused_qkv` mode) + ImageNet norm & learnable RGBA conv |
| `dit_imf.zig` | `MultiHeadFullSelfDiffusionTransformer` (`flito_1step`, `flito_4step_mfinit`) |
| `dit.zig` | `DiffusionTransformer` (`flito_4step_dmdinit`, bf16, PixArt AdaLN, Euler/Heun + CFG) |
| `voxel.zig` | `SSLatentDecoder`, wrapper over `src/sdk/mesh/ss_decoder.zig`, occupied voxel extraction |
| `gs_decoder.zig` | `GaussianDecoderXv` with shifted-window localized voxel self-attention |
| `mesh_decoder.zig` | `MeshDecoderV2` using `src/sdk/mesh/sparse.zig` (`Conv3` + `subdivide` + `Voxels`) |
| `flexicubes.zig` / `flexicubes_tables.zig` | Pure-Zig CPU FlexiCubes dual contouring, normals, spatial-hash kNN coloring, sRGB->linear |
| `plugin.zig` | Media table, request parsing, per-stage `Scope` lifecycle, tiny synthetic conformance fixture |

## Rules

- `config.zig` stays strictly MLX-free.
- Reuse shared SDK helpers: `src/sdk/mesh/splat.zig`, `src/sdk/mesh/glb.zig` (`writeGlbVertexColor`),
  `src/sdk/mesh/sparse.zig`, `src/sdk/mesh/ss_decoder.zig`, `src/sdk/vision/dinov2.zig`,
  `src/sdk/vision/birefnet.zig` (MIT BiRefNet; do not bundle non-commercial RMBG-2.0),
  `src/sdk/blocks/dit/modulate.zig` (`modulateScope`), `src/sdk/blocks/norms/layer_norm_f32.zig` (`layerNorm32`),
  and `src/sdk/media/image_pixels.zig` (`hasRealAlpha`).
- Weights are under the Apple Machine Learning Research Model License (non-commercial research only).
