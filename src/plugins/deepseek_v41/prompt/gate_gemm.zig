//! The wide router's f32 logits as one launch of MLX's fused NAX GEMM body at this machine's tile (the pick on the M5
//! Max).
//!
//! The model's `gateLogits` past the decode width runs `matmul(astype(x, f32), transpose(astype(gate_w, f32)))`,
//! x bf16 [rows, 5,120] and gate_w [384, 5,120] (bf16 on the NVFP4 pack): two casts and MLX's NAX matmul (MLX_ENABLE_TF32
//! unset: 1), its regular fused kernel from 1,707 rows (K < 3 max(M, N)), its split K below. This runs the chain as
//! one launch: MLX's fused NAX GEMM kernel at nt (steel/gemm/kernels/steel_gemm_fused_nax.h `gemm`, MLX 0.32.3:
//! TurboNAX's mlx_gemm_nt.metal) and its gemm_loop (mlx_gemm_loop.metal: verbatim but A's and B's memory
//! types), reading x and gate_w in their stored types and static_casting each element to float as it loads (the values
//! astype makes, bf16 and f16 alike: no cast passes), the statements of MLX's kernel at this machine's tile (bm 64, bn 128,
//! bk 256, wm 2, wn 4, swizzle 1; MLX's own here is swizzle 2): each simdgroup's tile whole 16-row fragments and N pairs
//! of 16 columns and BK whole SK 32 steps, so every output's k order is MLX's (the 16 x 32 x 16 MMA from k = 0, whatever
//! the tile) and the words are the chain's. Measured (bf16 operands): 0 differing words at 16,383, 4,097 and 2,048 rows; per call 1.773x at 16,383 rows (the chain 2,719 us, the
//! launch 1,536), 1.731x at 4,097 and 1.525x at 2,048. A call is taken only where MLX runs its regular kernel on the NAX
//! path; elsewhere (fewer rows: decode's GEMV and the CED decoder's 128 rows on MLX's split K; no NAX; other shapes or
//! types) the chain. 21 calls a 16K card, every word the chain's; cold prefill +0.65%, new text +0.21%.

const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
/// MLX's fused NAX GEMM at a tile of our own, its words MLX's (TurboNAX, build.zig.zon).
const mg = @import("turbonax").mlx_gemm;

const A = mlx.mlx_array;

pub const Tile = mg.Tile;
/// hgf3u's pick (w-hgf3u-20261103-1359): the widening launch at this tile.
pub const tile = mg.tile;
pub const admitted = mg.admitted;
pub const mlxRegular = mg.mlxRegular;
pub const header = mg.header;
pub const body = mg.body;
const shapeOf = mg.shapeOf;
const launch = mg.launch;

/// The router's f32 logits [rows, E] for x [rows, K] by gate_w [E, K] (each in its stored float type: x bf16 and gate_w
/// f16 on the pack) as the launch (lazy, the caller owns them); null where it declines (no NAX, fewer rows than MLX's
/// regular kernel takes, other shapes or types: the chain).
pub fn router(s: mlx.mlx_stream, x: A, w: A, nax: bool) !?A {
    if (!nax or !mlx.streamIsGpu(s)) return null;
    const mnk = shapeOf(x, w) orelse return null;
    if (!mlxRegular(mnk[0], mnk[1], mnk[2])) return null;
    return try launch(s, x, w, .float32, .float32, tile, mnk, false);
}

/// `MLX_SERVE_DSV41_PF_COMP_BF16` / `MLX_SERVE_DSV41_PF_ROUTER_BF16`: y f32 [M, N] = x [M, K] w [N, K]^T with x and w
/// both stored bf16, the launch's MMA in bf16 (bf16 tiles into f32 accumulators: each product of two bf16 values is
/// exact in f32, as in the f32 chain's MMA, so only the sums' order can differ) and the accumulators stored as f32
/// (lazy, the caller owns y); null where it declines (no NAX, a CPU stream, another type or shape). `sum`: `.single`,
/// one running f32 sum over K (MLX's regular kernel's order: the router's words); `.blocked`, each BK block's products
/// summed apart and the blocks' sums added (the compressor: no farther from float64 than the per-span split K it
/// replaces).
pub const Sum = enum { single, blocked };
pub fn bf16F32(s: mlx.mlx_stream, x: A, w: A, nax: bool, sum: Sum) !?A {
    return bf16F32At(s, x, w, nax, bf16_tile, sum);
}

/// `bf16F32` at tile `t` (the ubench's other tiles).
pub fn bf16F32At(s: mlx.mlx_stream, x: A, w: A, nax: bool, t: Tile, sum: Sum) !?A {
    if (!nax or !mlx.streamIsGpu(s) or !admitted(t)) return null;
    if (mlx.mlx_array_dtype(x) != .bfloat16 or mlx.mlx_array_dtype(w) != .bfloat16) return null;
    const mnk = shapeOf(x, w) orelse return null;
    return try launch(s, x, w, .bfloat16, .float32, t, mnk, sum == .blocked and !blocked_plant);
}
/// The compressor float64 test's planted control: `.blocked` runs the single running sum.
pub var blocked_plant = false;

/// The bf16 MMA's tile (the ubench's pick at the compressor's and router's shapes).
pub const bf16_tile: Tile = tile;

test "gate_gemm tiles: MLX's own and the pick are exact by construction; SN must be N pairs, BK whole steps" {
    try std.testing.expect(admitted(tile));
    try std.testing.expect(admitted(.{ .bm = 64, .bn = 128, .bk = 256, .wm = 2, .wn = 4, .swz = 2 }));
    try std.testing.expect(admitted(.{ .bm = 32, .bn = 384, .bk = 256, .wm = 1, .wn = 6, .swz = 2 }));
    try std.testing.expect(!admitted(.{ .bm = 64, .bn = 64, .bk = 256, .wm = 2, .wn = 4, .swz = 2 }));
    try std.testing.expect(!admitted(.{ .bm = 64, .bn = 128, .bk = 48, .wm = 2, .wn = 4, .swz = 2 }));
    try std.testing.expect(!admitted(.{ .bm = 8, .bn = 128, .bk = 256, .wm = 1, .wn = 4, .swz = 2 }));
}

test "gate_gemm: MLX's regular kernel from 1,707 rows at K 5,120 and N 384; its split K below" {
    try std.testing.expect(mlxRegular(16383, 384, 5120));
    try std.testing.expect(mlxRegular(2048, 384, 5120));
    try std.testing.expect(mlxRegular(1707, 384, 5120));
    try std.testing.expect(!mlxRegular(1706, 384, 5120));
    try std.testing.expect(!mlxRegular(128, 384, 5120));
}
