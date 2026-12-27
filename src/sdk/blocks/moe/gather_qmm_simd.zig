//! M4 Max sorted affine4 prefill. Gate/up reads tokens through the row map;
//! down consumes those activations in expert order with the same tiles.
const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const device = @import("../../../mlx/device.zig");
const Bank = @import("moe_affine4.zig").Bank;
const Tiles = @import("gather_qmm_nax.zig").Tiles;
const A = mlx.mlx_array;

pub const source = @import("../../../mlx/kernels.zig").source("kernels/moe/gather_qmm_simd.metal");
pub const inputs = [_][*:0]const u8{ "x", "w", "scales", "biases", "up_w", "up_scales", "up_biases", "tiles", "tile_count", "sig", "rmap" };
pub const bm = 16;
pub const Pair = struct { up: Bank, sig: A, rmap: A };
var kernel: ?mlx.mlx_fast_metal_kernel = null;

fn matches(x: A, dt: mlx.mlx_dtype, shape: []const c_int) bool {
    return x.ctx != null and mlx.mlx_array_dtype(x) == dt and std.mem.eql(c_int, mlx.getShape(x), shape);
}

fn bankMatches(b: Bank, k: c_int, n: c_int) bool {
    const g = [_]c_int{ 256, n, @divExact(k, 64) };
    return matches(b.w, .uint32, &.{ 256, n, @divExact(k, 8) }) and matches(b.s, .bfloat16, &g) and matches(b.b, .bfloat16, &g);
}

pub fn supported(s: mlx.mlx_stream, tokens: c_int, x: A, ids: A, rmap: A, gate: Bank, up: Bank, down: Bank) bool {
    if (tokens < 128 or tokens > 8192 or !mlx.metalKernelsAvailable() or !mlx.streamIsGpu(s)) return false;
    const gpu = device.device();
    if (gpu.gen != 16 or gpu.apple_suffix != 's' or gpu.phone or gpu.nax) return false;
    return matches(x, .bfloat16, &.{ tokens, 2048 }) and matches(ids, .uint32, &.{tokens * 8}) and
        matches(rmap, .uint32, &.{tokens * 8}) and bankMatches(gate, 2048, 512) and
        bankMatches(up, 2048, 512) and bankMatches(down, 512, 2048);
}

pub fn project(s: mlx.mlx_stream, x: A, bank: Bank, pair: ?Pair, tiles: Tiles, rows: c_int) !A {
    if (kernel == null) {
        const ins = mlx.mlx_vector_string_new_data(&inputs, inputs.len);
        defer _ = mlx.mlx_vector_string_free(ins);
        const outs = mlx.mlx_vector_string_new_data(&.{"y"}, 1);
        defer _ = mlx.mlx_vector_string_free(outs);
        const k = mlx.mlx_fast_metal_kernel_new("msv_gqmm_simd", ins, outs, source, "", true, false);
        if (k.ctx == null) return error.MetalKernelCompileFailed;
        kernel = k;
        @import("../../util/log.zig").info("[moe] SIMD tiled prefill engaged (assignments={d})\n", .{rows});
    }
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    const ws = mlx.getShape(bank.w);
    const n = ws[1];
    const threads: c_int = if (pair != null) 64 else 32;
    const shape = [_]c_int{ rows, 1, n };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, if (pair != null) &.{ rows, n } else &shape, if (pair != null) 2 else 3, .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, threads, @divExact(n, 32), tiles.max_tiles));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, threads, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "K", ws[2] * 8));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "N", n));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_bool(cfg, "GU", pair != null));

    // Down specializes away the second bank, sigmoid table and row map.
    const p = pair orelse Pair{ .up = bank, .sig = bank.b, .rmap = tiles.tiles };
    const args = [_]A{ x, bank.w, bank.s, bank.b, p.up.w, p.up.s, p.up.b, tiles.tiles, tiles.count, p.sig, p.rmap };
    const in = mlx.mlx_vector_array_new_data(&args, args.len);
    defer _ = mlx.mlx_vector_array_free(in);
    var out = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out, kernel.?, in, cfg, s));
    var y = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_vector_array_get(&y, out, 0));
    return y;
}
