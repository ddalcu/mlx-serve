//! M4 Max sorted affine4 prefill. Gate/up reads tokens through the row map;
//! down consumes those activations in expert order with the same tiles.
const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const device = @import("../../../mlx/device.zig");
const Bank = @import("moe_affine4.zig").Bank;
const gather = @import("gather_qmm_nax.zig");
const A = mlx.mlx_array;

pub const source = @import("../../../mlx/kernels.zig").source("kernels/moe/gather_qmm_simd.metal");
pub const inputs = [_][*:0]const u8{ "x", "w", "scales", "biases", "up_w", "up_scales", "up_biases", "tiles", "tile_count", "sig", "rmap" };
pub const bm = 32;
pub const routes = 8;
const max_tokens = 8192;
pub const Pair = struct { up: Bank, sig: A, rmap: A };
var kernel: ?mlx.mlx_fast_metal_kernel = null;

fn matches(x: A, dt: mlx.mlx_dtype, shape: []const c_int) bool {
    return x.ctx != null and mlx.mlx_array_dtype(x) == dt and std.mem.eql(c_int, mlx.getShape(x), shape);
}

pub fn supportsQuant(qp: @import("../../quant/params.zig").QuantParams) bool {
    return qp.mode == .affine and qp.bits == 4 and qp.group_size == 64;
}

pub fn projectionFits(rows: usize, k: usize, n: usize) bool {
    if (rows == 0 or rows > max_tokens * routes or k == 0 or k % 64 != 0 or n == 0 or n % 32 != 0) return false;
    // The kernel indexes both the 256 expert matrices and the routed rows in uint.
    const limit = std.math.maxInt(u32);
    return k <= limit / 256 / n and @max(k, n) <= limit / rows;
}

fn bankMatches(b: Bank, k: c_int, n: c_int) bool {
    const g = [_]c_int{ 256, n, @divExact(k, 64) };
    return matches(b.w, .uint32, &.{ 256, n, @divExact(k, 8) }) and matches(b.s, .bfloat16, &g) and matches(b.b, .bfloat16, &g);
}

pub fn banksMatch(gate: Bank, up: Bank, down: Bank) bool {
    return bankMatches(gate, 2048, 512) and
        bankMatches(up, 2048, 512) and bankMatches(down, 512, 2048);
}

pub fn supportsWeights(mw: *const @import("weights.zig").MoeMlpWeights) bool {
    if (mw.bank_views == null or mw.gate_expert_scale.ctx != null or mw.up_expert_scale.ctx != null) return false;
    return banksMatch(
        .{ .w = mw.switch_gate_w, .s = mw.switch_gate_s, .b = mw.switch_gate_b },
        .{ .w = mw.switch_up_w, .s = mw.switch_up_s, .b = mw.switch_up_b },
        .{ .w = mw.switch_down_w, .s = mw.switch_down_s, .b = mw.switch_down_b },
    );
}

pub fn supportsInputs(s: mlx.mlx_stream, tokens: c_int, x: A, ids: A, rmap: A) bool {
    if (tokens < 128 or tokens > max_tokens or !mlx.metalKernelsAvailable() or !mlx.streamIsGpu(s)) return false;
    if (!device.device().isG16s() or @import("../linear/prefill_dq_gemm.zig").f16PrefillEnabled()) return false;
    return matches(x, .bfloat16, &.{ tokens, 2048 }) and matches(ids, .uint32, &.{tokens * routes}) and
        matches(rmap, .uint32, &.{tokens * routes});
}

pub fn project(s: mlx.mlx_stream, x: A, bank: Bank, pair: ?Pair, tiles: gather.Tiles, rows: c_int) !A {
    if (!mlx.metalKernelsAvailable() or !mlx.streamIsGpu(s) or !device.device().isG16s()) return error.UnsupportedDevice;
    const ws = mlx.getShape(bank.w);
    if (rows <= 0 or ws.len != 3 or ws[2] <= 0 or ws[1] <= 0 or
        !projectionFits(@intCast(rows), @as(usize, @intCast(ws[2])) * 8, @intCast(ws[1]))) return error.UnsupportedShape;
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
    return gather.applyOne(kernel.?, &args, cfg, s);
}
