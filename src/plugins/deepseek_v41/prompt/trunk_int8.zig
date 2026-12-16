//! Group-64 activation quantization changes logits. Only the wide projection calls
//! on a resident M5 Ultra load use this pair, and exact mode never builds it.
const std = @import("std");
const d = @import("../deepseek_v41.zig");
const mlx = @import("../../../mlx/ffi.zig");
const source = @import("../../../mlx/kernels.zig").source;
const A = mlx.mlx_array;
const Kernel = mlx.mlx_fast_metal_kernel;
const Config = mlx.mlx_fast_metal_kernel_config;

pub const q_name = "dsv41_trunk_int8_quant";
pub const mm_name = "dsv41_trunk_int8";
pub const mm_in = [_][*:0]const u8{ "xq", "xs", "w", "scales", "biases", "M_size" };
pub const q_source = source("plugins/deepseek_v41/kernels/trunk_int8_quant.metal");
pub const mm_source = source("plugins/deepseek_v41/kernels/trunk_int8.metal");
pub const header = source("plugins/deepseek_v41/kernels/trunk_int8_header.metal");

pub const Kernels = struct {
    q: Kernel,
    mm: Kernel,

    pub fn init() !Kernels {
        const q = try d.buildKernel(q_name, &.{"x"}, &.{ "xq", "xs" }, q_source, "");
        errdefer _ = mlx.mlx_fast_metal_kernel_free(q);
        return .{ .q = q, .mm = try d.buildKernel(mm_name, &mm_in, &.{"y"}, mm_source, header) };
    }

    pub fn deinit(self: Kernels) void {
        _ = mlx.mlx_fast_metal_kernel_free(self.q);
        _ = mlx.mlx_fast_metal_kernel_free(self.mm);
    }
};

pub fn padded(rows: usize) usize {
    return (rows + 63) / 64 * 64;
}

pub fn quantThreads(k: usize) usize {
    return (k + 255) / 256 * 32;
}

fn eligible(rows: usize, k: usize, n: usize, bits: u32, gs: u32) bool {
    if (rows < 512 or bits < 4 or bits > 6 or gs != 64) return false;
    // At full width, quantizing both routed and dense activations exceeds the T6 quality budget.
    if (bits == 6 and rows >= 8192) return false;
    if ((k == 1280 and n == 32768) or (k == 8192 and n == 5120)) return true;
    return bits <= 5 and ((k == 5120 and n == 4608) or (k == 2304 and n == 5120));
}

pub fn apply(sc: *d.Scope, m: *const d.Dsv41Model, l: *const d.Lin, x: A) !A {
    const xs = mlx.getShape(x);
    if (xs.len != 2 or l.ext != null or l.qp.mode != .affine or l.s.ctx == null or l.b.ctx == null)
        return l.apply(sc, x);
    const ws = mlx.getShape(l.w);
    const rows, const k = xs[0..2].*;
    if (ws.len != 2 or !eligible(@intCast(rows), @intCast(k), @intCast(ws[0]), l.qp.bits, l.qp.group_size))
        return l.apply(sc, x);
    const kernels = m.trunk_int8 orelse return l.apply(sc, x);
    if (m.trace != null or m.stream_tap != null or m.ablation != null or m.qat_off or !m.attn_f16 or m.exact.on or
        !mlx.streamIsGpu(sc.s) or mlx.mlx_array_dtype(x) != .bfloat16 or mlx.mlx_array_dtype(l.w) != .uint32 or
        mlx.mlx_array_dtype(l.s) != .bfloat16 or mlx.mlx_array_dtype(l.b) != .bfloat16) return l.apply(sc, x);
    const n = ws[0];
    const bits: c_int = @intCast(l.qp.bits);
    const groups = [_]c_int{ n, @divExact(k, 64) };
    if (ws[1] != @divExact(k * bits, 32) or !std.mem.eql(c_int, &groups, mlx.getShape(l.s)) or
        !std.mem.eql(c_int, &groups, mlx.getShape(l.b))) return l.apply(sc, x);

    const rpad: c_int = @intCast(padded(@intCast(rows)));
    const tx: c_int = @intCast(quantThreads(@intCast(k)));
    const q = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(q);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(q, &.{ rpad, k }, 2, .int8));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(q, &.{ rpad, @divExact(k, 32) }, 2, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(q, tx, rpad, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(q, @min(tx, 256), 1, 1));
    var packed_x: [2]A = undefined;
    try invoke(sc, kernels.q, q, &.{x}, &packed_x);

    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &.{ rows, n }, 2, .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, n * 2, @divExact(rpad, 64), 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 128, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BITS", bits));
    var result: [1]A = undefined;
    try invoke(sc, kernels.mm, cfg, &.{ packed_x[0], packed_x[1], l.w, l.s, l.b, try sc.i(rows) }, &result);
    return result[0];
}

fn invoke(sc: *d.Scope, kernel: Kernel, cfg: Config, args: []const A, out: []A) !void {
    const iv = mlx.mlx_vector_array_new_data(args.ptr, args.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kernel, iv, cfg, sc.s));
    for (out, 0..) |*v, i| {
        var z = mlx.mlx_array_new();
        v.* = try sc.res(mlx.mlx_vector_array_get(&z, ov, i), &z);
    }
}

test "dsv41 trunk INT8 only covers measured wide attention and shared projections" {
    for (4..7) |bits| {
        try std.testing.expect(eligible(512, 1280, 32768, @intCast(bits), 64));
        try std.testing.expect(eligible(4096, 8192, 5120, @intCast(bits), 64));
        try std.testing.expectEqual(bits <= 5, eligible(8192, 8192, 5120, @intCast(bits), 64));
        try std.testing.expectEqual(bits <= 5, eligible(512, 5120, 4608, @intCast(bits), 64));
        try std.testing.expectEqual(bits <= 5, eligible(8192, 2304, 5120, @intCast(bits), 64));
    }
    try std.testing.expect(!eligible(8192, 1280, 32768, 6, 64));
    try std.testing.expect(!eligible(16384, 8192, 5120, 6, 64));
    try std.testing.expect(!eligible(511, 1280, 32768, 6, 64));
    try std.testing.expect(!eligible(8192, 8192, 5120, 6, 128));
    try std.testing.expect(!eligible(8192, 1280, 32768, 8, 32));
    try std.testing.expect(!eligible(8192, 5120, 4096, 5, 64));
}
