//! One-token, unmasked reads of eight independent Qwen4 KV caches.
const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const device = @import("../../../mlx/device.zig");
const DenseKVView = @import("../../../sdk/blocks/attention/kv_view.zig").DenseKVView;

const source = @import("../../../mlx/kernels.zig").source;
const env = @import("../../../env.zig");
const log = @import("../../../sdk/util/log.zig");

pub const part_source = source("plugins/qwen4_exp/kernels/dense_slots_part.metal");
pub const merge_source = source("plugins/qwen4_exp/kernels/dense_slots_merge.metal");
pub const inputs = [_][*:0]const u8{ "q", "meta", "k0", "v0", "k1", "v1", "k2", "v2", "k3", "v3", "k4", "v4", "k5", "v5", "k6", "v6", "k7", "v7" };
const Shape = struct { total: c_int = 0, widest: c_int = 0, wide_values: bool = false };
const Cfg = mlx.mlx_fast_metal_kernel_config;
var part_kernel: ?mlx.mlx_fast_metal_kernel = null;
var merge_kernel: ?mlx.mlx_fast_metal_kernel = null;

fn kernel(name: [*:0]const u8, ins: []const [*:0]const u8, outs: []const [*:0]const u8, body: [*:0]const u8) !mlx.mlx_fast_metal_kernel {
    const in = mlx.mlx_vector_string_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_string_free(in);
    const out = mlx.mlx_vector_string_new_data(outs.ptr, outs.len);
    defer _ = mlx.mlx_vector_string_free(out);
    const k = mlx.mlx_fast_metal_kernel_new(name, in, out, body, "", false, false);
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    return k;
}

fn makeConfigs(key: Shape) ![2]Cfg {
    const dtype: mlx.mlx_dtype = if (key.wide_values) .float32 else .bfloat16;
    const part = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(part);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(part, &.{ key.total * 16, 256 }, 2, dtype));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(part, &.{ key.total * 16, 2 }, 2, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(part, key.widest * 128, 2, 8));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(part, 128, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(part, "U", dtype));
    const merge = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(merge);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(merge, &.{ 8, 16, 1, 256 }, 4, .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(merge, 32, 32, 128));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(merge, 32, 8, 1));
    return .{ part, merge };
}

fn apply(s: mlx.mlx_stream, k: mlx.mlx_fast_metal_kernel, cfg: Cfg, args: []const mlx.mlx_array, out: []mlx.mlx_array) !void {
    const in = mlx.mlx_vector_array_new_data(args.ptr, args.len);
    defer _ = mlx.mlx_vector_array_free(in);
    var arrays = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(arrays);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&arrays, k, in, cfg, s));
    if (mlx.mlx_vector_array_size(arrays) != out.len) return error.MetalKernelBadOutputCount;
    for (out, 0..) |*a, i| try mlx.check(mlx.mlx_vector_array_get(a, arrays, i));
}

pub fn eligible(gpu: device.Device) bool {
    return gpu.isG16s() and env.get(.MLX_SDPA_BLOCKS) == null;
}

// A solo warm request never builds the eight-cache variants. Compile both partial dtypes on the width sweep.
pub fn warm(t: *const @import("../trunk.zig").Trunk) !bool {
    if (!eligible(device.device()) or !mlx.metalKernelsAvailable() or !mlx.streamIsGpu(t.s)) return false;
    if (t.config.head_dim != 256 or t.config.num_attention_heads != 16 or t.config.num_key_value_heads != 2) return false;
    var g = @import("../../../mlx/ops.zig").Graph.init(t.allocator, t.s);
    defer g.deinit();
    const q = try g.contiguous(try g.zeros(&.{ 8, 16, 1, 256 }, .bfloat16));
    for ([_]c_int{ 512, 1024 }) |n| {
        const kv = try g.contiguous(try g.zeros(&.{ 1, 2, n, 256 }, .bfloat16));
        const views: [8]DenseKVView = @splat(.{ .k = kv, .v = kv, .kv_cap = n, .owned = false });
        const out = (try run(t.s, q, &views, 0.0625)) orelse return false;
        defer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_array_eval(out));
    }
    return true;
}

pub fn attend(s: mlx.mlx_stream, q: mlx.mlx_array, views: []const DenseKVView, scale: f32) !?mlx.mlx_array {
    const out = (try run(s, q, views, scale)) orelse return null;
    const Once = struct {
        var logged = false;
    };
    if (!Once.logged) {
        Once.logged = true;
        log.info("[qwen4] dense slot attention engaged (slots=8 head_dim=256)\n", .{});
    }
    return out;
}

pub fn viewLength(v: DenseKVView) ?c_int {
    if (v.scheme != .off or v.has_split_prefix or v.k.ctx == null or v.v.ctx == null) return null;
    if (mlx.mlx_array_dtype(v.k) != .bfloat16 or mlx.mlx_array_dtype(v.v) != .bfloat16) return null;
    const sh = mlx.getShape(v.k);
    if (sh.len != 4 or sh[0] != 1 or sh[1] != 2 or sh[3] != 256 or !std.mem.eql(c_int, mlx.getShape(v.v), sh)) return null;
    return sh[2];
}

fn run(s: mlx.mlx_stream, q: mlx.mlx_array, views: []const DenseKVView, scale: f32) !?mlx.mlx_array {
    if (views.len != 8 or !eligible(device.device()) or !mlx.metalKernelsAvailable() or !mlx.streamIsGpu(s)) return null;
    if (mlx.mlx_array_dtype(q) != .bfloat16 or !std.mem.eql(c_int, mlx.getShape(q), &.{ 8, 16, 1, 256 })) return null;
    var args: [inputs.len]mlx.mlx_array = undefined;
    args[0] = q;
    var meta: [1 + 4 * 8]i32 = undefined;
    meta[0] = @bitCast(scale);
    var key = Shape{};
    for (views, 0..) |v, i| {
        const n = viewLength(v) orelse return null;
        if (n < 512 or n > 2048 or v.kv_cap < n or v.kv_cap > std.math.maxInt(i32) / 256) return null;
        // Match MLX sdpa_vector and both g16s two-pass widths per slot, even in a mixed batch.
        const splits: c_int = if (n < 1024) 32 else if (n == 1024) 64 else 128;
        // Lazy slices can report contiguous strides. The cache owns the parent head stride.
        meta[1 + i * 4 ..][0..4].* = .{ n, v.kv_cap * 256, key.total, splits };
        key.total += splits;
        key.widest = @max(key.widest, splits);
        key.wide_values = key.wide_values or splits == 32;
        args[2 + i * 2] = v.k;
        args[3 + i * 2] = v.v;
    }
    if (part_kernel == null) part_kernel = try kernel("msv_qwen4_slots_part", &inputs, &.{ "vals_out", "weight" }, part_source);
    if (merge_kernel == null) merge_kernel = try kernel("msv_qwen4_slots_merge", &.{ "part", "weight", "meta" }, &.{"out"}, merge_source);
    const cfg = try makeConfigs(key);
    defer for (cfg) |c| {
        _ = mlx.mlx_fast_metal_kernel_config_free(c);
    };
    args[1] = mlx.mlx_array_new_data(&meta, &.{meta.len}, 1, .int32);
    defer _ = mlx.mlx_array_free(args[1]);
    var parts: [2]mlx.mlx_array = @splat(.{});
    defer for (parts) |a| {
        _ = mlx.mlx_array_free(a);
    };
    try apply(s, part_kernel.?, cfg[0], &args, &parts);
    var out: [1]mlx.mlx_array = .{.{}};
    errdefer _ = mlx.mlx_array_free(out[0]);
    try apply(s, merge_kernel.?, cfg[1], &.{ parts[0], parts[1], args[1] }, &out);
    return out[0];
}

test "qwen4 dense slots match solo SDPA across its split threshold and decline unknown strides" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    if (!eligible(device.device())) return error.SkipZigTest;
    const parity = @import("../../../sdk/testing/parity.zig");
    const bytes = @import("../../../sdk/testing/kernel_contract/metal.zig").bytes;
    const Trunk = @import("../trunk.zig").Trunk;
    var trunk: Trunk = undefined;
    trunk.s = mlx.gpuStream();
    var prng = std.Random.DefaultPrng.init(1512);
    const rnd = prng.random();
    const qt = try parity.testRandUniformBf16(rnd, &.{ 16, 8, 1, 256 }, -1.5, 1.5, trunk.s);
    defer _ = mlx.mlx_array_free(qt);
    var q = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q);
    try mlx.check(mlx.mlx_transpose_axes(&q, qt, &.{ 1, 0, 2, 3 }, 4, trunk.s));
    const fused: [8]bool = @splat(false);
    for ([_][8]c_int{
        .{ 531, 512, 538, 1023, 579, 576, 513, 600 },
        .{ 1024, 521, 1025, 1023, 1090, 512, 2048, 1024 },
        .{ 1123, 1024, 1027, 2048, 1040, 1028, 1300, 1026 },
    }) |lengths| {
        var views: [8]DenseKVView = @splat(.{ .k = .{}, .v = .{}, .owned = true });
        defer for (&views) |*view| view.deinit();
        for (&views, lengths, 0..) |*view, n, i| {
            const cap = n + @as(c_int, @intCast(i * 7));
            for ([_]*mlx.mlx_array{ &view.k, &view.v }) |out| {
                const parent = try parity.testRandUniformBf16(rnd, &.{ 1, 2, cap, 256 }, -1.5, 1.5, trunk.s);
                defer _ = mlx.mlx_array_free(parent);
                try mlx.check(mlx.mlx_slice(out, parent, &.{ 0, 0, 0, 0 }, 4, &.{ 1, 2, n, 256 }, 4, &.{ 1, 1, 1, 1 }, 4, trunk.s));
            }
            view.kv_cap = cap;
        }
        const got = (try attend(trunk.s, q, &views, 0.0625)) orelse return error.DenseSlotsDeclined;
        defer _ = mlx.mlx_array_free(got);
        try std.testing.expectEqualSlices(c_int, mlx.getShape(q), mlx.getShape(got));
        try std.testing.expect(try attend(trunk.s, q, views[0..7], 0.0625) == null);
        views[3].has_split_prefix = true;
        try std.testing.expect(try attend(trunk.s, q, &views, 0.0625) == null);
        views[3].has_split_prefix = false;
        views[5].scheme = .sym_i8;
        try std.testing.expect(try attend(trunk.s, q, &views, 0.0625) == null);
        views[5].scheme = .off;
        views[2].kv_cap = 0;
        try std.testing.expect(try attend(trunk.s, q, &views, 0.0625) == null);
        const ref = try trunk.perSlotBatchedAttn(q, &views, &fused, 1, 0.0625);
        defer _ = mlx.mlx_array_free(ref);
        try std.testing.expectEqualSlices(u8, try bytes(ref), try bytes(got));
    }
}

test "qwen4 dense slot warmup selects the eight-cache geometry only" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    if (!eligible(device.device())) return error.SkipZigTest;
    var t: @import("../trunk.zig").Trunk = undefined;
    t.allocator = std.testing.allocator;
    t.s = mlx.gpuStream();
    t.config = .{ .head_dim = 256, .num_attention_heads = 16, .num_key_value_heads = 2 };
    try std.testing.expect(try warm(&t));
    try std.testing.expect(part_kernel != null and merge_kernel != null);
    t.config.num_attention_heads = 24;
    try std.testing.expect(!try warm(&t));
    t.config.num_attention_heads = 16;
    t.config.num_key_value_heads = 4;
    try std.testing.expect(!try warm(&t));
    t.config.num_key_value_heads = 2;
    t.config.head_dim = 128;
    try std.testing.expect(!try warm(&t));
}
