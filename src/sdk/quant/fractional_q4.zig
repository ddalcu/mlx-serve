//! Meta's packed INT4 (`quant_method: fractional_q4`, `format: packed`; Muse-Glimmer-1.5-30B-INT4), repacked at load
//! into MLX affine triples without requantizing: the stored codes are MLX's words (low nibble = even column).
//! The pack's `packed_quant_config.json` states the layout:
//!   language model, per 256 weights: w = (q + offset) * scale, so MLX's bias is offset * scale
//!   vision `int4_affine`, per 32: w = q * scale + min
//!   vision `int8_symmetric`, per 32: w = v * scale, MLX's 8-bit affine over v + 128 with bias -128 * scale
//! MLX's kernels stop at group size 128, so a wider scale and bias repeat along the row.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const Weights = @import("../weights/resident.zig").Weights;

pub const method = @import("../config/quantization_config.zig").packed_q4_method;
/// The widest group MLX's affine kernels take.
pub const group_size = 128;

/// Rewrites every packed module of `weights` as `.weight` (u32), `.scales` and `.biases` (bf16, the compute dtype:
/// MLX would widen every activation to theirs).
pub fn adapt(weights: *Weights) !void {
    const a = weights.allocator;
    const s = mlx.weightLoadStream();
    defer _ = mlx.mlx_stream_free(s);
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const aa = arena.allocator();

    const suffix = ".weight_scale";
    var bases: std.ArrayList([]const u8) = .empty;
    var it = weights.map.keyIterator();
    while (it.next()) |k| if (std.mem.endsWith(u8, k.*, suffix)) try bases.append(aa, try aa.dupe(u8, k.*[0 .. k.len - suffix.len]));

    for (bases.items) |base| {
        var t: Tmp = .{ .s = s };
        defer t.deinit();
        const stored_scale = t.keep(take(weights, aa, base, "weight_scale") orelse return error.MissingWeight);
        const packed_codes = take(weights, aa, base, "weight_packed");
        const int8 = if (packed_codes == null) take(weights, aa, base, "weight") else null;
        var codes = t.keep(packed_codes orelse int8 orelse return error.MissingWeight);
        const offset = take(weights, aa, base, "weight_offset");
        const min = take(weights, aa, base, "weight_min");
        for ([_]?mlx.mlx_array{ offset, min }) |x| if (x) |h| {
            _ = t.keep(h);
        };

        var scale = try t.op(mlx.mlx_astype, .{ stored_scale, mlx.mlx_dtype.float32 });
        var bias: mlx.mlx_array = undefined;
        if (offset) |z| {
            bias = try t.op(mlx.mlx_multiply, .{ try t.op(mlx.mlx_astype, .{ z, mlx.mlx_dtype.float32 }), scale });
        } else if (min) |m| {
            bias = try t.op(mlx.mlx_astype, .{ m, mlx.mlx_dtype.float32 });
        } else {
            if (int8 == null or mlx.mlx_array_dtype(codes) != .int8) return error.UnsupportedQuantMode;
            const high = t.keep(mlx.mlx_array_new_data(&[_]u8{0x80}, &[_]c_int{}, 0, .uint8));
            codes = try t.op(mlx.mlx_bitwise_xor, .{ try t.op(mlx.mlx_view, .{ codes, mlx.mlx_dtype.uint8 }), high });
            bias = try t.op(mlx.mlx_multiply, .{ scale, t.keep(mlx.mlx_array_new_float(-128)) });
        }

        const cols = mlx.getShape(codes)[1] * @as(c_int, if (int8 == null) 2 else 1);
        const group = @divExact(cols, mlx.getShape(scale)[1]);
        if (group > group_size) {
            const n = @divExact(group, group_size);
            scale = try t.op(mlx.mlx_repeat_axis, .{ scale, n, @as(c_int, 1) });
            bias = try t.op(mlx.mlx_repeat_axis, .{ bias, n, @as(c_int, 1) });
        }

        try put(weights, base, "weight", try t.op(mlx.mlx_view, .{ codes, mlx.mlx_dtype.uint32 }));
        try put(weights, base, "scales", try t.op(mlx.mlx_astype, .{ scale, mlx.mlx_dtype.bfloat16 }));
        try put(weights, base, "biases", try t.op(mlx.mlx_astype, .{ bias, mlx.mlx_dtype.bfloat16 }));
    }
}

/// The handles one module's repack makes, freed together (the map takes its own).
const Tmp = struct {
    s: mlx.mlx_stream,
    held: [16]mlx.mlx_array = undefined,
    n: usize = 0,

    fn keep(t: *Tmp, a: mlx.mlx_array) mlx.mlx_array {
        t.held[t.n] = a;
        t.n += 1;
        return a;
    }

    fn op(t: *Tmp, f: anytype, args: anytype) !mlx.mlx_array {
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(@call(.auto, f, .{&out} ++ args ++ .{t.s}));
        return t.keep(out);
    }

    fn deinit(t: *Tmp) void {
        for (t.held[0..t.n]) |a| _ = mlx.mlx_array_free(a);
    }
};

/// Removes `<base>.<leaf>` from the map, handing over its handle.
fn take(weights: *Weights, a: std.mem.Allocator, base: []const u8, leaf: []const u8) ?mlx.mlx_array {
    const name = std.fmt.allocPrint(a, "{s}.{s}", .{ base, leaf }) catch return null;
    const kv = weights.map.fetchRemove(name) orelse return null;
    weights.allocator.free(kv.key);
    return kv.value;
}

fn put(weights: *Weights, base: []const u8, leaf: []const u8, v: mlx.mlx_array) !void {
    const name = try std.fmt.allocPrint(weights.allocator, "{s}.{s}", .{ base, leaf });
    errdefer weights.allocator.free(name);
    var h = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(h);
    try mlx.check(mlx.mlx_array_set(&h, v));
    try weights.map.put(name, h);
}

// ── tests ──

const testing = std.testing;

fn add(weights: *Weights, name: []const u8, data: *const anyopaque, shape: []const c_int, dtype: mlx.mlx_dtype) !void {
    const k = try weights.allocator.dupe(u8, name);
    errdefer weights.allocator.free(k);
    try weights.map.put(k, mlx.mlx_array_new_data(data, shape.ptr, @intCast(shape.len), dtype));
}

/// `base`'s MLX triple dequantized to f32, into `out`.
fn dequantized(weights: *const Weights, base: []const u8, bits: c_int, group: c_int, out: []f32) !void {
    var nb: [64]u8 = undefined;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var parts: [3]mlx.mlx_array = undefined;
    for ([_][]const u8{ "weight", "scales", "biases" }, &parts) |leaf, *p|
        p.* = weights.get(try std.fmt.bufPrint(&nb, "{s}.{s}", .{ base, leaf })) orelse return error.TestExpectedTriple;
    try testing.expectEqual(mlx.mlx_dtype.uint32, mlx.mlx_array_dtype(parts[0]));
    try testing.expectEqual(mlx.mlx_dtype.bfloat16, mlx.mlx_array_dtype(parts[1]));
    try testing.expectEqual(mlx.mlx_dtype.bfloat16, mlx.mlx_array_dtype(parts[2]));
    // Scales and biases widen first: MLX dequantizes in their dtype, and the kernels accumulate in f32.
    for (parts[1..]) |*p| {
        var wide = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_astype(&wide, p.*, .float32, s));
        p.* = wide;
    }
    defer for (parts[1..]) |p| {
        _ = mlx.mlx_array_free(p);
    };
    var dq = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(dq);
    try mlx.check(mlx.mlx_dequantize(&dq, parts[0], parts[1], parts[2], mlx.mlx_optional_int.some(group), mlx.mlx_optional_int.some(bits), "affine", .{ .ctx = null }, .{ .value = .float32, .has_value = true }, s));
    try mlx.check(mlx.mlx_array_eval(dq));
    try testing.expectEqual(out.len, mlx.mlx_array_size(dq));
    @memcpy(out, mlx.mlx_array_data_float32(dq).?[0..out.len]);
}

test "packed INT4 repack: every module dequantizes to the pack's formula" {
    var w = Weights.init(testing.allocator);
    defer w.deinit();
    var rng = std.Random.DefaultPrng.init(7);
    const r = rng.random();

    // Language model: two rows of 512, a scale and a fractional offset per 256.
    var codes: [2 * 256]u8 = undefined;
    r.bytes(&codes);
    const scale = [_]f16{ 0.001953, 0.0123, 0.5, 0.000244 };
    const offset = [_]f16{ -7.46875, -8.03125, -6.5, -8.40625 };
    try add(&w, "l.weight_packed", &codes, &.{ 2, 256 }, .uint8);
    try add(&w, "l.weight_scale", &scale, &.{ 2, 2 }, .float16);
    try add(&w, "l.weight_offset", &offset, &.{ 2, 2 }, .float16);
    // Vision: one row of 64 per scheme, per 32.
    const vscale = [_]f16{ 0.0071, 0.093 };
    const vmin = [_]f16{ -0.0522, -0.71 };
    try add(&w, "a.weight_packed", codes[0..32], &.{ 1, 32 }, .uint8);
    try add(&w, "a.weight_scale", &vscale, &.{ 1, 2 }, .float16);
    try add(&w, "a.weight_min", &vmin, &.{ 1, 2 }, .float16);
    var sym: [64]i8 = undefined;
    for (&sym, 0..) |*v, i| v.* = @intCast(@as(i32, @intCast(i * 4)) - 127);
    try add(&w, "s.weight", &sym, &.{ 1, 64 }, .int8);
    try add(&w, "s.weight_scale", &vscale, &.{ 1, 2 }, .float16);
    const dense = [_]f16{ 1, 2 };
    try add(&w, "n.weight", &dense, &.{2}, .float16);

    try adapt(&w);
    // Three triples and the untouched dense tensor; no packed leaf stays.
    try testing.expectEqual(@as(u32, 10), w.map.count());
    try testing.expectEqual(mlx.mlx_dtype.float16, mlx.mlx_array_dtype(w.get("n.weight").?));

    // Scales and biases are stored as bf16, so each term is off by at most half a bf16 ulp (2^-8 of its size).
    const u: f32 = 1.0 / 256.0;
    var got: [1024]f32 = undefined;
    try dequantized(&w, "l", 4, group_size, &got);
    for (got, 0..) |g, i| {
        const byte = codes[i / 2];
        const q: f32 = @floatFromInt(if (i % 2 == 0) byte & 0x0F else byte >> 4);
        const grp = i / 256;
        const want = (q + @as(f32, offset[grp])) * @as(f32, scale[grp]);
        try testing.expectApproxEqAbs(want, g, (q - @as(f32, offset[grp])) * @as(f32, scale[grp]) * u);
    }
    try dequantized(&w, "a", 4, 32, got[0..64]);
    for (got[0..64], 0..) |g, i| {
        const byte = codes[i / 2];
        const q: f32 = @floatFromInt(if (i % 2 == 0) byte & 0x0F else byte >> 4);
        const grp = i / 32;
        const want = q * @as(f32, vscale[grp]) + @as(f32, vmin[grp]);
        try testing.expectApproxEqAbs(want, g, (q * @as(f32, vscale[grp]) - @as(f32, vmin[grp])) * u);
    }
    try dequantized(&w, "s", 8, 32, got[0..64]);
    for (got[0..64], sym, 0..) |g, v, i| {
        const want = @as(f32, @floatFromInt(v)) * @as(f32, vscale[i / 32]);
        try testing.expectApproxEqAbs(want, g, @abs(want) * u);
    }
}
