//! One description of each tensor for the converted model and the small conformance fixture.
const std = @import("std");
const ops = @import("../../mlx/ops.zig");
const mlx = @import("../../mlx/ffi.zig");
const resident = @import("../../sdk/weights/resident.zig");
const Tensors = @import("../../sdk/testing/tensors.zig").Tensors;
const G = ops.Graph;
const A = ops.Array;
const Text = []const u8;

pub const Pack = struct {
    t: Tensors,

    pub fn add(p: *Pack, name: Text, shape: []const i32) !void {
        var dims: [4]u64 = undefined;
        for (shape, 0..) |d, i| dims[i] = @intCast(d);
        if (std.mem.endsWith(u8, name, "running_var") or std.mem.endsWith(u8, name, "norm.weight"))
            return p.t.fill("{s}", .{name}, dims[0..shape.len], .F32, 1);
        return p.t.rand("{s}", .{name}, dims[0..shape.len], .F32, 0.02);
    }
};

pub const Reader = struct {
    a: std.mem.Allocator,
    map: ?*resident.Weights = null,
    g: ?*G = null,
    pack: ?*Pack = null,
    prefix: Text = "",

    pub fn at(self: Reader, comptime f: Text, args: anytype) !Reader {
        var r = self;
        r.prefix = try std.fmt.allocPrint(r.a, "{s}" ++ f ++ ".", .{self.prefix} ++ args);
        return r;
    }

    pub fn get(r: Reader, suffix: Text, shape: []const i32) !A {
        const key = try std.mem.concat(r.a, u8, &.{ r.prefix, suffix });
        if (r.pack) |p| {
            try p.add(key, shape);
            return .{};
        }
        const w = r.map.?;
        const raw = w.get(key) orelse return error.MissingWeight;
        const g = r.g.?;
        if (ops.dtype(raw) == .uint32 and shape.len == 2 and std.mem.eql(u8, suffix, "weight")) {
            const scales = w.get(try std.mem.concat(r.a, u8, &.{ r.prefix, "scales" })) orelse return error.InvalidEditQuant;
            const biases = w.get(try std.mem.concat(r.a, u8, &.{ r.prefix, "biases" })) orelse return error.InvalidEditQuant;
            if (!std.mem.eql(i32, ops.shape(scales), ops.shape(biases)) or ops.shape(scales).len != 2 or ops.shape(scales)[0] != shape[0] or
                ops.shape(raw).len != 2 or ops.shape(raw)[0] != shape[0] or ops.shape(raw)[1] > shape[1] or
                !isFloat(scales) or ops.dtype(scales) != ops.dtype(biases)) return error.InvalidEditQuant;
            const qp = @import("../../sdk/quant/params.zig").affineParamsFromGeometry(raw, scales, @intCast(shape[1])) orelse return error.InvalidEditQuant;
            const v = try g.call(mlx.mlx_dequantize, .{
                raw,
                scales,
                biases,
                mlx.mlx_optional_int.some(@intCast(qp.group_size)),
                mlx.mlx_optional_int.some(@intCast(qp.bits)),
                "affine",
                A{},
                mlx.mlx_optional_dtype{ .has_value = true },
            });
            try ops.eval(v);
            w.remove(key);
            return v;
        }
        if (!isFloat(raw) or !std.mem.eql(i32, ops.shape(raw), shape)) return error.InvalidEditWeight;
        // Preserve Qwen's storage dtype. The embedding and all activations entering it are float32.
        if (ops.dtype(raw) == .float32 or std.mem.startsWith(u8, key, "llm.model.")) return g.keep(raw);
        const v = try g.astype(raw, .float32);
        try ops.eval(v);
        w.remove(key);
        return v;
    }

    pub fn linear(r: Reader, name: Text, in: i32, out: i32, bias: bool) !Linear {
        const p = try r.at("{s}", .{name});
        return .{ .w = try p.get("weight", &.{ out, in }), .b = if (bias) try p.get("bias", &.{out}) else null };
    }
};

fn isFloat(x: A) bool {
    return switch (ops.dtype(x)) {
        .float32, .float16, .bfloat16 => true,
        else => false,
    };
}

pub const Linear = struct {
    w: A,
    b: ?A = null,
    pub fn apply(l: Linear, g: *G, x: A) !A {
        return g.linear(x, l.w, l.b);
    }
};

pub fn poll(p: *const @import("../../abi/media.zig").Progress, x: A) !void {
    try ops.eval(x);
    if (p.boundary(p.ctx)) return error.Cancelled;
}

test "dots_tts_edit loads affine projection geometry per tensor and rejects incomplete scales" {
    const a = std.testing.allocator;
    var pool = std.heap.ArenaAllocator.init(a);
    defer pool.deinit();
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var g = G.init(a, s);
    defer g.deinit();
    var w = resident.Weights.init(a);
    defer w.deinit();
    const r = Reader{ .a = pool.allocator(), .map = &w, .g = &g };
    try w.put("x.weight", g.escape(try g.fromSlice(u32, &@as([4]u32, @splat(0x22222222)), &.{ 1, 4 })));
    try w.put("x.scales", g.escape(try g.ones(&.{ 1, 1 }, .float32)));
    try std.testing.expectError(error.InvalidEditQuant, r.linear("x", 32, 1, false));
    try w.put("x.biases", g.escape(try g.zeros(&.{ 1, 1 }, .float32)));
    try std.testing.expectError(error.InvalidEditQuant, r.linear("x", 17, 1, false));
    const l = try r.linear("x", 32, 1, false);
    try std.testing.expectEqualSlices(i32, &.{ 1, 32 }, ops.shape(l.w));
    try std.testing.expectEqual(@as(f32, 2), mlx.mlx_array_data_float32(l.w).?[31]);
}
