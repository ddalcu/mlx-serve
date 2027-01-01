//! Bind every tensor before serving. The conformance pack uses the same shape walk.
const std = @import("std");
const ops = @import("../../mlx/ops.zig");
const mlx = @import("../../mlx/ffi.zig");
const sdk = @import("../../sdk/root.zig");
const resident = @import("../../sdk/weights/resident.zig");
const quant = @import("../../sdk/quant/params.zig");
const Linear = @import("../../sdk/blocks/dit/linear.zig").Linear;
const embedding = @import("../../sdk/blocks/embedding.zig");
const A = ops.Array;
const G = ops.Graph;

pub const Projection = struct {
    linear: Linear,

    pub fn apply(self: Projection, g: *G, x: A) !A {
        const l = self.linear;
        // nn.Linear uses a fused addmm for biased dense projections.
        if (l.scales == null) if (l.bias) |bias| return g.call(mlx.mlx_addmm, .{ bias, x, try g.transpose(l.w, &.{ 1, 0 }), 1.0, 1.0 });
        return l.forward(g, x);
    }

    pub fn lookup(self: Projection, g: *G, ids: A) !A {
        const l = self.linear;
        const sc = l.scales orelse return g.take(l.w, ids, 0);
        return g.adopt(try embedding.gatherQuantizedRows(g.s, l.w, sc, l.biases, ids, l.group_size, l.bits, .affine, .{}, .{}));
    }
};

pub const Binder = struct {
    a: std.mem.Allocator,
    weights: ?*const resident.Weights = null,
    fixture: ?*sdk.tensors.Tensors = null,
    bits: u32 = 0,

    pub fn key(self: Binder, comptime fmt: []const u8, args: anytype) ![]const u8 {
        return std.fmt.allocPrint(self.a, fmt, args);
    }

    pub fn tensor(self: Binder, p: []const u8, tail: []const u8, shape: []const c_int, dt: ops.Dtype) !A {
        const name = try self.key("{s}.{s}", .{ p, tail });
        if (self.fixture) |t| {
            var dims: [4]u64 = undefined;
            for (shape, 0..) |n, i| dims[i] = @intCast(n);
            const ty: sdk.tensors.Dtype = if (dt == .float32) .F32 else .BF16;
            if (std.mem.endsWith(u8, name, "alpha") or std.mem.endsWith(u8, name, "short_factor") or std.mem.endsWith(u8, name, "norm.weight"))
                try t.fill("{s}", .{name}, dims[0..shape.len], ty, 1)
            else
                try t.rand("{s}", .{name}, dims[0..shape.len], ty, 0.06);
            return .{};
        }
        const x = self.weights.?.get(name) orelse return error.MissingWeight;
        if (!std.mem.eql(c_int, ops.shape(x), shape)) return error.InvalidTensorShape;
        if (ops.dtype(x) != dt) return error.UnservedTensorDtype;
        return x;
    }

    pub fn proj(self: Binder, p: []const u8, out: c_int, in: c_int, bias: bool) !Projection {
        const b = if (bias) try self.tensor(p, "bias", &.{out}, .bfloat16) else null;
        if (self.fixture) |t| {
            if (self.bits > 0 and @mod(in, 32) == 0) {
                const groups: u64 = @intCast(@divExact(in, 32));
                const rows: u64 = @intCast(out);
                try t.words("{s}.weight", .{p}, &.{ rows, groups * self.bits });
                try t.fill("{s}.scales", .{p}, &.{ rows, groups }, .BF16, 0.001);
                try t.fill("{s}.biases", .{p}, &.{ rows, groups }, .BF16, -0.02);
                return .{ .linear = .{ .w = .{} } };
            }
        }
        if (self.weights) |weights| {
            const w = weights.get(try self.key("{s}.weight", .{p})) orelse return error.MissingWeight;
            const sc = weights.get(try self.key("{s}.scales", .{p}));
            const bs = weights.get(try self.key("{s}.biases", .{p}));
            if (sc != null or bs != null or ops.dtype(w) == .uint32) {
                const s = sc orelse return error.UnservedQuantMode;
                const z = bs orelse return error.UnservedQuantMode;
                const sh = ops.shape(w);
                if (sh.len != 2 or sh[0] != out or sh[1] <= 0 or sh[1] > in or ops.dtype(w) != .uint32 or
                    ops.shape(s).len != 2 or ops.shape(s)[0] != out or ops.dtype(s) != .bfloat16 or
                    ops.dtype(z) != .bfloat16 or !std.mem.eql(c_int, ops.shape(s), ops.shape(z))) return error.UnservedQuantMode;
                const qp = quant.affineParamsFromGeometry(w, s, @intCast(in)) orelse return error.UnservedQuantMode;
                return .{ .linear = .{ .w = w, .scales = s, .biases = z, .bias = b, .bits = qp.bits, .group_size = qp.group_size } };
            }
        }
        return .{ .linear = .{ .w = try self.tensor(p, "weight", &.{ out, in }, .bfloat16), .bias = b } };
    }
};
