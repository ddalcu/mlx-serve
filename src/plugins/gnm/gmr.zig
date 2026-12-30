//! Face Talk's GNM v4 camera signature. Only constant buffers are read from
//! the pinned Google FlatBuffer. The entire transformer runs through mlx-c.
const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const Scope = @import("../../mlx/scope.zig").Scope;
const Graph = @import("../../mlx/ops.zig").Graph;
const gelu = @import("../../sdk/blocks/mlp/gelu.zig");
const A = mlx.mlx_array;
const gpa = std.heap.c_allocator;

pub const Crop = struct {
    rgb: [252 * 252 * 3]u8,
    camera: [3]f32,
};

pub const Portrait = extern struct {
    identity: [253]f32,
    translation: [3]f32,
    expression: [383]f32,
    rotation: [4][3]f32,
};

// These vtable slots, operator numbers and tensor shapes require this exact file.
pub const digest = "6ad55f8ce0404940b7ac1da758ec7a663f7b433de20f6d3146c41506ddf7e877";
const Table = struct {
    p: [*]const u8,

    fn read(p: [*]const u8) u32 {
        return std.mem.readInt(u32, p[0..4], .little);
    }

    fn field(t: Table, i: usize) [*]const u8 {
        const offset: i32 = @bitCast(read(t.p));
        const vt = if (offset < 0) t.p + @as(usize, @intCast(-offset)) else t.p - @as(usize, @intCast(offset));
        return t.p + std.mem.readInt(u16, (vt + 4 + 2 * i)[0..2], .little);
    }

    fn vector(t: Table, i: usize) [*]const u8 {
        const f = t.field(i);
        return f + read(f);
    }

    fn at(t: Table, i: usize, j: usize) Table {
        const item = t.vector(i) + 4 + j * 4;
        return .{ .p = item + read(item) };
    }
};

pub const Model = struct {
    weights: [714]A = @splat(.{ .ctx = null }),
    inputs: [2025][2]i32 = @splat(.{ -1, -1 }),
    stream: mlx.mlx_stream,

    pub fn deinit(m: *Model) void {
        for (m.weights) |v| if (v.ctx != null) {
            _ = mlx.mlx_array_free(v);
        };
        _ = mlx.mlx_stream_free(m.stream);
    }

    pub fn init(bytes: []const u8) !Model {
        const root = Table{ .p = bytes.ptr + Table.read(bytes.ptr) };
        const graph = root.at(2, 1);
        var m = Model{ .stream = mlx.mlx_default_gpu_stream_new() };
        errdefer m.deinit();
        for (&m.inputs, 0..) |*entry, i| {
            const args = graph.at(3, i).vector(1);
            for (1..@min(3, Table.read(args))) |j| entry[j - 1] = @bitCast(Table.read(args + 4 + j * 4));
        }
        for (&m.weights, 0..) |*w, i| {
            if (i < 2) continue;
            const tensor = graph.at(0, i);
            const buffer = root.at(4, Table.read(tensor.field(2)));
            const off = std.mem.readInt(u64, buffer.field(1)[0..8], .little);
            if (off >= bytes.len or off == 0) continue;
            const shape = tensor.vector(0);
            const rank: c_int = @intCast(Table.read(shape));
            if (rank > 4) continue;
            const dims: [*]const c_int = @ptrCast(@alignCast(shape + 4));
            var size: usize = 4;
            for (dims[0..@intCast(rank)]) |dim| size *= @intCast(dim);
            if (size != std.mem.readInt(u64, buffer.field(2)[0..8], .little) or size > bytes.len - off) continue;
            w.* = mlx.mlx_array_new_data(bytes.ptr + off, dims, rank, .float32);
            if (w.ctx == null) return error.MissingGmrWeight;
        }
        return m;
    }

    fn weight(m: *const Model, i: usize) A {
        return m.weights[@intCast(m.inputs[i][0])];
    }

    fn fc(m: *const Model, s: *Scope, x: A, i: usize) !A {
        const wt = try s.transpose(m.weight(i), &.{ 1, 0 });
        const bias = m.inputs[i][1];
        if (bias < 0) return s.matmul(x, wt);
        var o = mlx.mlx_array_new();
        return s.res(mlx.mlx_addmm(&o, m.weights[@intCast(bias)], x, wt, 1, 1, s.s), &o);
    }

    fn norm(m: *const Model, s: *Scope, x: A, i: usize) !A {
        return s.layerNorm(x, try s.reshape(m.weight(i + 10), &.{-1}), try s.reshape(m.weight(i + 12), &.{-1}), 1e-6);
    }

    fn attention(m: *const Model, s: *Scope, x: A, c: A, i: usize) !A {
        const q = try s.heads(try m.fc(s, x, i + 4), 16, 64);
        const k = try s.heads(try m.fc(s, c, i), 16, 64);
        const v = try s.heads(try m.fc(s, c, i + 2), 16, 64);
        // Query weights already include the scale.
        return m.fc(s, try s.merge(try s.sdpa(q, k, v, 1)), i + 14);
    }

    fn activate(s: *Scope, x: A) !A {
        var g = Graph.init(gpa, s.s);
        defer g.deinit();
        return s.keep(g.escape(try gelu.geluTanh(&g, x, .float32, gelu.SQRT_2_PI)));
    }

    pub fn predict(m: *const Model, crop: *const Crop) !Portrait {
        var s = Scope.init(gpa, m.stream);
        defer s.deinit();
        const w = &m.weights;
        const im = try s.keep(mlx.mlx_array_new_data(&crop.rgb, &.{ 1, 252, 252, 3 }, 4, .uint8));
        const patch = try s.conv2d(try s.astype(im, .float32), w[495], 14, 0);
        const tokens = try s.reshape(try s.add(try s.add(patch, w[713]), w[512]), &.{ 1, 324, 1024 });
        var x = try s.concat(&.{ try s.broadcast(w[697], &.{ 1, 2, 1024 }), tokens }, 1);
        for (0..24) |i| {
            const k = 13 + 46 * i;
            const z = try m.norm(&s, x, k);
            x = try s.add(x, try m.attention(&s, z, z, k + 13));
            const h = try m.fc(&s, try m.norm(&s, x, k + 29), k + 42);
            x = try s.add(x, try m.fc(&s, try activate(&s, h), k + 44));
            s.releaseExcept(&.{x});
        }
        const cam = try s.fromF32(&crop.camera, &.{ 1, 1, 3, 1 });
        const u = try s.mul(cam, try s.reshape(w[170], &.{ 1, 8, 1, 1 }));
        const emb = try s.reshape(try s.concat(&.{ try s.sin(u), try s.cos(u) }, 3), &.{ 1, 48 });
        const enc = try m.fc(&s, try activate(&s, try m.norm(&s, try m.fc(&s, emb, 1167), 1168)), 1182);
        const ctx = try s.concat(&.{ try s.reshape(enc, &.{ 1, 1, 1024 }), try m.norm(&s, x, 1117) }, 1);
        x = w[496];
        for (0..10) |i| {
            const k = 1205 + 78 * i;
            var q: A = undefined;
            if (i == 0) {
                const var_eps = try s.addS(try s.sub(w[499], w[498]), 1e-6);
                var r = mlx.mlx_array_new();
                const inv = try s.res(mlx.mlx_rsqrt(&r, var_eps, s.s), &r);
                const gain = try s.mul(try s.reshape(inv, &.{ 1, 9, 1 }), w[596]);
                q = try s.broadcast(try s.add(try s.mul(w[497], gain), w[595]), &.{ 1, 9, 1024 });
            } else {
                const z = try m.norm(&s, x, k - 45);
                x = try s.add(x, try m.attention(&s, z, z, k - 32));
                q = try m.norm(&s, x, k - 16);
            }
            x = try s.add(x, try m.attention(&s, q, try m.norm(&s, ctx, k - 13), k));
            const h = try m.fc(&s, try m.norm(&s, x, k + 16), k + 29);
            x = try s.add(x, try m.fc(&s, try activate(&s, h), k + 31));
            s.releaseExcept(&.{ x, ctx });
        }
        x = try m.norm(&s, x, 1940);
        const expr = try m.fc(&s, try s.reshape(try s.slice(x, 1, 7, 8), &.{ 1, 1024 }), 1962);
        const rot = try m.fc(&s, try s.reshape(try s.slice(x, 1, 4, 5), &.{ 1, 1024 }), 1958);
        const id = try m.fc(&s, try s.reshape(try s.slice(x, 1, 6, 7), &.{ 1, 1024 }), 1961);
        const root = try m.fc(&s, try s.reshape(try s.slice(x, 1, 5, 6), &.{ 1, 1024 }), 1960);
        try mlx.evalFields(.{ expr, rot, id, root });
        var fit: Portrait = undefined;
        fit.identity = (mlx.mlx_array_data_float32(id) orelse return error.NoData)[0..253].*;
        fit.expression = (mlx.mlx_array_data_float32(expr) orelse return error.NoData)[0..383].*;
        // The root head predicts a pixel offset and inverse depth through a softplus.
        const r = mlx.mlx_array_data_float32(root) orelse return error.NoData;
        const f = 252 / crop.camera[2];
        const z = f * 0.002 / @max(std.math.floatEps(f32), @max(r[2], 0) + @log(1 + @exp(-@abs(r[2]))));
        fit.translation = .{ (crop.camera[0] + r[0] / f) * z, (crop.camera[1] + r[1] / f) * z, z };
        const angles = mlx.mlx_array_data_float32(rot) orelse return error.NoData;
        for (&fit.rotation, 0..) |*angle, j| angle.* = try @import("rotation.zig").axis(angles[6 * j ..][0..6].*);
        for (std.mem.bytesAsSlice(f32, std.mem.asBytes(&fit))) |v| if (!std.math.isFinite(v)) return error.NonFinite;
        return fit;
    }
};
