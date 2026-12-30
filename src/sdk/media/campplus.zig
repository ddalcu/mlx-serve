//! CAM++ for the speech-mlx FunASR pack and dots-tts-mlx's torch-layout speaker pack.
//! Speech-mlx Dots Edit uses masked statistics even when the input has no padding.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const ops = @import("../../mlx/ops.zig");
const Weights = @import("../weights/resident.zig").Weights;
const G = ops.Graph;
const Array = mlx.mlx_array;
pub const Layout = enum { funasr, dots };

const kaldi = @import("kaldi.zig");
const Progress = @import("../../abi/media.zig").Progress;

const Affine = struct {
    scale: Array,
    shift: Array,

    fn apply(self: Affine, g: *G, x: Array) !Array {
        return g.add(try g.mul(x, self.scale), self.shift);
    }
};

const Conv = struct {
    weight: Array,
    bn: Affine,

    fn run(self: Conv, g: *G, x: Array, stride: i32, pad: i32) !Array {
        const y = try g.call(mlx.mlx_conv2d, .{ x, self.weight, stride, 1, pad, pad, 1, 1, 1 });
        return self.bn.apply(g, y);
    }
};

const Layer = struct {
    pre: Affine,
    reduce: Array,
    post: Affine,
    local: Array,
    gate1: Array,
    bias1: Array,
    gate2: Array,
    bias2: Array,
};

const lengths = [_]usize{ 12, 24, 16 };

const Net = struct {
    head: [12]Conv,
    tdnn: Array,
    tdnn_bn: Affine,
    layers: [52]Layer,
    transit: [3]Array,
    transit_bn: [3]Affine,
    final: Affine,
    dense: Array,
    dense_bn: Affine,
};

/// One tensor schema for validating the release packs and generating the tiny fixtures.
fn Reader(comptime Pack: type) type {
    const fixture = Pack != *const Weights;
    return struct {
        pack: Pack,
        layout: Layout,
        graph: if (fixture) void else *G,

        const Self = @This();
        const Name = struct { funasr: []const u8, dots: []const u8 };

        fn get(self: Self, base: Name, f: []const u8, d: []const u8, shape: []const i32) !Array {
            var buf: [160]u8 = undefined;
            const name = switch (self.layout) {
                .funasr => try std.fmt.bufPrint(&buf, "campplus.{s}{s}", .{ base.funasr, f }),
                .dots => try std.fmt.bufPrint(&buf, "model.{s}{s}", .{ base.dots, d }),
            };
            if (fixture) {
                try self.pack.add(name, shape);
                return .{};
            }
            const w = self.pack.get(name) orelse return error.MissingCampplusWeight;
            if (ops.dtype(w) != .float32 or !std.mem.eql(i32, ops.shape(w), shape)) return error.InvalidCampplusWeight;
            return w;
        }

        fn bn(self: Self, base: Name, comptime f: []const u8, comptime d: []const u8, channels: i32, affine: bool) !Affine {
            const sh = &.{channels};
            const head = f.len == 0 or f[f.len - 1] != '.';
            if (self.layout == .funasr) return .{
                .scale = try self.get(base, f ++ (if (head) ".0" else "1"), "", sh),
                .shift = try self.get(base, f ++ (if (head) ".1" else "2"), "", sh),
            };
            const mu = try self.get(base, "", d ++ ".running_mean", sh);
            const vr = try self.get(base, "", d ++ ".running_var", sh);
            const w = if (affine) try self.get(base, "", d ++ ".weight", sh) else Array{};
            const b = if (affine) try self.get(base, "", d ++ ".bias", sh) else Array{};
            if (fixture) return .{ .scale = .{}, .shift = .{} };
            const g = self.graph;
            const inv = try g.rsqrt(try g.addScalar(vr, 1e-5));
            const scale = if (affine) try g.mul(w, inv) else inv;
            const offset = try g.mul(mu, scale);
            return .{ .scale = scale, .shift = if (affine) try g.sub(b, offset) else try g.neg(offset) };
        }

        fn headConv(self: Self, base: Name, comptime fc: []const u8, comptime fb: []const u8, comptime dc: []const u8, comptime db: []const u8, c: i32, input: i32, k: i32) !Conv {
            const dots = self.layout == .dots;
            const w = try self.get(base, fc ++ ".0", dc ++ ".weight", if (dots) &.{ c, input, k, k } else &.{ c, k, k, input });
            return .{ .weight = if (!fixture and dots) try self.graph.transpose(w, &.{ 0, 2, 3, 1 }) else w, .bn = try self.bn(base, fb, db, c, true) };
        }

        fn conv(self: Self, base: Name, comptime f: []const u8, comptime d: []const u8, c: i32, input: i32, k: i32) !Array {
            const dots = self.layout == .dots;
            const w = try self.get(base, f ++ ".0", d ++ ".weight", if (dots) &.{ c, input, k } else &.{ c, k, input });
            return if (!fixture and dots) self.graph.transpose(w, &.{ 0, 2, 1 }) else w;
        }

        fn bind(self: Self) !Net {
            const first = if (self.layout == .dots) "model.head.conv1.weight" else "campplus.h_conv1.0";
            const c: i32 = if (fixture) 1 else blk: {
                const sh = ops.shape(self.pack.get(first) orelse return error.MissingCampplusWeight);
                if (sh.len != 4 or (sh[0] != 32 and sh[0] != 1)) return error.InvalidCampplusWeight;
                break :blk sh[0];
            };
            const head: Name = .{ .funasr = "h_", .dots = "head." };
            var net: Net = undefined;
            net.head[0] = try self.headConv(head, "conv1", "bn1", "conv1", "bn1", c, 1, 3);
            var index: usize = 1;
            for (0..4) |i| {
                var f: [32]u8 = undefined;
                var d: [32]u8 = undefined;
                const base: Name = .{ .funasr = try std.fmt.bufPrint(&f, "res.{d}", .{i}), .dots = try std.fmt.bufPrint(&d, "head.layer{d}.{d}", .{ i / 2 + 1, i % 2 }) };
                net.head[index] = try self.headConv(base, ".0", ".1", ".conv1", ".bn1", c, c, 3);
                net.head[index + 1] = try self.headConv(base, ".2", ".3", ".conv2", ".bn2", c, c, 3);
                index += 2;
                if (i % 2 == 0) {
                    net.head[index] = try self.headConv(base, ".4.0", ".4.1", ".shortcut.0", ".shortcut.1", c, c, 1);
                    index += 1;
                }
            }
            net.head[11] = try self.headConv(head, "conv2", "bn2", "conv2", "bn2", c, c, 3);
            const root: Name = .{ .funasr = "ops", .dots = "xvector" };
            var width = 4 * c;
            net.tdnn = try self.conv(root, ".0.1", ".tdnn.linear", width, 10 * c, 5);
            net.tdnn_bn = try self.bn(root, ".0.2.0.", ".tdnn.nonlinear.batchnorm", width, true);
            index = 0;
            for (lengths, 0..) |count, block| {
                var f: [32]u8 = undefined;
                var d: [40]u8 = undefined;
                for (0..count) |i| {
                    const base: Name = .{ .funasr = try std.fmt.bufPrint(&f, "ops.{d}.1.{d}", .{ 2 * block + 1, i }), .dots = try std.fmt.bufPrint(&d, "xvector.block{d}.tdnnd{d}", .{ block + 1, i + 1 }) };
                    net.layers[index] = .{
                        .pre = try self.bn(base, ".0.0.", ".nonlinear1.batchnorm", width, true),
                        .reduce = try self.conv(base, ".1", ".linear1", 4 * c, width, 1),
                        .post = try self.bn(base, ".2.0.", ".nonlinear2.batchnorm", 4 * c, true),
                        .local = try self.conv(base, ".3", ".cam_layer.linear_local", c, 4 * c, 3),
                        .gate1 = try self.conv(base, ".4", ".cam_layer.linear1", 2 * c, 4 * c, 1),
                        .bias1 = try self.get(base, ".4.1", ".cam_layer.linear1.bias", &.{2 * c}),
                        .gate2 = try self.conv(base, ".5", ".cam_layer.linear2", c, 2 * c, 1),
                        .bias2 = try self.get(base, ".5.1", ".cam_layer.linear2.bias", &.{c}),
                    };
                    width += c;
                    index += 1;
                }
                const tr: Name = .{ .funasr = try std.fmt.bufPrint(&f, "ops.{d}", .{2 * block + 2}), .dots = try std.fmt.bufPrint(&d, "xvector.transit{d}", .{block + 1}) };
                net.transit_bn[block] = try self.bn(tr, ".1.0.", ".nonlinear.batchnorm", width, true);
                net.transit[block] = try self.conv(tr, ".2", ".linear", @divExact(width, 2), width, 1);
                width = @divExact(width, 2);
            }
            const dim: i32 = if (self.layout == .dots) 512 else 192;
            net.final = try self.bn(root, ".7.1.0.", ".out_nonlinear.batchnorm", width, true);
            net.dense = try self.conv(root, ".9.1", ".dense.linear", dim, 2 * width, 1);
            net.dense_bn = try self.bn(root, ".9.2.0.", ".dense.nonlinear.batchnorm", dim, false);
            return net;
        }
    };
}

pub fn fixtureDots(pack: anytype) !void {
    try fixturePack(pack, .dots);
}

pub fn fixturePack(pack: anytype, layout: Layout) !void {
    _ = try (Reader(@TypeOf(pack)){ .pack = pack, .layout = layout, .graph = {} }).bind();
}

fn segments(g: *G, x: Array) !Array {
    const frames = ops.shape(x)[1];
    const count: usize = @intCast(@divTrunc(frames + 99, 100));
    const parts = try g.a.alloc(Array, count);
    defer g.a.free(parts);
    for (parts, 0..) |*part, i| {
        const start: i32 = @intCast(i * 100);
        const slice = try g.sliceAxis(x, 1, start, @min(frames, start + 100));
        part.* = try g.broadcast(try g.mean(slice, 1, true), ops.shape(slice));
    }
    return g.concat(parts, 1);
}

fn stats(g: *G, x: Array, layout: Layout) !Array {
    const frames = ops.shape(x)[1];
    const mean = try g.mean(x, 1, true);
    const sum = try g.sum(try g.square(try g.sub(x, mean)), 1, true);
    const variance = try g.div(sum, try g.scalar(@floatFromInt(frames - 1), .float32));
    // Dots passes lengths and uses the masked pooling floor even for one speaker.
    const floor = try g.scalar(if (layout == .dots) 0.01 else 0, .float32);
    return g.concat(&.{ mean, try g.sqrt(try g.maximum(variance, floor)) }, -1);
}

pub fn embed(g: *G, weights: *const Weights, wav16k: []const f32, layout: Layout) !Array {
    return embedWithProgress(g, weights, wav16k, layout, null);
}

pub fn embedWithProgress(parent: *G, weights: *const Weights, wav16k: []const f32, layout: Layout, progress: ?*const Progress) !Array {
    if (wav16k.len < 720) return error.SpeakerClipTooShort;
    var graph = parent.scope();
    defer graph.deinit();
    const g = &graph;
    const net = try (Reader(*const Weights){ .pack = weights, .layout = layout, .graph = g }).bind();
    const fb = try @import("progress.zig").offload(kaldi.fbank, .{ g.a, wav16k });
    defer g.a.free(fb);
    if (progress) |p| if (p.boundary(p.ctx)) return error.Cancelled;
    const feats = try g.fromSlice(f32, fb, &.{ 1, @intCast(fb.len / kaldi.NUM_MELS), kaldi.NUM_MELS });
    const centered = try g.sub(feats, try g.mean(feats, 1, true));
    const zero = try g.scalar(0, .float32);
    var x = try g.reshape(try g.transpose(centered, &.{ 0, 2, 1 }), &.{ 1, kaldi.NUM_MELS, -1, 1 });
    x = try g.maximum(try net.head[0].run(g, x, 1, 1), zero);
    for ([_]usize{ 1, 6 }) |i| {
        var y = try g.maximum(try net.head[i].run(g, x, 2, 1), zero);
        y = try net.head[i + 1].run(g, y, 1, 1);
        x = try g.maximum(try g.add(y, try net.head[i + 2].run(g, x, 2, 0)), zero);
        y = try g.maximum(try net.head[i + 3].run(g, x, 1, 1), zero);
        x = try g.maximum(try g.add(x, try net.head[i + 4].run(g, y, 1, 1)), zero);
    }
    x = try g.maximum(try net.head[11].run(g, x, 2, 1), zero);
    x = try g.reshape(try g.transpose(x, &.{ 0, 2, 3, 1 }), &.{ 1, ops.shape(x)[2], -1 });
    x = try g.maximum(try net.tdnn_bn.apply(g, try g.conv1d(x, net.tdnn, 2, 2, 1, 1)), zero);
    var index: usize = 0;
    for (lengths, 0..) |count, block| {
        const dil: i32 = if (block == 0) 1 else 2;
        for (net.layers[index..][0..count]) |l| {
            var stage = g.scope();
            defer stage.deinit();
            const s = &stage;
            var h = try s.maximum(try l.pre.apply(s, x), zero);
            h = try s.maximum(try l.post.apply(s, try s.conv1d(h, l.reduce, 1, 0, 1, 1)), zero);
            const local = try s.conv1d(h, l.local, 1, dil, dil, 1);
            var gate = try s.add(try s.mean(h, 1, true), try segments(s, h));
            gate = try s.maximum(try s.add(try s.conv1d(gate, l.gate1, 1, 0, 1, 1), l.bias1), zero);
            gate = try s.sigmoid(try s.add(try s.conv1d(gate, l.gate2, 1, 0, 1, 1), l.bias2));
            const next = try s.concat(&.{ x, try s.mul(local, gate) }, 2);
            g.drop(x);
            x = try g.keep(next);
        }
        index += count;
        x = try g.maximum(try net.transit_bn[block].apply(g, x), zero);
        x = try g.conv1d(x, net.transit[block], 1, 0, 1, 1);
        try ops.eval(x);
        if (progress) |p| if (p.boundary(p.ctx)) return error.Cancelled;
    }
    x = try g.maximum(try net.final.apply(g, x), zero);
    const out = try net.dense_bn.apply(g, try g.conv1d(try stats(g, x, layout), net.dense, 1, 0, 1, 1));
    return parent.reshape(out, &.{ 1, -1 });
}

test "voice_assessment CAM++: snipped frames must leave two samples for the unbiased variance" {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var g = G.init(std.testing.allocator, s);
    defer g.deinit();
    var w = Weights.init(std.testing.allocator);
    defer w.deinit();
    try std.testing.expectError(error.SpeakerClipTooShort, embed(&g, &w, &@as([719]f32, @splat(0)), .funasr));
}
