//! speech-mlx FP32 emotion2vec+ large and UTMOS22 strong. Both use a seven-convolution
//! audio frontend followed by twelve post-norm blocks with 64-wide attention heads.
const std = @import("std");
const ops = @import("../../mlx/ops.zig");
const mlx = @import("../../mlx/ffi.zig");
const Weights = @import("../../sdk/weights/resident.zig").Weights;
const gelu = @import("../../sdk/blocks/mlp/gelu.zig").geluErf;
const Progress = @import("../../abi/media.zig").Progress;
const G = ops.Graph;
const Array = ops.Array;
const Kind = enum { emotion, quality };

/// The converter writes linear projections transposed, and stores convolutions in MLX layout.
const Params = struct {
    weights: *const Weights,
    prefix: []const u8,

    fn get(self: Params, name: []const u8, shape: []const i32) !Array {
        var buf: [96]u8 = undefined;
        const key = try std.fmt.bufPrint(&buf, "{s}.{s}", .{ self.prefix, name });
        const w = self.weights.get(key) orelse return error.MissingSpeechWeight;
        if (ops.dtype(w) != .float32 or !std.mem.eql(i32, ops.shape(w), shape)) return error.InvalidSpeechWeight;
        return w;
    }

    fn project(self: Params, g: *G, x: Array, comptime key: []const u8, width: i32) !Array {
        const input = ops.shape(x)[ops.shape(x).len - 1];
        return g.add(try g.matmul(x, try self.get(key ++ ".0", &.{ input, width })), try self.get(key ++ ".1", &.{width}));
    }

    fn norm(self: Params, g: *G, x: Array, comptime key: []const u8) !Array {
        const d = ops.shape(x)[2];
        return g.layerNorm(x, try self.get(key ++ ".0", &.{d}), try self.get(key ++ ".1", &.{d}), 1e-5);
    }

    fn layer(self: Params, buf: []u8, section: []const u8, i: usize) !Params {
        return .{ .weights = self.weights, .prefix = try std.fmt.bufPrint(buf, "{s}.{s}.{d}", .{ self.prefix, section, i }) };
    }
};

fn boundary(p: ?*const Progress) !void {
    if (p) |cb| if (cb.boundary(cb.ctx)) return error.Cancelled;
}

fn normalize(g: *G, x: Array) !Array {
    const centered = try g.sub(x, try g.mean(x, 1, true));
    const variance = try g.mean(try g.square(centered), 1, true);
    return g.mul(centered, try g.rsqrt(try g.addScalar(variance, 1e-5)));
}

fn frontend(parent: *G, p: Params, wave: Array, emotion: bool, progress: ?*const Progress) !Array {
    var graph = parent.scope();
    defer graph.deinit();
    var x = if (emotion) try normalize(&graph, wave) else try graph.keep(wave);
    for ([_]i32{ 10, 3, 3, 3, 3, 2, 2 }, 0..) |k, i| {
        var g = graph.scope();
        defer g.deinit();
        var buf: [48]u8 = undefined;
        const layer = try p.layer(&buf, if (emotion) "local" else "convs", i);
        const w = try layer.get(if (emotion) "0.w" else "w", &.{ 512, k, if (i == 0) 1 else 512 });
        var y = try g.conv1d(x, w, if (i == 0) 5 else 2, 0, 1, 1);
        if (emotion) {
            y = try layer.norm(&g, y, "1");
        } else if (i == 0) {
            y = try g.add(try g.mul(try normalize(&g, y), try p.get("gn.0", &.{512})), try p.get("gn.1", &.{512}));
        }
        graph.drop(x);
        x = try graph.keep(try gelu(&g, y));
        if (i == 0 or i == 3) {
            try ops.eval(x);
            try boundary(progress);
        }
    }
    if (emotion) return parent.keep(try p.project(&graph, try p.norm(&graph, x, "proj_ln"), "proj_lin", 1024));
    return parent.keep(try p.project(&graph, try p.norm(&graph, x, "ln0"), "proj", 768));
}

fn alibi(g: *G, scale: Array, frames: i32) !Array {
    var slopes: [16]f32 = undefined;
    for (&slopes, 1..) |*v, i| v.* = -@exp2(-0.5 * @as(f32, @floatFromInt(i)));
    const bias = try g.mul(try g.fromSlice(f32, &slopes, &.{ 1, 16, 1, 1 }), try g.reshape(scale, &.{ 1, 16, 1, 1 }));
    const t = try g.arange(0, @floatFromInt(frames), 1, .float32);
    const distance = try g.abs(try g.sub(t, try g.reshape(t, &.{ frames, 1 })));
    // Learned extra tokens neither give nor receive a relative-position penalty.
    return g.mul(bias, try g.padAxis(try g.padAxis(distance, 0, 10, 0), 1, 10, 0));
}

fn position(g: *G, p: Params, x: Array, emotion: bool) !Array {
    if (emotion) {
        var y = x;
        for (0..5) |i| {
            var buf: [48]u8 = undefined;
            const l = try p.layer(&buf, "rel", i);
            y = try g.conv1d(y, try l.get("0.w", &.{ 1024, 19, 64 }), 1, 9, 1, 16);
            y = try g.add(y, try l.get("0.b", &.{1024}));
            y = try gelu(g, try g.layerNorm(y, .{}, .{}, 1e-5));
        }
        const extra = try p.get("extra", &.{ 1, 10, 1024 });
        return p.norm(g, try g.concat(&.{ extra, try g.add(x, y) }, 1), "ctx_norm");
    }
    const pos = try g.conv1d(x, try p.get("pos.w", &.{ 768, 128, 48 }), 1, 64, 1, 16);
    const same = try g.add(try g.sliceAxis(pos, 1, 0, ops.shape(x)[1]), try p.get("pos.b", &.{768}));
    return p.norm(g, try g.add(x, try gelu(g, same)), "enc_ln");
}

fn block(g: *G, p: Params, x: Array, mask: ops.Mask, emotion: bool) !Array {
    const d = ops.shape(x)[2];
    const fused = if (emotion) try p.project(g, x, "qkv", 3 * d) else Array{};
    var heads: [3]Array = undefined;
    inline for (&heads, 0..) |*h, i| {
        const t = if (emotion) try g.sliceAxis(fused, 2, @as(i32, i) * d, @as(i32, i + 1) * d) else try p.project(g, x, std.fmt.comptimePrint("qkv.{d}", .{i}), d);
        h.* = try g.splitHeads(t, @divExact(d, 64), 64);
    }
    const attn = try g.sdpa(heads[0], heads[1], heads[2], 0.125, mask);
    const out = try p.project(g, try g.mergeHeads(attn), "o", d);
    const y = try p.norm(g, try g.add(x, out), "n1");
    const ff = try p.project(g, try gelu(g, try p.project(g, y, "fc1", 4 * d)), "fc2", d);
    return p.norm(g, try g.add(y, ff), "n2");
}

fn encode(parent: *G, p: Params, audio: Array, emotion: bool, progress: ?*const Progress) !Array {
    var g = parent.scope();
    defer g.deinit();
    const local = try frontend(&g, p, audio, emotion, progress);
    const frames = ops.shape(local)[1];
    var x = try position(&g, p, local, emotion);
    var mask: ops.Mask = .none;
    if (emotion) {
        mask = .{ .array = try alibi(&g, try p.get("alibi_scale", &.{16}), frames) };
    } else if (@mod(frames, 2) != 0) {
        x = try g.padAxis(x, 1, 0, 1);
        const zeros = try g.zeros(&.{ 1, 1, 1, frames }, .float32);
        const pad = try g.full(&.{ 1, 1, 1, 1 }, try g.scalar(-std.math.inf(f32), .float32), .float32);
        mask = .{ .array = try g.concat(&.{ zeros, pad }, 3) };
    }
    for (0..12) |i| {
        var stage = g.scope();
        defer stage.deinit();
        var buf: [48]u8 = undefined;
        const l = if (!emotion) try p.layer(&buf, "layers", i) else if (i < 4) try p.layer(&buf, "prenet", i) else try p.layer(&buf, "blocks", i - 4);
        const y = try block(&stage, l, x, mask, emotion);
        g.drop(x);
        x = try g.keep(y);
        if (i % 4 == 3) {
            try ops.eval(x);
            if (progress) |cb| cb.report(cb.ctx, .of("transformer"), @intCast(i + 1), 12);
            try boundary(progress);
        }
    }
    const first: i32 = if (emotion) 10 else 0;
    return parent.sliceAxis(x, 1, first, first + frames);
}

fn bidirectional(g: *G, x: Array, reverse: Array, axis: i32) !Array {
    const left = try g.sliceAxis(x, 0, 0, 1);
    const right = try g.take(try g.sliceAxis(x, 0, 1, 2), reverse, 1);
    return g.concat(&.{ left, right }, axis);
}

/// Batched forward and backward PyTorch i,f,g,o gates, with one projection over the full clip.
fn quality(g: *G, p: Params, features: Array, progress: ?*const Progress) !Array {
    const frames = ops.shape(features)[1];
    const extra = try g.broadcast(try p.get("extra", &.{ 1, 256 }), &.{ 1, frames, 256 });
    const x = try g.concat(&.{ features, extra }, 2);
    const xp = try g.add(try g.matmul(x, try p.get("w_ih", &.{ 2, 1024, 2048 })), try p.get("b", &.{ 2, 1, 2048 }));
    const reverse = try g.arange(@floatFromInt(frames - 1), -1, -1, .int32);
    const input = try bidirectional(g, xp, reverse, 0);
    const recurrent = try p.get("w_hh", &.{ 2, 512, 2048 });
    var h = try g.zeros(&.{ 2, 1, 512 }, .float32);
    var c = try g.zeros(&.{ 2, 1, 512 }, .float32);
    const outputs = try g.a.alloc(Array, @intCast(frames));
    defer g.a.free(outputs);
    for (outputs, 0..) |*o, i| {
        var step = g.scope();
        defer step.deinit();
        const t: i32 = @intCast(i);
        const gates = try step.add(try step.sliceAxis(input, 1, t, t + 1), try step.matmul(h, recurrent));
        const ii = try step.sigmoid(try step.sliceAxis(gates, 2, 0, 512));
        const ff = try step.sigmoid(try step.sliceAxis(gates, 2, 512, 1024));
        const gg = try step.tanh(try step.sliceAxis(gates, 2, 1024, 1536));
        const oo = try step.sigmoid(try step.sliceAxis(gates, 2, 1536, 2048));
        const cell = try step.add(try step.mul(ff, c), try step.mul(ii, gg));
        g.drop(c);
        c = try g.keep(cell);
        h = try g.mul(oo, try step.tanh(c));
        o.* = h;
        if (i % 64 == 63) {
            try ops.evalMany(outputs[i - 63 .. i + 1]);
            if (progress) |cb| cb.report(cb.ctx, .of("recurrent"), @intCast(i + 1), @intCast(frames));
            try boundary(progress);
        }
    }
    const y = try bidirectional(g, try g.concat(outputs, 1), reverse, 2);
    const hidden = try g.maximum(try p.project(g, y, "p1", 2048), try g.scalar(0, .float32));
    const logits = try p.project(g, hidden, "p2", 1);
    return g.addScalar(try g.mulScalar(try g.mean(logits, 1, false), 2), 3);
}

pub fn assess(parent: *G, weights: *const Weights, samples: []const f32, kind: Kind, progress: ?*const Progress) !Array {
    if (samples.len < 400) return error.AudioTooShort;
    var g = parent.scope();
    defer g.deinit();
    const emotion = kind == .emotion;
    const p = Params{ .weights = weights, .prefix = if (emotion) "emotion2vec" else "utmos" };
    const audio = try g.fromSlice(f32, samples, &.{ 1, @intCast(samples.len), 1 });
    const features = try encode(&g, p, audio, emotion, progress);
    if (!emotion) return parent.keep(try quality(&g, p, features, progress));
    const logits = try p.project(&g, try g.mean(features, 1, false), "out", 9);
    return parent.softmax(logits, -1, true);
}
