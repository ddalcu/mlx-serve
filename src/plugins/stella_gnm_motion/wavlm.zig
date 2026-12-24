//! WavLM-base-plus up to layer 10, as the reference runs it: phonetic features are
//! the mean of layers 4 and 5, emotional ones the mean of 8, 9 and 10, at 50 Hz; then the pack's PCA projection.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const ops = @import("../../mlx/ops.zig");
const Weights = @import("../../sdk/weights/resident.zig").Weights;

const Array = ops.Array;
const Graph = ops.Graph;

const layers = 11;
const strides = [_]c_int{ 5, 2, 2, 2, 2, 2, 2 };
const buckets = 320;
const max_distance = 800;
const pos_groups = 16;
const eps = 1e-5;

pub const Wavlm = struct {
    a: std.mem.Allocator,
    w: *const Weights,
    /// The `wavlm_pca.*` tensors, which ship beside the flow weights.
    pca: *const Weights,
    heads: c_int,
    hidden: c_int,
    /// Conv kernels in MLX's [out, k, in], and the weight-normalized positional one.
    conv: [strides.len]Array = @splat(.{}),
    pos: Array = .{},
    /// The relative position bias [1, heads, T, T] of the last length asked for.
    bias: Array = .{},
    bias_len: c_int = 0,

    pub fn init(a: std.mem.Allocator, w: *const Weights, pca: *const Weights, s: ops.Stream) !Wavlm {
        const q = try get(w, "encoder.layers.0.attention.q_proj.weight");
        const rel = try get(w, "encoder.layers.0.attention.rel_attn_embed.weight");
        var self: Wavlm = .{ .a = a, .w = w, .pca = pca, .hidden = ops.shape(q)[0], .heads = ops.shape(rel)[1] };
        errdefer self.deinit();
        var g = Graph.init(a, s);
        defer g.deinit();
        var buf: [96]u8 = undefined;
        for (&self.conv, 0..) |*c, i| {
            const raw = try get(w, try std.fmt.bufPrint(&buf, "feature_extractor.conv_layers.{d}.conv.weight", .{i}));
            c.* = g.escape(try g.contiguous(try g.transpose(raw, &.{ 0, 2, 1 })));
        }
        const v = try get(w, "encoder.pos_conv_embed.conv.weight_v");
        const gain = try get(w, "encoder.pos_conv_embed.conv.weight_g");
        const sq = try g.sum(try g.sum(try g.square(v), 0, true), 1, true);
        const length = try g.sqrt(try g.addScalar(sq, 1e-12));
        const weighted = try g.mul(v, try g.div(gain, length));
        self.pos = g.escape(try g.contiguous(try g.transpose(weighted, &.{ 0, 2, 1 })));
        for (self.conv) |c| try ops.eval(c);
        try ops.eval(self.pos);
        return self;
    }

    pub fn deinit(self: *Wavlm) void {
        for (self.conv) |c| _ = mlx.mlx_array_free(c);
        _ = mlx.mlx_array_free(self.pos);
        _ = mlx.mlx_array_free(self.bias);
    }

    /// 16 kHz `pcm` (at least 400 samples) to [T, 2 * hidden] features at 50 Hz, the utterance normalized to unit
    /// variance with `floor` the least standard deviation (0 = the reference's).
    pub fn encode(self: *Wavlm, g: *Graph, pcm: []const f32, floor: f32) !Array {
        std.debug.assert(pcm.len >= 400);
        var x = try g.fromSlice(f32, pcm, &.{ 1, @intCast(pcm.len), 1 });
        const mean = try g.mean(x, 1, true);
        const centered = try g.sub(x, mean);
        var variance = try g.mean(try g.square(centered), 1, true);
        if (floor > 0) variance = try g.maximum(variance, try g.scalar(floor * floor, .float32));
        x = try g.div(centered, try g.sqrt(try g.addScalar(variance, 1e-7)));

        for (strides, self.conv, 0..) |stride, kernel, i| {
            x = try g.conv1d(x, kernel, stride, 0, 1, 1);
            if (i == 0) {
                // GroupNorm with one channel per group: a per-channel norm over time.
                const m = try g.mean(x, 1, true);
                const c = try g.sub(x, m);
                const v = try g.mean(try g.square(c), 1, true);
                const unit = try g.div(c, try g.sqrt(try g.addScalar(v, eps)));
                x = try g.add(try g.mul(unit, try get(self.w, "feature_extractor.conv_layers.0.layer_norm.weight")), try get(self.w, "feature_extractor.conv_layers.0.layer_norm.bias"));
            }
            x = try gelu(g, x);
        }
        x = try self.norm(g, x, "feature_projection.layer_norm", .{});
        x = try self.linear(g, x, "feature_projection.projection", .{});

        const half: c_int = @divTrunc(ops.shape(self.pos)[1], 2);
        const padded = try g.padAxis(x, 1, half, half);
        var p = try g.conv1d(padded, self.pos, 1, 0, 1, pos_groups);
        p = try g.add(p, try get(self.w, "encoder.pos_conv_embed.conv.bias"));
        x = try g.add(x, try gelu(g, try g.sliceAxis(p, 1, 0, ops.shape(x)[1])));
        x = try self.norm(g, x, "encoder.layer_norm", .{});

        const t = ops.shape(x)[1];
        const bias = try self.positionBias(g, t);
        var taps: [layers]Array = undefined;
        for (&taps, 0..) |*tap, li| {
            var c = g.scope();
            defer c.deinit();
            x = try g.keep(try self.layer(&c, x, li, bias));
            tap.* = x;
        }
        const phonetic = try g.mulScalar(try g.add(taps[4], taps[5]), 0.5);
        const emotional = try g.div(try g.add(try g.add(taps[8], taps[9]), taps[10]), try g.scalar(3, .float32));
        return g.reshape(try g.concat(&.{ phonetic, emotional }, 2), &.{ t, 2 * self.hidden });
    }

    /// The pack's PCA of each half, standardized: [T, 2 * hidden] to [T, wavlm_dim] (not yet clipped).
    pub fn project(self: *const Wavlm, g: *Graph, features: Array) !Array {
        const h = self.hidden;
        const ph = try g.matmul(try g.sub(try g.sliceAxis(features, 1, 0, h), try get(self.pca, "wavlm_pca.ph_mean")), try get(self.pca, "wavlm_pca.ph_basis"));
        const em = try g.matmul(try g.sub(try g.sliceAxis(features, 1, h, 2 * h), try get(self.pca, "wavlm_pca.em_mean")), try get(self.pca, "wavlm_pca.em_basis"));
        const both = try g.concat(&.{ ph, em }, 1);
        return g.div(try g.sub(both, try get(self.pca, "wavlm_pca.w_mean")), try get(self.pca, "wavlm_pca.w_std"));
    }

    fn layer(self: *Wavlm, g: *Graph, x: Array, li: usize, bias: Array) !Array {
        const sh = ops.shape(x);
        const t = sh[1];
        const h = self.heads;
        const d = @divExact(self.hidden, h);
        const at = .{li};
        const prefix = "encoder.layers.{d}.attention.";
        // The bias is gated per head by the layer's input.
        var gru = try self.linear(g, try g.reshape(x, &.{ 1, t, h, d }), prefix ++ "gru_rel_pos_linear", at);
        gru = try g.sigmoid(try g.mean(try g.reshape(gru, &.{ 1, t, h, 2, 4 }), -1, false));
        const ga = try g.transpose(try g.sliceAxis(gru, 3, 0, 1), &.{ 0, 2, 1, 3 });
        const gb = try g.transpose(try g.sliceAxis(gru, 3, 1, 2), &.{ 0, 2, 1, 3 });
        var buf: [96]u8 = undefined;
        const k = try get(self.w, try std.fmt.bufPrint(&buf, prefix ++ "gru_rel_pos_const", at));
        const gate = try g.addScalar(try g.mul(ga, try g.addScalar(try g.mul(gb, k), -1)), 2);

        const q = try g.splitHeads(try self.linear(g, x, prefix ++ "q_proj", at), h, d);
        const key = try g.splitHeads(try self.linear(g, x, prefix ++ "k_proj", at), h, d);
        const v = try g.splitHeads(try self.linear(g, x, prefix ++ "v_proj", at), h, d);
        const scale = 1 / @sqrt(@as(f32, @floatFromInt(d)));
        const out = try g.mergeHeads(try g.sdpa(q, key, v, scale, .{ .array = try g.mul(gate, bias) }));
        var y = try self.norm(g, try g.add(x, try self.linear(g, out, prefix ++ "out_proj", at)), "encoder.layers.{d}.layer_norm", at);
        const ff = try gelu(g, try self.linear(g, y, "encoder.layers.{d}.feed_forward.intermediate_dense", at));
        y = try g.add(y, try self.linear(g, ff, "encoder.layers.{d}.feed_forward.output_dense", at));
        return self.norm(g, y, "encoder.layers.{d}.final_layer_norm", at);
    }

    /// Hugging Face's bidirectional relative position buckets, looked up in the learned table.
    fn positionBias(self: *Wavlm, g: *Graph, t: c_int) !Array {
        if (self.bias_len == t) return g.keep(self.bias);
        const n: usize = @intCast(t);
        const ids = try self.a.alloc(i32, n * n);
        defer self.a.free(ids);
        for (0..n) |i| for (0..n) |j| {
            ids[i * n + j] = bucket(@as(i64, @intCast(j)) - @as(i64, @intCast(i)));
        };
        const table = try get(self.w, "encoder.layers.0.attention.rel_attn_embed.weight");
        const picked = try g.take(table, try g.fromSlice(i32, ids, &.{t * t}), 0);
        const by_head = try g.transpose(try g.reshape(picked, &.{ t, t, self.heads }), &.{ 2, 0, 1 });
        const bias = try g.contiguous(try g.expandDims(by_head, 0));
        _ = mlx.mlx_array_free(self.bias);
        self.bias = g.escape(bias);
        self.bias_len = t;
        return bias;
    }

    fn linear(self: *const Wavlm, g: *Graph, x: Array, comptime fmt: []const u8, args: anytype) !Array {
        var buf: [128]u8 = undefined;
        const w = try get(self.w, try std.fmt.bufPrint(&buf, fmt ++ ".weight", args));
        const b = try get(self.w, try std.fmt.bufPrint(&buf, fmt ++ ".bias", args));
        return g.linear(x, w, b);
    }

    fn norm(self: *const Wavlm, g: *Graph, x: Array, comptime fmt: []const u8, args: anytype) !Array {
        var buf: [128]u8 = undefined;
        const w = try get(self.w, try std.fmt.bufPrint(&buf, fmt ++ ".weight", args));
        const b = try get(self.w, try std.fmt.bufPrint(&buf, fmt ++ ".bias", args));
        return g.layerNorm(x, w, b, eps);
    }
};

pub fn get(w: *const Weights, name: []const u8) !Array {
    return w.get(name) orelse error.MissingWeight;
}

fn gelu(g: *Graph, x: Array) !Array {
    const e = try g.erf(try g.mulScalar(x, 1.0 / @sqrt(2.0)));
    return g.mulScalar(try g.mul(x, try g.addScalar(e, 1)), 0.5);
}

fn bucket(rel: i64) i32 {
    const half = buckets / 2;
    const exact = half / 2;
    const n: u64 = @abs(rel);
    const base: i32 = if (rel > 0) half else 0;
    if (n < exact) return base + @as(i32, @intCast(n));
    const ratio = @log(@as(f32, @floatFromInt(n)) / exact) / @log(@as(f32, max_distance) / exact);
    return base + @min(exact + @as(i32, @intFromFloat(ratio * (half - exact))), half - 1);
}

// ── tests ──

const testing = std.testing;

test "stella wavlm: relative position buckets are Hugging Face's" {
    const rel = [_]i64{ 0, -1, 1, -79, -80, -81, 97, 200, -200, -800, 5000 };
    const want = [_]i32{ 0, 1, 161, 79, 80, 80, 246, 271, 111, 159, 319 };
    for (rel, want) |r, w| try testing.expectEqual(w, bucket(r));
}
