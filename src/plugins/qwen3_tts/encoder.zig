//! The speech tokenizer's encoder: 24 kHz mono samples → the 16 codes a frame a transcript clone reads. Mimi (strided
//! causal convs, a causal transformer, a split residual VQ) as Qwen's tokenizer runs it, ported from transformers'
//! `MimiModel`. Loaded for one clip and freed: the caller caches the codes, so ~190 MB of weights never stay resident.
//! The geometry is the weights'; head width 64, RoPE base 10000 and eps 1e-5 are Mimi's published values.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const ops = @import("../../mlx/ops.zig");
const load = @import("../../sdk/weights/load.zig");
const gelu = @import("../../sdk/blocks/mlp/gelu.zig");

const Graph = ops.Graph;
const Array = ops.Array;

const head_dim = 64;
const eps = 1e-5;
/// The quantizers Qwen's tokenizer keeps of the pack's 32: the semantic one, then acoustic ones.
const groups = .{ .{ "semantic", 1 }, .{ "acoustic", 15 } };

/// Whether `speech_tokenizer/` weights include the encoder.
pub fn ships(w: *const load.Weights) bool {
    return w.get("encoder.downsample.conv.weight") != null;
}

/// The codes `[ceil(n / 1920), 16]` of `samples` (uint32, evaluated; the caller frees them).
pub fn encode(io: std.Io, a: std.mem.Allocator, s: mlx.mlx_stream, model_dir: []const u8, samples: []const f32) !Array {
    const dir = try std.fmt.allocPrint(a, "{s}/speech_tokenizer", .{model_dir});
    defer a.free(dir);
    var w = try load.loadWeights(io, a, dir);
    defer w.deinit();
    const e: Encoder = .{ .w = &w };

    var g = Graph.init(a, s);
    defer g.deinit();
    var x = try e.conv(&g, try g.fromSlice(f32, samples, &.{ 1, @intCast(samples.len), 1 }), "encoder.encoder.layers.{d}", .{0}, .same);
    // Evaluated a stage at a time: the first ones hold 64 channels per sample.
    for (0..4) |i| {
        const y = try e.stage(&g, x, 3 * i + 1);
        try ops.eval(y);
        g.drop(x);
        x = y;
    }
    x = try e.conv(&g, try elu(&g, x), "encoder.encoder.layers.{d}", .{14}, .same);
    // The matmuls run on the CPU: an M5 GPU rounds f32 ones to TF32, which moves 1 code in 20.
    const cpu = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(cpu);
    var t = Graph.init(a, cpu);
    defer t.deinit();
    var i: usize = 0;
    while (try e.find("encoder.encoder_transformer.layers.{d}.mlp.fc1.weight", .{i})) |_| : (i += 1) x = try e.layer(&t, x, i);
    const codes = try e.quantize(&t, try e.conv(&t, x, "encoder.downsample", .{}, .half_edge));
    try ops.eval(codes);
    return t.escape(codes);
}

const Encoder = struct {
    w: *const load.Weights,

    fn find(e: Encoder, comptime fmt: []const u8, args: anytype) !?Array {
        var buf: [128]u8 = undefined;
        return e.w.get(try std.fmt.bufPrint(&buf, fmt, args));
    }

    fn get(e: Encoder, comptime fmt: []const u8, args: anytype) !Array {
        return try e.find(fmt, args) orelse error.MissingEncoderWeight;
    }

    /// `half`: a stride of half the kernel. `half_edge`: the same, padded with the edge rows instead of zeros.
    const Stride = enum { same, half, half_edge };

    /// Causal conv on `[1, L, C]`: `k - stride` rows before, and after as many as the last stride lacks.
    fn conv(e: Encoder, parent: *Graph, x: Array, comptime name: []const u8, args: anytype, stride: Stride) !Array {
        var g = parent.scope();
        defer g.deinit();
        const w = try g.transpose(try e.get(name ++ ".conv.weight", args), &.{ 0, 2, 1 });
        const k = ops.shape(w)[1];
        const step: c_int = if (stride == .same) 1 else @divExact(k, 2);
        const len = ops.shape(x)[1];
        const after = @mod(-len, step);
        const padded = if (stride == .half_edge) blk: {
            const at = try g.arange(@floatFromInt(step - k), @floatFromInt(len + after), 1, .int32);
            const inside = try g.minimum(try g.maximum(at, try g.scalar(0, .int32)), try g.scalar(@floatFromInt(len - 1), .int32));
            break :blk try g.take(x, inside, 1);
        } else try g.padAxis(x, 1, k - step, after);
        const y = try g.conv1d(padded, w, step, 0, 1, 1);
        return parent.keep(if (try e.find(name ++ ".conv.bias", args)) |b| try g.add(y, b) else y);
    }

    /// A residual block (layer `i`) and the strided conv two layers on.
    fn stage(e: Encoder, parent: *Graph, x: Array, i: usize) !Array {
        var g = parent.scope();
        defer g.deinit();
        const narrow = try e.conv(&g, try elu(&g, x), "encoder.encoder.layers.{d}.block.1", .{i}, .same);
        const wide = try e.conv(&g, try elu(&g, narrow), "encoder.encoder.layers.{d}.block.3", .{i}, .same);
        return parent.keep(try e.conv(&g, try elu(&g, try g.add(x, wide)), "encoder.encoder.layers.{d}", .{i + 2}, .half));
    }

    fn layer(e: Encoder, parent: *Graph, x: Array, i: usize) !Array {
        var g = parent.scope();
        defer g.deinit();
        const p = "encoder.encoder_transformer.layers.{d}.";
        const heads = @divExact(ops.shape(x)[2], head_dim);
        const xn = try g.layerNorm(x, try e.get(p ++ "input_layernorm.weight", .{i}), try e.get(p ++ "input_layernorm.bias", .{i}), eps);
        var qkv: [3]Array = undefined;
        inline for (.{ "q", "k", "v" }, &qkv) |n, *out|
            out.* = try g.splitHeads(try g.linear(xn, try e.get(p ++ "self_attn." ++ n ++ "_proj.weight", .{i}), null), heads, head_dim);
        for (qkv[0..2]) |*r| r.* = try g.rope(r.*, head_dim, 10000, 0);
        const att = try g.mergeHeads(try g.sdpa(qkv[0], qkv[1], qkv[2], 1.0 / @sqrt(@as(f32, head_dim)), .causal));
        const o = try g.linear(att, try e.get(p ++ "self_attn.o_proj.weight", .{i}), null);
        const h = try g.add(x, try g.mul(o, try e.get(p ++ "self_attn_layer_scale.scale", .{i})));
        const hn = try g.layerNorm(h, try e.get(p ++ "post_attention_layernorm.weight", .{i}), try e.get(p ++ "post_attention_layernorm.bias", .{i}), eps);
        const up = try gelu.geluErf(&g, try g.linear(hn, try e.get(p ++ "mlp.fc1.weight", .{i}), null));
        const down = try g.linear(up, try e.get(p ++ "mlp.fc2.weight", .{i}), null);
        return parent.keep(try g.add(h, try g.mul(down, try e.get(p ++ "mlp_layer_scale.scale", .{i}))));
    }

    /// `x` `[1, T, C]` → `[T, 16]`: each group projects `x`, then every codebook takes the row nearest to what the ones
    /// before it left. `argmin |r - c|²` is `argmax r·c - |c|²/2`.
    fn quantize(e: Encoder, parent: *Graph, x: Array) !Array {
        var g = parent.scope();
        defer g.deinit();
        const frames = ops.shape(x)[1];
        var ids: [16]Array = undefined;
        var n: usize = 0;
        inline for (groups) |group| {
            const p = "encoder.quantizer." ++ group[0] ++ "_residual_vector_quantizer.";
            const proj = try e.get(p ++ "input_proj.weight", .{}); // a k=1 conv, `[256, C, 1]`
            const flat = try g.reshape(proj, ops.shape(proj)[0..2]);
            var rest = try g.linear(try g.reshape(x, &.{ frames, ops.shape(x)[2] }), flat, null);
            for (0..group[1]) |i| {
                const usage = try g.maximum(try e.get(p ++ "layers.{d}.codebook.cluster_usage", .{i}), try g.scalar(eps, .float32));
                const book = try g.div(try e.get(p ++ "layers.{d}.codebook.embed_sum", .{i}), try g.expandDims(usage, 1));
                const half_norm = try g.mulScalar(try g.sum(try g.square(book), 1, false), 0.5);
                const near = try g.argmax(try g.sub(try g.linear(rest, book, null), half_norm), 1, false);
                rest = try g.sub(rest, try g.take(book, near, 0));
                ids[n] = try g.expandDims(near, 1);
                n += 1;
            }
        }
        return parent.keep(try g.concat(&ids, 1));
    }
};

fn elu(parent: *Graph, x: Array) !Array {
    var g = parent.scope();
    defer g.deinit();
    const zero = try g.scalar(0, .float32);
    return parent.keep(try g.add(try g.maximum(x, zero), try g.addScalar(try g.exp(try g.minimum(x, zero)), -1)));
}
