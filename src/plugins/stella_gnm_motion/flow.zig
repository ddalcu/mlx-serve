//! The causal rectified-flow transformer, as the reference runs it: a causal mel stem, audio conditioning
//! shifted `lookahead` frames, AdaLN-Zero blocks of causal dilated conv, causal windowed RoPE attention and SwiGLU,
//! and the midpoint sampler with classifier-free guidance.

const std = @import("std");
const abi = @import("../../abi/media.zig");
const mlx = @import("../../mlx/ffi.zig");
const ops = @import("../../mlx/ops.zig");
const Weights = @import("../../sdk/weights/resident.zig").Weights;
const get = @import("wavlm.zig").get;

const Array = ops.Array;
const Graph = ops.Graph;

const eps = 1e-5;
const compiled = @import("../../sdk/bases/blocks/compiled.zig");

/// Pointwise chains repeated for each block of each midpoint evaluation.
pub const Gates = struct {
    const Op = enum { scale, residual, bias_silu, swiglu };
    closures: std.EnumArray(Op, compiled.Closure) = .initFill(.{ .ctx = null }),

    pub fn init(s: ops.Stream) Gates {
        var gates = Gates{};
        if (mlx.streamIsGpu(s)) inline for (std.enums.values(Op)) |op| {
            gates.closures.set(op, compiled.compile(ops.Stream, s, 1, trace(op), true));
        };
        return gates;
    }

    pub fn deinit(self: *Gates) void {
        for (&self.closures.values) |*c| compiled.free(c);
    }

    fn chain(g: *Graph, comptime op: Op, x: []const Array) !Array {
        return switch (op) {
            .scale => g.add(try g.mul(x[0], try g.addScalar(x[1], 1)), x[2]),
            .residual => g.add(x[0], try g.mul(x[1], x[2])),
            .bias_silu => g.silu(try g.add(x[0], x[1])),
            .swiglu => g.mul(try g.silu(x[0]), x[1]),
        };
    }

    fn trace(comptime op: Op) fn (*const ops.Stream, []const Array, *[1]Array) anyerror!void {
        return struct {
            fn run(s: *const ops.Stream, in: []const Array, out: *[1]Array) anyerror!void {
                var g = Graph.init(std.heap.c_allocator, s.*);
                defer g.deinit();
                out[0] = g.escape(try chain(&g, op, in));
            }
        }.run;
    }

    fn apply(self: *const Gates, g: *Graph, comptime op: Op, x: []const Array) !Array {
        const c = self.closures.get(op);
        if (c.ctx != null and ops.dtype(x[0]) == .float32)
            if (try compiled.apply(g, c, x, 1)) |out| return out[0];
        return chain(g, op, x);
    }
};

/// MLX Metal lowers a dilated depthwise convolution to grouped matrix
/// products. Spread the three coefficients once so the direct 1D kernel
/// can read them in the same order, with zeros between taps.
fn spread(g: *Graph, w: Array, d: c_int) !Array {
    const width = ops.shape(w)[0];
    const padded = try g.padAxis(w, 2, 0, d - 1);
    const flat = try g.reshape(padded, &.{ width, 3 * d, 1 });
    return g.contiguous(try g.sliceAxis(flat, 1, 0, 2 * d + 1));
}

pub fn prepareDepthwise(w: *Weights, dilations: []const u32, s: ops.Stream) !void {
    if (!mlx.streamIsGpu(s)) return;
    var buf: [96]u8 = undefined;
    for (dilations, 0..) |d, i| {
        if (d == 1 or d > 16) continue;
        const name = try std.fmt.bufPrint(&buf, "blocks.{d}.dwconv.weight", .{i});
        const weight = try get(w, name);
        const sh = ops.shape(weight);
        if (sh.len != 3 or sh[1] != 3 or sh[2] != 1) return error.BadPackConfig;
        if (ops.dtype(weight) != .float32) continue;
        var g = Graph.init(std.heap.c_allocator, s);
        defer g.deinit();
        const dense = try spread(&g, weight, @intCast(d));
        try ops.eval(dense);
        w.replace(name, g.escape(dense));
    }
}

fn depthwise(g: *Graph, x: Array, w: Array, d: c_int) !Array {
    const ks = ops.shape(w);
    if (ks.len != 3) return error.BadPackConfig;
    const dilation = if (ks[1] == 3) d else 1;
    return g.conv1d(try g.padAxis(x, 1, 2 * d, 0), w, 1, 0, dilation, ops.shape(x)[2]);
}

pub const Flow = struct {
    w: *const Weights,
    heads: c_int,
    gates: *const Gates = &.{},
    /// One per block.
    dilations: []const u32,
    /// Attention reaches back this many frames, itself included.
    window: u32,
    /// Mel rows a frame: 4 (15 fps) or 2 (30 fps).
    subframes: u32,
    lookahead: c_int,

    /// 60 Hz mel [B, subframes * T, 64] to [B, T, 128], strictly causal.
    pub fn stem(f: Flow, g: *Graph, mel: Array) !Array {
        var h = try g.padAxis(mel, 1, 3, 0);
        // The second conv halves again only when four rows make a frame.
        const halve = f.subframes == 4;
        inline for (.{ "1", "2" }) |n| {
            h = try g.conv1d(h, try get(f.w, "audio_stem.conv" ++ n ++ ".weight"), if (n[0] == '1' or halve) 2 else 1, 0, 1, 1);
            h = try g.add(h, try get(f.w, "audio_stem.conv" ++ n ++ ".bias"));
            h = try g.silu(try f.norm(g, h, "audio_stem.norm" ++ n, .{}));
            if (n[0] == '1') h = try g.padAxis(h, 1, if (halve) 3 else 4, 0);
        }
        return h;
    }

    /// The conditioning [B, T, width] of the concatenated features [B, T, F], each frame reading `lookahead` ahead.
    pub fn condition(f: Flow, g: *Graph, features: Array) !Array {
        const t = ops.shape(features)[1];
        const last = try g.sliceAxis(features, 1, t - 1, t);
        const lead = @min(f.lookahead, t);
        const shifted = if (lead == 0) features else blk: {
            const tail = try g.repeat(last, lead, 1);
            break :blk if (lead == t) tail else try g.concat(&.{ try g.sliceAxis(features, 1, lead, t), tail }, 1);
        };
        const h = try g.silu(try f.linear(g, shifted, "audio_proj.layers.0", .{}));
        return f.linear(g, h, "audio_proj.layers.3", .{});
    }

    /// The velocity of `x` [B, T, motion] at flow time `t` under `cond` [B, T, width].
    pub fn velocity(f: Flow, g: *Graph, x: Array, cond: Array, t: f32) !Array {
        return f.predict(g, x, cond, .{ .act = try f.activation(g, cond, t) });
    }

    fn activation(f: Flow, g: *Graph, cond: Array, t: f32) !Array {
        const half = 32;
        const freqs = try g.exp(try g.mulScalar(try g.arange(0, half, 1, .float32), -@log(10000.0) / @as(f32, half - 1)));
        const args = try g.reshape(try g.mulScalar(freqs, t * 100), &.{ 1, 1, half });
        const sinus = try g.concat(&.{ try g.sin(args), try g.cos(args) }, 2);
        const time = try f.linear(g, try g.silu(try f.linear(g, sinus, "time_mlp.layers.0", .{})), "time_mlp.layers.2", .{});

        const c = try g.add(cond, time);
        // The second guidance lane sees only zeros before the audio
        // projection. Its modulation is identical across all frames.
        var act = try g.silu(c);
        const sh = ops.shape(act);
        if (sh[0] == 2) {
            const rows = try g.reshape(act, &.{ 1, sh[1] * 2, sh[2] });
            act = try g.sliceAxis(rows, 1, 0, sh[1] + 1);
        }
        return act;
    }

    const Modulation = union(enum) { act: Array, projected: []const Array };

    fn predict(f: Flow, g: *Graph, x: Array, cond: Array, modulation: Modulation) !Array {
        var h = try g.add(try f.linear(g, x, "x_in", .{}), cond);
        for (0..f.dilations.len) |i| {
            var s = g.scope();
            defer s.deinit();
            const mods = switch (modulation) {
                .act => |act| try f.linear(&s, act, "blocks.{d}.ada", .{i}),
                .projected => |layers| layers[i],
            };
            h = try g.keep(try f.block(&s, h, mods, i));
        }
        return f.linear(g, try f.norm(g, h, "out_norm", .{}), "out_proj", .{});
    }

    fn block(f: Flow, g: *Graph, h0: Array, projected: Array, i: usize) !Array {
        const at = .{i};
        const t = ops.shape(h0)[1];
        const width = ops.shape(h0)[2];
        var mods = projected;
        if (ops.shape(h0)[0] == 2) {
            const first = try g.sliceAxis(mods, 1, 0, t);
            const last = try g.sliceAxis(mods, 1, t, t + 1);
            mods = try g.concat(&.{ first, try g.broadcast(last, ops.shape(first)) }, 0);
        }
        var mod: [9]Array = undefined;
        for (&mod, 0..) |*m, k| m.* = try g.sliceAxis(mods, 2, @intCast(k * @as(usize, @intCast(width))), @intCast((k + 1) * @as(usize, @intCast(width))));
        var buf: [96]u8 = undefined;

        // Causal dilated depthwise conv.
        const dilation: c_int = @intCast(f.dilations[i]);
        var u = try modulate(f.gates, g, h0, mod[0], mod[1]);
        const kernel = try get(f.w, try std.fmt.bufPrint(&buf, "blocks.{d}.dwconv.weight", at));
        u = try depthwise(g, u, kernel, dilation);
        const bias = try get(f.w, try std.fmt.bufPrint(&buf, "blocks.{d}.dwconv.bias", at));
        u = try f.linear(g, try f.gates.apply(g, .bias_silu, &.{ u, bias }), "blocks.{d}.pw", at);
        var h = try f.gates.apply(g, .residual, &.{ h0, mod[2], u });

        // Causal windowed attention with RoPE.
        u = try modulate(f.gates, g, h, mod[3], mod[4]);
        const qkv = try f.linear(g, u, "blocks.{d}.qkv", at);
        const d = @divExact(width, f.heads);
        // Queries and keys use the same positions and head width.
        const qk = try g.splitHeads(try g.sliceAxis(qkv, 2, 0, 2 * width), 2 * f.heads, d);
        const rotated = try g.rope(qk, d, 10000, 0);
        const q = try g.sliceAxis(rotated, 1, 0, f.heads);
        const k = try g.sliceAxis(rotated, 1, f.heads, 2 * f.heads);
        const v = try g.splitHeads(try g.sliceAxis(qkv, 2, 2 * width, 3 * width), f.heads, d);
        const mask: ops.Mask = if (t <= f.window) .causal else .{ .array = try windowMask(g, t, f.window) };
        const out = try g.mergeHeads(try g.sdpa(q, k, v, 1 / @sqrt(@as(f32, @floatFromInt(d))), mask));
        h = try f.gates.apply(g, .residual, &.{ h, mod[5], try f.linear(g, out, "blocks.{d}.proj", at) });

        // SwiGLU.
        u = try modulate(f.gates, g, h, mod[6], mod[7]);
        const gu = try f.linear(g, u, "blocks.{d}.gate_up", at);
        const hidden = @divExact(ops.shape(gu)[2], 2);
        const gate = try g.sliceAxis(gu, 2, 0, hidden);
        const up = try g.sliceAxis(gu, 2, hidden, 2 * hidden);
        const down = try f.linear(g, try f.gates.apply(g, .swiglu, &.{ gate, up }), "blocks.{d}.down", at);
        return f.gates.apply(g, .residual, &.{ h, mod[8], down });
    }

    fn linear(f: Flow, g: *Graph, x: Array, comptime fmt: []const u8, args: anytype) !Array {
        var buf: [96]u8 = undefined;
        const w = try get(f.w, try std.fmt.bufPrint(&buf, fmt ++ ".weight", args));
        const b = try get(f.w, try std.fmt.bufPrint(&buf, fmt ++ ".bias", args));
        // The trained flows run in f32. Fold the bias into the GEMM epilogue
        // instead of reading and writing every projection a second time.
        if (ops.dtype(x) == .float32 and ops.dtype(w) == .float32 and ops.dtype(b) == .float32 and mlx.streamOnGpuDevice(g.s))
            return g.call(mlx.mlx_addmm, .{ b, x, try g.transpose(w, &.{ 1, 0 }), 1.0, 1.0 });
        return g.linear(x, w, b);
    }

    fn norm(f: Flow, g: *Graph, x: Array, comptime fmt: []const u8, args: anytype) !Array {
        var buf: [96]u8 = undefined;
        const w = try get(f.w, try std.fmt.bufPrint(&buf, fmt ++ ".weight", args));
        const b = try get(f.w, try std.fmt.bufPrint(&buf, fmt ++ ".bias", args));
        return g.layerNorm(x, w, b, eps);
    }

    /// The midpoint ODE over t in [0, 1] with guidance `cfg`, to [1, T - H, motion]. The first H = `known`'s frames of
    /// `noise` belong to frames already emitted as `known`: they follow the straight path from their noise to it, so
    /// the new frames continue them. With `turn`, each step is evaluated and other work gets its turn after it.
    pub fn sample(f: Flow, g: *Graph, cond: Array, uncond: ?Array, noise: Array, known: ?Array, steps: u32, cfg: f32, turn: ?*const abi.Progress) !Array {
        const t = ops.shape(noise)[1];
        const past: c_int = if (known) |y| ops.shape(y)[1] else 0;
        var x = try g.sliceAxis(noise, 1, past, t);
        const z = if (past > 0) try g.sliceAxis(noise, 1, 0, past) else Array{};
        const dt = 1.0 / @as(f64, @floatFromInt(steps));
        const conds = if (uncond) |u| try g.concat(&.{ cond, u }, 0) else cond;
        const run: Ode = .{ .f = f, .cond = conds, .guided = uncond != null, .cfg = cfg, .z = z, .known = known };
        for (0..steps) |i| {
            var s = g.scope();
            defer s.deinit();
            const t0 = @as(f64, @floatFromInt(i)) * dt;
            // Both time embeddings depend only on conditioning. Read the Ada
            // weights once for the two evaluations, keeping just this step's
            // projections alive. Bound the extra storage to short GPU windows.
            const a0 = try f.activation(&s, conds, @floatCast(t0));
            const a1 = try f.activation(&s, conds, @floatCast(t0 + 0.5 * dt));
            var first: Modulation = .{ .act = a0 };
            var second: Modulation = .{ .act = a1 };
            var layers: [2][@import("config.zig").max_layers]Array = undefined;
            // A single row uses GEMV, which rounds differently from GEMM.
            const rows = ops.shape(a0)[1];
            if (rows > 1 and t <= 128 and mlx.streamIsGpu(g.s)) {
                const act = try s.concat(&.{ a0, a1 }, 1);
                for (0..f.dilations.len) |j| {
                    const mods = try f.linear(&s, act, "blocks.{d}.ada", .{j});
                    layers[0][j] = try s.sliceAxis(mods, 1, 0, rows);
                    layers[1][j] = try s.sliceAxis(mods, 1, rows, 2 * rows);
                }
                first = .{ .projected = layers[0][0..f.dilations.len] };
                second = .{ .projected = layers[1][0..f.dilations.len] };
            }
            const v0 = try run.velocity(&s, x, @floatCast(t0), first);
            const mid = try s.add(x, try s.mulScalar(v0, @floatCast(0.5 * dt)));
            const v1 = try run.velocity(&s, mid, @floatCast(t0 + 0.5 * dt), second);
            x = try g.keep(try s.add(x, try s.mulScalar(v1, @floatCast(dt))));
            if (turn) |p| {
                try ops.eval(x);
                if (p.boundary(p.ctx)) return error.ClientLeft;
            } else if (i + 1 < steps and mlx.streamOnGpuDevice(g.s)) {
                // Let the GPU run this midpoint step while the host builds the next.
                try ops.asyncMany(&.{x});
            }
        }
        return x;
    }
};

const Ode = struct {
    f: Flow,
    /// [1, T, W], or [2, T, W] (conditional, unconditional) when guided.
    cond: Array,
    guided: bool,
    cfg: f32,
    z: Array,
    known: ?Array,

    fn velocity(o: Ode, g: *Graph, x: Array, t: f32, modulation: Flow.Modulation) !Array {
        var full = x;
        if (o.known) |y| {
            const past = try g.add(try g.mulScalar(o.z, 1 - t), try g.mulScalar(y, t));
            full = try g.concat(&.{ past, x }, 1);
        }
        const frames = ops.shape(full)[1];
        const batch = if (o.guided) try g.concat(&.{ full, full }, 0) else full;
        var v = try o.f.predict(g, batch, o.cond, modulation);
        if (o.guided) {
            const c = try g.sliceAxis(v, 0, 0, 1);
            const u = try g.sliceAxis(v, 0, 1, 2);
            v = try g.add(u, try g.mulScalar(try g.sub(c, u), o.cfg));
        }
        return g.sliceAxis(v, 1, frames - ops.shape(x)[1], frames);
    }
};

/// norm(x) * (1 + scale) + shift, the norm without parameters.
fn modulate(gates: *const Gates, g: *Graph, x: Array, scale: Array, shift: Array) !Array {
    const n = try g.layerNorm(x, .{}, .{}, eps);
    return gates.apply(g, .scale, &.{ n, scale, shift });
}

/// [T, T] additive mask: 0 where 0 <= i - j < window, else -1e9.
fn windowMask(g: *Graph, t: c_int, window: u32) !Array {
    const pos = try g.arange(0, @floatFromInt(t), 1, .float32);
    const diff = try g.sub(try g.expandDims(pos, 1), try g.expandDims(pos, 0));
    const off = try g.scalar(-1e9, .float32);
    const near = try g.where(try g.less(diff, try g.scalar(@floatFromInt(window), .float32)), try g.scalar(0, .float32), off);
    return g.where(try g.less(diff, try g.scalar(0, .float32)), off, near);
}

test "stella gates: strided scale, shift and gate rows match the uncompiled f32 chains" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    var gates = Gates.init(s);
    defer gates.deinit();
    for (gates.closures.values) |c| try std.testing.expect(c.ctx != null);
    for ([_]c_int{ 320, 384, 512 }) |width| {
        var g = Graph.init(std.testing.allocator, s);
        defer g.deinit();
        const key = try g.call(mlx.mlx_random_key, .{@as(u64, 314)});
        const shape = [_]c_int{ 2, 37, 9 * width };
        const mods = try g.call(mlx.mlx_random_normal, .{ &shape, shape.len, ops.Dtype.float32, @as(f32, 0), @as(f32, 1), key });
        const x = try g.contiguous(try g.sliceAxis(mods, 2, 0, width));
        const scale = try g.sliceAxis(mods, 2, width, 2 * width);
        const shift = try g.sliceAxis(mods, 2, 2 * width, 3 * width);
        try ops.expectBitEqual(try gates.apply(&g, .scale, &.{ x, scale, shift }), try Gates.chain(&g, .scale, &.{ x, scale, shift }));
        try ops.expectBitEqual(try gates.apply(&g, .residual, &.{ x, scale, x }), try Gates.chain(&g, .residual, &.{ x, scale, x }));
        const bias = try g.reshape(try g.sliceAxis(try g.sliceAxis(x, 0, 0, 1), 1, 0, 1), &.{width});
        try ops.expectBitEqual(try gates.apply(&g, .bias_silu, &.{ x, bias }), try Gates.chain(&g, .bias_silu, &.{ x, bias }));
        try ops.expectBitEqual(try gates.apply(&g, .swiglu, &.{ scale, shift }), try Gates.chain(&g, .swiglu, &.{ scale, shift }));
    }
}

test "stella depthwise: direct convolution matches the dilated three taps even at the left edge" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    for ([_]c_int{ 320, 384, 512 }) |width| {
        for ([_]c_int{ 1, 2, 4, 8, 16 }) |d| {
            var g = Graph.init(std.testing.allocator, s);
            defer g.deinit();
            const key = try g.call(mlx.mlx_random_key, .{@as(u64, 21)});
            const shape = [_]c_int{ 2, 108, width };
            const x = try g.call(mlx.mlx_random_normal, .{ &shape, shape.len, ops.Dtype.float32, @as(f32, 0), @as(f32, 1), key });
            const w = try g.reshape(try g.sliceAxis(try g.sliceAxis(x, 0, 1, 2), 1, 0, 3), &.{ width, 3, 1 });
            const dense = if (d == 1) w else try spread(&g, w, d);
            for ([_]c_int{ 1, 2 * d, 2 * d + 1, 108 }) |n| {
                const input = try g.sliceAxis(x, 1, 0, n);
                const ref = try g.conv1d(try g.padAxis(input, 1, 2 * d, 0), w, 1, 0, d, width);
                try ops.expectBitEqual(try depthwise(&g, input, dense, d), ref);
            }
        }
    }
}
