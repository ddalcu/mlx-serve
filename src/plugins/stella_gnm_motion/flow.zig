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

pub const Flow = struct {
    w: *const Weights,
    heads: c_int,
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
        const half = 32;
        const freqs = try g.exp(try g.mulScalar(try g.arange(0, half, 1, .float32), -@log(10000.0) / @as(f32, half - 1)));
        const args = try g.reshape(try g.mulScalar(freqs, t * 100), &.{ 1, 1, half });
        const sinus = try g.concat(&.{ try g.sin(args), try g.cos(args) }, 2);
        const time = try f.linear(g, try g.silu(try f.linear(g, sinus, "time_mlp.layers.0", .{})), "time_mlp.layers.2", .{});

        const c = try g.add(cond, time);
        var h = try g.add(try f.linear(g, x, "x_in", .{}), cond);
        const act = try g.silu(c);
        for (0..f.dilations.len) |i| {
            var s = g.scope();
            defer s.deinit();
            h = try g.keep(try f.block(&s, h, act, i));
        }
        return f.linear(g, try f.norm(g, h, "out_norm", .{}), "out_proj", .{});
    }

    fn block(f: Flow, g: *Graph, h0: Array, act: Array, i: usize) !Array {
        const at = .{i};
        const t = ops.shape(h0)[1];
        const width = ops.shape(h0)[2];
        const mods = try f.linear(g, act, "blocks.{d}.ada", at);
        var mod: [9]Array = undefined;
        for (&mod, 0..) |*m, k| m.* = try g.sliceAxis(mods, 2, @intCast(k * @as(usize, @intCast(width))), @intCast((k + 1) * @as(usize, @intCast(width))));
        var buf: [96]u8 = undefined;

        // Causal dilated depthwise conv.
        const dilation: c_int = @intCast(f.dilations[i]);
        var u = try modulate(g, h0, mod[0], mod[1]);
        u = try g.padAxis(u, 1, 2 * dilation, 0);
        u = try g.conv1d(u, try get(f.w, try std.fmt.bufPrint(&buf, "blocks.{d}.dwconv.weight", at)), 1, 0, dilation, width);
        u = try g.add(u, try get(f.w, try std.fmt.bufPrint(&buf, "blocks.{d}.dwconv.bias", at)));
        u = try f.linear(g, try g.silu(u), "blocks.{d}.pw", at);
        var h = try g.add(h0, try g.mul(mod[2], u));

        // Causal windowed attention with RoPE.
        u = try modulate(g, h, mod[3], mod[4]);
        const qkv = try f.linear(g, u, "blocks.{d}.qkv", at);
        const d = @divExact(width, f.heads);
        var q = try g.splitHeads(try g.sliceAxis(qkv, 2, 0, width), f.heads, d);
        var k = try g.splitHeads(try g.sliceAxis(qkv, 2, width, 2 * width), f.heads, d);
        const v = try g.splitHeads(try g.sliceAxis(qkv, 2, 2 * width, 3 * width), f.heads, d);
        q = try g.rope(q, d, 10000, 0);
        k = try g.rope(k, d, 10000, 0);
        const mask: ops.Mask = if (t <= f.window) .causal else .{ .array = try windowMask(g, t, f.window) };
        const out = try g.mergeHeads(try g.sdpa(q, k, v, 1 / @sqrt(@as(f32, @floatFromInt(d))), mask));
        h = try g.add(h, try g.mul(mod[5], try f.linear(g, out, "blocks.{d}.proj", at)));

        // SwiGLU.
        u = try modulate(g, h, mod[6], mod[7]);
        const gu = try f.linear(g, u, "blocks.{d}.gate_up", at);
        const hidden = @divExact(ops.shape(gu)[2], 2);
        const gate = try g.sliceAxis(gu, 2, 0, hidden);
        const up = try g.sliceAxis(gu, 2, hidden, 2 * hidden);
        const down = try f.linear(g, try g.mul(try g.silu(gate), up), "blocks.{d}.down", at);
        return g.add(h, try g.mul(mod[8], down));
    }

    fn linear(f: Flow, g: *Graph, x: Array, comptime fmt: []const u8, args: anytype) !Array {
        var buf: [96]u8 = undefined;
        const w = try get(f.w, try std.fmt.bufPrint(&buf, fmt ++ ".weight", args));
        const b = try get(f.w, try std.fmt.bufPrint(&buf, fmt ++ ".bias", args));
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
            const v0 = try run.velocity(&s, x, @floatCast(t0));
            const mid = try s.add(x, try s.mulScalar(v0, @floatCast(0.5 * dt)));
            const v1 = try run.velocity(&s, mid, @floatCast(t0 + 0.5 * dt));
            x = try g.keep(try s.add(x, try s.mulScalar(v1, @floatCast(dt))));
            if (turn) |p| {
                try ops.eval(x);
                if (p.boundary(p.ctx)) return error.ClientLeft;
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

    fn velocity(o: Ode, g: *Graph, x: Array, t: f32) !Array {
        var full = x;
        if (o.known) |y| {
            const past = try g.add(try g.mulScalar(o.z, 1 - t), try g.mulScalar(y, t));
            full = try g.concat(&.{ past, x }, 1);
        }
        const frames = ops.shape(full)[1];
        const batch = if (o.guided) try g.concat(&.{ full, full }, 0) else full;
        var v = try o.f.velocity(g, batch, o.cond, t);
        if (o.guided) {
            const c = try g.sliceAxis(v, 0, 0, 1);
            const u = try g.sliceAxis(v, 0, 1, 2);
            v = try g.add(u, try g.mulScalar(try g.sub(c, u), o.cfg));
        }
        return g.sliceAxis(v, 1, frames - ops.shape(x)[1], frames);
    }
};

/// norm(x) * (1 + scale) + shift, the norm without parameters.
fn modulate(g: *Graph, x: Array, scale: Array, shift: Array) !Array {
    const n = try g.layerNorm(x, .{}, .{}, eps);
    return g.add(try g.mul(n, try g.addScalar(scale, 1)), shift);
}

/// [T, T] additive mask: 0 where 0 <= i - j < window, else -1e9.
fn windowMask(g: *Graph, t: c_int, window: u32) !Array {
    const pos = try g.arange(0, @floatFromInt(t), 1, .float32);
    const diff = try g.sub(try g.expandDims(pos, 1), try g.expandDims(pos, 0));
    const off = try g.scalar(-1e9, .float32);
    const near = try g.where(try g.less(diff, try g.scalar(@floatFromInt(window), .float32)), try g.scalar(0, .float32), off);
    return g.where(try g.less(diff, try g.scalar(0, .float32)), off, near);
}
