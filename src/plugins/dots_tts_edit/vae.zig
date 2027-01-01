//! 48 kHz AudioVAE. All stages are causal except the two five-tap convolutions at latent rate.
const std = @import("std");
const ops = @import("../../mlx/ops.zig");
const weights = @import("weights.zig");
const config = @import("config.zig");
const Progress = @import("../../abi/media.zig").Progress;
const Linear = weights.Linear;
const Reader = weights.Reader;
const G = ops.Graph;
const A = ops.Array;

const Conv = struct {
    w: A,
    b: ?A,

    fn load(r: Reader, in: i32, out: i32, k: i32, bias: bool) !Conv {
        return .{ .w = try r.get("weight", &.{ out, in, k }), .b = if (bias) try r.get("bias", &.{out}) else null };
    }

    fn run(c: Conv, parent: *G, x: A, stride: i32, dilation: i32) !A {
        var g = parent.scope();
        defer g.deinit();
        const w = try g.transpose(c.w, &.{ 0, 2, 1 });
        const pad = (ops.shape(w)[1] - 1) * dilation;
        const y = if (dilation == 0) try g.conv1d(x, w, 1, 2, 1, 1) else try g.conv1d(if (pad == 0) x else try g.padAxis(x, 1, pad, 0), w, stride, 0, dilation, 1);
        return parent.keep(if (c.b) |b| try g.add(y, b) else y);
    }
};

const Lstm = struct {
    ih: A,
    hh: A,
    bi: A,
    bh: A,

    fn run(l: Lstm, parent: *G, x: A, p: *const Progress) !A {
        var g = parent.scope();
        defer g.deinit();
        const h = ops.shape(x)[2];
        const n: usize = @intCast(ops.shape(x)[1]);
        const inp = try g.linear(x, l.ih, try g.add(l.bi, l.bh));
        const seq = try g.a.alloc(A, n);
        defer g.a.free(seq);
        var hx = try g.zeros(&.{ 1, 1, h }, .float32);
        var cx = hx;
        for (seq, 0..) |*row, i| {
            var step = g.scope();
            defer step.deinit();
            const t: i32 = @intCast(i);
            const gates = try step.add(try step.sliceAxis(inp, 1, t, t + 1), try step.linear(hx, l.hh, null));
            const it = try step.sigmoid(try step.sliceAxis(gates, 2, 0, h));
            const ft = try step.sigmoid(try step.sliceAxis(gates, 2, h, h * 2));
            const gt = try step.tanh(try step.sliceAxis(gates, 2, h * 2, h * 3));
            const ot = try step.sigmoid(try step.sliceAxis(gates, 2, h * 3, h * 4));
            cx = try g.keep(try step.add(try step.mul(ft, cx), try step.mul(it, gt)));
            hx = try g.keep(try step.mul(ot, try step.tanh(cx)));
            row.* = hx;
            if (i % 128 == 127) try weights.poll(p, hx);
        }
        const out = try g.concat(seq, 1);
        try weights.poll(p, out);
        return parent.keep(out);
    }
};

const Bottleneck = struct {
    before: Linear,
    after: Linear,
    layers: []Lstm,
    fn load(r: Reader, n: u32) !Bottleneck {
        const h = 512;
        const layers = try r.a.alloc(Lstm, n);
        const l = try r.at("1.lstm", .{});
        for (layers, 0..) |*cell, i| {
            cell.ih = try l.get(try std.fmt.allocPrint(r.a, "weight_ih_l{d}", .{i}), &.{ 4 * h, h });
            cell.hh = try l.get(try std.fmt.allocPrint(r.a, "weight_hh_l{d}", .{i}), &.{ 4 * h, h });
            cell.bi = try l.get(try std.fmt.allocPrint(r.a, "bias_ih_l{d}", .{i}), &.{4 * h});
            cell.bh = try l.get(try std.fmt.allocPrint(r.a, "bias_hh_l{d}", .{i}), &.{4 * h});
        }
        return .{ .before = try r.linear("0", 128, h, true), .after = try r.linear("2", h, 128, true), .layers = layers };
    }

    fn run(b: Bottleneck, g: *G, x: A, p: *const Progress) !A {
        const start = try b.before.apply(g, x);
        var y = start;
        for (b.layers) |l| y = try l.run(g, y, p);
        return b.after.apply(g, try g.add(y, start));
    }
};

fn leaky(g: *G, x: A, slope: f32) !A {
    return g.maximum(x, try g.mulScalar(x, slope));
}

const Down = struct {
    conv: Conv,
    first: [6]Conv,
    second: [6]Conv,
    fn run(d: *const Down, parent: *G, x: A, stride: i32, p: *const Progress) !A {
        var g = parent.scope();
        defer g.deinit();
        var y = try d.conv.run(&g, x, stride, 1);
        for (d.first, d.second, 0..) |a, b, i| {
            var step = g.scope();
            defer step.deinit();
            const t = try a.run(&step, try leaky(&step, y, 0.01), 1, @as(i32, 1) << @intCast(i));
            const next = try step.add(y, try b.run(&step, try leaky(&step, t, 0.01), 1, 1));
            g.drop(y);
            y = try g.keep(next);
        }
        y = try leaky(&g, y, 0.2);
        try weights.poll(p, y);
        return parent.keep(y);
    }
};

const Snake = struct {
    alpha: A,
    beta: A,
    up: A,
    down: A,

    fn load(r: Reader, ch: i32, fixed: bool) !Snake {
        const n = if (fixed) 1 else ch;
        return .{
            .alpha = try r.get("act.alpha", &.{ch}),
            .beta = try r.get("act.beta", &.{ch}),
            .up = try r.get("upsample.filter", &.{ n, 1, 12 }),
            .down = try r.get("downsample.lowpass.filter", &.{ n, 1, 12 }),
        };
    }

    fn run(s: Snake, g: *G, x: A, p: *const Progress) !A {
        return s.window(g, x, @max(1, @divTrunc(1 << 22, ops.shape(x)[2])), p);
    }

    fn window(s: Snake, parent: *G, x: A, limit: i32, p: *const Progress) !A {
        const len = ops.shape(x)[1];
        if (len <= limit) return s.apply(parent, x);
        var g = parent.scope();
        defer g.deinit();
        const parts = try g.a.alloc(A, @intCast(@divTrunc(len + limit - 1, limit)));
        defer g.a.free(parts);
        for (parts, 0..) |*part, i| {
            const start = @as(i32, @intCast(i)) * limit;
            const stop = @min(start + limit, len);
            // Five samples of upsampling history plus six for the low-pass filter.
            const left = @max(start - 11, 0);
            part.* = try g.sliceAxis(try s.apply(&g, try g.sliceAxis(x, 1, left, stop)), 1, start - left, stop - left);
            try weights.poll(p, part.*);
        }
        return parent.keep(try g.concat(parts, 1));
    }

    fn apply(s: Snake, parent: *G, x: A) !A {
        var g = parent.scope();
        defer g.deinit();
        const t = ops.shape(x)[1];
        const ch = ops.shape(x)[2];
        // Evaluate both phases of the causal 2x resampler together. F32 taps matter here:
        // low-precision grouped convolutions introduce a gain error over the 109 activations.
        const left = try g.expandDims(try g.padAxis(x, 1, 5, 0), 2);
        const up = try filter(&g, left, s.up, true, t);
        const z = try g.reshape(try g.mulScalar(up, 2), &.{ 1, 2 * t, ch });
        const alpha = try g.exp(s.alpha);
        const beta = try g.addScalar(try g.exp(s.beta), 1e-9);
        const act = try g.add(z, try g.div(try g.square(try g.sin(try g.mul(z, alpha))), beta));
        const pad = try g.repeat(try g.sliceAxis(act, 1, 0, 1), 11, 1);
        const padded = try g.concat(&.{ pad, try g.sliceAxis(act, 1, 0, 2 * t - 1) }, 1);
        const pairs = try g.reshape(padded, &.{ 1, t + 5, 2, ch });
        return parent.keep(try g.sum(try filter(&g, pairs, s.down, false, t), 2, false));
    }

    fn filter(parent: *G, x: A, w: A, upward: bool, t: i32) !A {
        var g = parent.scope();
        defer g.deinit();
        const taps = try g.transpose(try g.reshape(w, &.{ -1, 6, 2 }), &.{ 1, 2, 0 });
        var sum: A = .{};
        for (0..6) |idx| {
            const i: i32 = @intCast(idx);
            const offset = if (upward) 5 - i else i;
            const v = try g.sliceAxis(x, 1, offset, offset + t);
            const product = try g.mul(v, try g.sliceAxis(taps, 0, i, i + 1));
            sum = if (i == 0) product else try g.add(sum, product);
        }
        return parent.keep(sum);
    }
};

const Residual = struct {
    act: [6]Snake,
    conv: [6]Conv,
    fn run(r: *const Residual, parent: *G, x: A, p: *const Progress) !A {
        var g = parent.scope();
        defer g.deinit();
        var y = x;
        for ([_]i32{ 1, 3, 5 }, 0..) |d, i| {
            var step = g.scope();
            defer step.deinit();
            const j = i * 2;
            const t = try r.conv[j].run(&step, try r.act[j].run(&step, y, p), 1, d);
            const z = try r.conv[j + 1].run(&step, try r.act[j + 1].run(&step, t, p), 1, 1);
            const next = try step.add(y, z);
            if (i != 0) g.drop(y);
            y = try g.keep(next);
        }
        return parent.keep(y);
    }
};

const Up = struct {
    w: A,
    b: A,
    res: [3]Residual,
    fn run(u: *const Up, parent: *G, x: A, stride: i32, p: *const Progress) !A {
        var g = parent.scope();
        defer g.deinit();
        const up = try g.convTranspose1d(x, try g.transpose(u.w, &.{ 1, 2, 0 }), stride, 0, 1, 0, 1);
        const y = try g.add(try g.sliceAxis(up, 1, 0, ops.shape(x)[1] * stride), u.b);
        g.drop(up);
        var sum = try u.res[0].run(&g, y, p);
        for (u.res[1..]) |*r| {
            var step = g.scope();
            defer step.deinit();
            const next = try step.add(sum, try r.run(&step, y, p));
            g.drop(sum);
            sum = try g.keep(next);
        }
        const out = try g.mulScalar(sum, 1.0 / 3.0);
        try weights.poll(p, out);
        return parent.keep(out);
    }
};

pub const Codec = struct {
    enc_pre: Conv,
    down: [6]Down,
    enc_post: Conv,
    enc: Bottleneck,
    pre: Conv,
    post: Conv,
    dec: Bottleneck,
    dec_pre: Conv,
    up: [6]Up,
    act: Snake,
    dec_post: Conv,
    pub fn load(r: Reader, c: config.Config) !Codec {
        const v = c.root.vocoder;
        const e = try r.at("audio_encoder.generator", .{});
        const d = try r.at("decoder", .{});
        const ch = v.downsample_channels;
        var net: Codec = undefined;
        net.enc_pre = try Conv.load(try e.at("0.layer", .{}), 1, ch[0], 3, true);
        for (&net.down, v.downsample_rates, 0..) |*stage, rate, i| {
            stage.conv = try Conv.load(try e.at("{d}.layer", .{2 + 3 * i}), ch[i], ch[i + 1], 2 * rate, true);
            for (0..6) |j| {
                const b = try e.at("{d}.layers.{d}", .{ 3 + 3 * i, j });
                stage.first[j] = try Conv.load(try b.at("2", .{}), ch[i + 1], ch[i + 1], 3, true);
                stage.second[j] = try Conv.load(try b.at("5", .{}), ch[i + 1], ch[i + 1], 3, true);
            }
        }
        net.enc_post = try Conv.load(try e.at("20.layer", .{}), ch[6], 128, 5, true);
        net.enc = try Bottleneck.load(try r.at("enc_mi_layer", .{}), v.mi_num_layers);
        net.pre = try Conv.load(try r.at("pre_proj", .{}), 128, 256, 1, true);
        net.post = try Conv.load(try r.at("post_proj", .{}), 128, 128, 1, true);
        net.dec = try Bottleneck.load(try r.at("dec_mi_layer", .{}), v.mi_num_layers);
        var width = v.upsample_initial_channel;
        net.dec_pre = try Conv.load(try d.at("conv_pre", .{}), 128, width, 5, true);
        for (&net.up, config.rates, 0..) |*stage, rate, i| {
            const next = @divExact(width, 2);
            const up = try d.at("ups.{d}.0", .{i});
            stage.w = try up.get("weight", &.{ width, next, rate * 2 });
            stage.b = try up.get("bias", &.{next});
            for (&stage.res, [_]i32{ 3, 7, 11 }, 0..) |*b, k, j| {
                const path = try d.at("resblocks.{d}", .{i * 3 + j});
                for (0..6) |id| {
                    b.act[id] = try Snake.load(try path.at("activations.{d}", .{id}), next, true);
                    b.conv[id] = try Conv.load(try path.at("convs{d}.{d}", .{ id % 2 + 1, id / 2 }), next, next, k, true);
                }
            }
            width = next;
        }
        net.act = try Snake.load(try d.at("activation_post", .{}), width, false);
        net.dec_post = try Conv.load(try d.at("conv_post", .{}), width, 1, 7, false);
        return net;
    }

    pub fn encode(net: *const Codec, parent: *G, pcm: []const f32, p: *const Progress) !A {
        var g = parent.scope();
        defer g.deinit();
        const input = try g.fromSlice(f32, pcm, &.{ 1, @intCast(pcm.len), 1 });
        const raw = try net.enc_pre.run(&g, input, 1, 1);
        var x = try leaky(&g, raw, 0.2);
        g.drop(raw);
        for (&net.down, 0..) |*stage, i| {
            const y = try stage.run(&g, x, config.rates[5 - i], p);
            g.drop(x);
            x = y;
        }
        const y = try net.enc.run(&g, try net.enc_post.run(&g, x, 1, 0), p);
        return parent.keep(try net.pre.run(&g, y, 1, 1));
    }

    pub fn decode(net: *const Codec, parent: *G, latents: A, p: *const Progress) !A {
        var g = parent.scope();
        defer g.deinit();
        const y = try net.dec.run(&g, try net.post.run(&g, latents, 1, 1), p);
        var x = try net.dec_pre.run(&g, y, 1, 0);
        for (&net.up, config.rates) |*stage, rate| {
            const z = try stage.run(&g, x, rate, p);
            g.drop(x);
            x = z;
        }
        const wave = try net.dec_post.run(&g, try net.act.run(&g, x, p), 1, 1);
        return parent.keep(try g.contiguous(try g.maximum(try g.minimum(wave, try g.scalar(1, .float32)), try g.scalar(-1, .float32))));
    }
};

test "dots_tts_edit alias-free SnakeBeta has the same phase at every window boundary" {
    const stream = @import("../../mlx/ffi.zig").mlx_default_cpu_stream_new();
    defer _ = @import("../../mlx/ffi.zig").mlx_stream_free(stream);
    var g = G.init(std.testing.allocator, stream);
    defer g.deinit();
    const x = try g.reshape(try g.arange(0, 136, 1, .float32), &.{ 1, 68, 2 });
    const taps = try g.mulScalar(try g.reshape(try g.arange(0, 12, 1, .float32), &.{ 1, 1, 12 }), 0.001);
    const a = try g.ones(&.{2}, .float32);
    const s = Snake{ .up = taps, .down = taps, .alpha = a, .beta = a };
    const p = struct {
        fn boundary(_: ?*anyopaque) callconv(.c) bool {
            return false;
        }
        fn report(_: ?*anyopaque, _: @import("../../abi/media.zig").Str, _: u32, _: u32) callconv(.c) void {}
    };
    const got = try s.window(&g, x, 17, &.{ .ctx = null, .boundary = p.boundary, .report = p.report });
    const diff = try g.max(try g.reshape(try g.abs(try g.sub(got, try s.apply(&g, x))), &.{-1}), 0, false);
    try ops.eval(diff);
    try std.testing.expect(@import("../../mlx/ffi.zig").mlx_array_data_float32(diff).?[0] < 1e-6);
}
