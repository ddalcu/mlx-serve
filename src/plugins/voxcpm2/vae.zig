//! Causal audio VAE. Four 640-sample encoder frames are one patch. The 48 kHz
//! decoder expands each frame by 1,920 and the odd stride leaves an eight-sample tail.
const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const ops = @import("../../mlx/ops.zig");
const abi = @import("../../abi/media.zig");
const config = @import("config.zig");
const Binder = @import("weights.zig").Binder;
const A = ops.Array;
const G = ops.Graph;
const enc_patch = 2560;
const dec_patch = 7680;
const chunk = 16;
// Six input taps and the three dilated 7-tap residuals at each scale fit
// inside 32 frames of decoder history and 20,480 samples of encoder history.
const history = 8;

pub fn boundary(progress: ?*const abi.Progress) !void {
    if (progress) |p| if (p.boundary(p.ctx)) return error.Cancelled;
}

const Conv = struct {
    w: A,
    b: A,
    fn bind(b: Binder, p: []const u8, out: c_int, k: c_int, in: c_int) !Conv {
        return .{ .w = try b.tensor(p, "weight", &.{ out, k, in }, .float32), .b = try b.tensor(p, "bias", &.{out}, .float32) };
    }

    fn apply(c: Conv, g: *G, x: A, stride: c_int, dilation: c_int) !A {
        const sh = ops.shape(c.w);
        const left = if (stride > 1) stride + @mod(stride, 2) else (sh[1] - 1) * dilation;
        const input = if (left == 0) x else try g.padAxis(x, 1, left, 0);
        const groups = @divExact(ops.shape(x)[2], sh[2]);
        return g.add(try g.conv1d(input, c.w, stride, 0, dilation, groups), c.b);
    }
};

fn snake(g: *G, x: A, alpha: A) !A {
    const scale = try g.div(try g.scalar(1, .float32), try g.addScalar(alpha, 1e-9));
    // Power and square round differently before the encoder casts to BF16.
    const sine = try g.sin(try g.mul(alpha, x));
    return g.add(x, try g.mul(scale, try g.call(mlx.mlx_power, .{ sine, try g.scalar(2, .float32) })));
}

const Unit = struct {
    a: A,
    b: A,
    first: Conv,
    last: Conv,
    fn bind(b: Binder, p: []const u8, d: c_int) !Unit {
        return .{
            .a = try b.tensor(p, "snake1.alpha", &.{ 1, 1, d }, .float32),
            .b = try b.tensor(p, "snake2.alpha", &.{ 1, 1, d }, .float32),
            .first = try .bind(b, try b.key("{s}.conv1", .{p}), d, 7, 1),
            .last = try .bind(b, try b.key("{s}.conv2", .{p}), d, 1, d),
        };
    }
    fn apply(self: Unit, parent: *G, x: A, dilation: c_int) !A {
        var g = parent.scope();
        defer g.deinit();
        const h = try self.first.apply(&g, try snake(&g, x, self.a), 1, dilation);
        const out = try self.last.apply(&g, try snake(&g, h, self.b), 1, 1);
        return parent.keep(try g.add(x, out));
    }
};

const Block = struct {
    units: [3]Unit,
    conv: Conv,
    alpha: A,
    scale: A = .{},
    bias: A = .{},

    fn bind(b: Binder, comptime decoder: bool, i: usize, d: c_int, stride: c_int) !Block {
        const side = if (decoder) "decoder" else "encoder";
        const p = try b.key("audio_vae.{s}.blocks.layers.{d}", .{ side, i });
        const next = if (decoder) @divExact(d, 2) else d * 2;
        var res: Block = .{
            .units = undefined,
            .alpha = try b.tensor(p, "snake.alpha", &.{ 1, 1, d }, .float32),
            .conv = try .bind(b, try b.key("{s}.{s}", .{ p, if (decoder) "conv_t" else "conv" }), next, 2 * stride, d),
        };
        for (&res.units, 1..) |*unit, j| unit.* = try .bind(b, try b.key("{s}.res{d}", .{ p, j }), if (decoder) next else d);
        if (decoder) {
            const cond = try b.key("audio_vae.decoder.sr_cond_layers.{d}", .{i});
            res.scale = try b.tensor(cond, "scale_embed.weight", &.{ 4, d }, .float32);
            res.bias = try b.tensor(cond, "bias_embed.weight", &.{ 4, d }, .float32);
        }
        return res;
    }

    fn apply(self: *const Block, parent: *G, in: A, comptime decoder: bool, stride: c_int) !A {
        var g = parent.scope();
        defer g.deinit();
        var x = in;
        if (decoder) {
            // 48 kHz is in the uppermost sample-rate bucket at every stage.
            x = try g.add(try g.mul(x, try g.sliceAxis(self.scale, 0, 3, 4)), try g.sliceAxis(self.bias, 0, 3, 4));
            const up = try g.convTranspose1d(try snake(&g, x, self.alpha), self.conv.w, stride, 0, 1, @mod(stride, 2), 1);
            x = try g.add(try g.sliceAxis(up, 1, 0, ops.shape(up)[1] - stride), self.conv.b);
        }
        for (self.units, [_]c_int{ 1, 3, 9 }) |unit, dilation| x = try unit.apply(&g, x, dilation);
        if (!decoder) x = try self.conv.apply(&g, try snake(&g, x, self.alpha), stride, 1);
        return parent.keep(x);
    }
};

pub const Vae = struct {
    input: Conv,
    down: [4]Block,
    mu: Conv,
    depth: Conv,
    mix: Conv,
    up: [6]Block,
    alpha: A,
    output: Conv,

    pub fn bind(b: Binder, cfg: config.Config) !Vae {
        const v = cfg.audio_vae_config;
        const e: c_int = v.encoder_dim;
        const d: c_int = v.decoder_dim;
        var self: Vae = .{
            .input = try .bind(b, "audio_vae.encoder.conv_in", e, 7, 1),
            .down = undefined,
            .mu = try .bind(b, "audio_vae.encoder.fc_mu", 64, 3, e * 16),
            .depth = try .bind(b, "audio_vae.decoder.conv_in.layers.0", 64, 7, 1),
            .mix = try .bind(b, "audio_vae.decoder.conv_in.layers.1", d, 1, 64),
            .up = undefined,
            .alpha = try b.tensor("audio_vae.decoder", "snake_out.alpha", &.{ 1, 1, @divExact(d, 64) }, .float32),
            .output = try .bind(b, "audio_vae.decoder.conv_out", 1, 7, @divExact(d, 64)),
        };
        for (&self.down, config.enc_rates, 0..) |*block, r, i| block.* = try .bind(b, false, i, e << @intCast(i), r);
        for (&self.up, config.dec_rates, 0..) |*block, r, i| block.* = try .bind(b, true, i, d >> @intCast(i), r);
        return self;
    }

    pub fn encode(self: *const Vae, parent: *G, samples: []const f32, progress: ?*const abi.Progress) !A {
        const count = (samples.len + enc_patch - 1) / enc_patch;
        var outputs: std.ArrayList(A) = .empty;
        defer outputs.deinit(parent.a);
        var start: usize = 0;
        while (start < count) : (start += chunk) {
            var g = parent.scope();
            defer g.deinit();
            const from = start -| history;
            const end = @min(start + chunk, count);
            const pcm = samples[from * enc_patch .. @min(end * enc_patch, samples.len)];
            const raw = try g.fromSlice(f32, pcm, &.{ 1, @intCast(pcm.len), 1 });
            var x = try self.input.apply(&g, try g.padAxis(raw, 1, 0, @intCast((end - from) * enc_patch - pcm.len)), 1, 1);
            for (&self.down, config.enc_rates) |*block, r| x = try block.apply(&g, x, false, r);
            x = try self.mu.apply(&g, x, 1, 1);
            x = try g.sliceAxis(try g.reshape(x, &.{ -1, 4, 64 }), 0, @intCast(start - from), @intCast(end - from));
            try ops.eval(x);
            try outputs.append(parent.a, try parent.keep(x));
            try boundary(progress);
        }
        return parent.concat(outputs.items, 0);
    }

    pub fn decode(self: *const Vae, parent: *G, patches: A, progress: ?*const abi.Progress) !A {
        const count: usize = @intCast(ops.shape(patches)[0]);
        var outputs: std.ArrayList(A) = .empty;
        defer outputs.deinit(parent.a);
        var start: usize = 0;
        while (start < count) : (start += chunk) {
            var g = parent.scope();
            defer g.deinit();
            const from = start -| history;
            const end = @min(start + chunk, count);
            const part = try g.sliceAxis(patches, 0, @intCast(from), @intCast(end));
            var x = try self.depth.apply(&g, try g.reshape(part, &.{ 1, -1, 64 }), 1, 1);
            x = try self.mix.apply(&g, x, 1, 1);
            for (&self.up, config.dec_rates) |*block, r| x = try block.apply(&g, x, true, r);
            x = try g.tanh(try self.output.apply(&g, try snake(&g, x, self.alpha), 1, 1));
            const complete: c_int = @intCast((end - from) * dec_patch);
            if (ops.shape(x)[1] != complete + 8) return error.InvalidDecoderLength;
            const stop = if (end == count) complete + 8 else complete;
            x = try g.sliceAxis(x, 1, @intCast((start - from) * dec_patch), stop);
            try ops.eval(x);
            try outputs.append(parent.a, try parent.keep(x));
            try boundary(progress);
        }
        return parent.reshape(try parent.concat(outputs.items, 1), &.{-1});
    }
};
