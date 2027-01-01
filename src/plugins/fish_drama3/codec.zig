//! Fish S1 DAC, NTC throughout. See tests/dump_drama3_codec.py for the reference.

const std = @import("std");
const ops = @import("../../mlx/ops.zig");
const mlx = @import("../../mlx/ffi.zig");
const resident = @import("../../sdk/weights/resident.zig");
const abi = @import("../../abi/media.zig");
const Graph = ops.Graph;
const A = ops.Array;
const Allocator = std.mem.Allocator;
const Frame = [10]i32;
const hop = 2048;

// Dividing by sqrt(2) matches mlx-audio. Multiplying by its rounded reciprocal can flip a residual code.
fn gelu(g: *Graph, x: A) !A {
    const cdf = try g.addScalar(try g.erf(try g.div(x, try g.scalar(@sqrt(2.0), .float32))), 1);
    return g.mulScalar(try g.mul(x, cdf), 0.5);
}
const Tensors = @import("../../sdk/testing/tensors.zig").Tensors;
const rates = [_]c_int{ 2, 4, 8, 8 };
const window = 32;

/// The same tensor schema checks a real pack and writes the reduced conformance pack.
const Reader = struct {
    weights: *resident.Weights,
    stream: ops.Stream,

    fn get(r: Reader, key: []const u8, dims: []const c_int) !A {
        const w = r.weights.get(key) orelse return error.MissingCodecWeight;
        if (!std.mem.eql(c_int, ops.shape(w), dims)) return error.BadCodecShape;
        if (ops.dtype(w) != .float32) {
            if (ops.dtype(w) != .bfloat16 and ops.dtype(w) != .float16) return error.BadCodecDtype;
            var g = Graph.init(r.weights.allocator, r.stream);
            defer g.deinit();
            const x = try g.astype(w, .float32);
            try ops.eval(x);
            r.weights.replace(key, g.escape(x));
        }
        return r.weights.get(key).?;
    }

    fn fold(r: Reader, name: []const u8, v: A, gain: A) !A {
        var g = Graph.init(r.weights.allocator, r.stream);
        defer g.deinit();
        const n = ops.shape(v)[0];
        const mag = try g.sqrt(try g.sum(try g.reshape(try power2(&g, v), &.{ n, -1 }), 1, true));
        const w = try g.div(try g.mul(gain, v), try g.reshape(mag, &.{ n, 1, 1 }));
        try ops.eval(w);
        r.weights.replace(name, g.escape(w));
        return r.weights.get(name).?;
    }
};

const Writer = struct {
    tensors: *Tensors,
    fn get(r: Writer, key: []const u8, dims: []const c_int) !A {
        var sh: [3]u64 = undefined;
        for (dims, 0..) |d, i| sh[i] = @intCast(d);
        try r.tensors.rand("{s}", .{key}, sh[0..dims.len], .F32, 0.05);
        return .{};
    }
    fn fold(_: Writer, _: []const u8, _: A, _: A) !A {
        return .{};
    }
};

fn field(r: anytype, p: []const u8, k: []const u8, dims: []const c_int) !A {
    var b: [192]u8 = undefined;
    return r.get(try std.fmt.bufPrint(&b, "{s}.{s}", .{ p, k }), dims);
}

const Conv = struct {
    w: A,
    b: A,

    fn load(r: anytype, p: []const u8, n: c_int, m: c_int, k: c_int, kind: enum { normal, up, raw, proj, depth }) !Conv {
        const sh = [3]c_int{ if (kind == .up) n else m, if (kind == .up) m else if (kind == .depth) 1 else n, k };
        const w = switch (kind) {
            .normal, .up, .proj => blk: {
                const proj = kind == .proj;
                const gain = try field(r, p, if (proj) "weight_g" else "conv.parametrizations.weight.original0", &.{ sh[0], 1, 1 });
                var b: [192]u8 = undefined;
                const name = try std.fmt.bufPrint(&b, "{s}.{s}", .{ p, if (proj) "weight_v" else "conv.parametrizations.weight.original1" });
                break :blk try r.fold(name, try r.get(name, &sh), gain);
            },
            .raw, .depth => try field(r, p, "conv.weight", &sh),
        };
        return .{ .w = w, .b = try field(r, p, if (kind == .proj) "bias" else "conv.bias", &.{m}) };
    }

    fn run(self: Conv, g: *Graph, state: *State, x: A, stride: c_int, dilation: c_int, groups: c_int) !A {
        const left = (ops.shape(self.w)[2] - 1) * dilation + 1 - stride;
        const padded = if (left > 0) try state.context(g, x, left, true) else x;
        const w = try g.transpose(self.w, &.{ 0, 2, 1 });
        return g.add(try g.conv1d(padded, w, stride, 0, dilation, groups), self.b);
    }

    fn up(self: Conv, g: *Graph, state: *State, x: A, stride: c_int) !A {
        const w = try g.transpose(self.w, &.{ 1, 2, 0 });
        const y = try g.convTranspose1d(x, w, stride, 0, 1, 0, 1);
        const valid = ops.shape(x)[1] * stride;
        const length = ops.shape(y)[1];
        if (length == valid) return g.add(y, self.b);
        const carry = state.next();
        var z = try g.sliceAxis(y, 1, 0, valid);
        if (carry.ctx != null) {
            const n = length - valid;
            z = try g.concat(&.{ try g.add(try g.sliceAxis(z, 1, 0, n), carry.*), try g.sliceAxis(z, 1, n, valid) }, 1);
        }
        try State.save(g, carry, try g.sliceAxis(y, 1, valid, length));
        return g.add(z, self.b);
    }
};

/// One independent history per convolution and attention key/value in traversal order.
const State = struct {
    slots: [64]A = @splat(.{}),
    used: usize = 0,
    fn deinit(self: *State) void {
        for (self.slots) |x| if (x.ctx != null) {
            _ = mlx.mlx_array_free(x);
        };
    }
    fn next(self: *State) *A {
        defer self.used += 1;
        return &self.slots[self.used];
    }
    fn save(g: *Graph, slot: *A, tail: A) !void {
        // A slice pins the entire block. Materialize just the overlap.
        const value = try g.addScalar(tail, 0);
        if (slot.ctx != null) _ = mlx.mlx_array_free(slot.*);
        slot.* = g.escape(value);
    }
    fn context(self: *State, g: *Graph, x: A, n: c_int, pad: bool) !A {
        const slot = self.next();
        const y = if (slot.ctx != null) try g.concat(&.{ slot.*, x }, 1) else if (pad) try g.padAxis(x, 1, n, 0) else x;
        const end = ops.shape(y)[1];
        try save(g, slot, try g.sliceAxis(y, 1, @max(0, end - n), end));
        return y;
    }
    fn finish(self: *State, output: A, progress: *const abi.Progress) !void {
        self.slots[self.used] = output;
        defer self.slots[self.used] = .{};
        try ops.evalMany(self.slots[0 .. self.used + 1]);
        if (progress.boundary(progress.ctx)) return error.Cancelled;
    }
};

fn power2(g: *Graph, x: A) !A {
    return g.call(mlx.mlx_power, .{ x, try g.scalar(2, .float32) });
}
fn snake(g: *Graph, x: A, alpha: A) !A {
    const a = try g.reshape(alpha, &.{-1});
    const sin = try g.sin(try g.mul(x, a));
    const inv = try g.div(try g.scalar(1, .float32), try g.addScalar(a, 1e-9));
    return g.add(x, try g.mul(inv, try power2(g, sin)));
}

const Residual = struct {
    a: A,
    b: A,
    conv: Conv,
    point: Conv,
    fn load(r: anytype, p: []const u8, d: c_int) !Residual {
        var buf: [180]u8 = undefined;
        return .{
            .a = try field(r, p, "0.alpha", &.{ 1, d, 1 }),
            .b = try field(r, p, "2.alpha", &.{ 1, d, 1 }),
            .conv = try Conv.load(r, try std.fmt.bufPrint(&buf, "{s}.1", .{p}), d, d, 7, .normal),
            .point = try Conv.load(r, try std.fmt.bufPrint(&buf, "{s}.3", .{p}), d, d, 1, .normal),
        };
    }
    fn run(self: Residual, parent: *Graph, state: *State, x: A, dilation: c_int) !A {
        var g = parent.scope();
        defer g.deinit();
        const h = try self.conv.run(&g, state, try snake(&g, x, self.a), 1, dilation, 1);
        return parent.keep(try g.add(x, try self.point.run(&g, state, try snake(&g, h, self.b), 1, 1, 1)));
    }
};

const Block = struct {
    units: [3]Residual,
    alpha: A,
    conv: Conv,
    fn load(r: anytype, p: []const u8, d: c_int, stride: c_int, up: bool) !Block {
        var b: [180]u8 = undefined;
        var units: [3]Residual = undefined;
        for (&units, 0..) |*unit, i| unit.* = try Residual.load(r, try std.fmt.bufPrint(&b, "{s}.{d}.block", .{ p, i + @as(usize, if (up) 2 else 0) }), d);
        return .{
            .units = units,
            .alpha = try field(r, p, if (up) "0.alpha" else "3.alpha", &.{ 1, if (up) 2 * d else d, 1 }),
            .conv = if (up) try Conv.load(r, try std.fmt.bufPrint(&b, "{s}.1", .{p}), 2 * d, d, stride * 2, .up) else try Conv.load(r, try std.fmt.bufPrint(&b, "{s}.4", .{p}), d, d * 2, stride * 2, .normal),
        };
    }
    fn run(self: *const Block, parent: *Graph, state: *State, x: A, stride: c_int, up: bool) !A {
        var g = parent.scope();
        defer g.deinit();
        var h = if (up) try self.conv.up(&g, state, try snake(&g, x, self.alpha), stride) else x;
        for (self.units, [_]c_int{ 1, 3, 9 }) |unit, d| h = try unit.run(&g, state, h, d);
        if (!up) h = try self.conv.run(&g, state, try snake(&g, h, self.alpha), stride, 1, 1);
        return parent.keep(h);
    }
};

const Sampler = struct {
    conv: Conv,
    dw: Conv,
    norm: A,
    bias: A,
    w1: A,
    b1: A,
    w2: A,
    b2: A,
    gamma: A,
    fn load(r: anytype, p: []const u8, d: c_int) !Sampler {
        var b: [180]u8 = undefined;
        return .{
            .conv = try Conv.load(r, try std.fmt.bufPrint(&b, "{s}.0", .{p}), d, d, 2, .raw),
            .dw = try Conv.load(r, try std.fmt.bufPrint(&b, "{s}.1.dwconv", .{p}), d, d, 7, .depth),
            .norm = try field(r, p, "1.norm.weight", &.{d}),
            .bias = try field(r, p, "1.norm.bias", &.{d}),
            .w1 = try field(r, p, "1.pwconv1.weight", &.{ 4 * d, d }),
            .b1 = try field(r, p, "1.pwconv1.bias", &.{4 * d}),
            .w2 = try field(r, p, "1.pwconv2.weight", &.{ d, 4 * d }),
            .b2 = try field(r, p, "1.pwconv2.bias", &.{d}),
            .gamma = try field(r, p, "1.gamma", &.{d}),
        };
    }
    fn run(self: Sampler, parent: *Graph, state: *State, x: A, up: bool) !A {
        var g = parent.scope();
        defer g.deinit();
        const h = if (up) try self.conv.up(&g, state, x, 2) else try self.conv.run(&g, state, x, 2, 1, 1);
        const n = try self.dw.run(&g, state, h, 1, 1, ops.shape(h)[2]);
        const a = try g.layerNorm(n, self.norm, self.bias, 1e-6);
        const b = try gelu(&g, try g.linear(a, self.w1, self.b1));
        return parent.keep(try g.add(h, try g.mul(self.gamma, try g.linear(b, self.w2, self.b2))));
    }
};

const Layer = struct {
    qkv: A,
    out: A,
    attnNorm: A,
    attnScale: A,
    w1: A,
    w2: A,
    w3: A,
    ffnNorm: A,
    ffnScale: A,

    fn load(r: anytype, p: []const u8, d: c_int) !Layer {
        return .{
            .qkv = try field(r, p, "attention.wqkv.weight", &.{ 3 * d, d }),
            .out = try field(r, p, "attention.wo.weight", &.{ d, d }),
            .attnNorm = try field(r, p, "attention_norm.weight", &.{d}),
            .attnScale = try field(r, p, "attention_layer_scale.gamma", &.{d}),
            .ffnNorm = try field(r, p, "ffn_norm.weight", &.{d}),
            .ffnScale = try field(r, p, "ffn_layer_scale.gamma", &.{d}),
            .w1 = try field(r, p, "feed_forward.w1.weight", &.{ 3 * d, d }),
            .w2 = try field(r, p, "feed_forward.w2.weight", &.{ d, 3 * d }),
            .w3 = try field(r, p, "feed_forward.w3.weight", &.{ 3 * d, d }),
        };
    }
    fn run(l: Layer, parent: *Graph, state: *State, x: A, mask: A, freqs: A, keep: c_int) !A {
        var g = parent.scope();
        defer g.deinit();
        const d = ops.shape(x)[2];
        const qkv = try g.linear(try norm(&g, x, l.attnNorm), l.qkv, null);
        const total = ops.shape(freqs)[1];
        const q = try rotate(&g, try g.sliceAxis(qkv, 2, 0, d), try g.sliceAxis(freqs, 1, total - ops.shape(x)[1], total));
        const k = try rotate(&g, try state.context(&g, try g.sliceAxis(qkv, 2, d, 2 * d), keep, false), freqs);
        const v = try state.context(&g, try g.sliceAxis(qkv, 2, 2 * d, 3 * d), keep, false);
        const heads = @divExact(d, 64);
        const att = try g.sdpa(try g.splitHeads(q, heads, 64), try g.splitHeads(k, heads, 64), try g.splitHeads(v, heads, 64), 0.125, .{ .array = mask });
        const h = try g.add(x, try g.mul(l.attnScale, try g.linear(try g.mergeHeads(att), l.out, null)));
        const z = try norm(&g, h, l.ffnNorm);
        const ff = try g.mul(try g.silu(try g.linear(z, l.w1, null)), try g.linear(z, l.w3, null));
        return parent.keep(try g.add(h, try g.mul(l.ffnScale, try g.linear(ff, l.w2, null))));
    }
};

fn norm(g: *Graph, x: A, w: A) !A {
    const inv = try g.rsqrt(try g.addScalar(try g.mean(try g.square(x), -1, true), 1e-5));
    return g.mul(try g.mul(x, inv), w);
}

/// The table in a converted pack can differ from regenerated RoPE values.
fn rotate(g: *Graph, x: A, freqs: A) !A {
    const sh = ops.shape(x);
    const v = try g.reshape(x, &.{ 1, sh[1], -1, 32, 2 });
    const re = try g.sliceAxis(v, 4, 0, 1);
    const im = try g.sliceAxis(v, 4, 1, 2);
    const cos = try g.sliceAxis(freqs, 4, 0, 1);
    const sin = try g.sliceAxis(freqs, 4, 1, 2);
    const a = try g.sub(try g.mul(re, cos), try g.mul(im, sin));
    const b = try g.add(try g.mul(re, sin), try g.mul(im, cos));
    return g.reshape(try g.concat(&.{ a, b }, 4), sh);
}

fn Transformer(comptime n: usize) type {
    return struct {
        layers: [n]Layer,
        final: A,
        freqs: A,
        const keep = if (n == 4) 511 else 127;
        fn load(r: anytype, p: []const u8, d: c_int) !@This() {
            var layers: [n]Layer = undefined;
            var b: [180]u8 = undefined;
            for (&layers, 0..) |*layer, i| layer.* = try Layer.load(r, try std.fmt.bufPrint(&b, "{s}.layers.{d}", .{ p, i }), d);
            return .{ .layers = layers, .final = try field(r, p, "norm.weight", &.{d}), .freqs = try field(r, p, "freqs_cis", &.{ if (n == 4) 16384 else 4096, 32, 2 }) };
        }
        fn run(self: *const @This(), parent: *Graph, state: *State, x: A, pos: c_int) !A {
            var g = parent.scope();
            defer g.deinit();
            const len = ops.shape(x)[1];
            const cached = @min(keep, pos);
            // Once the stream fills the table, rebase both Q and the unrotated cached K.
            const end = @min(pos + len, ops.shape(self.freqs)[0]);
            const freq = try g.reshape(try g.sliceAxis(self.freqs, 0, end - cached - len, end), &.{ 1, len + cached, 1, 32, 2 });
            const rows = try g.reshape(try g.arange(@floatFromInt(cached), @floatFromInt(cached + len), 1, .float32), &.{ len, 1 });
            const cols = try g.arange(0, @floatFromInt(cached + len), 1, .float32);
            const delta = try g.sub(rows, cols);
            const valid = try g.call(mlx.mlx_logical_and, .{ try g.greater(delta, try g.scalar(-1, .float32)), try g.less(delta, try g.scalar(keep + 1, .float32)) });
            const mask = try g.where(valid, try g.scalar(0, .float32), try g.scalar(-1e9, .float32));
            var h = x;
            for (self.layers) |l| h = try l.run(&g, state, h, mask, freq, keep);
            return parent.keep(try norm(&g, h, self.final));
        }
    };
}

const Book = struct {
    table: A,
    input: Conv,
    out: Conv,
    fn load(r: anytype, p: []const u8, d: c_int, n: c_int) !Book {
        var b: [180]u8 = undefined;
        return .{
            .table = try field(r, p, "codebook.weight", &.{ n, 8 }),
            .input = try Conv.load(r, try std.fmt.bufPrint(&b, "{s}.in_proj", .{p}), d, 8, 1, .proj),
            .out = try Conv.load(r, try std.fmt.bufPrint(&b, "{s}.out_proj", .{p}), 8, d, 1, .proj),
        };
    }
    fn unit(g: *Graph, x: A) !A {
        const mag = try g.sqrt(try g.sum(try power2(g, x), -1, true));
        return g.div(x, try g.maximum(mag, try g.scalar(1e-12, .float32)));
    }
    fn nearest(book: Book, g: *Graph, x: A) !A {
        const enc = try unit(g, try g.reshape(x, &.{ -1, 8 }));
        const code = try unit(g, book.table);
        const dot = try g.linear(enc, code, null);
        const cn = try g.transpose(try g.sum(try power2(g, code), 1, true), &.{ 1, 0 });
        const en = try g.sum(try power2(g, enc), 1, true);
        const dist = try g.add(try g.sub(en, try g.mulScalar(dot, 2)), cn);
        return g.astype(try g.argmax(try g.neg(dist), 1, true), .int32);
    }
};

const Network = struct {
    enc: Conv,
    enc_blocks: [4]Block,
    enc_transformer: Transformer(4),
    enc_alpha: A,
    enc_out: Conv,
    down: [2]Sampler,
    pre: Transformer(8),
    books: [10]Book,
    post: Transformer(8),
    up: [2]Sampler,
    dec: Conv,
    dec_blocks: [4]Block,
    dec_alpha: A,
    dec_out: Conv,

    fn load(r: anytype, d: c_int, width: c_int) !Network {
        var b: [180]u8 = undefined;
        var net: Network = undefined;
        var e = @divExact(d, 16);
        var m = width;
        net.enc = try Conv.load(r, "encoder.block.0", 1, e, 7, .normal);
        net.dec = try Conv.load(r, "decoder.model.0", d, m, 7, .normal);
        for (0..4) |i| {
            net.enc_blocks[i] = try Block.load(r, try std.fmt.bufPrint(&b, "encoder.block.{d}.block", .{i + 1}), e, rates[i], false);
            e *= 2;
            m = @divExact(m, 2);
            net.dec_blocks[i] = try Block.load(r, try std.fmt.bufPrint(&b, "decoder.model.{d}.block", .{i + 1}), m, rates[3 - i], true);
        }
        net.enc_transformer = try Transformer(4).load(r, "encoder.block.4.block.5", d);
        net.enc_alpha = try field(r, "encoder.block.5", "alpha", &.{ 1, d, 1 });
        net.enc_out = try Conv.load(r, "encoder.block.6", d, d, 3, .normal);
        net.dec_alpha = try field(r, "decoder.model.5", "alpha", &.{ 1, m, 1 });
        net.dec_out = try Conv.load(r, "decoder.model.6", m, 1, 7, .normal);
        for (0..2) |i| {
            net.down[i] = try Sampler.load(r, try std.fmt.bufPrint(&b, "quantizer.downsample.{d}", .{i}), d);
            net.up[i] = try Sampler.load(r, try std.fmt.bufPrint(&b, "quantizer.upsample.{d}", .{i}), d);
        }
        net.pre = try Transformer(8).load(r, "quantizer.pre_module", d);
        net.post = try Transformer(8).load(r, "quantizer.post_module", d);
        net.books[0] = try Book.load(r, "quantizer.semantic_quantizer.quantizers.0", d, 4096);
        for (1..10) |i| net.books[i] = try Book.load(r, try std.fmt.bufPrint(&b, "quantizer.quantizer.quantizers.{d}", .{i - 1}), d, 1024);
        return net;
    }

    fn encode(net: *const Network, parent: *Graph, state: *State, samples: []const f32, pos: c_int) !A {
        var g = parent.scope();
        defer g.deinit();
        const x = try g.fromSlice(f32, samples, &.{ 1, @intCast(samples.len), 1 });
        const padded = try g.padAxis(x, 1, 0, @intCast((hop - samples.len % hop) % hop));
        var h = try net.enc.run(&g, state, padded, 1, 1, 1);
        for (&net.enc_blocks, rates) |*block, stride| h = try block.run(&g, state, h, stride, false);
        h = try net.enc_transformer.run(&g, state, h, pos * 4);
        h = try net.enc_out.run(&g, state, try snake(&g, h, net.enc_alpha), 1, 1, 1);
        for (net.down) |down| h = try down.run(&g, state, h, false);
        h = try net.pre.run(&g, state, h, pos);
        var codes: [10]A = undefined;
        for (net.books, 0..) |book, i| {
            const z = try book.input.run(&g, state, h, 1, 1, 1);
            codes[i] = try book.nearest(&g, z);
            const value = try g.transpose(try g.take(book.table, codes[i], 0), &.{ 1, 0, 2 });
            const q = try g.add(z, try g.sub(value, z));
            h = try g.sub(h, try book.out.run(&g, state, q, 1, 1, 1));
        }
        return parent.keep(try g.contiguous(try g.concat(&codes, 1)));
    }

    fn decode(net: *const Network, parent: *Graph, state: *State, frames: []const Frame, pos: c_int) !A {
        var g = parent.scope();
        defer g.deinit();
        const ids = try g.fromSlice(i32, std.mem.bytesAsSlice(i32, std.mem.sliceAsBytes(frames)), &.{ 1, @intCast(frames.len), 10 });
        var sem: A = undefined;
        var rest: A = undefined;
        for (net.books, 0..) |book, i| {
            const idx: c_int = @intCast(i);
            const raw = try g.reshape(try g.sliceAxis(ids, 2, idx, idx + 1), &.{ 1, -1 });
            const cap = try g.adopt(mlx.mlx_array_new_int(ops.shape(book.table)[0] - 1));
            const bounded = try g.minimum(try g.maximum(raw, try g.adopt(mlx.mlx_array_new_int(0))), cap);
            const x = try book.out.run(&g, state, try g.take(book.table, bounded, 0), 1, 1, 1);
            if (i == 0) sem = x else if (i == 1) rest = x else rest = try g.add(rest, x);
        }
        var h = try net.post.run(&g, state, try g.add(sem, rest), pos);
        for (net.up) |up| h = try up.run(&g, state, h, true);
        h = try net.dec.run(&g, state, h, 1, 1, 1);
        for (&net.dec_blocks, 0..) |*block, i| h = try block.run(&g, state, h, rates[3 - i], true);
        return parent.keep(try g.contiguous(try g.tanh(try net.dec_out.run(&g, state, try snake(&g, h, net.dec_alpha), 1, 1, 1))));
    }
};

pub fn tiny(a: Allocator) ![]const u8 {
    var t = Tensors.init(a, 107);
    _ = try Network.load(Writer{ .tensors = &t }, 64, 32);
    return t.bytes();
}

pub const Codec = struct {
    w: resident.Weights,
    s: ops.Stream,
    net: Network,
    pub fn init(_: std.Io, a: Allocator, dir: []const u8, s: ops.Stream) !Codec {
        var w = try resident.loadWeightsFile(a, dir, "codec.safetensors");
        errdefer w.deinit();
        const first = w.get("quantizer.post_module.norm.weight") orelse return error.MissingCodecWeight;
        const dims = ops.shape(first);
        if (dims.len != 1 or (dims[0] != 1024 and dims[0] != 64)) return error.BadCodecShape;
        const d = dims[0];
        const net = try Network.load(Reader{ .weights = &w, .stream = s }, d, if (d == 1024) 1536 else 32);
        return .{ .w = w, .s = s, .net = net };
    }
    pub fn deinit(self: *Codec) void {
        self.w.deinit();
    }
    pub fn encode(self: *Codec, a: Allocator, samples: []const f32, progress: *const abi.Progress) ![]Frame {
        if (samples.len == 0 or samples.len > 4096 * hop) return error.InvalidReferenceLength;
        const out = try a.alloc(Frame, std.math.divCeil(usize, samples.len, hop) catch unreachable);
        errdefer a.free(out);
        var state = State{};
        defer state.deinit();
        var offset: usize = 0;
        while (offset < out.len) : (offset += window) {
            var g = Graph.init(self.w.allocator, self.s);
            defer g.deinit();
            state.used = 0;
            const frames = try self.net.encode(&g, &state, samples[offset * hop .. @min(samples.len, (offset + window) * hop)], @intCast(offset));
            try state.finish(frames, progress);
            const dst = std.mem.bytesAsSlice(i32, std.mem.sliceAsBytes(out[offset..@min(out.len, offset + window)]));
            if (mlx.mlx_array_size(frames) != dst.len) return error.BadCodecShape;
            @memcpy(dst, mlx.mlx_array_data_int32(frames).?[0..dst.len]);
        }
        return out;
    }
    pub fn decode(self: *Codec, a: Allocator, frames: []const Frame, progress: *const abi.Progress) ![]f32 {
        var stream = Stream{};
        defer stream.deinit();
        return stream.decode(self, a, frames, progress);
    }
};

/// Keep one per utterance, including all of a long text's turns.
pub const Stream = struct {
    state: State = .{},
    pos: c_int = 0,
    pub fn deinit(self: *Stream) void {
        self.state.deinit();
    }
    pub fn decode(self: *Stream, codec: *Codec, a: Allocator, frames: []const Frame, progress: *const abi.Progress) ![]f32 {
        const out = try a.alloc(f32, try std.math.mul(usize, frames.len, hop));
        errdefer a.free(out);
        const state = &self.state;
        var offset: usize = 0;
        while (offset < frames.len) : (offset += window) {
            var g = Graph.init(codec.w.allocator, codec.s);
            defer g.deinit();
            state.used = 0;
            const end = @min(frames.len, offset + window);
            const pcm = try codec.net.decode(&g, state, frames[offset..end], self.pos);
            self.pos = @min(4096, self.pos + @as(c_int, @intCast(end - offset)));
            try state.finish(pcm, progress);
            const dst = out[offset * hop .. end * hop];
            if (mlx.mlx_array_size(pcm) != dst.len) return error.BadCodecShape;
            @memcpy(dst, mlx.mlx_array_data_float32(pcm).?[0..dst.len]);
        }
        return out;
    }
};

const testing = std.testing;

test "fish_drama3 codec: reference audio codes and cross-window PCM match mlx-audio" {
    const pack = std.mem.span(std.c.getenv("DRAMA3_MODEL") orelse return error.SkipZigTest);
    const dir = std.mem.span(std.c.getenv("DRAMA3_CODEC_FIXTURE") orelse return error.SkipZigTest);
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = testing.allocator;
    var oracle = try resident.loadWeightsFile(a, dir, "codec_oracle.safetensors");
    defer oracle.deinit();
    const audio = oracle.get("audio").?;
    const frames = oracle.get("frames").?;
    const pcm = oracle.get("pcm").?;
    try ops.evalMany(&.{ audio, frames, pcm });
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var codec = try Codec.init(testing.io, a, pack, s);
    defer codec.deinit();
    const Sink = struct {
        fn report(_: ?*anyopaque, _: abi.Str, _: u32, _: u32) callconv(.c) void {}
        fn boundary(_: ?*anyopaque) callconv(.c) bool {
            return false;
        }
    };
    const progress = abi.Progress{ .ctx = null, .report = Sink.report, .boundary = Sink.boundary };
    const want = std.mem.bytesAsSlice(Frame, std.mem.sliceAsBytes(mlx.mlx_array_data_int32(frames).?[0..mlx.mlx_array_size(frames)]));
    const got = try codec.encode(a, mlx.mlx_array_data_float32(audio).?[0..mlx.mlx_array_size(audio)], &progress);
    defer a.free(got);
    try testing.expectEqual(want.len, got.len);
    const decoded = try codec.decode(a, want, &progress);
    defer a.free(decoded);
    try testing.expectEqual(mlx.mlx_array_size(pcm), decoded.len);
    var dot: f64 = 0;
    var gg: f64 = 0;
    var ww: f64 = 0;
    for (decoded, mlx.mlx_array_data_float32(pcm).?[0..decoded.len]) |g, w| {
        dot += @as(f64, g) * w;
        gg += @as(f64, g) * g;
        ww += @as(f64, w) * w;
    }
    const cos = dot / @sqrt(gg * ww);
    const ratio = @sqrt(gg / ww);
    var matches: usize = 0;
    for (got, want) |g, w| for (g, w) |x, y| {
        matches += @intFromBool(x == y);
    };
    std.debug.print("codec: {d}/{d} codes, waveform cosine={d} RMS ratio={d}\n", .{ matches, got.len * 10, cos, ratio });
    try testing.expect(cos > 0.999 and @abs(ratio - 1) < 0.01);
    try testing.expectEqual(got.len * 10, matches);
}

test "fish_drama3 codec: arbitrary streaming cuts retain history, encode and decode both poll" {
    const a = testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "codec.safetensors", .data = try tiny(arena.allocator()) });
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = buf[0..try tmp.dir.realPath(testing.io, &buf)];
    const cpu = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(cpu);
    var codec = try Codec.init(testing.io, a, path, cpu);
    defer codec.deinit();
    const Hooks = struct {
        fn report(_: ?*anyopaque, _: abi.Str, _: u32, _: u32) callconv(.c) void {}
        fn boundary(ctx: ?*anyopaque) callconv(.c) bool {
            return ctx != null;
        }
    };
    var p = abi.Progress{ .ctx = null, .report = Hooks.report, .boundary = Hooks.boundary };
    const ids = [_]Frame{ @splat(0), @splat(4095), @splat(3) };
    const whole = try codec.decode(a, &ids, &p);
    defer a.free(whole);
    try testing.expectEqual(3 * hop, whole.len);
    var stream = Stream{};
    defer stream.deinit();
    for (0..ids.len) |i| {
        const piece = try stream.decode(&codec, a, ids[i..][0..1], &p);
        defer a.free(piece);
        for (piece, whole[i * hop ..][0..hop]) |x, y| try testing.expectApproxEqAbs(y, x, 0.00001);
    }
    p.ctx = &codec;
    try testing.expectError(error.Cancelled, codec.decode(a, &ids, &p));
    try testing.expectError(error.Cancelled, codec.encode(a, whole, &p));
}
