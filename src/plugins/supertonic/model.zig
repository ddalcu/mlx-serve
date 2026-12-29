//! Single-utterance Supertonic 3. Channels last throughout. The text and
//! latent masks are all ones because no sequences are padded for batching.
const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const ops = @import("../../mlx/ops.zig");
const gelu = @import("../../sdk/blocks/mlp/gelu.zig").geluErf;
const load = @import("../../sdk/weights/load.zig");
const quant = @import("../../sdk/quant/params.zig");
const A = ops.Array;
const G = ops.Graph;
const shape = ops.shape;
const Str = []const u8;
const a = std.heap.c_allocator;
const vec = "ttl.vector_field.";

const Layer = struct {
    w: *const load.Weights,
    prefix: Str,
    fn find(l: Layer, suffix: Str) ?A {
        var buf: [192]u8 = undefined;
        const key = std.fmt.bufPrint(&buf, "{s}{s}", .{ l.prefix, suffix }) catch return null;
        return l.w.get(key);
    }
    fn get(l: Layer, suffix: Str) !A {
        return l.find(suffix) orelse error.MissingWeight;
    }
    fn at(l: Layer, buf: *[144]u8, comptime fmt: Str, args: anytype) Layer {
        return .{ .w = l.w, .prefix = std.fmt.bufPrint(buf, "{s}" ++ fmt, .{l.prefix} ++ args) catch unreachable };
    }
    fn lin(l: Layer, g: *G, x: A, comptime name: Str) !A {
        const w = try l.get(name ++ ".weight");
        const b = l.find(name ++ ".bias");
        if (ops.dtype(w) != .uint32) return g.linear(x, w, b);
        const scales = try l.get(name ++ ".scales");
        const sh = shape(x);
        const q = quant.affineParamsFromGeometry(w, scales, @intCast(sh[sh.len - 1])) orelse return error.UnsupportedQuant;
        const y = try g.qmm(x, w, scales, try l.get(name ++ ".biases"), @intCast(q.group_size), @intCast(q.bits));
        return if (b) |bias| g.add(y, bias) else y;
    }
    fn norm(l: Layer, g: *G, x: A, comptime name: Str) !A {
        return g.layerNorm(x, try l.get(name ++ ".weight"), try l.get(name ++ ".bias"), 1e-6);
    }
    fn block(l: Layer, parent: *G, x: A, dilation: c_int, comptime causal: bool) !A {
        var g = parent.scope();
        defer g.deinit();
        const dw = if (causal) "dwconv.net" else "dwconv";
        const w = try l.get(dw ++ ".weight");
        if (shape(w).len != 3 or shape(w)[1] != (if (causal) @as(c_int, 7) else 5)) return error.BadWeight;
        const pad = (shape(w)[1] - 1) * dilation;
        const right = if (causal) 0 else @divExact(pad, 2);
        const p = try edge(&g, x, pad - right, right);
        const h = try g.add(try g.conv1d(p, w, 1, 0, dilation, shape(x)[2]), try l.get(dw ++ ".bias"));
        const u = try l.lin(&g, try l.norm(&g, h, "norm.norm"), "pwconv1");
        const v = try l.lin(&g, try gelu(&g, u), "pwconv2");
        return parent.keep(try g.add(x, try g.mul(v, try l.get("gamma"))));
    }
};

fn edge(g: *G, x: A, left: c_int, right: c_int) !A {
    const n = shape(x)[1];
    const first = try g.repeat(try g.sliceAxis(x, 1, 0, 1), left, 1);
    if (right == 0) return g.concat(&.{ first, x }, 1);
    const last = try g.repeat(try g.sliceAxis(x, 1, n - 1, n), right, 1);
    return g.concat(&.{ first, x, last }, 1);
}

fn prelu(g: *G, x: A, slope: A) !A {
    return g.where(try g.less(x, try g.scalar(0, .float32)), try g.mul(x, slope), x);
}

// The text encoders use a learned relative key and value for each offset
// -4 ... +4. A tenth, zero, column represents everything outside the window.
const Relative = struct {
    keys: A,
    values: A,
    fn init(g: *G, len: c_int) !Relative {
        const r = try g.arange(0, @floatFromInt(len), 1, .int32);
        const i = try g.reshape(r, &.{ len, 1 });
        const four = try g.scalar(4, .int32);
        const k = try g.add(try g.sub(r, i), four);
        const v = try g.add(i, try g.arange(-4, 5, 1, .int32));
        return .{ .keys = try bounded(g, k, 9, len, len), .values = try bounded(g, v, len, len, 9) };
    }
    fn bounded(g: *G, x: A, end: c_int, h: c_int, w: c_int) !A {
        const max = try g.scalar(@floatFromInt(end), .int32);
        const safe = try g.where(try g.less(x, try g.scalar(0, .int32)), max, try g.minimum(x, max));
        return g.reshape(safe, &.{ 1, 1, h, w });
    }
    fn attention(r: Relative, g: *G, l: Layer, x: A, heads: c_int) !A {
        if (shape(x).len != 3 or @mod(shape(x)[2], heads) != 0) return error.BadWeight;
        const d = @divExact(shape(x)[2], heads);
        const q = try g.mulScalar(try g.splitHeads(try l.lin(g, x, "conv_q"), heads, d), 1 / @sqrt(@as(f32, @floatFromInt(d))));
        const k = try g.splitHeads(try l.lin(g, x, "conv_k"), heads, d);
        const v = try g.splitHeads(try l.lin(g, x, "conv_v"), heads, d);
        const dots = try g.matmul(q, try g.transpose(k, &.{ 0, 1, 3, 2 }));
        const rel = try g.matmul(q, try g.transpose(try l.get("emb_rel_k"), &.{ 0, 2, 1 }));
        const scores = try g.add(dots, try g.takeAlong(try g.padAxis(rel, 3, 0, 1), r.keys, 3));
        const weights = try g.softmax(scores, -1, true);
        const local = try g.takeAlong(try g.padAxis(weights, 3, 0, 1), r.values, 3);
        const sum = try g.add(try g.matmul(weights, v), try g.matmul(local, try l.get("emb_rel_v")));
        return l.lin(g, try g.mergeHeads(sum), "conv_o");
    }
};

fn encodeText(g: *G, l: Layer, ids: A, comptime duration: bool) !A {
    var x = try g.take(try l.get("text_embedder.char_embedder.weight"), ids, 0);
    if (duration) x = try g.concat(&.{ try l.get("sentence_token"), x }, 1);
    for (0..6) |i| {
        var buf: [144]u8 = undefined;
        const block = l.at(&buf, "convnext.convnext.{d}.", .{i});
        x = try block.block(g, x, if (duration) 1 else @as(c_int, 1) << @intCast(i / 2), false);
    }
    const residual = x;
    const rel = try Relative.init(g, shape(x)[1]);
    for (0..if (duration) 2 else 4) |i| {
        var buf: [144]u8 = undefined;
        var c = g.scope();
        defer c.deinit();
        const h = try rel.attention(&c, l.at(&buf, "attn_encoder.attn_layers.{d}.", .{i}), x, if (duration) 2 else 4);
        const y = try l.at(&buf, "attn_encoder.norm_layers_1.{d}.", .{i}).norm(&c, try c.add(x, h), "norm");
        const ff = l.at(&buf, "attn_encoder.ffn_layers.{d}.", .{i});
        const up = try c.maximum(try ff.lin(&c, y, "conv_1"), try c.scalar(0, .float32));
        const down = try ff.lin(&c, up, "conv_2");
        x = try g.keep(try l.at(&buf, "attn_encoder.norm_layers_2.{d}.", .{i}).norm(&c, try c.add(y, down), "norm"));
    }
    x = try g.add(x, residual);
    return if (duration) l.lin(g, try g.sliceAxis(x, 1, 0, 1), "proj_out.net") else x;
}

const Rotation = struct {
    sin: A,
    cos: A,
    fn init(g: *G, n: c_int, theta: A) !Rotation {
        const indices = try g.reshape(try g.arange(0, @floatFromInt(n), 1, .float32), &.{ n, 1 });
        const phase = try g.mul(try g.mulScalar(indices, 1 / @as(f32, @floatFromInt(n))), theta);
        return .{ .sin = try g.sin(phase), .cos = try g.cos(phase) };
    }
    fn apply(r: Rotation, g: *G, x: A) !A {
        const half = @divExact(shape(x)[3], 2);
        const lo = try g.sliceAxis(x, 3, 0, half);
        const hi = try g.sliceAxis(x, 3, half, 2 * half);
        const y = try g.sub(try g.mul(lo, r.cos), try g.mul(hi, r.sin));
        const z = try g.add(try g.mul(lo, r.sin), try g.mul(hi, r.cos));
        return g.concat(&.{ y, z }, 3);
    }
};

const KV = struct {
    k: A,
    v: A,
    fn init(g: *G, l: Layer, key: A, value: A, rot: ?Rotation) !KV {
        const h: c_int = if (rot != null) 8 else 2;
        const kp = try l.lin(g, key, "W_key.linear");
        if (shape(kp).len != 3 or @mod(shape(kp)[2], h) != 0) return error.BadWeight;
        const d = @divExact(shape(kp)[2], h);
        const k = try g.splitHeads(kp, h, d);
        return .{ .k = if (rot) |r| try r.apply(g, k) else try g.tanh(k), .v = try g.splitHeads(try l.lin(g, value, "W_value.linear"), h, d) };
    }
    fn apply(kv: KV, g: *G, l: Layer, x: A, rot: ?Rotation) !A {
        const sh = shape(kv.k);
        const q = try g.splitHeads(try l.lin(g, x, "W_query.linear"), sh[1], sh[3]);
        const out = try g.sdpa(if (rot) |r| try r.apply(g, q) else q, kv.k, kv.v, 1.0 / 16.0, .none);
        return l.lin(g, try g.mergeHeads(out), "out_fc.linear");
    }
};

fn prompt(g: *G, l: Layer, text: A, key: A, style: A) !A {
    var query = text;
    for (1..3) |i| {
        var buf: [144]u8 = undefined;
        const at = l.at(&buf, "attention{d}.", .{i});
        const kv = try KV.init(g, at, key, style, null);
        query = try g.add(text, try kv.apply(g, at, query, null));
    }
    return l.norm(g, query, "norm.norm");
}

// Conditioning is shared across all Euler steps. The first batch element
// carries the requested voice and text, the other carries the learned nulls.
const Conditions = struct {
    text: [4]KV,
    style: [4]KV,
    rot: Rotation,
    fn init(g: *G, l: Layer, text: A, key: A, style: A, frames: c_int) !Conditions {
        const theta = try l.get("vector_field.main_blocks.3.attn.theta");
        const text_rot = try Rotation.init(g, shape(text)[1], theta);
        const off = try g.broadcast(try l.get("uncond_masker.text_special_token"), shape(text));
        const pair = try g.concat(&.{ text, off }, 0);
        const keys = try g.concat(&.{ key, try l.get("uncond_masker.style_key_special_token") }, 0);
        const values = try g.concat(&.{ style, try l.get("uncond_masker.style_value_special_token") }, 0);
        var result = Conditions{ .text = undefined, .style = undefined, .rot = try Rotation.init(g, frames, theta) };
        for (0..4) |i| {
            var buf: [144]u8 = undefined;
            result.text[i] = try KV.init(g, l.at(&buf, "vector_field.main_blocks.{d}.attn.", .{6 * i + 3}), pair, pair, text_rot);
            result.style[i] = try KV.init(g, l.at(&buf, "vector_field.main_blocks.{d}.attention.", .{6 * i + 5}), keys, values, null);
        }
        return result;
    }
};

fn advance(g: *G, l: Layer, z: A, cond: *const Conditions, step: usize, steps: usize) !A {
    const dt = 1 / @as(f32, @floatFromInt(steps));
    const phase = try g.mulScalar(try l.get("freq"), 1000 * dt * @as(f32, @floatFromInt(step)));
    const t = try l.lin(g, try g.concat(&.{ try g.sin(phase), try g.cos(phase) }, 1), "time_encoder.mlp.0.linear");
    const mish = try g.mul(t, try g.tanh(try g.log(try g.addScalar(try g.exp(t), 1))));
    const time = try l.lin(g, mish, "time_encoder.mlp.2.linear");
    const input = try l.lin(g, z, "proj_in.net");
    var x = try g.concat(&.{ input, input }, 0);
    var buf: [144]u8 = undefined;
    for (0..4) |i| {
        const base = i * 6;
        for (0..4) |j| {
            x = try l.at(&buf, "main_blocks.{d}.convnext.{d}.", .{ base, j }).block(g, x, @as(c_int, 1) << @intCast(j), false);
        }
        x = try g.add(x, try l.at(&buf, "main_blocks.{d}.", .{base + 1}).lin(g, time, "linear.linear"));
        x = try l.at(&buf, "main_blocks.{d}.convnext.0.", .{base + 2}).block(g, x, 1, false);
        const th = try cond.text[i].apply(g, l.at(&buf, "main_blocks.{d}.attn.", .{base + 3}), x, cond.rot);
        x = try l.at(&buf, "main_blocks.{d}.", .{base + 3}).norm(g, try g.add(x, th), "norm.norm");
        x = try l.at(&buf, "main_blocks.{d}.convnext.0.", .{base + 4}).block(g, x, 1, false);
        const sh = try cond.style[i].apply(g, l.at(&buf, "main_blocks.{d}.attention.", .{base + 5}), x, null);
        x = try l.at(&buf, "main_blocks.{d}.", .{base + 5}).norm(g, try g.add(x, sh), "norm.norm");
    }
    for (0..4) |i| x = try l.at(&buf, "last_convnext.convnext.{d}.", .{i}).block(g, x, 1, false);
    const v = try l.lin(g, x, "proj_out.net");
    const on = try g.mulScalar(try g.sliceAxis(v, 0, 0, 1), 4);
    const off = try g.mulScalar(try g.sliceAxis(v, 0, 1, 2), 3);
    return g.add(z, try g.mulScalar(try g.sub(on, off), dt));
}

fn decode(g: *G, l: Layer, z: A) !A {
    const lat = try g.transpose(try g.reshape(z, &.{ 1, -1, 24, 6 }), &.{ 0, 1, 3, 2 });
    const raw = try g.mulScalar(try g.reshape(lat, &.{ 1, -1, 24 }), 4);
    const x = try g.add(try g.mul(raw, try l.get("latent_std")), try l.get("latent_mean"));
    var buf: [144]u8 = undefined;
    const d = l.at(&buf, "decoder.", .{});
    var h = try g.add(try g.conv1d(try edge(g, x, 6, 0), try d.get("embed.weight"), 1, 0, 1, 1), try d.get("embed.bias"));
    for ([_]c_int{ 1, 2, 4, 1, 2, 4, 1, 1, 1, 1 }, 0..) |dilation, i| {
        var name: [144]u8 = undefined;
        h = try d.at(&name, "convnext.{d}.", .{i}).block(g, h, dilation, true);
    }
    const var_eps = try g.addScalar(try d.get("final_norm.norm.running_var"), 1e-5);
    const gain = try g.mul(try g.rsqrt(var_eps), try d.get("final_norm.norm.weight"));
    const centered = try g.sub(h, try d.get("final_norm.norm.running_mean"));
    h = try g.add(try g.mul(centered, gain), try d.get("final_norm.norm.bias"));
    const n = shape(h)[1];
    const p = try edge(g, h, 2, 0);
    const taps = try g.concat(&.{ try g.sliceAxis(p, 1, 0, n), try g.sliceAxis(p, 1, 1, n + 1), h }, 2);
    const head = try d.lin(g, taps, "head.layer1.net");
    return g.contiguous(try d.lin(g, try prelu(g, head, try d.get("head.slope")), "head.layer2"));
}

fn uniform(state: *u32) f64 {
    state.* = state.* *% 1664525 +% 1013904223;
    return (@as(f64, @floatFromInt(state.*)) + 0.5) / 4294967296.0;
}
fn noise(g: *G, frames: c_int, seed: u32) !A {
    const data = try a.alloc(f32, 144 * @as(usize, @intCast(frames)));
    defer a.free(data);
    var state = seed;
    var i: usize = 0;
    while (i < data.len) : (i += 2) {
        const r = @sqrt(-2 * @log(uniform(&state)));
        const phase = 2 * std.math.pi * uniform(&state);
        data[i] = @floatCast(r * @cos(phase));
        data[i + 1] = @floatCast(r * @sin(phase));
    }
    return g.transpose(try g.fromSlice(f32, data, &.{ 1, 144, frames }), &.{ 0, 2, 1 });
}

pub const Model = struct {
    w: load.Weights,
    stream: ops.Stream,
    tokenizer: []u8,
    fn layer(self: *const Model, comptime prefix: Str) Layer {
        return .{ .w = &self.w, .prefix = prefix };
    }
    pub fn init(path: Str, stream: ops.Stream) !Model {
        const io = std.Io.Threaded.global_single_threaded.io();
        var dir = try std.Io.Dir.cwd().openDir(io, path, .{});
        defer dir.close(io);
        const json = try dir.readFileAlloc(io, "config.json", a, .limited(64 << 10));
        defer a.free(json);
        const options = try std.json.parseFromSlice(struct { version: u32 }, a, json, .{ .ignore_unknown_fields = true });
        defer options.deinit();
        if (options.value.version != 3) return error.UnsupportedConfig;
        const tokenizer = try dir.readFileAlloc(io, "tokenizer.bin", a, .limited(2 << 20));
        errdefer a.free(tokenizer);
        if (tokenizer.len < offset_bytes or tokenizer.len % 2 != 0) return error.BadTokenizer;
        var w = try load.loadWeightsFile(a, path, "model.safetensors");
        errdefer w.deinit();
        var g = G.init(a, stream);
        defer g.deinit();
        var it = w.map.valueIterator();
        while (it.next()) |v| {
            switch (ops.dtype(v.*)) {
                .float32, .uint32 => {},
                .float16, .bfloat16 => {
                    const f = try g.astype(v.*, .float32);
                    _ = mlx.mlx_array_free(v.*);
                    v.* = g.escape(f);
                },
                else => return error.BadWeight,
            }
        }
        const model = Model{ .w = w, .stream = stream, .tokenizer = tokenizer };
        const dp = try model.layer("dp.sentence_encoder.").get("text_embedder.char_embedder.weight");
        const te = try model.layer("ttl.text_encoder.").get("text_embedder.char_embedder.weight");
        if (shape(dp).len != 2 or shape(te).len != 2 or shape(te)[0] != shape(dp)[0]) return error.BadWeight;
        for (std.mem.bytesAsSlice(u16, tokenizer[offset_bytes..])) |id| if (id >= shape(dp)[0]) return error.BadTokenizer;
        return model;
    }
    pub fn deinit(e: *Model) void {
        e.w.deinit();
        a.free(e.tokenizer);
    }
    const offset_bytes = 65537 * 4;
    fn tokens(e: *const Model, g: *G, input: Str, lang: Str) !A {
        const offsets = std.mem.bytesAsSlice(u32, e.tokenizer[0..offset_bytes]);
        const data = std.mem.bytesAsSlice(u16, e.tokenizer[offset_bytes..]);
        var buf: [512]i32 = undefined;
        var len: usize = 0;
        const s = std.mem.trim(u8, input, " \n\t\r");
        if (s.len == 0) return error.EmptyText;
        const end = if (std.mem.indexOfScalar(u8, ".!?", s[s.len - 1]) == null) "." else "";
        const parts = [_]Str{ "<", lang, ">", s, end, "</", lang, ">" };
        var space = false;
        for (parts) |part| {
            const view = try std.unicode.Utf8View.init(part);
            var it = view.iterator();
            while (it.nextCodepoint()) |cp| {
                const ws = cp <= 32;
                if (space and ws) continue;
                space = ws;
                if (cp > 65535) continue;
                const c = switch (cp) {
                    0...32 => ' ',
                    0x2018, 0x2019 => '\'',
                    0x201c, 0x201d => '"',
                    0x2013, 0x2014 => '-',
                    0x15e => 'Ș',
                    0x15f => 'ș',
                    0x162 => 'Ț',
                    0x163 => 'ț',
                    else => cp,
                };
                const lo = offsets[c];
                const hi = offsets[c + 1];
                if (hi < lo or hi > data.len) return error.BadTokenizer;
                for (data[lo..hi]) |id| {
                    if (len >= buf.len) return error.TextTooLong;
                    buf[len] = id;
                    len += 1;
                }
            }
        }
        if (len == 0) return error.EmptyText;
        return g.fromSlice(i32, buf[0..len], &.{ 1, @intCast(len) });
    }
    pub fn synth(e: *const Model, input: Str, lang: Str, voice: Str, seed: u32, speed: f32, progress: anytype) ![]f32 {
        var g = G.init(a, e.stream);
        defer g.deinit();
        var buf: [144]u8 = undefined;
        if (voice.len != 2 or (voice[0] != 'F' and voice[0] != 'M') or voice[1] < '1' or voice[1] > '5') return error.InvalidVoice;
        const speaker = e.layer("").at(&buf, "voices.{s}.", .{voice});
        const dp = speaker.find("style_dp") orelse return error.InvalidVoice;
        const style = speaker.find("style_ttl") orelse return error.InvalidVoice;
        const ids = try e.tokens(&g, input, lang);
        const predictor = e.layer("dp.predictor.");
        const encoded = try encodeText(&g, e.layer("dp.sentence_encoder."), ids, true);
        const features = try g.concat(&.{ encoded, try g.reshape(dp, &.{ 1, 1, -1 }) }, 2);
        const hidden = try predictor.lin(&g, features, "layers.0");
        const active = try prelu(&g, hidden, try predictor.get("activation.weight"));
        const duration = try g.exp(try predictor.lin(&g, active, "layers.1"));
        try ops.eval(duration);
        if (mlx.mlx_array_size(duration) != 1) return error.BadWeight;
        const seconds = (mlx.mlx_array_data_float32(duration) orelse return error.BadDuration)[0] / speed;
        if (!(seconds > 0 and seconds <= 45)) return error.BadDuration;
        const length: usize = @intFromFloat(seconds * 44100);
        const frames: c_int = @intCast((length + 3071) / 3072);
        if (frames == 0) return error.BadDuration;
        const text = try encodeText(&g, e.layer("ttl.text_encoder."), ids, false);
        const ttl = e.layer("ttl.");
        const key = try ttl.get("style_encoder.style_token_layer.style_key");
        const conditioned = try prompt(&g, e.layer("ttl.speech_prompted_text_encoder."), text, key, style);
        const cond = try Conditions.init(&g, ttl, conditioned, key, style, frames);
        var z = try noise(&g, frames, seed);
        for (0..8) |step| {
            if (progress.cancelled()) return error.Cancelled;
            var c = g.scope();
            defer c.deinit();
            z = try g.keep(try advance(&c, e.layer(vec), z, &cond, step, 8));
            try ops.eval(z);
        }
        if (progress.cancelled()) return error.Cancelled;
        const pcm = try decode(&g, e.layer("ae."), z);
        try ops.eval(pcm);
        if (mlx.mlx_array_size(pcm) < length) return error.BadFrame;
        const samples = (mlx.mlx_array_data_float32(pcm) orelse return error.BadFrame)[0..length];
        for (samples) |v| if (!std.math.isFinite(v)) return error.BadFrame;
        return a.dupe(f32, samples);
    }
};
