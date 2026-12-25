//! Streaming Phonon. The two causal transformers have independent KV histories.
//! Mimi also carries the left edge of each convolution from frame to frame.
const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const ops = @import("../../mlx/ops.zig");
const compiled = @import("../../sdk/bases/blocks/compiled.zig");
const gelu = @import("../../sdk/blocks/mlp/gelu.zig");
const load = @import("../../sdk/weights/load.zig");
const Tokenizer = @import("text.zig").Tokenizer;
const A = ops.Array;
const G = ops.Graph;
const shape = ops.shape;
const Weights = load.Weights;
const Allocator = std.mem.Allocator;
const Str = []const u8;
const gpa = std.heap.c_allocator;
const conditions = "flow_lm.condition_provider.conditioners.";
const net = "flow_lm.flow_net.";

const Config = struct {
    languages: []const Str = &.{"en"},
    flow_lm: struct {
        d_model: u16,
        attn_dim: ?u16 = null,
        num_kv_heads: ?u8 = null,
        num_layers: u8,
        num_heads: u8,
        n_bins: u32,
        ldim: u16,
        flow_depth: u8,
        flow_type: enum { lsd, drifting, pointwise } = .lsd,
        max_period: f32 = 10000,
        gelu: enum { erf, tanh } = .erf,
    },
    mimi: struct {
        ratios: []const u16,
        dimension: u16,
        transformer_d_model: ?u16 = null,
        n_residual_layers: u8 = 1,
        transformer_num_layers: u8,
        transformer_num_heads: u8,
        transformer_context: u16,
        transformer_max_period: f32 = 10000,
        sample_rate: u32,
        frame_rate: f32,
        gelu: enum { erf, tanh } = .erf,
    },
    conditioners: []const struct {
        name: Str,
        lut: ?struct { possible_values: []const Str, default_value: ?Str = null } = null,
        continuous: ?struct { dim: u16 } = null,
    } = &.{},
    lsd_decode_steps: u8 = 1,
    eos_threshold: f32 = 4,
    fn validate(c: Config) !void {
        const f = c.flow_lm;
        const m = c.mimi;
        const kv = f.num_kv_heads orelse f.num_heads;
        const attn = f.attn_dim orelse f.d_model;
        const dec = m.transformer_d_model orelse m.dimension;
        if (f.d_model == 0 or f.d_model > 1024 or f.num_heads == 0 or attn == 0 or attn > 2048 or attn % (2 * @as(usize, f.num_heads)) != 0 or kv == 0 or f.num_heads % kv != 0 or
            f.num_layers == 0 or f.num_layers > 12 or f.n_bins == 0 or f.n_bins > 256000 or f.ldim == 0 or f.ldim > 256 or f.flow_depth > 16 or (f.flow_type == .lsd and c.lsd_decode_steps != 1) or
            m.transformer_num_heads == 0 or m.dimension == 0 or m.dimension > 1024 or dec == 0 or dec > 1024 or dec % (2 * @as(usize, m.transformer_num_heads)) != 0 or m.n_residual_layers != 1 or
            m.transformer_num_layers > 8 or m.transformer_context < 2 or m.ratios.len > 5 or m.ratios.len == 0 or m.frame_rate != 12.5 or m.sample_rate != 24000) return error.UnsupportedConfig;
        var n: usize = 1920;
        for (m.ratios) |r| {
            if (r < 2 or n % r != 0) return error.UnsupportedConfig;
            n /= r;
        }
    }
};

fn name(comptime fmt: Str, args: anytype, buf: *[192]u8) Str {
    return std.fmt.bufPrint(buf, fmt, args) catch unreachable;
}
// Accept both training and exported tensor names. Rename keys once, leaving the
// frame loop with a single lookup and a single owner of every MLX handle.
fn canonicalize(w: *Weights, a: Allocator) !void {
    const mappings = [_][2]Str{
        .{ "flow_lm.backbone.", "flow_lm.transformer." },
        .{ "flow_lm.flow.", net },
        .{ "flow_lm.conditioner.", conditions ++ "transcript_in_segment." },
        .{ "flow_lm.speaker_proj_weight", conditions ++ "speaker_wavs.output_proj.weight" },
        .{ "mimi.model.", "mimi." },
    };
    const keys = try a.alloc(Str, w.count());
    var it = w.map.keyIterator();
    for (keys) |*k| k.* = it.next().?.*;
    for (keys) |k| for (mappings) |pair| {
        if (!std.mem.startsWith(u8, k, pair[0])) continue;
        const key = try std.mem.concat(w.allocator, u8, &.{ pair[1], k[pair[0].len..] });
        errdefer w.allocator.free(key);
        if (w.map.contains(key)) return error.DuplicateWeight;
        try w.map.put(key, w.get(k).?);
        _ = w.map.remove(k);
        w.allocator.free(k);
        break;
    };
}
fn weight(w: *const Weights, k: Str) !A {
    return w.get(k) orelse error.MissingWeight;
}
const Layer = struct {
    w: *const Weights,
    prefix: Str,
    fn get(self: Layer, suffix: Str) !A {
        var buf: [192]u8 = undefined;
        return weight(self.w, name("{s}{s}", .{ self.prefix, suffix }, &buf));
    }
    fn lin(self: Layer, g: *G, x: A, comptime part: Str, bias: bool) !A {
        return g.linear(x, try self.get(part ++ ".weight"), if (bias) try self.get(part ++ ".bias") else null);
    }
    fn norm(self: Layer, g: *G, x: A, comptime part: Str, eps: f32) !A {
        return g.layerNorm(x, try self.get(part ++ ".weight"), try self.get(part ++ ".bias"), eps);
    }
};

fn retain(g: *G, dst: *A, x: A) void {
    const held = g.escape(x);
    if (dst.ctx != null) _ = mlx.mlx_array_free(dst.*);
    dst.* = held;
}

const Cache = struct {
    slots: [24]A = @splat(.{}),
    offset: c_int = 0,
    fn deinit(c: *Cache) void {
        for (c.slots) |v| if (v.ctx != null) {
            _ = mlx.mlx_array_free(v);
        };
    }
    fn append(c: *Cache, g: *G, i: usize, v: A, limit: c_int) !A {
        const slot = &c.slots[i];
        const all = if (slot.ctx != null) try g.concat(&.{ slot.*, v }, 2) else v;
        const stop = shape(all)[2];
        retain(g, slot, if (limit != 0 and stop >= limit) try g.sliceAxis(all, 2, stop - limit + 1, stop) else all);
        return all;
    }
};

fn transformer(e: *const Model, g: *G, input: A, cache: *Cache, comptime mimi: bool) !A {
    const f = e.cfg.flow_lm;
    const m = e.cfg.mimi;
    const h: c_int = if (mimi) m.transformer_num_heads else f.num_heads;
    const kv: c_int = if (mimi) h else f.num_kv_heads orelse f.num_heads;
    const width: c_int = if (mimi) m.transformer_d_model orelse m.dimension else f.attn_dim orelse f.d_model;
    const d = @divExact(width, h);
    const base = if (mimi) m.transformer_max_period else f.max_period;
    const limit: c_int = if (mimi) m.transformer_context else 0;
    const prefix = if (mimi) "mimi.decoder_transformer.transformer.layers." else "flow_lm.transformer.layers.";
    const count = if (mimi) m.transformer_num_layers else f.num_layers;
    const exact = if (mimi) m.gelu == .erf else f.gelu == .erf;
    const rows = shape(input)[1];
    const keys = rows + if (cache.slots[0].ctx != null) shape(cache.slots[0])[2] else @as(c_int, 0);
    const mask: ops.Mask = if (mimi and keys > limit) blk: {
        const idx = try g.arange(0, @floatFromInt(keys), 1, .int32);
        const pos = try g.reshape(try g.sliceAxis(idx, 0, keys - rows, keys), &.{ rows, 1 });
        const delta = try g.sub(pos, idx);
        const future = try g.less(delta, try g.scalar(0, .int32));
        const past = try g.greater(delta, try g.scalar(@floatFromInt(limit - 1), .int32));
        const zero = try g.scalar(0, .float32);
        const off = try g.scalar(-std.math.inf(f32), .float32);
        break :blk .{ .array = try g.where(future, off, try g.where(past, off, zero)) };
    } else if (rows == 1) .none else .causal;
    var x = input;
    for (0..count) |i| {
        var buf: [192]u8 = undefined;
        const l = Layer{ .w = &e.w, .prefix = name(prefix ++ "{d}.", .{i}, &buf) };
        const qkv = try l.lin(g, try l.norm(g, x, "norm1", 1e-5), "self_attn.in_proj", false);
        if (shape(qkv).len != 3 or shape(qkv)[2] != width + 2 * kv * d) return error.BadWeight;
        // All heads use the same positions. Rotate Q and K together,
        // leaving V untouched. Phonon pairs adjacent channels.
        const heads = try g.splitHeads(qkv, h + 2 * kv, d);
        const qk = try g.sliceAxis(heads, 1, 0, h + kv);
        const rotated = try g.call(mlx.mlx_fast_rope, .{ qk, d, true, mlx.mlx_optional_float.some(base), 1.0, cache.offset, A{} });
        const q = try g.sliceAxis(rotated, 1, 0, h);
        const k = try cache.append(g, 2 * i, try g.sliceAxis(rotated, 1, h, h + kv), limit);
        const v = try cache.append(g, 2 * i + 1, try g.sliceAxis(heads, 1, h + kv, h + 2 * kv), limit);
        const a = try g.sdpa(q, k, v, 1 / @sqrt(@as(f32, @floatFromInt(d))), mask);
        const out = try l.lin(g, try g.mergeHeads(a), "self_attn.out_proj", false);
        x = try g.add(x, if (mimi) try g.mul(out, try l.get("layer_scale_1.scale")) else out);
        const ff = try l.lin(g, try l.norm(g, x, "norm2", 1e-5), "linear1", false);
        const act = if (exact) try e.gelu_op.apply(g, ff) else try gelu.geluTanh(g, ff, .float32, gelu.SQRT_2_PI);
        const y = try l.lin(g, act, "linear2", false);
        x = try g.add(x, if (mimi) try g.mul(y, try l.get("layer_scale_2.scale")) else y);
    }
    cache.offset += shape(input)[1];
    return x;
}

fn timeEmbedding(g: *G, w: *const Weights) !A {
    var t: [2]A = undefined;
    inline for (0..2) |i| {
        const layer = Layer{ .w = w, .prefix = std.fmt.comptimePrint(net ++ "time_embed.{d}.", .{i}) };
        const phase = try g.mulScalar(try layer.get("freqs"), @floatFromInt(i));
        const xy = try g.concat(&.{ try g.cos(phase), try g.sin(phase) }, 0);
        const hidden = try g.silu(try layer.lin(g, xy, "mlp.0", true));
        const v = try layer.lin(g, hidden, "mlp.2", true);
        t[i] = try g.rmsNorm(v, try layer.get("mlp.3.alpha"), 1e-5);
    }
    return g.mulScalar(try g.add(t[0], t[1]), 0.5);
}

fn modulate(g: *G, x: A, params: A) !A {
    if (shape(x).len != 3 or shape(params).len != 3 or shape(params)[2] < 2 * shape(x)[2]) return error.BadWeight;
    const d = shape(x)[2];
    const shift = try g.sliceAxis(params, 2, 0, d);
    const scale = try g.sliceAxis(params, 2, d, 2 * d);
    return g.add(shift, try g.mul(x, try g.addScalar(scale, 1)));
}

fn flow(e: *const Model, g: *G, z: A, noise: A) !A {
    const l = Layer{ .w = &e.w, .prefix = net };
    var y = try l.lin(g, z, "cond_embed", true);
    if (e.time.ctx != null) y = try g.add(y, e.time);
    y = try g.silu(y);
    var x = try l.lin(g, noise, "input_proj", true);
    for (0..e.cfg.flow_lm.flow_depth) |i| {
        var buf: [192]u8 = undefined;
        const r = Layer{ .w = &e.w, .prefix = name(net ++ "res_blocks.{d}.", .{i}, &buf) };
        const p = try r.lin(g, y, "adaLN_modulation.1", true);
        const h = try modulate(g, try r.norm(g, x, "in_ln", 1e-6), p);
        const mlp = try r.lin(g, try g.silu(try r.lin(g, h, "mlp.0", true)), "mlp.2", true);
        const d = shape(x)[2];
        x = try g.add(x, try g.mul(mlp, try g.sliceAxis(p, 2, 2 * d, 3 * d)));
    }
    const p = try l.lin(g, y, "final_layer.adaLN_modulation.1", true);
    const out = try l.lin(g, try modulate(g, try g.layerNorm(x, .{}, .{}, 1e-6), p), "final_layer.linear", true);
    return if (e.cfg.flow_lm.flow_type == .drifting) out else g.add(noise, out);
}

// Keep each elementwise chain to one dispatch across sequence lengths.
fn Activation(comptime op: fn (*G, A) anyerror!A) type {
    return struct {
        closure: compiled.Closure = .{ .ctx = null },
        fn run(stream: *const ops.Stream, in: []const A, out: *[1]A) !void {
            var g = G.init(gpa, stream.*);
            defer g.deinit();
            out[0] = g.escape(try op(&g, in[0]));
        }
        fn init(stream: ops.Stream) @This() {
            return if (mlx.streamOnGpuDevice(stream)) .{ .closure = compiled.compile(ops.Stream, stream, 1, run, true) } else .{};
        }
        fn apply(self: @This(), g: *G, x: A) !A {
            if (self.closure.ctx != null) {
                if (try compiled.apply(g, self.closure, &.{x}, 1)) |out| return out[0];
            }
            return op(g, x);
        }
    };
}

fn elu(g: *G, x: A) !A {
    const zero = try g.scalar(0, .float32);
    return g.add(try g.maximum(x, zero), try g.addScalar(try g.exp(try g.minimum(x, zero)), -1));
}

const State = struct {
    lm: Cache = .{},
    codec: Cache = .{},
    edges: [14]A = @splat(.{}),
    latent: A = .{},
    fn deinit(s: *State) void {
        s.lm.deinit();
        s.codec.deinit();
        for (s.edges) |v| if (v.ctx != null) {
            _ = mlx.mlx_array_free(v);
        };
        if (s.latent.ctx != null) _ = mlx.mlx_array_free(s.latent);
    }

    fn conv(g: *G, l: Layer, comptime part: Str, input: A, edge: ?*A) !A {
        const w = try l.get(part ++ "weight");
        if (shape(w).len != 3 or shape(w)[1] < 1) return error.BadWeight;
        const k = shape(w)[1];
        var x = input;
        if (edge) |p| {
            x = if (p.ctx == null) try g.padAxis(x, 1, k - 1, 0) else try g.concat(&.{ p.*, x }, 1);
            const len = shape(x)[1];
            retain(g, p, try g.sliceAxis(x, 1, len - k + 1, len));
        }
        const y = if (k == 1) try g.linear(x, try g.reshape(w, &.{ shape(w)[0], -1 }), null) else try g.conv1d(x, w, 1, 0, 1, 1);
        return g.add(y, try l.get(part ++ "bias"));
    }

    // Every decoder transpose kernel spans two strides. Keep the second half
    // of its last row for the next frame; the bias is applied after overlap.
    fn overlap(g: *G, y: A, edge: *A, stride: c_int) !A {
        const n = shape(y)[1] - stride;
        const body = try g.sliceAxis(y, 1, 0, n);
        const result = if (edge.ctx == null) body else try g.add(body, try g.padAxis(edge.*, 1, 0, n - stride));
        retain(g, edge, try g.sliceAxis(y, 1, n, n + stride));
        return result;
    }
    fn decode(s: *State, g: *G, e: *const Model) !A {
        const w = &e.w;
        const z = try g.add(try g.mul(s.latent, try weight(w, "flow_lm.emb_std")), try weight(w, "flow_lm.emb_mean"));
        const proj = try weight(w, "mimi.quantizer.output_proj.weight");
        if (shape(proj).len < 2) return error.BadWeight;
        var x = try g.linear(z, try g.reshape(proj, &.{ shape(proj)[0], -1 }), null);
        if (w.get("mimi.upsample.convtr.convtr.weight")) |us| {
            if (shape(us).len != 3 or @mod(shape(us)[2], 2) != 0 or shape(us)[2] == 0) return error.BadWeight;
            const kernel = try g.transpose(us, &.{ 1, 2, 0 });
            x = try overlap(g, try g.mul(x, kernel), &s.edges[0], @divExact(shape(kernel)[1], 2));
        }
        if (w.get("mimi.decoder_transformer.input_proj.weight")) |p| x = try g.linear(x, p, null);
        x = try transformer(e, g, x, &s.codec, true);
        if (w.get("mimi.decoder_transformer.output_proj.0.weight")) |p| x = try g.linear(x, p, null);
        const prefix = "mimi.decoder.model.";
        x = try conv(g, .{ .w = w, .prefix = prefix }, "0.conv.", x, &s.edges[1]);
        for (e.cfg.mimi.ratios, 0..) |stride, i| {
            var buf: [192]u8 = undefined;
            const up = Layer{ .w = w, .prefix = name(prefix ++ "{d}.convtr.", .{3 * i + 2}, &buf) };
            const kernel = try up.get("weight");
            if (shape(kernel).len != 3 or shape(kernel)[1] != 2 * stride) return error.BadWeight;
            const y = try g.convTranspose1d(try e.elu_op.apply(g, x), kernel, stride, 0, 1, 0, 1);
            x = try g.add(try overlap(g, y, &s.edges[2 + 2 * i], stride), try up.get("bias"));
            const r = Layer{ .w = w, .prefix = name(prefix ++ "{d}.block.", .{3 * i + 3}, &buf) };
            const h = try conv(g, r, "1.conv.", try e.elu_op.apply(g, x), &s.edges[3 + 2 * i]);
            x = try g.add(x, try conv(g, r, "3.conv.", try e.elu_op.apply(g, h), null));
        }
        var buf: [192]u8 = undefined;
        return conv(g, .{ .w = w, .prefix = name(prefix ++ "{d}.", .{3 * e.cfg.mimi.ratios.len + 2}, &buf) }, "conv.", try e.elu_op.apply(g, x), &s.edges[13]);
    }
};

fn condition(g: *G, e: *const Model, voice: Str) !A {
    var result = try g.zeros(&.{ 1, 1, e.cfg.flow_lm.d_model }, .float32);
    for (e.cfg.conditioners) |c| {
        if (c.name.len > 64) return error.BadCondition;
        var buf: [192]u8 = undefined;
        const l = Layer{ .w = &e.w, .prefix = name(conditions ++ "{s}.", .{c.name}, &buf) };
        const values = if (c.lut) |lut| blk: {
            if (lut.possible_values.len == 0) return error.BadCondition;
            const target = if (std.mem.eql(u8, c.name, "num_speakers")) "1" else if (isDefault(voice)) blk2: {
                if (lut.default_value) |def| for (lut.possible_values) |v| {
                    if (std.mem.eql(u8, v, def)) break :blk2 v;
                };
                break :blk2 lut.possible_values[0];
            } else voice;
            const idx = for (lut.possible_values, 0..) |id, i| {
                if (std.ascii.eqlIgnoreCase(id, target)) break @as(i32, @intCast(i));
            } else return error.InvalidVoice;
            const table = try l.get("embed.weight");
            if (shape(table).len != 2 or idx >= shape(table)[0]) return error.BadCondition;
            break :blk try g.sliceAxis(table, 0, idx, idx + 1);
        } else if (c.continuous) |cc| blk: {
            if (cc.dim > 4096 or cc.dim % 2 != 0) return error.BadCondition;
            // Zero duration delta: cos(0) followed by sin(0).
            const sh = &[_]c_int{ 1, cc.dim / 2 };
            break :blk try g.concat(&.{ try g.ones(sh, .float32), try g.zeros(sh, .float32) }, 1);
        } else return error.BadCondition;
        const out = if (e.w.get(name(conditions ++ "{s}.output_proj.weight", .{c.name}, &buf))) |p| try g.linear(values, p, null) else values;
        result = try g.add(result, out);
    }
    return result;
}

fn isDefault(v: Str) bool {
    return v.len == 0 or std.mem.eql(u8, v, "default");
}

pub const Model = struct {
    arena: std.heap.ArenaAllocator,
    path: Str,
    w: Weights,
    cfg: Config,
    tok: Tokenizer,
    stream: ops.Stream,
    time: A = .{},
    voice: A = .{},
    primed: Cache = .{},
    sampler: compiled.Closure = .{ .ctx = null },
    gelu_op: Activation(gelu.geluErf) = .{},
    elu_op: Activation(elu) = .{},
    pub fn init(path: Str, stream: ops.Stream) !Model {
        var arena = std.heap.ArenaAllocator.init(gpa);
        errdefer arena.deinit();
        const a = arena.allocator();
        const io = std.Io.Threaded.global_single_threaded.io();
        var dir = try std.Io.Dir.cwd().openDir(io, path, .{});
        defer dir.close(io);
        const json = try dir.readFileAlloc(io, "config.json", a, .limited(256 * 1024));
        const cfg = try std.json.parseFromSliceLeaky(Config, a, json, .{ .ignore_unknown_fields = true });
        try cfg.validate();
        const tok = try Tokenizer.parse(a, try dir.readFileAlloc(io, "tokenizer.json", a, .limited(8 << 20)), cfg.flow_lm.n_bins);
        var w = try load.loadWeightsFile(gpa, path, "model.safetensors");
        errdefer w.deinit();
        try canonicalize(&w, a);
        var g = G.init(gpa, stream);
        defer g.deinit();
        var it = w.map.iterator();
        const tensors = try a.alloc(A, w.count());
        for (tensors) |*arr| {
            const entry = it.next().?;
            const k = entry.key_ptr.*;
            const v = entry.value_ptr;
            if (ops.dtype(v.*) != .float32) retain(&g, v, try g.astype(v.*, .float32));
            // MLX uses channels-last kernels. Reorder once, before the first frame.
            if (std.mem.startsWith(u8, k, "mimi.decoder.model.") and std.mem.endsWith(u8, k, ".weight")) {
                if (shape(v.*).len != 3) return error.BadWeight;
                const order: []const c_int = if (std.mem.endsWith(u8, k, ".convtr.weight")) &.{ 1, 2, 0 } else &.{ 0, 2, 1 };
                retain(&g, v, try g.contiguous(try g.transpose(v.*, order)));
            }
            arr.* = v.*;
        }
        try ops.evalMany(tensors);
        const owned_path = try a.dupe(u8, path);
        var self = Model{ .arena = arena, .path = owned_path, .w = w, .cfg = cfg, .tok = tok, .stream = stream };
        if (cfg.flow_lm.flow_type == .lsd) {
            const t = try timeEmbedding(&g, &w);
            try ops.eval(t);
            self.time = g.escape(t);
        }
        errdefer if (self.time.ctx != null) {
            _ = mlx.mlx_array_free(self.time);
        };
        const has_voice = if (dir.access(io, "default-voice.safetensors", .{})) true else |_| false;
        if (self.speakers() or has_voice) {
            const voice = try self.loadVoice(&g, "default-voice.safetensors");
            try ops.eval(voice);
            self.voice = g.escape(voice);
            errdefer _ = mlx.mlx_array_free(self.voice);
            errdefer self.primed.deinit();
            const h = try transformer(&self, &g, self.voice, &self.primed, false);
            try ops.eval(h);
        }
        self.gelu_op = .init(stream);
        self.elu_op = .init(stream);
        return self;
    }
    fn speakers(e: *const Model) bool {
        return e.w.get(conditions ++ "speaker_wavs.output_proj.weight") != null;
    }
    fn loadVoice(e: *const Model, g: *G, rel: Str) !A {
        var voice = load.loadWeightsFile(gpa, e.path, rel) catch return error.InvalidVoice;
        defer voice.deinit();
        const latent = voice.get("speaker_wavs");
        var v = latent orelse voice.get("emb") orelse voice.get("audio_prompt") orelse return error.InvalidVoice;
        v = try g.astype(v, .float32);
        if (shape(v).len == 2) v = try g.expandDims(v, 0);
        if (shape(v).len != 3 or shape(v)[0] != 1) return error.InvalidVoice;
        if (latent != null) {
            const p = try weight(&e.w, conditions ++ "speaker_wavs.output_proj.weight");
            if (shape(p).len != 2 or shape(v)[1] != shape(p)[1]) return error.InvalidVoice;
            v = try g.linear(try g.transpose(v, &.{ 0, 2, 1 }), p, null);
        }
        if (shape(v)[1] < 1 or shape(v)[1] > 512 or shape(v)[2] != e.cfg.flow_lm.d_model) return error.InvalidVoice;
        if (e.w.get(conditions ++ "speaker_wavs.sink")) |prefix| v = try g.concat(&.{ prefix, v }, 1);
        return v;
    }
    pub fn deinit(e: *Model) void {
        if (e.time.ctx != null) _ = mlx.mlx_array_free(e.time);
        compiled.free(&e.sampler);
        compiled.free(&e.gelu_op.closure);
        compiled.free(&e.elu_op.closure);
        e.primed.deinit();
        if (e.voice.ctx != null) _ = mlx.mlx_array_free(e.voice);
        e.w.deinit();
        e.arena.deinit();
    }

    const Sampler = struct { model: *const Model };
    fn sampleGraph(ptr: *const Sampler, inputs: []const A, out: *[1]A) !void {
        const e = ptr.model;
        var g = G.init(gpa, e.stream);
        defer g.deinit();
        out[0] = g.escape(try flow(e, &g, inputs[0], inputs[1]));
    }
    fn sample(e: *Model, g: *G, z: A, noise: A) !A {
        if (e.sampler.ctx != null) {
            if (try compiled.apply(g, e.sampler, &.{ z, noise }, 1)) |out| return out[0];
        }
        return flow(e, g, z, noise);
    }
    /// One utterance. Only immutable weights and compiled ops are shared.
    pub const Stream = struct {
        arena: std.heap.ArenaAllocator,
        graph: G,
        prompt: A = .{},
        sum: A = .{},
        tokens: []const i32 = &.{},
        ids: []const i32 = &.{},
        temp: f32,
        prng: std.Random.DefaultPrng,
        state: State = .{},
        tail: usize = 0,
        stop: usize = 0,
        index: usize = 0,
        pending: ?Frame = null,

        const Frame = struct {
            pcm: A,
            eos: A,
            fn deinit(frame: Frame) void {
                _ = mlx.mlx_array_free(frame.pcm);
                _ = mlx.mlx_array_free(frame.eos);
            }
        };

        pub fn init(self: *Stream, e: *Model, text: Str, voice: Str, temperature: f32, seed: u64) !void {
            self.* = .{ .arena = .init(gpa), .graph = .init(gpa, e.stream), .temp = temperature, .prng = .init(seed) };
            errdefer self.deinit();
            const a = self.arena.allocator();
            const g = &self.graph;
            var prompt = e.voice;
            if (prompt.ctx == null and !isDefault(voice)) {
                for (e.cfg.conditioners) |c| {
                    if (std.mem.eql(u8, c.name, "voice_name")) break;
                } else return error.InvalidVoice;
            }
            if (prompt.ctx != null and !isDefault(voice)) {
                if (voice.len > 96) return error.InvalidVoice;
                for (voice) |b| if (!std.ascii.isAlphanumeric(b) and b != '_' and b != '-') return error.InvalidVoice;
                prompt = try e.loadVoice(g, try std.fmt.allocPrint(a, "voices/{s}.safetensors", .{voice}));
            }
            const sum = try condition(g, e, voice);
            const tokens = try e.tok.encode(a, text);
            if (e.sampler.ctx == null and mlx.streamOnGpuDevice(e.stream)) e.sampler = compiled.compile(Sampler, .{ .model = e }, 1, sampleGraph, false);

            self.tokens = tokens;
            self.prompt = prompt;
            self.sum = sum;
        }
        pub fn deinit(self: *Stream) void {
            if (self.pending) |frame| frame.deinit();
            self.state.deinit();
            self.graph.deinit();
            self.arena.deinit();
        }
        pub fn tick(self: *Stream, e: *Model, sink: anytype) !bool {
            if (sink.cancelled()) return error.Cancelled;
            const prompt = self.prompt;
            const state = &self.state;
            const use_prefix = prompt.ctx != null and prompt.ctx == e.voice.ctx;
            if (self.index == self.stop) {
                if (self.tokens.len == 0) return false;
                state.deinit();
                state.* = .{};
                const part = e.tok.chunk(self.tokens);
                self.ids = self.tokens[0..part.len];
                self.tokens = self.tokens[part.len..];
                self.index = 0;
                self.stop = (part.len * 25 + 5) / 6 + 25;
                self.tail = part.tail;
                if (use_prefix) {
                    state.lm.offset = e.primed.offset;
                    for (e.primed.slots, &state.lm.slots) |src, *dst| if (src.ctx != null) {
                        dst.* = mlx.mlx_array_new();
                        try mlx.check(mlx.mlx_array_set(dst, src));
                    };
                }
            }
            const frame = self.pending orelse try self.buildFrame(e, use_prefix);
            self.pending = null;
            defer frame.deinit();
            try self.emit(e, frame, sink);
            self.index += 1;
            // Leave one frame on the GPU while the host serves the other speakers.
            // Never cross a chunk boundary or emit before the next cancellation check.
            if (sink.raw and self.index < self.stop and mlx.streamOnGpuDevice(e.stream)) {
                const next = try self.buildFrame(e, use_prefix);
                self.pending = next;
                try ops.asyncMany(&.{ next.pcm, next.eos });
            }
            return self.index < self.stop or self.tokens.len != 0;
        }
        fn buildFrame(self: *Stream, e: *Model, use_prefix: bool) !Frame {
            const state = &self.state;
            const prompt = self.prompt;
            const ids = self.ids;
            const i = self.index;
            const f = e.cfg.flow_lm;
            const lm = Layer{ .w = &e.w, .prefix = "flow_lm." };
            const rng = self.prng.random();
            const temp = self.temp;
            var g = G.init(gpa, e.stream);
            defer g.deinit();
            const prev = if (i == 0) try g.reshape(try lm.get("bos_emb"), &.{ 1, 1, f.ldim }) else state.latent;
            var x = try g.add(try lm.lin(&g, prev, "input_linear", false), self.sum);
            if (i == 0) {
                const table = try weight(&e.w, conditions ++ "transcript_in_segment.embed.weight");
                const idx = try g.fromSlice(i32, ids, &.{ 1, @intCast(ids.len) });
                var emb = try g.take(table, idx, 0);
                if (e.w.get(conditions ++ "transcript_in_segment.output_proj.weight")) |p| emb = try g.linear(emb, p, null);
                if (e.w.get(conditions ++ "transcript_in_segment.sink")) |prefix| emb = try g.concat(&.{ prefix, emb }, 1);
                x = if (prompt.ctx != null and !use_prefix) try g.concat(&.{ prompt, emb, x }, 1) else try g.concat(&.{ emb, x }, 1);
            }
            const h = try transformer(e, &g, x, &state.lm, false);
            const len = shape(h)[1];
            var z = try lm.norm(&g, if (len == 1) h else try g.sliceAxis(h, 1, len - 1, len), "out_norm", 1e-5);
            if (e.w.get("flow_lm.z_proj.weight")) |p| z = try g.linear(z, p, null);
            const eos = try lm.lin(&g, z, "out_eos", true);
            var noise: [256]f32 = undefined;
            for (noise[0..f.ldim]) |*v| v.* = if (temp == 0) 0 else rng.floatNorm(f32) * @sqrt(temp);
            retain(&g, &state.latent, try e.sample(&g, z, try g.fromSlice(f32, noise[0..f.ldim], &.{ 1, 1, f.ldim })));
            // Let the GPU run the flow while the host builds this frame's Mimi decoder.
            if (mlx.streamOnGpuDevice(g.s)) try ops.asyncMany(&.{ state.latent, eos });
            const pcm = try g.contiguous(try state.decode(&g, e));
            return .{ .pcm = g.escape(pcm), .eos = g.escape(eos) };
        }
        fn emit(self: *Stream, e: *Model, frame: Frame, sink: anytype) !void {
            const pcm = frame.pcm;
            const eos = frame.eos;
            const i = self.index;
            try ops.evalMany(&.{ pcm, eos });
            if (mlx.mlx_array_size(pcm) != 1920) return error.BadFrame;
            if ((mlx.mlx_array_data_float32(eos) orelse return error.BadFrame)[0] > e.cfg.eos_threshold) self.stop = @min(self.stop, i + self.tail + 1);
            const samples = (mlx.mlx_array_data_float32(pcm) orelse return error.BadFrame)[0..1920];
            for (samples) |v| if (!std.math.isFinite(v)) return error.BadFrame;
            if (i == 0) {
                // Match Gradium's 20 ms raised-cosine fade at each decoder reset.
                var first: [1920]f32 = samples[0..1920].*;
                for (first[0..480], 0..) |*v, j| v.* *= 0.5 - 0.5 * @cos(std.math.pi * (@as(f32, @floatFromInt(j)) / 480));
                try sink.send(&first);
            } else try sink.send(samples);
        }
    };
};
