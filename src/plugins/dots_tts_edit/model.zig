//! Causal audio patches and Qwen2.5 feed a classifier-free guided velocity field.
const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const ops = @import("../../mlx/ops.zig");
const weights = @import("weights.zig");
const Reader = weights.Reader;
const Linear = weights.Linear;
const Config = @import("config.zig").Config;
const Progress = @import("../../abi/media.zig").Progress;
const G = ops.Graph;
const A = ops.Array;

const Cache = struct {
    k: A = .{},
    v: A = .{},
    fn close(c: *Cache) void {
        if (c.k.ctx != null) _ = mlx.mlx_array_free(c.k);
        if (c.v.ctx != null) _ = mlx.mlx_array_free(c.v);
    }
    fn append(c: *Cache, g: *G, k: A, v: A) !void {
        const keys = if (c.k.ctx == null) k else try g.concat(&.{ c.k, k }, 2);
        const vals = if (c.v.ctx == null) v else try g.concat(&.{ c.v, v }, 2);
        c.close();
        c.* = .{ .k = g.escape(keys), .v = g.escape(vals) };
    }
};
pub const State = struct {
    lm: [32]Cache = @splat(.{}),
    patch: [32]Cache = @splat(.{}),
    tail: A = .{},

    pub fn close(s: *State) void {
        for (&s.lm) |*c| c.close();
        for (&s.patch) |*c| c.close();
        if (s.tail.ctx != null) _ = mlx.mlx_array_free(s.tail);
    }
};

const Kind = enum { lm, patch, flow };
const Block = struct {
    kind: Kind,
    n: i32,
    kv: i32,
    d: i32,
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    fc1: Linear,
    fc2: Linear,
    gate: Linear,
    norm1: A,
    norm2: A,

    fn load(r: Reader, kind: Kind, h: i32, n: i32, kv: i32, ff: i32) !Block {
        const lm = kind == .lm;
        const is_flow = kind == .flow;
        const d = @divExact(h, n);
        const attn = try r.at("{s}", .{if (lm) "self_attn" else "attn"});
        return .{
            .kind = kind,
            .n = n,
            .kv = kv,
            .d = d,
            .q = try attn.linear("q_proj", h, h, lm),
            .k = try attn.linear("k_proj", h, kv * d, lm),
            .v = try attn.linear("v_proj", h, kv * d, lm),
            .o = try attn.linear("o_proj", h, h, !lm),
            .fc1 = try r.linear(if (lm) "mlp.up_proj" else "ffn.fc1", h, ff, !lm),
            .fc2 = try r.linear(if (lm) "mlp.down_proj" else "ffn.fc2", ff, h, !lm),
            .gate = switch (kind) {
                .lm => try r.linear("mlp.gate_proj", h, ff, false),
                .patch => .{ .w = .{} },
                .flow => try r.linear("adaLN_modulation.1", h, h * 6, true),
            },
            .norm1 = if (is_flow) try attn.get("q_norm.weight", &.{d}) else try r.get(if (lm) "input_layernorm.weight" else "attn_norm.weight", &.{h}),
            .norm2 = if (is_flow) try attn.get("k_norm.weight", &.{d}) else try r.get(if (lm) "post_attention_layernorm.weight" else "ffn_norm.weight", &.{h}),
        };
    }

    fn attention(b: Block, g: *G, x: A, cache: ?*Cache, mask: ops.Mask) !A {
        var q = try g.splitHeads(try b.q.apply(g, x), b.n, b.d);
        var k = try g.splitHeads(try b.k.apply(g, x), b.kv, b.d);
        const v = try g.splitHeads(try b.v.apply(g, x), b.kv, b.d);
        if (b.kind == .flow) {
            q = try g.rope(try g.rmsNorm(q, b.norm1, std.math.floatEps(f32)), b.d, 10000, 0);
            k = try g.rope(try g.rmsNorm(k, b.norm2, std.math.floatEps(f32)), b.d, 10000, 0);
        }
        if (cache) |c| {
            if (b.kind == .lm) {
                const pos = if (c.k.ctx == null) 0 else ops.shape(c.k)[2];
                q = try g.rope(q, b.d, 1e6, pos);
                k = try g.rope(k, b.d, 1e6, pos);
            }
            try c.append(g, k, v);
        }
        const y = try g.sdpa(q, if (cache) |c| c.k else k, if (cache) |c| c.v else v, 1 / @sqrt(@as(f32, @floatFromInt(b.d))), mask);
        return b.o.apply(g, try g.mergeHeads(y));
    }

    // The converted patch layers have no rotary embedding or qk norms even though the config lists both.
    fn causal(b: Block, parent: *G, x: A, c: *Cache) !A {
        var g = parent.scope();
        defer g.deinit();
        const eps: f32 = if (b.kind == .lm) 1e-6 else std.math.floatEps(f32);
        const norm = try g.rmsNorm(x, b.norm1, eps);
        const y = try g.add(x, try b.attention(&g, norm, c, if (ops.shape(x)[1] == 1) .none else .causal));
        const z = try g.rmsNorm(y, b.norm2, eps);
        const up = try b.fc1.apply(&g, z);
        const act = if (b.kind == .lm) try g.mul(up, try g.silu(try b.gate.apply(&g, z))) else try g.silu(up);
        return parent.keep(try g.add(y, try b.fc2.apply(&g, act)));
    }

    fn flow(b: Block, parent: *G, x: A, mask: ops.Mask, mod: A) !A {
        var g = parent.scope();
        defer g.deinit();
        const h = b.n * b.d;
        const att = try b.attention(&g, try modulate(&g, x, mod, 0), null, mask);
        const y = try g.add(x, try g.mul(att, try g.sliceAxis(mod, 2, h * 2, h * 3)));
        const up = try b.fc1.apply(&g, try modulate(&g, y, mod, h * 3));
        const act = try @import("../../sdk/blocks/mlp/gelu.zig").geluTanh(&g, up, .float32, 0.7978845608028654);
        const ff = try b.fc2.apply(&g, act);
        return parent.keep(try g.add(y, try g.mul(ff, try g.sliceAxis(mod, 2, h * 5, h * 6))));
    }
};

fn modulate(g: *G, x: A, m: A, start: i32) !A {
    const h = ops.shape(x)[2];
    const scale = try g.addScalar(try g.sliceAxis(m, 2, start + h, start + h * 2), 1);
    const shift = try g.sliceAxis(m, 2, start, start + h);
    return g.add(try g.mul(try g.layerNorm(x, .{}, .{}, 1e-5), scale), shift);
}

fn pass(parent: *G, blocks: []const Block, caches: []Cache, input: A, p: *const Progress) !A {
    var g = parent.scope();
    defer g.deinit();
    var x = input;
    for (blocks, 0..) |b, i| {
        const y = try b.causal(&g, x, &caches[i]);
        if (i > 0) g.drop(x);
        x = y;
        if (ops.shape(x)[1] > 128 and i % 8 == 7) try weights.poll(p, x);
    }
    return parent.keep(x);
}

const Condition = struct {
    blocks: [32]A = undefined,
    output: A,
    steps: i32,
};

pub const Model = struct {
    table: A,
    final: A,
    llm: []Block,
    encoder: []Block,
    dit: []Block,
    down: A,
    down_bias: A,
    patch_in: Linear,
    patch_out: Linear,
    eos1: Linear,
    eos2: Linear,
    xvec: Linear,
    norm_w: A,
    norm_b: A,
    hidden: Linear,
    latent: Linear,
    coords: Linear,
    time1: Linear,
    time2: Linear,
    input: Linear,
    modulation: Linear,
    output: Linear,

    pub fn load(r: Reader, c: Config) !Model {
        const l = c.lm;
        const e = c.root.PatchEncoder;
        const d = c.root.DiT;
        const lm = try r.at("llm.model", .{});
        const pe = try r.at("patch_encoder", .{});
        const f = try r.at("velocity_field_predictor", .{});
        const llm = try r.a.alloc(Block, l.num_hidden_layers);
        const encoder = try r.a.alloc(Block, e.num_layers);
        const dit = try r.a.alloc(Block, d.num_layers);
        for (llm, 0..) |*b, i| b.* = try Block.load(try lm.at("layers.{d}", .{i}), .lm, l.hidden_size, l.num_attention_heads, l.num_key_value_heads, l.intermediate_size);
        for (encoder, 0..) |*b, i| b.* = try Block.load(try pe.at("encoder.layers.{d}", .{i}), .patch, e.hidden_size, e.num_heads, e.num_heads, e.ffn_hidden_size);
        for (dit, 0..) |*b, i| b.* = try Block.load(try f.at("blocks.{d}", .{i}), .flow, d.hidden_size, d.num_heads, d.num_heads, d.ffn_hidden_size);
        const h = d.hidden_size;
        const u = l.hidden_size;
        return .{
            .llm = llm,
            .encoder = encoder,
            .dit = dit,
            .table = try (try lm.at("embed_tokens", .{})).get("weight", &.{ l.vocab_size, u }),
            .final = try lm.get("norm.weight", &.{u}),
            .down = try pe.get("ds_proj.weight", &.{ 128, 128, 2 }),
            .down_bias = try pe.get("ds_proj.bias", &.{128}),
            .patch_in = try pe.linear("in_proj", 128, e.hidden_size, true),
            .patch_out = try pe.linear("out_proj", 2 * e.hidden_size, u, true),
            .eos1 = try r.linear("eos_proj.0", u, u, true),
            .eos2 = try r.linear("eos_proj.2", u, 2, true),
            .xvec = try r.linear("xvec_proj.0", 512, h, true),
            .norm_w = try r.get("xvec_proj.1.weight", &.{h}),
            .norm_b = try r.get("xvec_proj.1.bias", &.{h}),
            .hidden = try r.linear("hidden_proj", u, h, true),
            .latent = try r.linear("latent_proj", 128, h, true),
            .coords = try r.linear("coordinate_proj", 128, h, true),
            .time1 = try f.linear("time_embedder.mlp.0", 256, h, true),
            .time2 = try f.linear("time_embedder.mlp.2", h, h, true),
            .input = try f.linear("input_layer", h, h, true),
            .modulation = try f.linear("output_layer.adaLN_modulation.1", h, 2 * h, true),
            .output = try f.linear("output_layer.linear", h, 128, true),
        };
    }

    pub fn patch(m: *const Model, g: *G, state: *State, lat: A, p: *const Progress) !A {
        const n = ops.shape(lat)[1];
        const padded = if (state.tail.ctx == null) try g.padAxis(lat, 1, 1, 0) else try g.concat(&.{ state.tail, lat }, 1);
        const tail = try g.sliceAxis(lat, 1, n - 1, n);
        if (state.tail.ctx != null) _ = mlx.mlx_array_free(state.tail);
        state.tail = g.escape(tail);
        const down = try g.add(try g.conv1d(padded, try g.transpose(m.down, &.{ 0, 2, 1 }), 2, 0, 1, 1), m.down_bias);
        const y = try pass(g, m.encoder, &state.patch, try m.patch_in.apply(g, down), p);
        return m.patch_out.apply(g, try g.reshape(y, &.{ 1, @divExact(n, 4), -1 }));
    }

    pub fn language(m: *const Model, g: *G, state: *State, x: A, p: *const Progress) !A {
        return g.rmsNorm(try pass(g, m.llm, &state.lm, x, p), m.final, 1e-6);
    }

    pub fn stop(m: *const Model, g: *G, h: A) !bool {
        const y = try m.eos2.apply(g, try g.silu(try m.eos1.apply(g, h)));
        const probs = try g.contiguous(try g.softmax(y, 2, false));
        try ops.eval(probs);
        return (mlx.mlx_array_data_float32(probs) orelse return error.NoData)[1] > 0.8;
    }

    // Speaker and time depend on the solver step alone. Project their modulation once for every patch.
    pub fn condition(m: *const Model, g: *G, xv: A, n: i32) !Condition {
        const sp = try g.layerNorm(try m.xvec.apply(g, try g.mulScalar(xv, 1.5)), m.norm_w, m.norm_b, 1e-5);
        const both = try g.expandDims(try g.padAxis(sp, 0, 0, 1), 0);
        const times = try g.mulScalar(try g.arange(0, @floatFromInt(n), 1, .float32), 1 / @as(f32, @floatFromInt(n)));
        const freq = try g.exp(try g.mulScalar(try g.arange(0, 128, 1, .float32), -@log(@as(f32, 10000)) / 128));
        const args = try g.mul(try g.expandDims(times, 1), freq);
        const t = try m.time2.apply(g, try g.silu(try m.time1.apply(g, try g.concat(&.{ try g.cos(args), try g.sin(args) }, 1))));
        const c = try g.silu(try g.add(try g.expandDims(t, 1), both));
        var cond = Condition{ .steps = n, .output = try m.modulation.apply(g, c) };
        for (m.dit, 0..) |b, i| cond.blocks[i] = try b.gate.apply(g, c);
        try ops.evalMany(cond.blocks[0..m.dit.len]);
        return cond;
    }

    fn select(g: *G, m: A, i: i32) !A {
        return g.reshape(try g.sliceAxis(m, 0, i, i + 1), &.{ 2, 1, -1 });
    }

    pub fn history(m: *const Model, g: *G, prev: ?A, z: ?A, h: A) !A {
        const hidden = try m.hidden.apply(g, try g.padAxis(h, 0, 0, 1));
        if (prev) |old| return g.concat(&.{ old, try g.repeat(try m.latent.apply(g, z.?), 2, 0), hidden }, 1);
        return hidden;
    }

    fn velocity(m: *const Model, g: *G, z: A, h: A, mask: ops.Mask, c: *const Condition, i: i32) !A {
        const coord = try g.repeat(try m.coords.apply(g, z), 2, 0);
        var x = try m.input.apply(g, try g.concat(&.{ h, coord }, 1));
        for (m.dit, 0..) |b, j| {
            const next = try b.flow(g, x, mask, try select(g, c.blocks[j], i));
            g.drop(x);
            x = next;
        }
        const n = ops.shape(h)[1];
        const y = try m.output.apply(g, try modulate(g, try g.sliceAxis(x, 1, n, n + 4), try select(g, c.output, i), 0));
        const pred = try g.sliceAxis(y, 0, 0, 1);
        return g.add(pred, try g.sub(pred, try g.sliceAxis(y, 0, 1, 2)));
    }

    pub fn solve(m: *const Model, parent: *G, start: A, h: A, c: *const Condition, p: *const Progress) !A {
        var g = parent.scope();
        defer g.deinit();
        const len = ops.shape(h)[1] + 4;
        const pos = try g.arange(0, @floatFromInt(len), 1, .float32);
        const rows = try g.expandDims(pos, 1);
        // Earlier patches are causal. The newest hidden row and its four latent coordinates attend to everything.
        const last = try g.greater(rows, try g.scalar(@floatFromInt(len - 6), .float32));
        const blocked = try g.where(last, try g.scalar(0, .float32), try g.where(try g.less(rows, pos), try g.scalar(-std.math.inf(f32), .float32), try g.scalar(0, .float32)));
        const mask = ops.Mask{ .array = try g.reshape(blocked, &.{ 1, 1, len, len }) };
        const dt = 1 / @as(f32, @floatFromInt(c.steps));
        var z = start;
        for (0..@intCast(c.steps)) |i| {
            var step = g.scope();
            defer step.deinit();
            const v = try m.velocity(&step, z, h, mask, c, @intCast(i));
            const next = try step.add(z, try step.mulScalar(v, dt));
            try weights.poll(p, next);
            if (i > 0) g.drop(z);
            z = try g.keep(next);
        }
        return parent.keep(z);
    }
};
