//! Base and residual LMs cache the causal prefix. The local encoder and flow
//! estimator use the same attention block bidirectionally within one patch.
const std = @import("std");
const ops = @import("../../mlx/ops.zig");
const mlx = @import("../../mlx/ffi.zig");
const cfg = @import("config.zig");
const weights = @import("weights.zig");
const Binder = weights.Binder;
const Projection = weights.Projection;
const A = ops.Array;
const G = ops.Graph;

const KV = struct {
    k: A = .{},
    v: A = .{},

    fn deinit(kv: *KV) void {
        if (kv.k.ctx != null) _ = mlx.mlx_array_free(kv.k);
        if (kv.v.ctx != null) _ = mlx.mlx_array_free(kv.v);
    }
};

pub const Cache = struct {
    offset: c_int = 0,
    layers: [28]KV = @splat(.{}),

    pub fn deinit(c: *Cache) void {
        for (&c.layers) |*kv| kv.deinit();
    }
};

const Rotary = struct {
    cos: A,
    sin: A,

    fn init(g: *G, stack: *const Stack, offset: c_int, len: c_int) !Rotary {
        const positions = try g.arange(@floatFromInt(offset), @floatFromInt(offset + len), 1, .float32);
        const reciprocal = try g.div(try g.scalar(1, .float32), stack.factor);
        const scaled = try g.mul(try g.reshape(positions, &.{ len, 1 }), reciprocal);
        const freq = try g.mul(scaled, stack.inv_freq);
        const theta = try g.reshape(try g.concat(&.{ freq, freq }, 1), &.{ 1, 1, len, -1 });
        return .{ .cos = try g.cos(theta), .sin = try g.sin(theta) };
    }

    fn apply(self: Rotary, g: *G, x: A) !A {
        const hd = ops.shape(x)[3];
        const half = @divExact(hd, 2);
        const rot = try g.concat(&.{ try g.neg(try g.sliceAxis(x, 3, half, hd)), try g.sliceAxis(x, 3, 0, half) }, 3);
        return g.astype(try g.add(try g.mul(x, self.cos), try g.mul(rot, self.sin)), ops.dtype(x));
    }
};

const Layer = struct {
    input_norm: A,
    post_norm: A,
    q: Projection,
    k: Projection,
    v: Projection,
    o: Projection,
    gate: Projection,
    up: Projection,
    down: Projection,

    fn bind(b: Binder, p: []const u8, c: cfg.Stack, kv: c_int) !Layer {
        const h: c_int = c.hidden_dim;
        const hd: c_int = c.kv_channels;
        const d = c.num_heads * hd;
        return .{
            .input_norm = try b.tensor(p, "input_layernorm.weight", &.{h}, .bfloat16),
            .post_norm = try b.tensor(p, "post_attention_layernorm.weight", &.{h}, .bfloat16),
            .q = try b.proj(try b.key("{s}.self_attn.q_proj", .{p}), d, h, false),
            .k = try b.proj(try b.key("{s}.self_attn.k_proj", .{p}), kv * hd, h, false),
            .v = try b.proj(try b.key("{s}.self_attn.v_proj", .{p}), kv * hd, h, false),
            .o = try b.proj(try b.key("{s}.self_attn.o_proj", .{p}), h, d, false),
            .gate = try b.proj(try b.key("{s}.mlp.gate_proj", .{p}), c.ffn_dim, h, false),
            .up = try b.proj(try b.key("{s}.mlp.up_proj", .{p}), c.ffn_dim, h, false),
            .down = try b.proj(try b.key("{s}.mlp.down_proj", .{p}), h, c.ffn_dim, false),
        };
    }

    fn forward(l: *const Layer, parent: *G, stack: *const Stack, input: A, rotary: ?Rotary, mask: ops.Mask, kv: ?*KV) !A {
        var g = parent.scope();
        defer g.deinit();
        const h = try g.rmsNorm(input, l.input_norm, 1e-5);
        const hd = stack.hd;
        var q = try g.splitHeads(try l.q.apply(&g, h), stack.heads, hd);
        var k = try g.splitHeads(try l.k.apply(&g, h), stack.kv_heads, hd);
        var v = try g.splitHeads(try l.v.apply(&g, h), stack.kv_heads, hd);
        if (rotary) |rot| {
            q = try rot.apply(&g, q);
            k = try rot.apply(&g, k);
        }
        if (kv) |cache| {
            if (cache.k.ctx != null) {
                k = try g.concat(&.{ cache.k, k }, 2);
                v = try g.concat(&.{ cache.v, v }, 2);
                cache.deinit();
            }
            cache.* = .{ .k = g.escape(k), .v = g.escape(v) };
        }
        const attn = try g.sdpa(q, k, v, 1 / @sqrt(@as(f32, @floatFromInt(hd))), mask);
        const x = try g.add(input, try l.o.apply(&g, try g.mergeHeads(attn)));
        const y = try g.rmsNorm(x, l.post_norm, 1e-5);
        const swiglu = try g.mul(try g.silu(try l.gate.apply(&g, y)), try l.up.apply(&g, y));
        return parent.keep(try g.add(x, try l.down.apply(&g, swiglu)));
    }
};

pub const Stack = struct {
    heads: c_int,
    kv_heads: c_int,
    hd: c_int,
    layers: []Layer,
    norm: A,
    inv_freq: A = .{},
    factor: A = .{},

    pub fn bind(b: Binder, p: []const u8, c: cfg.Stack, kv: c_int, rope: bool) !Stack {
        var stack: Stack = .{
            .heads = c.num_heads,
            .kv_heads = kv,
            .hd = c.kv_channels,
            .layers = try b.a.alloc(Layer, c.num_layers),
            .norm = try b.tensor(p, "norm.weight", &.{c.hidden_dim}, .bfloat16),
        };
        if (rope) {
            stack.inv_freq = try b.tensor(p, "rope.inv_freq", &.{@divExact(stack.hd, 2)}, .float32);
            stack.factor = try b.tensor(p, "rope.short_factor", &.{@divExact(stack.hd, 2)}, .float32);
        }
        for (stack.layers, 0..) |*l, i| l.* = try .bind(b, try b.key("{s}.layers.{d}", .{ p, i }), c, kv);
        return stack;
    }

    pub fn forward(stack: *const Stack, parent: *G, input: A, cache: ?*Cache) !A {
        var g = parent.scope();
        defer g.deinit();
        const len = ops.shape(input)[1];
        const offset = if (cache) |c| c.offset else 0;
        const rot = if (stack.factor.ctx == null) null else try Rotary.init(&g, stack, offset, len);
        var mask: ops.Mask = .none;
        if (cache != null and len > 1) {
            const pos = try g.arange(0, @floatFromInt(len), 1, .int32);
            const future = try g.less(try g.reshape(pos, &.{ len, 1 }), pos);
            mask = .{ .array = try g.where(future, try g.scalarLike(input, -std.math.inf(f32)), try g.scalarLike(input, 0)) };
        }
        var x = input;
        for (stack.layers, 0..) |*layer, i| {
            const next = try layer.forward(&g, stack, x, rot, mask, if (cache) |c| &c.layers[i] else null);
            if (i > 0) g.drop(x);
            x = next;
        }
        if (cache) |c| c.offset += len;
        return parent.keep(try g.rmsNorm(x, stack.norm, 1e-5));
    }
};
