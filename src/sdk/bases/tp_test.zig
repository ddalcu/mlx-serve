//! Hermetic multi-rank TP2 & TP4 tests for `sdk/bases/tp.zig` and shared `sdk/bases` blocks:
//! lockstep mock `DistOps` collective group, orientation-aware dense `[in, out]` and quantized
//! Affine Q4/Q8 (`group_size` 64 & 128) slicing, exact-handle `releaseTensor` checks, bias-once
//! `.cols`, fail-closed quant/feature refusals, `TpPlacement` billing, and block/decoder parity.

const std = @import("std");
const testing = std.testing;
const abi = @import("../../abi/plugin.zig");
const quant_abi = @import("../../abi/quant.zig");
const mlx = @import("../../mlx/ffi.zig");
const ops = @import("../../mlx/ops.zig");
const mlx_array = @import("../../mlx/array.zig");
const bases = @import("bases.zig");
const tp_mod = @import("tp.zig");
const block = @import("block.zig");
const run_mod = @import("run.zig");
const linear_mod = @import("blocks/linear.zig");
const mlp_mod = @import("blocks/mlp.zig");
const moe_mod = @import("blocks/moe.zig");
const attn_mod = @import("blocks/attention.zig");
const da_mod = @import("blocks/decoder_attention.zig");
const head_mod = @import("blocks/head.zig");
const embed_mod = @import("blocks/embed.zig");
const norm_mod = @import("blocks/norm.zig");
const seam_mod = @import("blocks/seam.zig");
const QuantParams = @import("../quant/params.zig").QuantParams;
const Resident = @import("../weights/resident.zig").Resident;
const Weights = @import("../weights/resident.zig").Weights;
const test_cache = @import("../testing/cache_ops.zig");
const parity = @import("../testing/parity.zig");

const Array = ops.Array;
const Graph = ops.Graph;
const Linear = linear_mod.Linear;
const Bank = moe_mod.Bank;
const Tp = tp_mod.Tp;

/// Lockstep multi-threaded mock collective group (`N = 2..8`) implementing `abi.DistOps`.
/// Uses baton passing so N real OS threads synchronize at every collective while strictly
/// serializing MLX C API calls across threads.
pub const MockGroup = struct {
    pub const max_ranks = 8;

    size: u32,
    s: mlx.mlx_stream,
    turn: std.atomic.Value(u32) = .init(0),
    gen: std.atomic.Value(u32) = .init(0),
    arrived: u32 = 0,
    op_kind: OpKind = .sum,
    inputs: [max_ranks]Array = @splat(.{}),
    outputs: [max_ranks]Array = @splat(.{}),
    finished: [max_ranks]bool = @splat(false),
    aborted: std.atomic.Value(bool) = .init(false),
    collectives: std.atomic.Value(u32) = .init(0),
    rank_ctxs: [max_ranks]RankCtx = undefined,

    const OpKind = enum { sum, gather };

    pub const RankCtx = struct {
        group: *MockGroup,
        rank: u32,
    };

    pub fn init(self: *MockGroup, size: u32, s: mlx.mlx_stream) void {
        self.* = .{ .size = size, .s = s };
        for (0..size) |r| self.rank_ctxs[r] = .{ .group = self, .rank = @intCast(r) };
    }

    pub fn resetStep(self: *MockGroup) void {
        for (0..self.size) |r| {
            freeArr(&self.inputs[r]);
            freeArr(&self.outputs[r]);
            self.finished[r] = false;
        }
        self.arrived = 0;
        self.turn.store(0, .release);
        self.aborted.store(false, .release);
    }

    pub fn deinit(self: *MockGroup) void {
        for (0..self.size) |r| {
            freeArr(&self.inputs[r]);
            freeArr(&self.outputs[r]);
        }
    }

    pub fn distOps(self: *MockGroup, rank: u32) abi.DistOps {
        return .{
            .ctx = &self.rank_ctxs[rank],
            .rank = rank,
            .world_size = self.size,
            .all_sum = &allSumCb,
            .all_gather = &allGatherCb,
        };
    }

    pub fn tp(self: *MockGroup, rank: u32) Tp {
        return .{ .rank = rank, .world_size = self.size, .ops = self.distOps(rank) };
    }

    pub fn enter(self: *MockGroup, rank: u32) bool {
        while (true) {
            if (self.aborted.load(.acquire)) return false;
            if (self.turn.load(.acquire) == rank) return true;
            std.Thread.yield() catch {};
        }
    }

    pub fn leave(self: *MockGroup, rank: u32) void {
        self.finished[rank] = true;
        self.advanceTurn();
    }

    pub fn abort(self: *MockGroup) void {
        self.aborted.store(true, .release);
    }

    fn advanceTurn(self: *MockGroup) void {
        for (0..self.size) |r| {
            if (!self.finished[r]) {
                self.turn.store(@intCast(r), .release);
                return;
            }
        }
        self.turn.store(self.size, .release);
    }

    fn allSumCb(ctx: ?*anyopaque, x: abi.Array, out: *abi.Array) callconv(.c) abi.Verdict {
        const rc: *RankCtx = @ptrCast(@alignCast(ctx.?));
        return rc.group.collective(rc.rank, .sum, x, out);
    }

    fn allGatherCb(ctx: ?*anyopaque, x: abi.Array, out: *abi.Array) callconv(.c) abi.Verdict {
        const rc: *RankCtx = @ptrCast(@alignCast(ctx.?));
        return rc.group.collective(rc.rank, .gather, x, out);
    }

    fn collective(self: *MockGroup, rank: u32, kind: OpKind, x: abi.Array, out: *abi.Array) abi.Verdict {
        const ts = mlx.mlx_default_cpu_stream_new();
        defer _ = mlx.mlx_stream_free(ts);
        const owned_in = mlx_array.materializedOwnedCopy(ts, .{ .ctx = x.ctx }) catch |e| {
            self.abort();
            return .{ .code = .failed, .why = abi.Str.of(@errorName(e)) };
        };
        mlx.check(mlx.mlx_array_eval(owned_in)) catch |e| {
            _ = mlx.mlx_array_free(owned_in);
            self.abort();
            return .{ .code = .failed, .why = abi.Str.of(@errorName(e)) };
        };
        if (self.arrived == 0) {
            self.op_kind = kind;
        } else if (self.op_kind != kind) {
            _ = mlx.mlx_array_free(owned_in);
            self.abort();
            return .{ .code = .failed, .why = abi.Str.of("CollectiveKindMismatch") };
        }
        self.inputs[rank] = owned_in;
        self.arrived += 1;

        if (self.arrived < self.size) {
            const my_gen = self.gen.load(.acquire);
            self.turn.store((rank + 1) % self.size, .release);
            while (true) {
                if (self.aborted.load(.acquire)) return .{ .code = .failed, .why = abi.Str.of("GroupAborted") };
                if (self.gen.load(.acquire) > my_gen and self.turn.load(.acquire) == rank) break;
                std.Thread.yield() catch {};
            }
            const res = self.outputs[rank];
            self.outputs[rank] = .{};
            out.* = .{ .ctx = res.ctx };
            return .ok;
        }

        // Last arriving rank holds the MLX baton exclusively and reduces all inputs.
        const reduced = self.reduceInputs(ts) catch |e| {
            self.abort();
            return .{ .code = .failed, .why = abi.Str.of(@errorName(e)) };
        };
        defer _ = mlx.mlx_array_free(reduced);
        for (0..self.size) |r| freeArr(&self.inputs[r]);
        for (0..self.size) |r| {
            const copy = mlx_array.materializedOwnedCopy(ts, reduced) catch |e| {
                self.abort();
                return .{ .code = .failed, .why = abi.Str.of(@errorName(e)) };
            };
            mlx.check(mlx.mlx_array_eval(copy)) catch |e| {
                _ = mlx.mlx_array_free(copy);
                self.abort();
                return .{ .code = .failed, .why = abi.Str.of(@errorName(e)) };
            };
            self.outputs[r] = copy;
        }
        self.arrived = 0;
        _ = self.collectives.fetchAdd(1, .release);
        _ = self.gen.fetchAdd(1, .release);
        self.turn.store(0, .release);
        while (true) {
            if (self.aborted.load(.acquire)) return .{ .code = .failed, .why = abi.Str.of("GroupAborted") };
            if (self.turn.load(.acquire) == rank) break;
            std.Thread.yield() catch {};
        }
        const res = self.outputs[rank];
        self.outputs[rank] = .{};
        out.* = .{ .ctx = res.ctx };
        return .ok;
    }

    fn reduceInputs(self: *MockGroup, ts: mlx.mlx_stream) !Array {
        switch (self.op_kind) {
            .sum => {
                var acc = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(acc);
                try mlx.check(mlx.mlx_array_set(&acc, self.inputs[0]));
                for (1..self.size) |r| {
                    var next = mlx.mlx_array_new();
                    try mlx.check(mlx.mlx_add(&next, acc, self.inputs[r], ts));
                    _ = mlx.mlx_array_free(acc);
                    acc = next;
                }
                try mlx.check(mlx.mlx_array_eval(acc));
                return acc;
            },
            .gather => {
                const vec = mlx.mlx_vector_array_new_data(&self.inputs, self.size);
                defer _ = mlx.mlx_vector_array_free(vec);
                const ndim = mlx.getShape(self.inputs[0]).len;
                var cat = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(cat);
                try mlx.check(mlx.mlx_concatenate_axis(&cat, vec, @intCast(ndim - 1), ts));
                try mlx.check(mlx.mlx_array_eval(cat));
                return cat;
            },
        }
    }
};

fn freeArr(a: *Array) void {
    if (a.ctx != null) {
        _ = mlx.mlx_array_free(a.*);
        a.* = .{};
    }
}

fn freeLinear(l: *Linear) void {
    freeArr(&l.w);
    freeArr(&l.s);
    freeArr(&l.b);
    freeArr(&l.bias);
}

fn freeBank(bk: *Bank) void {
    freeArr(&bk.w);
    freeArr(&bk.s);
    freeArr(&bk.b);
}

fn cloneArr(a: Array) !Array {
    if (a.ctx == null) return .{};
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_array_set(&out, a));
    return out;
}

fn cloneLinear(l: Linear) !Linear {
    var out = l;
    out.w = try cloneArr(l.w);
    errdefer freeArr(&out.w);
    out.s = try cloneArr(l.s);
    errdefer freeArr(&out.s);
    out.b = try cloneArr(l.b);
    errdefer freeArr(&out.b);
    out.bias = try cloneArr(l.bias);
    return out;
}

fn cloneBank(bk: Bank) !Bank {
    var out = bk;
    out.w = try cloneArr(bk.w);
    errdefer freeArr(&out.w);
    out.s = try cloneArr(bk.s);
    errdefer freeArr(&out.s);
    out.b = try cloneArr(bk.b);
    return out;
}

fn randArray(a: std.mem.Allocator, seed: *u64, shape: []const c_int, scale: f32, dtype: mlx.mlx_dtype, s: mlx.mlx_stream) !Array {
    var total: usize = 1;
    for (shape) |d| total *= @intCast(d);
    const buf = try a.alloc(f32, total);
    defer a.free(buf);
    var rng = std.Random.DefaultPrng.init(seed.*);
    seed.* += 1;
    for (buf) |*v| v.* = (rng.random().float(f32) * 2.0 - 1.0) * scale;
    const f32_arr = mlx.mlx_array_new_data(buf.ptr, shape.ptr, @intCast(shape.len), .float32);
    if (dtype == .float32) {
        try mlx.check(mlx.mlx_array_eval(f32_arr));
        return f32_arr;
    }
    defer _ = mlx.mlx_array_free(f32_arr);
    var cast = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(cast);
    try mlx.check(mlx.mlx_astype(&cast, f32_arr, dtype, s));
    try mlx.check(mlx.mlx_array_eval(cast));
    return cast;
}

const WeightMode = union(enum) {
    dense_f32,
    dense_bf16,
    affine: struct { bits: u32, group_size: u32 },
};

/// Builds a `Linear` in the exact runtime orientation `native.loadInto` produces:
/// - dense: pre-transposed `[in, out]` (`s.ctx == null`)
/// - affine: quantized `[out, in_packed]` (`s.ctx != null`, `b.ctx != null`)
fn makeLinear(a: std.mem.Allocator, seed: *u64, in_dim: c_int, out_dim: c_int, scale: f32, mode: WeightMode, s: mlx.mlx_stream) !Linear {
    switch (mode) {
        .dense_f32 => {
            const w = try randArray(a, seed, &.{ in_dim, out_dim }, scale, .float32, s);
            return .{ .w = w };
        },
        .dense_bf16 => {
            const w = try randArray(a, seed, &.{ in_dim, out_dim }, scale, .bfloat16, s);
            return .{ .w = w };
        },
        .affine => |q| {
            const dense = try randArray(a, seed, &.{ out_dim, in_dim }, scale, .bfloat16, s);
            defer _ = mlx.mlx_array_free(dense);
            var vec = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(vec);
            try mlx.check(mlx.mlx_quantize(&vec, dense, mlx.mlx_optional_int.some(@intCast(q.group_size)), mlx.mlx_optional_int.some(@intCast(q.bits)), "affine", .{}, s));
            var w = mlx.mlx_array_new();
            var sc = mlx.mlx_array_new();
            var bi = mlx.mlx_array_new();
            errdefer {
                freeArr(&w);
                freeArr(&sc);
                freeArr(&bi);
            }
            try mlx.check(mlx.mlx_vector_array_get(&w, vec, 0));
            try mlx.check(mlx.mlx_vector_array_get(&sc, vec, 1));
            try mlx.check(mlx.mlx_vector_array_get(&bi, vec, 2));
            try mlx.check(mlx.mlx_array_eval(w));
            try mlx.check(mlx.mlx_array_eval(sc));
            try mlx.check(mlx.mlx_array_eval(bi));
            return .{ .w = w, .s = sc, .b = bi, .bits = q.bits, .group_size = q.group_size, .mode = .affine };
        },
    }
}

/// Builds a 3-D expert `Bank`: dense `[E, in, out]` or quantized `[E, out, in_packed]`.
fn makeBank(a: std.mem.Allocator, seed: *u64, experts: c_int, in_dim: c_int, out_dim: c_int, scale: f32, mode: WeightMode, s: mlx.mlx_stream) !Bank {
    switch (mode) {
        .dense_f32 => return .{ .w = try randArray(a, seed, &.{ experts, in_dim, out_dim }, scale, .float32, s), .qp = .{ .bits = 0, .group_size = 64 } },
        .dense_bf16 => return .{ .w = try randArray(a, seed, &.{ experts, in_dim, out_dim }, scale, .bfloat16, s), .qp = .{ .bits = 0, .group_size = 64 } },
        .affine => |q| {
            const dense = try randArray(a, seed, &.{ experts, out_dim, in_dim }, scale, .bfloat16, s);
            defer _ = mlx.mlx_array_free(dense);
            var vec = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(vec);
            try mlx.check(mlx.mlx_quantize(&vec, dense, mlx.mlx_optional_int.some(@intCast(q.group_size)), mlx.mlx_optional_int.some(@intCast(q.bits)), "affine", .{}, s));
            var w = mlx.mlx_array_new();
            var sc = mlx.mlx_array_new();
            var bi = mlx.mlx_array_new();
            errdefer {
                freeArr(&w);
                freeArr(&sc);
                freeArr(&bi);
            }
            try mlx.check(mlx.mlx_vector_array_get(&w, vec, 0));
            try mlx.check(mlx.mlx_vector_array_get(&sc, vec, 1));
            try mlx.check(mlx.mlx_vector_array_get(&bi, vec, 2));
            try mlx.check(mlx.mlx_array_eval(w));
            try mlx.check(mlx.mlx_array_eval(sc));
            try mlx.check(mlx.mlx_array_eval(bi));
            return .{ .w = w, .s = sc, .b = bi, .qp = .{ .bits = q.bits, .group_size = q.group_size, .mode = .affine } };
        },
    }
}

/// Counting `quant_abi.Source` wrapping a `Resident` map so tests can assert exact-handle release counts.
const CountingSource = struct {
    res: Resident,
    release_calls: u32 = 0,
    release_true: u32 = 0,

    fn init(a: std.mem.Allocator) CountingSource {
        return .{ .res = Resident.adopt(Weights.init(a)) };
    }

    fn deinit(self: *CountingSource) void {
        self.res.deinit();
    }

    fn put(self: *CountingSource, key: []const u8, arr: Array) !void {
        const dup = try self.res.weights.allocator.dupe(u8, key);
        errdefer self.res.weights.allocator.free(dup);
        const h = try cloneArr(arr);
        errdefer _ = mlx.mlx_array_free(h);
        try self.res.weights.map.put(dup, h);
    }

    fn source(self: *CountingSource) quant_abi.Source {
        return .{ .ctx = self, .get = &getCb, .resident = true, .release = &releaseCb };
    }

    fn getCb(ctx: ?*anyopaque, name: abi.Str) callconv(.c) abi.Array {
        const self: *const CountingSource = @ptrCast(@alignCast(ctx.?));
        const a = self.res.weights.get(name.slice()) orelse return .{};
        return .{ .ctx = a.ctx };
    }

    fn releaseCb(ctx: ?*anyopaque, a: abi.Array) callconv(.c) bool {
        const self: *CountingSource = @ptrCast(@alignCast(ctx.?));
        self.release_calls += 1;
        const ok = self.res.weights.removeArray(.{ .ctx = a.ctx });
        if (ok) self.release_true += 1;
        return ok;
    }
};

test "tp placement: attention, misaligned o_proj, shared-KV consumers, 584 GiB MoE, hybrid mixers, and unknown fallback" {
    // Standard dense decoder (e.g. Llama 70B): both attention and MLP shard cleanly at TP4.
    const dense_p = tp_mod.TpPlacement.plan(.{
        .hidden_size = 8192,
        .intermediate_size = 28672,
        .num_hidden_layers = 80,
        .num_attention_heads = 64,
        .num_key_value_heads = 8,
        .head_dim = 128,
        .vocab_size = 128256,
        .tie_word_embeddings = false,
        .quant_bits = 4,
        .quant_group_size = 64,
        .world_size = 4,
    });
    try testing.expect(dense_p.canServe());
    try testing.expect(dense_p.layer(0).attn_sharded);
    try testing.expect(dense_p.layer(0).mlp_sharded);
    try testing.expectEqual(@as(u32, 4), dense_p.layer(0).kv_head_div);
    try testing.expectEqual(@as(u32, 4), dense_p.uniformKvHeadDiv());
    try testing.expectEqual(@as(u64, 1024), dense_p.localKvBytesPerToken(4096));
    try testing.expect(dense_p.lm_head_rank0_only);
    const r0 = dense_p.rankBytes(40 * (1 << 30), 0);
    const r1 = dense_p.rankBytes(40 * (1 << 30), 1);
    try testing.expect(r0 > r1); // rank 0 holds untied lm_head; workers do not
    try testing.expect(r0 < 20 * (1 << 30));

    // Misaligned o_proj (heads * head_dim = 4 * 64 = 256 not divisible by 4 * 128 = 512) replicates attention
    // while still sharding MLP; kv_head_div stays 1 so KV is not under-billed.
    const mis_attn = tp_mod.TpPlacement.plan(.{
        .hidden_size = 512,
        .intermediate_size = 2048,
        .num_hidden_layers = 4,
        .num_attention_heads = 4,
        .num_key_value_heads = 4,
        .head_dim = 64,
        .vocab_size = 1024,
        .tie_word_embeddings = true,
        .quant_bits = 4,
        .quant_group_size = 128,
        .world_size = 4,
    });
    try testing.expect(mis_attn.canServe());
    try testing.expect(!mis_attn.layer(0).attn_sharded);
    try testing.expect(mis_attn.layer(0).mlp_sharded);
    try testing.expectEqual(@as(u32, 1), mis_attn.layer(0).kv_head_div);
    try testing.expectEqual(@as(u64, 4096), mis_attn.localKvBytesPerToken(4096));
    try testing.expectEqual(mis_attn.rankBytes(8 * (1 << 30), 0), mis_attn.rankBytes(8 * (1 << 30), 1)); // tied head

    // Shared-KV source + consumers: if ANY consumer has incompatible head count or misaligned o_proj,
    // both the source and ALL consumers fall back to replicated together.
    const shared_bad_layers = [_]tp_mod.LayerSpec{
        .{ .mixer = .attention, .heads = 16, .kv_heads = 4, .head_dim = 64, .mlp_intermediate = 2048 },
        .{ .mixer = .attention, .heads = 16, .kv_heads = 4, .head_dim = 64, .kv_source = 0, .mlp_intermediate = 2048 },
        // Consumer 2 has 6 heads (not divisible by 4) -> forces source 0 and consumer 1 to replicate too!
        .{ .mixer = .attention, .heads = 6, .kv_heads = 2, .head_dim = 64, .kv_source = 0, .mlp_intermediate = 2048 },
    };
    const shared_bad = tp_mod.TpPlacement.plan(.{
        .hidden_size = 1024,
        .num_hidden_layers = 3,
        .vocab_size = 4096,
        .quant_bits = 4,
        .quant_group_size = 64,
        .layers = &shared_bad_layers,
        .world_size = 4,
    });
    for (0..3) |li| {
        try testing.expect(!shared_bad.layer(@intCast(li)).attn_sharded);
        try testing.expectEqual(@as(u32, 1), shared_bad.layer(@intCast(li)).kv_head_div);
    }
    // When source and all consumers agree (even with distinct valid global head counts 16 and 8), all shard!
    const shared_ok_layers = [_]tp_mod.LayerSpec{
        .{ .mixer = .attention, .heads = 16, .kv_heads = 4, .head_dim = 64, .mlp_intermediate = 2048 },
        .{ .mixer = .attention, .heads = 8, .kv_heads = 4, .head_dim = 64, .kv_source = 0, .mlp_intermediate = 2048 },
    };
    const shared_ok = tp_mod.TpPlacement.plan(.{
        .hidden_size = 1024,
        .num_hidden_layers = 2,
        .vocab_size = 4096,
        .quant_bits = 4,
        .quant_group_size = 64,
        .layers = &shared_ok_layers,
        .world_size = 4,
    });
    try testing.expect(shared_ok.layer(0).attn_sharded and shared_ok.layer(1).attn_sharded);
    try testing.expectEqual(@as(u32, 4), shared_ok.layer(0).kv_head_div);
    try testing.expectEqual(@as(u32, 4), shared_ok.layer(1).kv_head_div);

    // Chained 2-hop kv_source (L2 -> L1 -> L0): indivisible L2 must force L1 AND L0 to replicate too;
    // head_dim mismatch and self-referencing kv_source must also refuse sharding across the group.
    const chained_layers = [_]tp_mod.LayerSpec{
        .{ .mixer = .attention, .heads = 16, .kv_heads = 4, .head_dim = 64, .mlp_intermediate = 2048 },
        .{ .mixer = .attention, .heads = 16, .kv_heads = 4, .head_dim = 64, .kv_source = 0, .mlp_intermediate = 2048 },
        .{ .mixer = .attention, .heads = 6, .kv_heads = 4, .head_dim = 64, .kv_source = 1, .mlp_intermediate = 2048 },
    };
    const chained = tp_mod.TpPlacement.plan(.{
        .hidden_size = 1024,
        .num_hidden_layers = 3,
        .vocab_size = 4096,
        .quant_bits = 4,
        .quant_group_size = 64,
        .layers = &chained_layers,
        .world_size = 4,
    });
    for (0..3) |li| try testing.expect(!chained.layer(@intCast(li)).attn_sharded);

    const hdim_mismatch_layers = [_]tp_mod.LayerSpec{
        .{ .mixer = .attention, .heads = 16, .kv_heads = 4, .head_dim = 64, .mlp_intermediate = 2048 },
        .{ .mixer = .attention, .heads = 16, .kv_heads = 4, .head_dim = 128, .kv_source = 0, .mlp_intermediate = 2048 },
    };
    const hdim_bad = tp_mod.TpPlacement.plan(.{
        .hidden_size = 1024,
        .num_hidden_layers = 2,
        .vocab_size = 4096,
        .layers = &hdim_mismatch_layers,
        .world_size = 4,
    });
    try testing.expect(!hdim_bad.layer(0).attn_sharded and !hdim_bad.layer(1).attn_sharded);

    const self_ref_layers = [_]tp_mod.LayerSpec{
        .{ .mixer = .attention, .heads = 16, .kv_heads = 4, .head_dim = 64, .kv_source = 0, .mlp_intermediate = 2048 },
    };
    const self_ref = tp_mod.TpPlacement.plan(.{
        .hidden_size = 1024,
        .num_hidden_layers = 1,
        .vocab_size = 4096,
        .layers = &self_ref_layers,
        .world_size = 4,
    });
    try testing.expect(!self_ref.layer(0).attn_sharded);

    // 584 GiB MoE pack across 4 ranks: experts shard cleanly; rank0 + untied head stays well below 200 GiB.
    const gib: u64 = 1 << 30;
    const moe_p = tp_mod.TpPlacement.plan(.{
        .hidden_size = 7168,
        .moe_intermediate_size = 2048,
        .shared_expert_intermediate_size = 2048,
        .num_experts = 256,
        .num_hidden_layers = 61,
        .num_attention_heads = 64,
        .num_key_value_heads = 8,
        .head_dim = 128,
        .vocab_size = 129280,
        .tie_word_embeddings = false,
        .quant_bits = 4,
        .quant_group_size = 64,
        .world_size = 4,
    });
    try testing.expect(moe_p.canServe());
    try testing.expect(moe_p.layer(0).moe_sharded);
    try testing.expect(moe_p.layer(0).shared_expert_sharded);
    const moe_r0 = moe_p.rankBytes(584 * gib, 0);
    const moe_r1 = moe_p.rankBytes(584 * gib, 1);
    try testing.expect(moe_r0 < 170 * gib and moe_r1 < 165 * gib);
    try testing.expect(moe_r0 > 140 * gib);

    // Hybrid GDN / Mamba2 / GatedConv mixers are explicitly replicated (never divided by N).
    const hybrid_layers = [_]tp_mod.LayerSpec{
        .{ .mixer = .gdn, .mlp_intermediate = 4096 },
        .{ .mixer = .mamba2, .mlp_intermediate = 4096 },
        .{ .mixer = .gated_conv, .mlp_intermediate = 4096 },
        .{ .mixer = .attention, .heads = 16, .kv_heads = 4, .head_dim = 128, .mlp_intermediate = 4096 },
    };
    const hybrid_p = tp_mod.TpPlacement.plan(.{
        .hidden_size = 2048,
        .num_hidden_layers = 4,
        .vocab_size = 32000,
        .quant_bits = 4,
        .quant_group_size = 64,
        .layers = &hybrid_layers,
        .world_size = 4,
    });
    try testing.expect(!hybrid_p.layer(0).attn_sharded);
    try testing.expect(!hybrid_p.layer(1).attn_sharded);
    try testing.expect(!hybrid_p.layer(2).attn_sharded);
    try testing.expect(hybrid_p.layer(3).attn_sharded);
    try testing.expect(hybrid_p.replicated_elems > 3 * 4 * 2048 * 2048);

    // Unknown / missing config dimensions conservatively fall back to billing `whole`.
    const unknown = tp_mod.TpPlacement.plan(.{ .hidden_size = 0, .num_hidden_layers = 8, .vocab_size = 0, .world_size = 4 });
    try testing.expect(!unknown.canServe());
    try testing.expectEqual(@as(u64, 100 * gib), unknown.rankBytes(100 * gib, 0));
    try testing.expectEqual(@as(u64, 100 * gib), unknown.rankBytes(100 * gib, 1));
    try testing.expectEqual(@as(u64, 4096), unknown.localKvBytesPerToken(4096));

    // Extreme untrusted group_size (0x80000000) with world_size=2 must not overflow u32 or divide by zero.
    const huge_gs = tp_mod.TpPlacement.plan(.{
        .hidden_size = 4096,
        .intermediate_size = 14336,
        .num_hidden_layers = 4,
        .num_attention_heads = 32,
        .num_key_value_heads = 8,
        .head_dim = 128,
        .vocab_size = 32000,
        .quant_bits = 4,
        .quant_group_size = 0x8000_0000,
        .world_size = 2,
    });
    try testing.expect(!huge_gs.canServe());
    try testing.expectEqual(@as(u64, 40 * gib), huge_gs.rankBytes(40 * gib, 0));
}

test "tp guards: refuse fp8, gguf, unknown/malformed quant json, outside/ext, rht, lora, Moe format_banks/streamed/fused, and uneven dims" {
    try testing.expectError(error.DistQuantUnsupported, tp_mod.checkQuantMode(.gguf));
    try testing.expectError(error.DistQuantUnsupported, tp_mod.checkBlockJson("{\"mode\":\"gguf\"}"));
    try testing.expectError(error.DistQuantUnsupported, tp_mod.checkBlockJson("{\"mode\":\"fp8_block128\"}"));
    try testing.expectError(error.DistQuantUnsupported, tp_mod.checkBlockJson("{\"mode\":\"fp8_rows\"}"));
    try testing.expectError(error.DistQuantUnsupported, tp_mod.checkBlockJson("{\"layer0\":{\"mode\":\"fp8\"}}"));
    try testing.expectError(error.DistQuantUnsupported, tp_mod.checkBlockJson("{\"quant_method\":\"fp8\",\"weight_block_size\":[128,128]}"));
    try testing.expectError(error.DistQuantUnsupported, tp_mod.checkBlockJson("{\"mode\":\"exl3\"}"));
    try testing.expectError(error.DistQuantUnsupported, tp_mod.checkBlockJson("{\"quant_method\":\"bitsandbytes\"}"));
    try testing.expectError(error.DistQuantUnsupported, tp_mod.checkBlockJson("{\"mode\":123}"));
    try testing.expectError(error.DistQuantUnsupported, tp_mod.checkBlockJson("{bad"));
    try testing.expectError(error.DistQuantUnsupported, tp_mod.checkBlockJson("[]"));
    try tp_mod.checkBlockJson("{\"bits\":4,\"group_size\":64,\"mode\":\"affine\"}");
    try tp_mod.checkBlockJson("{\"quant_method\":\"modelopt\",\"mode\":\"nvfp4\"}");

    // Feature checks on Linear
    var l_gguf: Linear = .{ .mode = .gguf };
    try testing.expectError(error.DistQuantUnsupported, tp_mod.checkLinear(&l_gguf));
    var l_ext: Linear = .{ .ext = @import("../quant/outside.zig").Weight{ .t = undefined, .w = .{} } };
    try testing.expectError(error.DistFeatureUnsupported, tp_mod.checkLinear(&l_ext));
    var rht_reg: @import("../quant/hadamard/rht.zig").Registry = undefined;
    var l_rht: Linear = .{ .rht = &rht_reg };
    try testing.expectError(error.DistFeatureUnsupported, tp_mod.checkLinear(&l_rht));
    var l_lora: Linear = .{ .lora_count = 1 };
    try testing.expectError(error.DistFeatureUnsupported, tp_mod.checkLinear(&l_lora));

    // Production Moe.forward refusal for `format_banks`, `streamed`, and `fused` under active TP.
    const fb_dummy: moe_mod.FormatBanks = undefined;
    const st_dummy: moe_mod.Streamed = undefined;
    const fu_dummy: moe_mod.Fused = undefined;
    const fake_ops: abi.DistOps = .{ .ctx = null, .rank = 0, .world_size = 4, .all_sum = undefined, .all_gather = undefined };
    const tp4: Tp = .{ .rank = 0, .world_size = 4, .ops = fake_ops };
    const base_moe: moe_mod.Moe.Weights = .{
        .router = .{},
        .route = .softmax,
        .gate = .{ .w = .{}, .qp = .{ .bits = 0, .group_size = 64 } },
        .up = .{ .w = .{}, .qp = .{ .bits = 0, .group_size = 64 } },
        .down = .{ .w = .{}, .qp = .{ .bits = 0, .group_size = 64 } },
        .top_k = 2,
        .experts = 4,
        .tp_sharded = true,
    };
    const sh = bases.Shared.init(1e-5, 1e-5);
    var dummy_g: Graph = undefined;
    var moe_ctx: block.Ctx = .{ .g = &dummy_g, .shared = &sh, .mode = .decode, .rows = 1, .slots = 1, .positions = &.{0}, .tp = tp4 };
    var m1 = base_moe;
    m1.format_banks = fb_dummy;
    try testing.expectError(error.DistFeatureUnsupported, moe_mod.Moe.forward(&m1, &moe_ctx, .{}));
    var m2 = base_moe;
    m2.streamed = st_dummy;
    try testing.expectError(error.DistFeatureUnsupported, moe_mod.Moe.forward(&m2, &moe_ctx, .{}));
    var m3 = base_moe;
    m3.fused = fu_dummy;
    try testing.expectError(error.DistFeatureUnsupported, moe_mod.Moe.forward(&m3, &moe_ctx, .{}));
    // Refusal must also fire when routed experts are replicated (`tp_sharded = false`) under active TP.
    var m4 = base_moe;
    m4.tp_sharded = false;
    m4.format_banks = fb_dummy;
    try testing.expectError(error.DistFeatureUnsupported, moe_mod.Moe.forward(&m4, &moe_ctx, .{}));

    // Uneven dims on dense and quantized linears
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var seed: u64 = 10;

    // Dense [in=64, out=10]: out not divisible by 4 -> DistShardUneven
    var ld = try makeLinear(testing.allocator, &seed, 64, 10, 0.1, .dense_bf16, s);
    defer freeLinear(&ld);
    try testing.expectError(error.DistShardUneven, tp_mod.sliceLinear(&ld, null, "x", 64, 10, .rows, tp4, s));

    // Quantized [out=64, in=128], group_size=64: in=128 not divisible by 4 * 64 = 256 -> DistShardUneven
    var lq = try makeLinear(testing.allocator, &seed, 128, 64, 0.1, .{ .affine = .{ .bits = 4, .group_size = 64 } }, s);
    defer freeLinear(&lq);
    try testing.expectError(error.DistShardUneven, tp_mod.sliceLinear(&lq, null, "x", 128, 64, .cols, tp4, s));
}

test "tp slicing: dense [in,out] vs quantized [out,in] orientation, exact-handle releaseTensor == true, and bias-once" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var seed: u64 = 42;
    const fake_ops: abi.DistOps = .{ .ctx = null, .rank = 0, .world_size = 4, .all_sum = undefined, .all_gather = undefined };

    // (a) Dense pre-transposed [in=128, out=256]: `.rows` slices axis -1 (out -> 64), `.cols` slices axis -2 (in -> 32).
    {
        var cs = CountingSource.init(testing.allocator);
        defer cs.deinit();
        var l_row = try makeLinear(testing.allocator, &seed, 128, 256, 0.1, .dense_bf16, s);
        defer freeLinear(&l_row);
        try cs.put("layer.q_proj.weight", l_row.w);
        const src = cs.source();
        try tp_mod.sliceLinear(&l_row, &src, "layer.q_proj", 128, 256, .rows, .{ .rank = 2, .world_size = 4, .ops = fake_ops }, s);
        const sh = mlx.getShape(l_row.w);
        try testing.expectEqual(@as(c_int, 128), sh[0]);
        try testing.expectEqual(@as(c_int, 64), sh[1]);
        try testing.expectEqual(@as(u32, 1), cs.release_calls);
        try testing.expectEqual(@as(u32, 1), cs.release_true);
        try testing.expect(src.tensor("layer.q_proj.weight").ctx == null);

        var l_col = try makeLinear(testing.allocator, &seed, 128, 256, 0.1, .dense_bf16, s);
        defer freeLinear(&l_col);
        try cs.put("layer.o_proj.weight", l_col.w);
        try tp_mod.sliceLinear(&l_col, &src, "layer.o_proj", 128, 256, .cols, .{ .rank = 1, .world_size = 4, .ops = fake_ops }, s);
        const csh = mlx.getShape(l_col.w);
        try testing.expectEqual(@as(c_int, 32), csh[0]);
        try testing.expectEqual(@as(c_int, 256), csh[1]);
        try testing.expectEqual(@as(u32, 2), cs.release_true);
        try testing.expect(src.tensor("layer.o_proj.weight").ctx == null);
    }

    // (b) Quantized affine Q4 [out=256, in=512], group_size=128: `.rows` slices axis 0, `.cols` slices axis 1;
    //     all three source handles (weight, scales, biases) release with `== true`.
    {
        var cs = CountingSource.init(testing.allocator);
        defer cs.deinit();
        var lq = try makeLinear(testing.allocator, &seed, 512, 256, 0.1, .{ .affine = .{ .bits = 4, .group_size = 128 } }, s);
        defer freeLinear(&lq);
        try cs.put("layer.down.weight", lq.w);
        try cs.put("layer.down.scales", lq.s);
        try cs.put("layer.down.biases", lq.b);
        const src = cs.source();
        try tp_mod.sliceLinear(&lq, &src, "layer.down", 512, 256, .cols, .{ .rank = 3, .world_size = 4, .ops = fake_ops }, s);
        try testing.expectEqual(@as(c_int, 256), mlx.getShape(lq.w)[0]);
        try testing.expectEqual(@as(c_int, 16), mlx.getShape(lq.w)[1]); // 512/4 = 128 in_dim -> 128*4/32 = 16 u32s
        try testing.expectEqual(@as(c_int, 1), mlx.getShape(lq.s)[1]); // 128 / 128 = 1 group
        try testing.expectEqual(@as(u32, 3), cs.release_calls);
        try testing.expectEqual(@as(u32, 3), cs.release_true);
        try testing.expect(src.tensor("layer.down.weight").ctx == null);
        try testing.expect(src.tensor("layer.down.scales").ctx == null);
        try testing.expect(src.tensor("layer.down.biases").ctx == null);
    }

    // (c) 3-D expert Bank (dense [E, in, out] and quantized [E, out, in_packed]): never splits E, releases exact handles.
    {
        var cs = CountingSource.init(testing.allocator);
        defer cs.deinit();
        var bk_d = try makeBank(testing.allocator, &seed, 4, 256, 128, 0.1, .dense_bf16, s);
        defer freeBank(&bk_d);
        try cs.put("moe.down.weight", bk_d.w);
        const src = cs.source();
        try tp_mod.sliceBank(&bk_d, &src, "moe.down", 256, 128, .cols, .{ .rank = 1, .world_size = 4, .ops = fake_ops }, s);
        try testing.expectEqualSlices(c_int, &.{ 4, 64, 128 }, mlx.getShape(bk_d.w));
        try testing.expectEqual(@as(u32, 1), cs.release_true);

        var bk_q = try makeBank(testing.allocator, &seed, 4, 256, 128, 0.1, .{ .affine = .{ .bits = 4, .group_size = 64 } }, s);
        defer freeBank(&bk_q);
        try cs.put("moe.gate.weight", bk_q.w);
        try cs.put("moe.gate.scales", bk_q.s);
        try cs.put("moe.gate.biases", bk_q.b);
        try tp_mod.sliceBank(&bk_q, &src, "moe.gate", 256, 128, .rows, .{ .rank = 0, .world_size = 4, .ops = fake_ops }, s);
        try testing.expectEqual(@as(c_int, 4), mlx.getShape(bk_q.w)[0]);
        try testing.expectEqual(@as(c_int, 32), mlx.getShape(bk_q.w)[1]);
        try testing.expectEqual(@as(u32, 4), cs.release_true);
    }

    // (d) Bias slicing: `.rows` shards 1-D vector; `.cols` keeps on rank 0 only and nulls ranks 1..N-1.
    {
        var cs = CountingSource.init(testing.allocator);
        defer cs.deinit();
        const b_full = try randArray(testing.allocator, &seed, &.{64}, 0.5, .float32, s);
        defer _ = mlx.mlx_array_free(b_full);
        try cs.put("proj.bias", b_full);
        const src = cs.source();

        var b_r0 = try cloneArr(b_full);
        defer freeArr(&b_r0);
        try tp_mod.sliceBias(&b_r0, &src, "proj", .cols, .{ .rank = 0, .world_size = 4, .ops = fake_ops }, s);
        try testing.expect(b_r0.ctx != null);
        try testing.expectEqual(@as(c_int, 64), mlx.getShape(b_r0)[0]);
        try testing.expectEqual(@as(u32, 1), cs.release_true);
        try testing.expect(src.tensor("proj.bias").ctx == null);

        var b_r1 = try cloneArr(b_full);
        defer freeArr(&b_r1);
        try tp_mod.sliceBias(&b_r1, null, "proj", .cols, .{ .rank = 1, .world_size = 4, .ops = fake_ops }, s);
        try testing.expect(b_r1.ctx == null);

        var b_rows = try cloneArr(b_full);
        defer freeArr(&b_rows);
        try tp_mod.sliceBias(&b_rows, null, "proj", .rows, .{ .rank = 2, .world_size = 4, .ops = fake_ops }, s);
        try testing.expectEqual(@as(c_int, 16), mlx.getShape(b_rows)[0]);
    }
}

fn runSwiGluParity(n_ranks: u32, mode: WeightMode, with_bias: bool, tol: f32) !void {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const hidden: c_int = 256;
    const inter: c_int = 512;
    var seed: u64 = 100 + n_ranks;

    var gate = try makeLinear(testing.allocator, &seed, hidden, inter, 0.08, mode, s);
    defer freeLinear(&gate);
    var up = try makeLinear(testing.allocator, &seed, hidden, inter, 0.08, mode, s);
    defer freeLinear(&up);
    var down = try makeLinear(testing.allocator, &seed, inter, hidden, 0.08, mode, s);
    defer freeLinear(&down);
    const act_dt: mlx.mlx_dtype = if (mode == .dense_f32) .float32 else .bfloat16;
    if (with_bias) {
        gate.bias = try randArray(testing.allocator, &seed, &.{inter}, 0.2, act_dt, s);
        up.bias = try randArray(testing.allocator, &seed, &.{inter}, 0.2, act_dt, s);
        down.bias = try randArray(testing.allocator, &seed, &.{hidden}, 0.2, act_dt, s);
    }
    const x = try randArray(testing.allocator, &seed, &.{ 1, 5, hidden }, 0.4, act_dt, s);
    defer _ = mlx.mlx_array_free(x);

    // TP1 reference
    const shared_ref = bases.Shared.init(1e-5, 1e-5);
    var g_ref = Graph.init(testing.allocator, s);
    defer g_ref.deinit();
    var c_ref: block.Ctx = .{ .g = &g_ref, .shared = &shared_ref, .mode = .prefill, .rows = 5, .slots = 1, .positions = &.{0} };
    const w_ref: mlp_mod.SwiGlu.Weights = .{ .gate = gate, .up = up, .down = down };
    const y_ref = try mlp_mod.SwiGlu.forward(&w_ref, &c_ref, x);
    try mlx.check(mlx.mlx_array_eval(y_ref));

    // TP-N lockstep execution across N real threads
    var mg: MockGroup = undefined;
    mg.init(n_ranks, s);
    defer mg.deinit();

    var rank_w: [MockGroup.max_ranks]mlp_mod.SwiGlu.Weights = undefined;
    var built: u32 = 0;
    defer for (0..built) |r| {
        freeLinear(&rank_w[r].gate);
        freeLinear(&rank_w[r].up);
        freeLinear(&rank_w[r].down);
    };
    for (0..n_ranks) |r| {
        const tp = mg.tp(@intCast(r));
        var gr = try cloneLinear(gate);
        errdefer freeLinear(&gr);
        var ur = try cloneLinear(up);
        errdefer freeLinear(&ur);
        var dr = try cloneLinear(down);
        errdefer freeLinear(&dr);
        try tp_mod.sliceLinear(&gr, null, "", hidden, inter, .rows, tp, s);
        try tp_mod.sliceLinear(&ur, null, "", hidden, inter, .rows, tp, s);
        try tp_mod.sliceLinear(&dr, null, "", inter, hidden, .cols, tp, s);
        rank_w[r] = .{ .gate = gr, .up = ur, .down = dr, .tp_sharded = true };
        built += 1;
    }

    var outs: [MockGroup.max_ranks]Array = @splat(.{});
    defer for (0..n_ranks) |r| freeArr(&outs[r]);
    var errs: [MockGroup.max_ranks]?anyerror = @splat(null);
    const Worker = struct {
        fn run(g_ptr: *MockGroup, rank: u32, w: *const mlp_mod.SwiGlu.Weights, inp: Array, sh: *const bases.Shared, out_slot: *Array, err_slot: *?anyerror) void {
            if (!g_ptr.enter(rank)) {
                err_slot.* = error.GroupAborted;
                return;
            }
            defer g_ptr.leave(rank);
            const ts = mlx.mlx_default_cpu_stream_new();
            defer _ = mlx.mlx_stream_free(ts);
            var gr = Graph.init(std.heap.c_allocator, ts);
            defer gr.deinit();
            var ctx: block.Ctx = .{ .g = &gr, .shared = sh, .mode = .prefill, .rows = 5, .slots = 1, .positions = &.{0}, .tp = g_ptr.tp(rank) };
            const y = mlp_mod.SwiGlu.forward(w, &ctx, inp) catch |e| {
                err_slot.* = e;
                g_ptr.abort();
                return;
            };
            const owned = mlx_array.materializedOwnedCopy(ts, y) catch |e| {
                err_slot.* = e;
                g_ptr.abort();
                return;
            };
            mlx.check(mlx.mlx_array_eval(owned)) catch |e| {
                _ = mlx.mlx_array_free(owned);
                err_slot.* = e;
                g_ptr.abort();
                return;
            };
            out_slot.* = owned;
        }
    };
    var threads: [MockGroup.max_ranks]std.Thread = undefined;
    for (0..n_ranks) |r| {
        threads[r] = try std.Thread.spawn(.{}, Worker.run, .{ &mg, @as(u32, @intCast(r)), &rank_w[r], x, &shared_ref, &outs[r], &errs[r] });
    }
    for (0..n_ranks) |r| threads[r].join();
    for (0..n_ranks) |r| if (errs[r]) |e| return e;
    try testing.expectEqual(@as(u32, 1), mg.collectives.load(.acquire));

    for (0..n_ranks) |r| {
        const diff = try parity.maxAbsDiffF32(outs[r], y_ref, s);
        try testing.expect(diff <= tol);
    }
}

test "tp SwiGlu: TP2 and TP4 parity across dense F32, BF16, Affine Q4/Q8 (gs 64/128) and bias-once" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    try runSwiGluParity(2, .dense_f32, true, 1e-4);
    try runSwiGluParity(4, .dense_f32, true, 1e-4);
    try runSwiGluParity(4, .dense_bf16, true, 2e-2);
    try runSwiGluParity(2, .{ .affine = .{ .bits = 4, .group_size = 64 } }, true, 2e-2);
    try runSwiGluParity(4, .{ .affine = .{ .bits = 8, .group_size = 128 } }, false, 2e-2);
}

test "tp GatedMlp: TP2 parity and bypasses offloadMlp when TP is active" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const hidden: c_int = 256;
    const inter: c_int = 512;
    var seed: u64 = 200;

    var gate = try makeLinear(testing.allocator, &seed, hidden, inter, 0.08, .dense_f32, s);
    defer freeLinear(&gate);
    var up = try makeLinear(testing.allocator, &seed, hidden, inter, 0.08, .dense_f32, s);
    defer freeLinear(&up);
    var down = try makeLinear(testing.allocator, &seed, inter, hidden, 0.08, .dense_f32, s);
    defer freeLinear(&down);
    const x = try randArray(testing.allocator, &seed, &.{ 1, 3, hidden }, 0.3, .float32, s);
    defer _ = mlx.mlx_array_free(x);

    const shared = bases.Shared.init(1e-5, 1e-5);
    var g_ref = Graph.init(testing.allocator, s);
    defer g_ref.deinit();
    var c_ref: block.Ctx = .{ .g = &g_ref, .shared = &shared, .mode = .prefill, .rows = 3, .slots = 1, .positions = &.{0} };
    const w_ref: mlp_mod.GatedMlp.Weights = .{ .gate = gate, .up = up, .down = down };
    const y_ref = try mlp_mod.GatedMlp.forward(&w_ref, &c_ref, x);
    try mlx.check(mlx.mlx_array_eval(y_ref));

    // Attach an offload hook that MUST NOT be invoked when TP is active.
    const OffloadTrap = struct {
        called: std.atomic.Value(bool) = .init(false),
        fn runMlp(ctx: *anyopaque, _: u32, _: abi.Array, _: *abi.Array) callconv(.c) bool {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.called.store(true, .release);
            return true;
        }
        fn runGdn(_: *anyopaque, _: u32, _: abi.Array, _: *abi.Array, _: *abi.Array) callconv(.c) bool {
            return false;
        }
    };
    var trap: OffloadTrap = .{};
    const offload_ops: abi.Offload = .{ .ctx = &trap, .mlp = &OffloadTrap.runMlp, .gdn_proj = &OffloadTrap.runGdn };

    var mg: MockGroup = undefined;
    mg.init(2, s);
    defer mg.deinit();
    var rw: [2]mlp_mod.GatedMlp.Weights = undefined;
    for (0..2) |r| {
        const tp = mg.tp(@intCast(r));
        var gr = try cloneLinear(gate);
        var ur = try cloneLinear(up);
        var dr = try cloneLinear(down);
        try tp_mod.sliceLinear(&gr, null, "", hidden, inter, .rows, tp, s);
        try tp_mod.sliceLinear(&ur, null, "", hidden, inter, .rows, tp, s);
        try tp_mod.sliceLinear(&dr, null, "", inter, hidden, .cols, tp, s);
        rw[r] = .{ .gate = gr, .up = ur, .down = dr, .tp_sharded = true };
    }
    defer for (&rw) |*w| {
        freeLinear(&w.gate);
        freeLinear(&w.up);
        freeLinear(&w.down);
    };

    var outs: [2]Array = @splat(.{});
    defer for (&outs) |*o| freeArr(o);
    var errs: [2]?anyerror = @splat(null);
    const Worker = struct {
        fn run(g_ptr: *MockGroup, rank: u32, w: *const mlp_mod.GatedMlp.Weights, inp: Array, sh: *const bases.Shared, off: *const abi.Offload, out_slot: *Array, err_slot: *?anyerror) void {
            if (!g_ptr.enter(rank)) return;
            defer g_ptr.leave(rank);
            const ts = mlx.mlx_default_cpu_stream_new();
            defer _ = mlx.mlx_stream_free(ts);
            var gr = Graph.init(std.heap.c_allocator, ts);
            defer gr.deinit();
            var ctx: block.Ctx = .{ .g = &gr, .shared = sh, .offload = off, .mode = .prefill, .rows = 3, .slots = 1, .positions = &.{0}, .tp = g_ptr.tp(rank) };
            const y = mlp_mod.GatedMlp.forward(w, &ctx, inp) catch |e| {
                err_slot.* = e;
                g_ptr.abort();
                return;
            };
            out_slot.* = mlx_array.materializedOwnedCopy(ts, y) catch |e| {
                err_slot.* = e;
                g_ptr.abort();
                return;
            };
            mlx.check(mlx.mlx_array_eval(out_slot.*)) catch |e| {
                err_slot.* = e;
                g_ptr.abort();
            };
        }
    };
    var t0 = try std.Thread.spawn(.{}, Worker.run, .{ &mg, 0, &rw[0], x, &shared, &offload_ops, &outs[0], &errs[0] });
    var t1 = try std.Thread.spawn(.{}, Worker.run, .{ &mg, 1, &rw[1], x, &shared, &offload_ops, &outs[1], &errs[1] });
    t0.join();
    t1.join();
    for (errs) |eo| if (eo) |e| return e;
    try testing.expect(!trap.called.load(.acquire));
    try testing.expect((try parity.maxAbsDiffF32(outs[0], y_ref, s)) <= 1e-4);
    try testing.expect((try parity.maxAbsDiffF32(outs[1], y_ref, s)) <= 1e-4);
}

fn runMoeParity(n_ranks: u32, mode: WeightMode, routed_sharded: bool, shared_sharded: bool, rows: c_int, tol: f32) !void {
    return runMoeParityEx(n_ranks, mode, routed_sharded, shared_sharded, rows, tol, false, null);
}

fn runMoeParityEx(n_ranks: u32, mode: WeightMode, routed_sharded: bool, shared_sharded: bool, rows: c_int, tol: f32, use_gpu: bool, clamp: ?u32) !void {
    const s = if (use_gpu) mlx.gpuStream() else mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const hidden: c_int = 128;
    const inter: c_int = if (routed_sharded) 256 else 128;
    const se_inter: c_int = if (shared_sharded) 256 else 128;
    const experts: c_int = 4;
    var seed: u64 = 300 + n_ranks + @as(u64, @intCast(rows));

    const act_dt: mlx.mlx_dtype = if (mode == .dense_f32) .float32 else .bfloat16;
    var router = try makeLinear(testing.allocator, &seed, hidden, experts, 0.2, if (mode == .dense_f32) .dense_f32 else .dense_bf16, s);
    defer freeLinear(&router);
    var gate = try makeBank(testing.allocator, &seed, experts, hidden, inter, 0.08, mode, s);
    defer freeBank(&gate);
    var up = try makeBank(testing.allocator, &seed, experts, hidden, inter, 0.08, mode, s);
    defer freeBank(&up);
    var down = try makeBank(testing.allocator, &seed, experts, inter, hidden, 0.08, mode, s);
    defer freeBank(&down);

    var se_gate = try makeLinear(testing.allocator, &seed, hidden, se_inter, 0.08, mode, s);
    defer freeLinear(&se_gate);
    var se_up = try makeLinear(testing.allocator, &seed, hidden, se_inter, 0.08, mode, s);
    defer freeLinear(&se_up);
    var se_down = try makeLinear(testing.allocator, &seed, se_inter, hidden, 0.08, mode, s);
    defer freeLinear(&se_down);

    const x = try randArray(testing.allocator, &seed, &.{ 1, rows, hidden }, 0.3, act_dt, s);
    defer _ = mlx.mlx_array_free(x);

    const shared_cfg = bases.Shared.init(1e-5, 1e-5);
    const w_ref: moe_mod.Moe.Weights = .{
        .router = router,
        .route = .softmax,
        .gate = gate,
        .up = up,
        .down = down,
        .shared = .{ .gate = se_gate, .up = se_up, .down = se_down },
        .top_k = 2,
        .experts = experts,
        .clamp = clamp,
    };
    var g_ref = Graph.init(testing.allocator, s);
    defer g_ref.deinit();
    var c_ref: block.Ctx = .{ .g = &g_ref, .shared = &shared_cfg, .mode = if (rows == 1) .decode else .prefill, .rows = rows, .slots = 1, .positions = &.{0} };
    const y_ref = try moe_mod.Moe.forward(&w_ref, &c_ref, x);
    try mlx.check(mlx.mlx_array_eval(y_ref));

    var mg: MockGroup = undefined;
    mg.init(n_ranks, s);
    defer mg.deinit();
    var rw: [MockGroup.max_ranks]moe_mod.Moe.Weights = undefined;
    var built: u32 = 0;
    defer for (0..built) |r| {
        freeLinear(&rw[r].router);
        freeBank(&rw[r].gate);
        freeBank(&rw[r].up);
        freeBank(&rw[r].down);
        if (rw[r].shared) |*se| {
            freeLinear(&se.gate);
            freeLinear(&se.up);
            freeLinear(&se.down);
        }
    };
    for (0..n_ranks) |r| {
        const tp = mg.tp(@intCast(r));
        var g_bk = try cloneBank(gate);
        var u_bk = try cloneBank(up);
        var d_bk = try cloneBank(down);
        if (routed_sharded) {
            const inter_u32: u32 = @intCast(inter);
            try tp_mod.sliceBank(&g_bk, null, "", hidden, inter_u32, .rows, tp, s);
            try tp_mod.sliceBank(&u_bk, null, "", hidden, inter_u32, .rows, tp, s);
            try tp_mod.sliceBank(&d_bk, null, "", inter_u32, hidden, .cols, tp, s);
        }

        var sg = try cloneLinear(se_gate);
        var su = try cloneLinear(se_up);
        var sd = try cloneLinear(se_down);
        if (shared_sharded) {
            const se_u32: u32 = @intCast(se_inter);
            try tp_mod.sliceLinear(&sg, null, "", hidden, se_u32, .rows, tp, s);
            try tp_mod.sliceLinear(&su, null, "", hidden, se_u32, .rows, tp, s);
            try tp_mod.sliceLinear(&sd, null, "", se_u32, hidden, .cols, tp, s);
        }
        rw[r] = .{
            .router = try cloneLinear(router),
            .route = .softmax,
            .gate = g_bk,
            .up = u_bk,
            .down = d_bk,
            .shared = .{ .gate = sg, .up = su, .down = sd, .tp_sharded = shared_sharded },
            .top_k = 2,
            .experts = experts,
            .clamp = clamp,
            .tp_sharded = routed_sharded,
        };
        built += 1;
    }

    var outs: [MockGroup.max_ranks]Array = @splat(.{});
    defer for (0..n_ranks) |r| freeArr(&outs[r]);
    var errs: [MockGroup.max_ranks]?anyerror = @splat(null);
    const Worker = struct {
        fn run(g_ptr: *MockGroup, rank: u32, w: *const moe_mod.Moe.Weights, inp: Array, nrows: c_int, sh: *const bases.Shared, gpu: bool, out_slot: *Array, err_slot: *?anyerror) void {
            if (!g_ptr.enter(rank)) return;
            defer g_ptr.leave(rank);
            const ts = if (gpu) mlx.gpuStream() else mlx.mlx_default_cpu_stream_new();
            defer _ = mlx.mlx_stream_free(ts);
            var gr = Graph.init(std.heap.c_allocator, ts);
            defer gr.deinit();
            var ctx: block.Ctx = .{ .g = &gr, .shared = sh, .mode = if (nrows == 1) .decode else .prefill, .rows = nrows, .slots = 1, .positions = &.{0}, .tp = g_ptr.tp(rank) };
            const y = moe_mod.Moe.forward(w, &ctx, inp) catch |e| {
                err_slot.* = e;
                g_ptr.abort();
                return;
            };
            out_slot.* = mlx_array.materializedOwnedCopy(ts, y) catch |e| {
                err_slot.* = e;
                g_ptr.abort();
                return;
            };
            mlx.check(mlx.mlx_array_eval(out_slot.*)) catch |e| {
                err_slot.* = e;
                g_ptr.abort();
            };
        }
    };
    var threads: [MockGroup.max_ranks]std.Thread = undefined;
    for (0..n_ranks) |r| {
        threads[r] = try std.Thread.spawn(.{}, Worker.run, .{ &mg, @as(u32, @intCast(r)), &rw[r], x, rows, &shared_cfg, use_gpu, &outs[r], &errs[r] });
    }
    for (0..n_ranks) |r| threads[r].join();
    for (0..n_ranks) |r| if (errs[r]) |e| return e;
    // Exactly ONE allSum per MoE layer when either routed or shared (or both) are sharded.
    const want_collectives: u32 = if (routed_sharded or shared_sharded) 1 else 0;
    try testing.expectEqual(want_collectives, mg.collectives.load(.acquire));

    for (0..n_ranks) |r| {
        const diff = try parity.maxAbsDiffF32(outs[r], y_ref, s);
        try testing.expect(diff <= tol);
        if (r > 0) {
            const rank_diff = try parity.maxAbsDiffF32(outs[r], outs[0], s);
            try testing.expectEqual(@as(f32, 0.0), rank_diff);
        }
    }
}

test "tp Moe: Metal GPU affine-4 decode mlpTpReplicatedRouted matches TP1 and agrees across ranks" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    // inter=128 replicated, se_inter=256 sharded across TP2 (se_inter_local=128, se_inter_local % inter == 0),
    // clamp=0 on Metal GPU exercises moe_affine4.decode and proves ungatedA4 refuses the mixed-sharding fusion.
    try runMoeParityEx(2, .{ .affine = .{ .bits = 4, .group_size = 64 } }, false, true, 1, 2e-2, true, 0);
}

test "tp Moe: TP2 and TP4 parity for routed + sharded-shared (1 allSum), replicated-shared, and replicated-routed/sharded-shared across dense & affine Q4" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    try runMoeParity(2, .dense_f32, true, true, 1, 1e-4);
    try runMoeParity(4, .dense_f32, true, true, 4, 1e-4);
    try runMoeParity(4, .dense_f32, true, false, 1, 1e-4);
    try runMoeParity(4, .dense_f32, false, true, 2, 1e-4);
    try runMoeParity(2, .{ .affine = .{ .bits = 4, .group_size = 64 } }, true, true, 1, 2e-2);
    try runMoeParity(4, .{ .affine = .{ .bits = 4, .group_size = 64 } }, true, true, 3, 2e-2);
    try runMoeParity(4, .{ .affine = .{ .bits = 4, .group_size = 64 } }, false, true, 1, 2e-2);
}

test "tp DecoderAttention: head-sharded TP2/TP4, replicated fallback, shared-KV kv_source consumer, and HybridAttention" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const hidden: c_int = 256;
    const heads: c_int = 8;
    const kv_heads: c_int = 4;
    const hd: c_int = 32;
    var seed: u64 = 400;

    // (a) Shared-KV two-layer DecoderAttention (layer 0 = source, layer 1 = consumer reading layer 0's KV), TP4.
    const SharedAttn = da_mod.DecoderAttention(.{ .kv_sharing = true });
    const geo_full: da_mod.Geo = .{
        .heads = heads,
        .kv_heads = kv_heads,
        .head_dim = hd,
        .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(hd))),
        .rope_dims = hd,
        .rope_base = 10000.0,
        .rope_scale = 1.0,
    };
    var l0_ref: SharedAttn.Weights = .{
        .q = try makeLinear(testing.allocator, &seed, hidden, heads * hd, 0.08, .dense_f32, s),
        .k = try makeLinear(testing.allocator, &seed, hidden, kv_heads * hd, 0.08, .dense_f32, s),
        .v = try makeLinear(testing.allocator, &seed, hidden, kv_heads * hd, 0.08, .dense_f32, s),
        .o = try makeLinear(testing.allocator, &seed, heads * hd, hidden, 0.08, .dense_f32, s),
        .geo = geo_full,
    };
    defer {
        freeLinear(&l0_ref.q);
        freeLinear(&l0_ref.k);
        freeLinear(&l0_ref.v);
        freeLinear(&l0_ref.o);
    }
    var l1_ref: SharedAttn.Weights = .{
        .q = try makeLinear(testing.allocator, &seed, hidden, heads * hd, 0.08, .dense_f32, s),
        .o = try makeLinear(testing.allocator, &seed, heads * hd, hidden, 0.08, .dense_f32, s),
        .geo = geo_full,
        .kv_source = 0,
    };
    defer {
        freeLinear(&l1_ref.q);
        freeLinear(&l1_ref.o);
    }
    const x_pf = try randArray(testing.allocator, &seed, &.{ 1, 4, hidden }, 0.3, .float32, s);
    defer _ = mlx.mlx_array_free(x_pf);
    const x_dec = try randArray(testing.allocator, &seed, &.{ 1, 1, hidden }, 0.3, .float32, s);
    defer _ = mlx.mlx_array_free(x_dec);

    const shared = bases.Shared.init(1e-5, 1e-5);
    var ref_cache = try test_cache.TestCache.init(testing.allocator, 2);
    defer ref_cache.deinit();
    var y1_pf_ref: Array = .{};
    defer freeArr(&y1_pf_ref);
    var y1_dec_ref: Array = .{};
    defer freeArr(&y1_dec_ref);
    {
        var g = Graph.init(testing.allocator, s);
        defer g.deinit();
        var c: block.Ctx = .{ .g = &g, .shared = &shared, .cache_ops = &test_cache.ops, .caches = &.{ref_cache.handle()}, .mode = .prefill, .rows = 4, .slots = 1, .positions = &.{0}, .layer = 0 };
        const h0 = try SharedAttn.forward(&l0_ref, &c, x_pf);
        c.layer = 1;
        const h1 = try SharedAttn.forward(&l1_ref, &c, h0);
        y1_pf_ref = try mlx_array.materializedOwnedCopy(s, h1);
        try mlx.check(mlx.mlx_array_eval(y1_pf_ref));
    }
    {
        var g = Graph.init(testing.allocator, s);
        defer g.deinit();
        var c: block.Ctx = .{ .g = &g, .shared = &shared, .cache_ops = &test_cache.ops, .caches = &.{ref_cache.handle()}, .mode = .decode, .rows = 1, .slots = 1, .positions = &.{4}, .layer = 0 };
        const h0 = try SharedAttn.forward(&l0_ref, &c, x_dec);
        c.layer = 1;
        const h1 = try SharedAttn.forward(&l1_ref, &c, h0);
        y1_dec_ref = try mlx_array.materializedOwnedCopy(s, h1);
        try mlx.check(mlx.mlx_array_eval(y1_dec_ref));
    }

    // Run both sharded (TP4) AND replicated-fallback (`tp_sharded = false`, TP2)
    for ([_]struct { n: u32, sharded: bool }{ .{ .n = 4, .sharded = true }, .{ .n = 2, .sharded = false } }) |arm| {
        var mg: MockGroup = undefined;
        mg.init(arm.n, s);
        defer mg.deinit();

        var rw0: [4]SharedAttn.Weights = undefined;
        var rw1: [4]SharedAttn.Weights = undefined;
        var caches: [4]test_cache.TestCache = undefined;
        for (0..arm.n) |r| {
            caches[r] = try test_cache.TestCache.init(testing.allocator, 2);
            const tp = mg.tp(@intCast(r));
            const rcut: tp_mod.Cut = if (arm.sharded) .rows else .none;
            const ccut: tp_mod.Cut = if (arm.sharded) .cols else .none;
            var q0 = try cloneLinear(l0_ref.q);
            var k0 = try cloneLinear(l0_ref.k);
            var v0 = try cloneLinear(l0_ref.v);
            var o0 = try cloneLinear(l0_ref.o);
            try tp_mod.sliceLinear(&q0, null, "", hidden, heads * hd, rcut, tp, s);
            try tp_mod.sliceLinear(&k0, null, "", hidden, kv_heads * hd, rcut, tp, s);
            try tp_mod.sliceLinear(&v0, null, "", hidden, kv_heads * hd, rcut, tp, s);
            try tp_mod.sliceLinear(&o0, null, "", heads * hd, hidden, ccut, tp, s);
            var q1 = try cloneLinear(l1_ref.q);
            var o1 = try cloneLinear(l1_ref.o);
            try tp_mod.sliceLinear(&q1, null, "", hidden, heads * hd, rcut, tp, s);
            try tp_mod.sliceLinear(&o1, null, "", heads * hd, hidden, ccut, tp, s);
            var geo = geo_full;
            if (arm.sharded) {
                geo.heads = @divExact(heads, @as(c_int, @intCast(arm.n)));
                geo.kv_heads = @divExact(kv_heads, @as(c_int, @intCast(arm.n)));
            }
            rw0[r] = .{ .q = q0, .k = k0, .v = v0, .o = o0, .geo = geo, .tp_sharded = arm.sharded };
            rw1[r] = .{ .q = q1, .o = o1, .geo = geo, .kv_source = 0, .tp_sharded = arm.sharded };
        }
        defer for (0..arm.n) |r| {
            caches[r].deinit();
            freeLinear(&rw0[r].q);
            freeLinear(&rw0[r].k);
            freeLinear(&rw0[r].v);
            freeLinear(&rw0[r].o);
            freeLinear(&rw1[r].q);
            freeLinear(&rw1[r].o);
        };

        const StepRun = struct {
            fn go(g_ptr: *MockGroup, rank: u32, w0: *const SharedAttn.Weights, w1: *const SharedAttn.Weights, tc: *test_cache.TestCache, inp: Array, nrows: c_int, sh: *const bases.Shared, out_slot: *Array, err_slot: *?anyerror) void {
                if (!g_ptr.enter(rank)) return;
                defer g_ptr.leave(rank);
                const ts = mlx.mlx_default_cpu_stream_new();
                defer _ = mlx.mlx_stream_free(ts);
                var gr = Graph.init(std.heap.c_allocator, ts);
                defer gr.deinit();
                var ch = [_]abi.Handle{tc.handle()};
                const p = [_]u32{@intCast(tc.layers[0].rows)};
                var ctx: block.Ctx = .{ .g = &gr, .shared = sh, .cache_ops = &test_cache.ops, .caches = &ch, .mode = if (nrows == 1) .decode else .prefill, .rows = nrows, .slots = 1, .positions = &p, .layer = 0, .tp = g_ptr.tp(rank) };
                const h0 = SharedAttn.forward(w0, &ctx, inp) catch |e| {
                    err_slot.* = e;
                    g_ptr.abort();
                    return;
                };
                ctx.layer = 1;
                const h1 = SharedAttn.forward(w1, &ctx, h0) catch |e| {
                    err_slot.* = e;
                    g_ptr.abort();
                    return;
                };
                out_slot.* = mlx_array.materializedOwnedCopy(ts, h1) catch |e| {
                    err_slot.* = e;
                    g_ptr.abort();
                    return;
                };
                mlx.check(mlx.mlx_array_eval(out_slot.*)) catch |e| {
                    err_slot.* = e;
                    g_ptr.abort();
                };
            }
        };
        for ([_]struct { inp: Array, nrows: c_int, ref: Array }{ .{ .inp = x_pf, .nrows = 4, .ref = y1_pf_ref }, .{ .inp = x_dec, .nrows = 1, .ref = y1_dec_ref } }) |st| {
            mg.resetStep();
            var outs: [4]Array = @splat(.{});
            defer for (0..arm.n) |r| freeArr(&outs[r]);
            var errs: [4]?anyerror = @splat(null);
            var th: [4]std.Thread = undefined;
            for (0..arm.n) |r| th[r] = try std.Thread.spawn(.{}, StepRun.go, .{ &mg, @as(u32, @intCast(r)), &rw0[r], &rw1[r], &caches[r], st.inp, st.nrows, &shared, &outs[r], &errs[r] });
            for (0..arm.n) |r| th[r].join();
            for (0..arm.n) |r| if (errs[r]) |e| return e;
            for (0..arm.n) |r| try testing.expect((try parity.maxAbsDiffF32(outs[r], st.ref, s)) <= 1e-4);
        }
        try testing.expectEqual(if (arm.sharded) @as(u32, 4) else @as(u32, 0), mg.collectives.load(.acquire));
    }

    // (b) HybridAttention TP2 parity (prefill + decode).
    {
        const hw_ref: attn_mod.HybridAttention.Weights = .{ .q = l0_ref.q, .k = l0_ref.k, .v = l0_ref.v, .o = l0_ref.o, .geo = geo_full };
        var hc_ref = try test_cache.TestCache.init(testing.allocator, 1);
        defer hc_ref.deinit();
        var g_ref = Graph.init(testing.allocator, s);
        defer g_ref.deinit();
        var c_ref: block.Ctx = .{ .g = &g_ref, .shared = &shared, .cache_ops = &test_cache.ops, .caches = &.{hc_ref.handle()}, .mode = .prefill, .rows = 4, .slots = 1, .positions = &.{0} };
        const hy_ref = try attn_mod.HybridAttention.forward(&hw_ref, &c_ref, x_pf);
        try mlx.check(mlx.mlx_array_eval(hy_ref));

        var mg: MockGroup = undefined;
        mg.init(2, s);
        defer mg.deinit();
        var hw: [2]attn_mod.HybridAttention.Weights = undefined;
        var hc: [2]test_cache.TestCache = undefined;
        for (0..2) |r| {
            hc[r] = try test_cache.TestCache.init(testing.allocator, 1);
            const tp = mg.tp(@intCast(r));
            var q = try cloneLinear(l0_ref.q);
            var k = try cloneLinear(l0_ref.k);
            var v = try cloneLinear(l0_ref.v);
            var o = try cloneLinear(l0_ref.o);
            try tp_mod.sliceLinear(&q, null, "", hidden, heads * hd, .rows, tp, s);
            try tp_mod.sliceLinear(&k, null, "", hidden, kv_heads * hd, .rows, tp, s);
            try tp_mod.sliceLinear(&v, null, "", hidden, kv_heads * hd, .rows, tp, s);
            try tp_mod.sliceLinear(&o, null, "", heads * hd, hidden, .cols, tp, s);
            var geo = geo_full;
            geo.heads = @divExact(heads, 2);
            geo.kv_heads = @divExact(kv_heads, 2);
            hw[r] = .{ .q = q, .k = k, .v = v, .o = o, .geo = geo, .tp_sharded = true };
        }
        defer for (0..2) |r| {
            hc[r].deinit();
            freeLinear(&hw[r].q);
            freeLinear(&hw[r].k);
            freeLinear(&hw[r].v);
            freeLinear(&hw[r].o);
        };

        var outs: [2]Array = @splat(.{});
        defer for (&outs) |*o| freeArr(o);
        var errs: [2]?anyerror = @splat(null);
        const HRun = struct {
            fn go(g_ptr: *MockGroup, rank: u32, w: *const attn_mod.HybridAttention.Weights, tc: *test_cache.TestCache, inp: Array, sh: *const bases.Shared, out_slot: *Array, err_slot: *?anyerror) void {
                if (!g_ptr.enter(rank)) return;
                defer g_ptr.leave(rank);
                const ts = mlx.mlx_default_cpu_stream_new();
                defer _ = mlx.mlx_stream_free(ts);
                var gr = Graph.init(std.heap.c_allocator, ts);
                defer gr.deinit();
                var ch = [_]abi.Handle{tc.handle()};
                var ctx: block.Ctx = .{ .g = &gr, .shared = sh, .cache_ops = &test_cache.ops, .caches = &ch, .mode = .prefill, .rows = 4, .slots = 1, .positions = &.{0}, .tp = g_ptr.tp(rank) };
                const y = attn_mod.HybridAttention.forward(w, &ctx, inp) catch |e| {
                    err_slot.* = e;
                    g_ptr.abort();
                    return;
                };
                out_slot.* = mlx_array.materializedOwnedCopy(ts, y) catch |e| {
                    err_slot.* = e;
                    g_ptr.abort();
                    return;
                };
                mlx.check(mlx.mlx_array_eval(out_slot.*)) catch |e| {
                    err_slot.* = e;
                    g_ptr.abort();
                };
            }
        };
        var t0 = try std.Thread.spawn(.{}, HRun.go, .{ &mg, 0, &hw[0], &hc[0], x_pf, &shared, &outs[0], &errs[0] });
        var t1 = try std.Thread.spawn(.{}, HRun.go, .{ &mg, 1, &hw[1], &hc[1], x_pf, &shared, &outs[1], &errs[1] });
        t0.join();
        t1.join();
        for (errs) |eo| if (eo) |e| return e;
        try testing.expect((try parity.maxAbsDiffF32(outs[0], hy_ref, s)) <= 1e-4);
        try testing.expect((try parity.maxAbsDiffF32(outs[1], hy_ref, s)) <= 1e-4);
    }
}

const TestDecoder = bases.Decoder(.{
    .embed = embed_mod.TableEmbed,
    .norm = norm_mod.RmsNorm,
    .mixer = attn_mod.Attention,
    .mlp = mlp_mod.SwiGlu,
    .seam = seam_mod.ResidualTail,
    .head = head_mod.LmHead,
});

test "tp Decoder + LmHead: TP1 vs TP2 vs TP4 exact greedy parity across prefill, decode, batched_rows, verify, and worker null-LmHead hidden root" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);

    // First verify LmHead returns error.LmHeadAbsent when weight is null (untied worker rank).
    {
        var g = Graph.init(testing.allocator, s);
        defer g.deinit();
        const sh = bases.Shared.init(1e-5, 1e-5);
        var c: block.Ctx = .{ .g = &g, .shared = &sh, .mode = .decode, .rows = 1, .positions = &.{0} };
        var dseed: u64 = 1;
        const dummy_x = try randArray(testing.allocator, &dseed, &.{ 1, 1, 16 }, 0.1, .float32, s);
        defer _ = mlx.mlx_array_free(dummy_x);
        const empty_head: head_mod.LmHead.Weights = .{ .w = .{} };
        try testing.expectError(error.LmHeadAbsent, head_mod.LmHead.forward(&empty_head, &c, dummy_x));
    }

    const Arm = struct { n: u32, mode: WeightMode, tied: bool, tol: f32 };
    for ([_]Arm{
        .{ .n = 2, .mode = .dense_f32, .tied = false, .tol = 1e-4 },
        .{ .n = 4, .mode = .dense_f32, .tied = true, .tol = 1e-4 },
        .{ .n = 4, .mode = .{ .affine = .{ .bits = 4, .group_size = 64 } }, .tied = false, .tol = 2e-2 },
    }) |arm| {
        const vocab: c_int = 64;
        const hidden: c_int = 256;
        const inter: c_int = 512;
        const heads: c_int = 8;
        const kv_heads: c_int = 4;
        const hd: c_int = 32;
        const n_layers: usize = 2;
        var seed: u64 = 700 + arm.n + (if (arm.tied) @as(u64, 10) else 0);
        const act_dt: mlx.mlx_dtype = if (arm.mode == .dense_f32) .float32 else .bfloat16;

        const embed_w = try randArray(testing.allocator, &seed, &.{ vocab, hidden }, 1.0, act_dt, s);
        defer _ = mlx.mlx_array_free(embed_w);
        const head_w = if (arm.tied) try cloneArr(embed_w) else try randArray(testing.allocator, &seed, &.{ vocab, hidden }, 0.05, act_dt, s);
        defer _ = mlx.mlx_array_free(head_w);
        const norm_ones = try testing.allocator.alloc(f32, hidden);
        defer testing.allocator.free(norm_ones);
        @memset(norm_ones, 0.5);
        const final_norm_f = mlx.mlx_array_new_data(norm_ones.ptr, &[_]c_int{hidden}, 1, .float32);
        defer _ = mlx.mlx_array_free(final_norm_f);
        var final_norm = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(final_norm);
        try mlx.check(mlx.mlx_astype(&final_norm, final_norm_f, act_dt, s));
        try mlx.check(mlx.mlx_array_eval(final_norm));

        const geo_full: da_mod.Geo = .{
            .heads = heads,
            .kv_heads = kv_heads,
            .head_dim = hd,
            .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(hd))),
            .rope_dims = hd,
            .rope_base = 10000.0,
            .rope_scale = 1.0,
        };
        var ref_layers: [n_layers]TestDecoder.Layer = undefined;
        for (0..n_layers) |li| {
            ref_layers[li] = .{
                .input_norm = try cloneArr(final_norm),
                .post_norm = try cloneArr(final_norm),
                .mixer = .{
                    .q = try makeLinear(testing.allocator, &seed, hidden, heads * hd, 0.08, arm.mode, s),
                    .k = try makeLinear(testing.allocator, &seed, hidden, kv_heads * hd, 0.08, arm.mode, s),
                    .v = try makeLinear(testing.allocator, &seed, hidden, kv_heads * hd, 0.08, arm.mode, s),
                    .o = try makeLinear(testing.allocator, &seed, heads * hd, hidden, 0.08, arm.mode, s),
                    .geo = geo_full,
                },
                .mlp = .{
                    .gate = try makeLinear(testing.allocator, &seed, hidden, inter, 0.08, arm.mode, s),
                    .up = try makeLinear(testing.allocator, &seed, hidden, inter, 0.08, arm.mode, s),
                    .down = try makeLinear(testing.allocator, &seed, inter, hidden, 0.08, arm.mode, s),
                },
            };
        }
        defer for (&ref_layers) |*L| {
            freeArr(&L.input_norm);
            freeArr(&L.post_norm);
            freeLinear(&L.mixer.q);
            freeLinear(&L.mixer.k);
            freeLinear(&L.mixer.v);
            freeLinear(&L.mixer.o);
            freeLinear(&L.mlp.gate);
            freeLinear(&L.mlp.up);
            freeLinear(&L.mlp.down);
        };

        var ref_model: bases.Model(TestDecoder) = .{
            .weights = .{
                .embed = .{ .table = .{ .w = embed_w }, .hidden = hidden, .act = act_dt },
                .layers = &ref_layers,
                .final_norm = final_norm,
                .head = .{ .w = head_w },
            },
            .shared = bases.Shared.init(1e-5, 1e-5),
            .a = testing.allocator,
            .s = s,
        };
        defer ref_model.shared.deinit();

        // Build N-rank sharded models (workers get null LmHead when untied!).
        var mg: MockGroup = undefined;
        mg.init(arm.n, s);
        defer mg.deinit();
        var rank_layers: [4][n_layers]TestDecoder.Layer = undefined;
        var rank_models: [4]bases.Model(TestDecoder) = undefined;
        var rank_caches_s0: [4]test_cache.TestCache = undefined;
        var rank_caches_s1: [4]test_cache.TestCache = undefined;
        for (0..arm.n) |r| {
            rank_caches_s0[r] = try test_cache.TestCache.init(testing.allocator, n_layers);
            rank_caches_s1[r] = try test_cache.TestCache.init(testing.allocator, n_layers);
            const tp = mg.tp(@intCast(r));
            var geo = geo_full;
            geo.heads = @divExact(heads, @as(c_int, @intCast(arm.n)));
            geo.kv_heads = @divExact(kv_heads, @as(c_int, @intCast(arm.n)));
            for (0..n_layers) |li| {
                var q = try cloneLinear(ref_layers[li].mixer.q);
                var k = try cloneLinear(ref_layers[li].mixer.k);
                var v = try cloneLinear(ref_layers[li].mixer.v);
                var o = try cloneLinear(ref_layers[li].mixer.o);
                var ga = try cloneLinear(ref_layers[li].mlp.gate);
                var up = try cloneLinear(ref_layers[li].mlp.up);
                var dn = try cloneLinear(ref_layers[li].mlp.down);
                try tp_mod.sliceLinear(&q, null, "", hidden, heads * hd, .rows, tp, s);
                try tp_mod.sliceLinear(&k, null, "", hidden, kv_heads * hd, .rows, tp, s);
                try tp_mod.sliceLinear(&v, null, "", hidden, kv_heads * hd, .rows, tp, s);
                try tp_mod.sliceLinear(&o, null, "", heads * hd, hidden, .cols, tp, s);
                try tp_mod.sliceLinear(&ga, null, "", hidden, inter, .rows, tp, s);
                try tp_mod.sliceLinear(&up, null, "", hidden, inter, .rows, tp, s);
                try tp_mod.sliceLinear(&dn, null, "", inter, hidden, .cols, tp, s);
                rank_layers[r][li] = .{
                    .input_norm = try cloneArr(final_norm),
                    .post_norm = try cloneArr(final_norm),
                    .mixer = .{ .q = q, .k = k, .v = v, .o = o, .geo = geo, .tp_sharded = true },
                    .mlp = .{ .gate = ga, .up = up, .down = dn, .tp_sharded = true },
                };
            }
            const worker_head: Array = if (r == 0 or arm.tied) head_w else .{};
            rank_models[r] = .{
                .weights = .{
                    .embed = .{ .table = .{ .w = embed_w }, .hidden = hidden, .act = act_dt },
                    .layers = &rank_layers[r],
                    .final_norm = final_norm,
                    .head = .{ .w = worker_head },
                },
                .shared = bases.Shared.init(1e-5, 1e-5),
                .a = testing.allocator,
                .s = s,
                .tp = tp,
            };
        }
        defer for (0..arm.n) |r| {
            rank_caches_s0[r].deinit();
            rank_caches_s1[r].deinit();
            rank_models[r].shared.deinit();
            for (&rank_layers[r]) |*L| {
                freeArr(&L.input_norm);
                freeArr(&L.post_norm);
                freeLinear(&L.mixer.q);
                freeLinear(&L.mixer.k);
                freeLinear(&L.mixer.v);
                freeLinear(&L.mixer.o);
                freeLinear(&L.mlp.gate);
                freeLinear(&L.mlp.up);
                freeLinear(&L.mlp.down);
            }
        };

        var ref_c0 = try test_cache.TestCache.init(testing.allocator, n_layers);
        defer ref_c0.deinit();
        var ref_c1 = try test_cache.TestCache.init(testing.allocator, n_layers);
        defer ref_c1.deinit();

        const StepSpec = struct {
            tokens: []const u32,
            mode: abi.Mode,
            logits: abi.Logits,
            slot_idx: u8, // 0, 1, or 2 = batched [s0, s1]
        };
        const steps = [_]StepSpec{
            .{ .tokens = &.{ 3, 7, 11, 19 }, .mode = .prefill, .logits = .last_row, .slot_idx = 0 },
            .{ .tokens = &.{ 5, 9, 13 }, .mode = .prefill, .logits = .last_row, .slot_idx = 1 },
            .{ .tokens = &.{21}, .mode = .decode, .logits = .last_row, .slot_idx = 0 },
            .{ .tokens = &.{ 23, 29 }, .mode = .batched_rows, .logits = .all_rows, .slot_idx = 2 },
            .{ .tokens = &.{ 31, 37, 41 }, .mode = .verify, .logits = .all_rows, .slot_idx = 0 },
        };

        for (steps) |st| {
            // TP1 reference step
            var ref_caches_arr = [_]abi.Handle{ ref_c0.handle(), ref_c1.handle() };
            var ref_one_cache = [_]abi.Handle{if (st.slot_idx == 1) ref_c1.handle() else ref_c0.handle()};
            const ref_sids_b = [_]u32{ 1, 2 };
            const ref_sids_1 = [_]u32{if (st.slot_idx == 1) 2 else 1};
            const ref_pos_b = [_]u32{ @intCast(ref_c0.layers[0].rows), @intCast(ref_c1.layers[0].rows) };
            const ref_pos_1 = [_]u32{@intCast(if (st.slot_idx == 1) ref_c1.layers[0].rows else ref_c0.layers[0].rows)};
            const ref_f: abi.Forward = .{
                .mode = st.mode,
                .logits = st.logits,
                .want_hidden = true,
                .rows = if (st.slot_idx == 2) 1 else @intCast(st.tokens.len),
                .tokens = abi.Span(u32).of(st.tokens),
                .slots = if (st.slot_idx == 2) abi.Span(u32).of(&ref_sids_b) else abi.Span(u32).of(&ref_sids_1),
                .positions = if (st.slot_idx == 2) abi.Span(u32).of(&ref_pos_b) else abi.Span(u32).of(&ref_pos_1),
                .caches = if (st.slot_idx == 2) abi.Span(abi.Handle).of(&ref_caches_arr) else abi.Span(abi.Handle).of(&ref_one_cache),
                .cache_ops = &test_cache.ops,
            };
            var ref_out: abi.ForwardOut = .{};
            try testing.expect(run_mod.tableForward(TestDecoder, &ref_model, &ref_f, &ref_out).isOk());
            defer {
                if (ref_out.logits.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = ref_out.logits.ctx });
                if (ref_out.hidden.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = ref_out.hidden.ctx });
            }
            try mlx.check(mlx.mlx_array_eval(.{ .ctx = ref_out.logits.ctx }));
            try mlx.check(mlx.mlx_array_eval(.{ .ctx = ref_out.hidden.ctx }));

            // TP-N lockstep step: rank 0 requests logits + hidden; workers ALWAYS request logits = .none, want_hidden = true!
            mg.resetStep();
            var rank_outs: [4]abi.ForwardOut = @splat(.{});
            defer for (0..arm.n) |r| {
                if (rank_outs[r].logits.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = rank_outs[r].logits.ctx });
                if (rank_outs[r].hidden.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = rank_outs[r].hidden.ctx });
            };
            var errs: [4]?anyerror = @splat(null);
            const FwdWorker = struct {
                fn go(
                    g_ptr: *MockGroup,
                    rank: u32,
                    mdl: *bases.Model(TestDecoder),
                    c0: *test_cache.TestCache,
                    c1: *test_cache.TestCache,
                    spec: StepSpec,
                    out_p: *abi.ForwardOut,
                    err_p: *?anyerror,
                ) void {
                    if (!g_ptr.enter(rank)) return;
                    defer g_ptr.leave(rank);
                    const ts = mlx.mlx_default_cpu_stream_new();
                    defer _ = mlx.mlx_stream_free(ts);
                    mdl.s = ts;
                    var cs = [_]abi.Handle{ c0.handle(), c1.handle() };
                    var one_c = [_]abi.Handle{if (spec.slot_idx == 1) c1.handle() else c0.handle()};
                    const sids_b = [_]u32{ 1, 2 };
                    const sids_1 = [_]u32{if (spec.slot_idx == 1) 2 else 1};
                    const pos_b = [_]u32{ @intCast(c0.layers[0].rows), @intCast(c1.layers[0].rows) };
                    const pos_1 = [_]u32{@intCast(if (spec.slot_idx == 1) c1.layers[0].rows else c0.layers[0].rows)};
                    const fwd: abi.Forward = .{
                        .mode = spec.mode,
                        .logits = if (rank == 0) spec.logits else .none,
                        .want_hidden = true,
                        .rows = if (spec.slot_idx == 2) 1 else @intCast(spec.tokens.len),
                        .tokens = abi.Span(u32).of(spec.tokens),
                        .slots = if (spec.slot_idx == 2) abi.Span(u32).of(&sids_b) else abi.Span(u32).of(&sids_1),
                        .positions = if (spec.slot_idx == 2) abi.Span(u32).of(&pos_b) else abi.Span(u32).of(&pos_1),
                        .caches = if (spec.slot_idx == 2) abi.Span(abi.Handle).of(&cs) else abi.Span(abi.Handle).of(&one_c),
                        .cache_ops = &test_cache.ops,
                    };
                    const v = run_mod.tableForward(TestDecoder, mdl, &fwd, out_p);
                    if (!v.isOk()) {
                        err_p.* = error.ForwardFailed;
                        g_ptr.abort();
                        return;
                    }
                    if (rank == 0 and out_p.logits.ctx != null) {
                        mlx.check(mlx.mlx_array_eval(.{ .ctx = out_p.logits.ctx })) catch |e| {
                            err_p.* = e;
                            g_ptr.abort();
                            return;
                        };
                    }
                    if (out_p.hidden.ctx != null) {
                        mlx.check(mlx.mlx_array_eval(.{ .ctx = out_p.hidden.ctx })) catch |e| {
                            err_p.* = e;
                            g_ptr.abort();
                        };
                    }
                }
            };
            var th: [4]std.Thread = undefined;
            for (0..arm.n) |r| {
                th[r] = try std.Thread.spawn(.{}, FwdWorker.go, .{ &mg, @as(u32, @intCast(r)), &rank_models[r], &rank_caches_s0[r], &rank_caches_s1[r], st, &rank_outs[r], &errs[r] });
            }
            for (0..arm.n) |r| th[r].join();
            for (0..arm.n) |r| if (errs[r]) |e| return e;

            // Rank 0 logits match TP1 within tolerance AND argmax greedy tokens match exactly.
            try testing.expect(rank_outs[0].logits.ctx != null);
            const logit_diff = try parity.maxAbsDiffF32(.{ .ctx = rank_outs[0].logits.ctx }, .{ .ctx = ref_out.logits.ctx }, s);
            try testing.expect(logit_diff <= arm.tol);

            const n_rows: usize = if (st.logits == .last_row) 1 else st.tokens.len;
            const ref_l = try testing.allocator.alloc(f32, n_rows * @as(usize, @intCast(vocab)));
            defer testing.allocator.free(ref_l);
            const tp_l = try testing.allocator.alloc(f32, n_rows * @as(usize, @intCast(vocab)));
            defer testing.allocator.free(tp_l);
            try parity.testReadF32(.{ .ctx = ref_out.logits.ctx }, ref_l, s);
            try parity.testReadF32(.{ .ctx = rank_outs[0].logits.ctx }, tp_l, s);
            for (0..n_rows) |ri| {
                const v_sz: usize = @intCast(vocab);
                const r_arg = std.mem.indexOfMax(f32, ref_l[ri * v_sz ..][0..v_sz]);
                const t_arg = std.mem.indexOfMax(f32, tp_l[ri * v_sz ..][0..v_sz]);
                try testing.expectEqual(r_arg, t_arg);
            }

            // Workers produced NO logits (null LmHead never touched) and matching evaluated `hidden` root!
            for (1..arm.n) |r| {
                try testing.expect(rank_outs[r].logits.ctx == null);
                try testing.expect(rank_outs[r].hidden.ctx != null);
                const h_rank0 = try parity.maxAbsDiffF32(.{ .ctx = rank_outs[r].hidden.ctx }, .{ .ctx = rank_outs[0].hidden.ctx }, s);
                try testing.expectEqual(@as(f32, 0), h_rank0);
                const h_diff = try parity.maxAbsDiffF32(.{ .ctx = rank_outs[r].hidden.ctx }, .{ .ctx = ref_out.hidden.ctx }, s);
                try testing.expect(h_diff <= arm.tol);
            }
        }
    }
}
