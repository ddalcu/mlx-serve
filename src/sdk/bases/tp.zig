//! Generic N-rank tensor-parallel primitives for `sdk/bases` blocks and loaders:
//! collective context (`Tp`), orientation-aware weight/bank/bias slicing with exact-handle
//! source release, fail-closed quant/feature guards, and the single-source-of-truth
//! `TpPlacement` planner shared by loaders and cluster memory billing.

const std = @import("std");
const abi = @import("../../abi/plugin.zig");
const quant_abi = @import("../../abi/quant.zig");
const mlx = @import("../../mlx/ffi.zig");
const ops = @import("../../mlx/ops.zig");
const mlx_array = @import("../../mlx/array.zig");
const QuantMode = @import("../quant/params.zig").QuantMode;
const linear = @import("blocks/linear.zig");
const moe = @import("blocks/moe.zig");
const fused_rows = @import("../blocks/linear/fused_rows.zig");

const Array = ops.Array;
const Graph = ops.Graph;
const Linear = linear.Linear;

/// Tensor-parallel collective context carried on `block.Ctx` and `run.Run`.
/// Inactive (`world_size == 1`, `ops == null`) by default: zero overhead when standalone.
pub const Tp = struct {
    rank: u32 = 0,
    world_size: u32 = 1,
    ops: ?abi.DistOps = null,

    pub fn active(self: Tp) bool {
        return self.world_size > 1 and self.ops != null;
    }

    pub fn fromLoadCtx(ctx: *const abi.LoadCtx) !Tp {
        const d = ctx.distOps() orelse return .{};
        if (d.world_size <= 1) return .{};
        if (d.rank >= d.world_size) return error.DistBadRank;
        return .{ .rank = d.rank, .world_size = d.world_size, .ops = d.copy() };
    }

    pub fn allSum(self: Tp, g: *Graph, x: Array) !Array {
        if (!self.active()) return x;
        const d = self.ops.?;
        var out: abi.Array = .{};
        const v = d.all_sum(d.ctx, .{ .ctx = x.ctx }, &out);
        if (!v.isOk() or out.ctx == null) return error.DistCollectiveFailed;
        return g.adopt(.{ .ctx = out.ctx });
    }
};

/// Which logical projection axis to shard across ranks.
pub const Cut = enum {
    /// Replicated whole on every rank.
    none,
    /// Column-parallel / output channels (`q`, `k`, `v`, `gate`, `up`, expert `gate`/`up`).
    rows,
    /// Row-parallel / input channels (`o`, `down`, expert `down`).
    cols,
};

/// Minimum alignment quantum along a quantized `.cols` input axis per rank.
pub fn quantStride(group_size: u32) u32 {
    return @max(@as(u32, 64), group_size);
}

// ── Fail-closed quant and feature guards ──

pub fn checkQuantMode(mode: QuantMode) !void {
    switch (mode) {
        .affine, .nvfp4, .mxfp4, .mxfp8 => {},
        .gguf => return error.DistQuantUnsupported,
    }
}

/// Fails closed on any unsupported quantization mode/method or malformed `quantization` JSON block under TP.
pub fn checkBlockJson(block_json: []const u8) !void {
    if (block_json.len == 0 or std.mem.eql(u8, block_json, "{}")) return;
    var arena = std.heap.ArenaAllocator.init(std.heap.c_allocator);
    defer arena.deinit();
    const doc = std.json.parseFromSliceLeaky(std.json.Value, arena.allocator(), block_json, .{}) catch return error.DistQuantUnsupported;
    if (doc != .object) return error.DistQuantUnsupported;
    try checkQuantObject(doc.object);
}

fn checkQuantObject(obj: std.json.ObjectMap) !void {
    if (obj.get("weight_block_size") != null) return error.DistQuantUnsupported;
    if (obj.get("mode")) |m| {
        if (m != .string) return error.DistQuantUnsupported;
        const s = m.string;
        if (!(std.mem.eql(u8, s, "affine") or
            std.mem.eql(u8, s, "nvfp4") or
            std.mem.eql(u8, s, "mxfp4") or
            std.mem.eql(u8, s, "mxfp8")))
        {
            return error.DistQuantUnsupported;
        }
    }
    if (obj.get("quant_method")) |qm| {
        if (qm != .string or !std.mem.eql(u8, qm.string, "modelopt")) {
            return error.DistQuantUnsupported;
        }
    }
    var it = obj.iterator();
    while (it.next()) |e| if (e.value_ptr.* == .object) {
        try checkQuantObject(e.value_ptr.object);
    };
}

/// Refuses unsupported quantization formats or runtime projection features under TP.
pub fn checkLinear(l: *const Linear) !void {
    try checkQuantMode(l.mode);
    if (l.s.ctx != null) {
        if (l.bits == 0 or mlx.mlx_array_dtype(l.s) == .bool_) return error.DistQuantUnsupported;
    }
    if (l.ext != null) return error.DistFeatureUnsupported;
    if (l.rht != null or l.signs.ctx != null) return error.DistFeatureUnsupported;
    if (l.lora_count > 0) return error.DistFeatureUnsupported;
}

/// Refuses unsupported expert bank quant layouts under TP.
pub fn checkBank(bk: *const moe.Bank) !void {
    try checkQuantMode(bk.qp.mode);
    if (bk.s.ctx != null) {
        if (bk.qp.bits == 0 or mlx.mlx_array_dtype(bk.s) == .bool_) return error.DistQuantUnsupported;
    }
}

// ── Orientation-aware slicing and exact-handle source release ──

/// Slices `a` along `axis` in `[start, stop)` into a newly allocated contiguous buffer and evaluates it.
/// Never returns a strided view that aliases the parent buffer.
pub fn sliceAxisMaterialized(a: Array, axis: usize, start: c_int, stop: c_int, s: mlx.mlx_stream) !Array {
    const sh = mlx.getShape(a);
    if (axis >= sh.len or sh.len > 8) return error.DistBadShape;
    if (start < 0 or stop < start or stop > sh[axis]) return error.DistBadShape;
    var lo: [8]c_int = @splat(0);
    var hi: [8]c_int = undefined;
    const st: [8]c_int = @splat(1);
    for (sh, 0..) |d, i| hi[i] = d;
    lo[axis] = start;
    hi[axis] = stop;
    var view = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(view);
    try mlx.check(mlx.mlx_slice(&view, a, &lo, sh.len, &hi, sh.len, &st, sh.len, s));
    const owned = try mlx_array.materializedOwnedCopy(s, view);
    errdefer _ = mlx.mlx_array_free(owned);
    try mlx.check(mlx.mlx_array_eval(owned));
    return owned;
}

/// Materializes an owned copy of `a` (whole tensor) and evaluates it, breaking any alias to a source buffer.
fn materializeWhole(a: Array, s: mlx.mlx_stream) !Array {
    const owned = try mlx_array.materializedOwnedCopy(s, a);
    errdefer _ = mlx.mlx_array_free(owned);
    try mlx.check(mlx.mlx_array_eval(owned));
    return owned;
}

/// Releases the exact `abi.Array` handle stored in `src` under `<base>.<suffix>`.
/// Returns true iff `src` held the key and released it.
pub fn releaseSourceKey(src: *const quant_abi.Source, base: []const u8, suffix: []const u8) bool {
    if (base.len == 0) return false;
    var nb: [320]u8 = undefined;
    const full = std.fmt.bufPrint(&nb, "{s}.{s}", .{ base, suffix }) catch return false;
    const orig = src.tensor(full);
    if (orig.ctx == null) return false;
    return src.releaseTensor(orig);
}

/// Releases all source tensors for `<base>.{weight,scales,biases,bias}` that exist in `src`.
pub fn releaseProjectionSource(src: *const quant_abi.Source, base: []const u8) u32 {
    var n: u32 = 0;
    for ([_][]const u8{ "weight", "scales", "biases", "bias" }) |sfx| {
        if (releaseSourceKey(src, base, sfx)) n += 1;
    }
    return n;
}

/// Evaluates all non-null arrays in `arrays` in one batch.
/// Under active TP, replicated weights (embeddings, norms, untied heads, unsharded layers) must
/// not remain lazy safetensors `Load` primitives on the CPU stream when the first collective
/// forward runs: `patches/mlx-gpu-waits-for-reads.patch` synchronizes CPU `Load` streams before
/// subsequent GPU ops, which deadlocks if a `Load` sits behind a GPU->CPU `allSum` fence whose
/// GPU command buffer has not yet been finalized.
pub fn materializeArrays(arrays: []const Array) !void {
    if (arrays.len == 0) return;
    const vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(vec);
    for (arrays) |a| if (a.ctx != null) {
        _ = mlx.mlx_vector_array_append_value(vec, a);
    };
    if (mlx.mlx_vector_array_size(vec) > 0) try mlx.check(mlx.mlx_eval(vec));
}

fn freeArray(a: Array) void {
    if (a.ctx != null) _ = mlx.mlx_array_free(a);
}

/// Orientation-aware TP slicing of a 2-D `Linear`:
/// - Quantized (`l.s.ctx != null`): `[out, in_packed]` cuts `.rows` on axis `-2`, `.cols` on axis `-1`
///   with `in_dim % (world_size * max(64, group_size)) == 0`.
/// - Dense pre-transposed (`l.s.ctx == null`): `[in, out]` cuts `.rows` on axis `-1`, `.cols` on axis `-2`.
/// Materializes contiguous owned copies, frees previous handles, and releases the exact original handles
/// from `src` (`src.releaseTensor(src.tensor(full))`). Also slices `l.bias` if present.
pub fn sliceLinear(
    l: *Linear,
    src: ?*const quant_abi.Source,
    base: []const u8,
    in_dim: u32,
    out_dim: u32,
    cut: Cut,
    tp: Tp,
    s: mlx.mlx_stream,
) !void {
    if (!tp.active()) return;
    try checkLinear(l);
    if (cut == .none) {
        try materializeArrays(&.{ l.w, l.s, l.b, l.bias });
        return;
    }
    const n_u32 = tp.world_size;
    const n: c_int = @intCast(n_u32);
    const rank: c_int = @intCast(tp.rank);

    if (l.s.ctx == null) {
        // Dense pre-transposed [in, out] (`native.loadInto` calls `transposeBf16Weight`).
        const sh = mlx.getShape(l.w);
        if (sh.len != 2) return error.DistBadShape;
        if (in_dim > 0 and sh[0] != @as(c_int, @intCast(in_dim))) return error.DistBadShape;
        if (out_dim > 0 and sh[1] != @as(c_int, @intCast(out_dim))) return error.DistBadShape;
        const ax: usize = switch (cut) {
            .rows => 1, // axis -1 = out
            .cols => 0, // axis -2 = in
            .none => unreachable,
        };
        if (sh[ax] <= 0) return error.DistBadShape;
        if (@mod(sh[ax], n) != 0) return error.DistShardUneven;
        const part = @divExact(sh[ax], n);
        const nw = try sliceAxisMaterialized(l.w, ax, rank * part, (rank + 1) * part, s);
        freeArray(l.w);
        l.w = nw;
        if (src) |sp| _ = releaseSourceKey(sp, base, "weight");
    } else {
        // Quantized [out, in_packed], scales/biases [out, in_groups].
        const wsh = mlx.getShape(l.w);
        const ssh = mlx.getShape(l.s);
        if (wsh.len != 2 or ssh.len != 2 or wsh[0] != ssh[0]) return error.DistBadShape;
        if (out_dim > 0 and wsh[0] != @as(c_int, @intCast(out_dim))) return error.DistBadShape;
        if (l.b.ctx != null) {
            const bsh = mlx.getShape(l.b);
            if (bsh.len != 2 or bsh[0] != ssh[0] or bsh[1] != ssh[1]) return error.DistBadShape;
        }
        const ax: usize = switch (cut) {
            .rows => 0, // axis -2 = out
            .cols => 1, // axis -1 = in_packed / in_groups
            .none => unreachable,
        };
        if (cut == .cols) {
            if (l.group_size == 0) return error.DistQuantUnsupported;
            const packed_in = std.math.mul(u64, @intCast(ssh[1]), l.group_size) catch return error.DistBadShape;
            const eff_in: u64 = if (in_dim > 0) in_dim else packed_in;
            if (eff_in != packed_in) return error.DistBadShape;
            const stride = std.math.mul(u64, n_u32, quantStride(l.group_size)) catch return error.DistShardUneven;
            if (eff_in % stride != 0) return error.DistShardUneven;
        }
        if (wsh[ax] <= 0 or ssh[ax] <= 0) return error.DistBadShape;
        if (@mod(wsh[ax], n) != 0 or @mod(ssh[ax], n) != 0) return error.DistShardUneven;
        const w_part = @divExact(wsh[ax], n);
        const s_part = @divExact(ssh[ax], n);
        const nw = try sliceAxisMaterialized(l.w, ax, rank * w_part, (rank + 1) * w_part, s);
        errdefer freeArray(nw);
        const ns = try sliceAxisMaterialized(l.s, ax, rank * s_part, (rank + 1) * s_part, s);
        errdefer freeArray(ns);
        const nb: Array = if (l.b.ctx != null) try sliceAxisMaterialized(l.b, ax, rank * s_part, (rank + 1) * s_part, s) else .{};
        errdefer freeArray(nb);
        freeArray(l.w);
        freeArray(l.s);
        freeArray(l.b);
        l.w = nw;
        l.s = ns;
        l.b = nb;
        if (src) |sp| {
            _ = releaseSourceKey(sp, base, "weight");
            _ = releaseSourceKey(sp, base, "scales");
            if (l.b.ctx != null) _ = releaseSourceKey(sp, base, "biases");
        }
    }

    if (l.bias.ctx != null) {
        try sliceBias(&l.bias, src, base, cut, tp, s);
    }
}

/// Orientation-aware TP slicing of a 3-D expert `moe.Bank`:
/// - Quantized (`bk.s.ctx != null`): `[E, out, in_packed]` cuts `.rows` on axis `-2` (1), `.cols` on axis `-1` (2).
/// - Dense pre-transposed (`bk.s.ctx == null`): `[E, in, out]` cuts `.rows` on axis `-1` (2), `.cols` on axis `-2` (1).
/// Never splits the expert dimension `E`.
pub fn sliceBank(
    bk: *moe.Bank,
    src: ?*const quant_abi.Source,
    base: []const u8,
    in_dim: u32,
    out_dim: u32,
    cut: Cut,
    tp: Tp,
    s: mlx.mlx_stream,
) !void {
    if (!tp.active()) return;
    try checkBank(bk);
    if (cut == .none) {
        try materializeArrays(&.{ bk.w, bk.s, bk.b });
        return;
    }
    const n_u32 = tp.world_size;
    const n: c_int = @intCast(n_u32);
    const rank: c_int = @intCast(tp.rank);

    if (bk.s.ctx == null) {
        // Dense pre-transposed [E, in, out].
        const sh = mlx.getShape(bk.w);
        if (sh.len != 3) return error.DistBadShape;
        if (in_dim > 0 and sh[1] != @as(c_int, @intCast(in_dim))) return error.DistBadShape;
        if (out_dim > 0 and sh[2] != @as(c_int, @intCast(out_dim))) return error.DistBadShape;
        const ax: usize = switch (cut) {
            .rows => 2, // axis -1 = out
            .cols => 1, // axis -2 = in
            .none => unreachable,
        };
        if (sh[ax] <= 0) return error.DistBadShape;
        if (@mod(sh[ax], n) != 0) return error.DistShardUneven;
        const part = @divExact(sh[ax], n);
        const nw = try sliceAxisMaterialized(bk.w, ax, rank * part, (rank + 1) * part, s);
        freeArray(bk.w);
        bk.w = nw;
        if (src) |sp| _ = releaseSourceKey(sp, base, "weight");
    } else {
        // Quantized [E, out, in_packed], scales/biases [E, out, in_groups].
        const wsh = mlx.getShape(bk.w);
        const ssh = mlx.getShape(bk.s);
        if (wsh.len != 3 or ssh.len != 3 or wsh[0] != ssh[0] or wsh[1] != ssh[1]) return error.DistBadShape;
        if (out_dim > 0 and wsh[1] != @as(c_int, @intCast(out_dim))) return error.DistBadShape;
        if (bk.b.ctx != null) {
            const bsh = mlx.getShape(bk.b);
            if (bsh.len != 3 or bsh[0] != ssh[0] or bsh[1] != ssh[1] or bsh[2] != ssh[2]) return error.DistBadShape;
        }
        const ax: usize = switch (cut) {
            .rows => 1, // axis -2 = out
            .cols => 2, // axis -1 = in_packed / in_groups
            .none => unreachable,
        };
        if (cut == .cols) {
            if (bk.qp.group_size == 0) return error.DistQuantUnsupported;
            const packed_in = std.math.mul(u64, @intCast(ssh[2]), bk.qp.group_size) catch return error.DistBadShape;
            const eff_in: u64 = if (in_dim > 0) in_dim else packed_in;
            if (eff_in != packed_in) return error.DistBadShape;
            const stride = std.math.mul(u64, n_u32, quantStride(bk.qp.group_size)) catch return error.DistShardUneven;
            if (eff_in % stride != 0) return error.DistShardUneven;
        }
        if (wsh[ax] <= 0 or ssh[ax] <= 0) return error.DistBadShape;
        if (@mod(wsh[ax], n) != 0 or @mod(ssh[ax], n) != 0) return error.DistShardUneven;
        const w_part = @divExact(wsh[ax], n);
        const s_part = @divExact(ssh[ax], n);
        const nw = try sliceAxisMaterialized(bk.w, ax, rank * w_part, (rank + 1) * w_part, s);
        errdefer freeArray(nw);
        const ns = try sliceAxisMaterialized(bk.s, ax, rank * s_part, (rank + 1) * s_part, s);
        errdefer freeArray(ns);
        const nb: Array = if (bk.b.ctx != null) try sliceAxisMaterialized(bk.b, ax, rank * s_part, (rank + 1) * s_part, s) else .{};
        errdefer freeArray(nb);
        freeArray(bk.w);
        freeArray(bk.s);
        freeArray(bk.b);
        bk.w = nw;
        bk.s = ns;
        bk.b = nb;
        if (src) |sp| {
            _ = releaseSourceKey(sp, base, "weight");
            _ = releaseSourceKey(sp, base, "scales");
            if (bk.b.ctx != null) _ = releaseSourceKey(sp, base, "biases");
        }
    }
}

/// Shards a 1-D additive projection bias:
/// - `.rows`: slices `[out]` into `[rank * part .. (rank + 1) * part]` (materialized contiguous copy).
/// - `.cols`: keeps bias on rank 0 only (materialized owned copy), frees and nulls it on ranks `1..N-1`
///   so `allSum` adds bias exactly once.
/// Releases the exact `<base>.bias` handle from `src` when provided.
pub fn sliceBias(
    bias: *Array,
    src: ?*const quant_abi.Source,
    base: []const u8,
    cut: Cut,
    tp: Tp,
    s: mlx.mlx_stream,
) !void {
    if (!tp.active() or bias.ctx == null) return;
    if (cut == .none) {
        try materializeArrays(&.{bias.*});
        return;
    }
    const sh = mlx.getShape(bias.*);
    if (sh.len != 1) return error.DistBadShape;
    const n: c_int = @intCast(tp.world_size);
    const rank: c_int = @intCast(tp.rank);

    switch (cut) {
        .rows => {
            if (@mod(sh[0], n) != 0) return error.DistShardUneven;
            const part = @divExact(sh[0], n);
            const nb = try sliceAxisMaterialized(bias.*, 0, rank * part, (rank + 1) * part, s);
            freeArray(bias.*);
            bias.* = nb;
        },
        .cols => {
            if (tp.rank == 0) {
                const nb = try materializeWhole(bias.*, s);
                freeArray(bias.*);
                bias.* = nb;
            } else {
                freeArray(bias.*);
                bias.* = .{};
            }
        },
        .none => unreachable,
    }
    if (src) |sp| _ = releaseSourceKey(sp, base, "bias");
}

/// Joins already-sliced materialized rank-local quantized `Linear`s into one row-joined group,
/// rewriting each part to a row view of the joined buffer and freeing the individual sliced leaves.
/// Does not consult `src` or `fused_rows.Links` (source tensors were already released during slicing).
pub fn joinSliced(o: anytype, parts: []const *Linear, s: mlx.mlx_stream) !linear.Joined {
    var triples: [4][3]*Array = undefined;
    var originals: [4][3]Array = undefined;
    for (parts, 0..) |p, i| {
        triples[i] = .{ &p.w, &p.s, &p.b };
        originals[i] = .{ p.w, p.s, p.b };
    }
    const fused = (try fused_rows.fuseRowGroup(triples[0..parts.len], s)) orelse return .{};
    for (originals[0..parts.len]) |set| for (set) |a| freeArray(a);
    for ([_]Array{ fused.w, fused.s, fused.b }) |a| try o.own(a);
    const q = parts[0];
    return .{
        .lin = .{ .w = fused.w, .s = fused.s, .b = fused.b, .bits = q.bits, .group_size = q.group_size, .mode = q.mode },
        .widths = fused.widths,
    };
}

// ── Single-source-of-truth placement & billing planner (`TpPlacement`) ──

pub const max_layers = 256;

/// Mixer kind for a layer; only `.attention` is eligible for head-sharding.
/// Recurrent/conv mixers (`gdn`, `mamba2`, `gated_conv`) are always classified as replicated.
pub const MixerKind = enum(u8) {
    attention,
    gdn,
    mamba2,
    gated_conv,
    other_replicated,
};

pub const LayerSpec = struct {
    mixer: MixerKind = .attention,
    heads: u32 = 0,
    kv_heads: u32 = 0,
    head_dim: u32 = 0,
    /// Shared-KV source layer index; null when this layer projects its own K/V.
    kv_source: ?u32 = null,
    /// Dense MLP intermediate size on this layer (0 = none).
    mlp_intermediate: u32 = 0,
    /// Routed MoE expert count on this layer (0 = none).
    num_experts: u32 = 0,
    /// MoE per-expert intermediate size on this layer.
    moe_intermediate: u32 = 0,
    /// MoE shared-expert intermediate size on this layer (0 = none).
    shared_expert_intermediate: u32 = 0,
};

pub const ModelSpec = struct {
    hidden_size: u32 = 0,
    intermediate_size: u32 = 0,
    moe_intermediate_size: u32 = 0,
    shared_expert_intermediate_size: u32 = 0,
    num_experts: u32 = 0,
    num_hidden_layers: u32 = 0,
    num_attention_heads: u32 = 0,
    num_key_value_heads: u32 = 0,
    head_dim: u32 = 0,
    vocab_size: u32 = 0,
    tie_word_embeddings: bool = false,
    /// 0 = dense; >0 = quantized bit width.
    quant_bits: u32 = 0,
    /// 0 = dense; >0 = quantization group size.
    quant_group_size: u32 = 0,
    /// Optional per-layer geometry. Empty = uniform decoder layers derived from the scalar fields.
    layers: []const LayerSpec = &.{},
    world_size: u32 = 1,
};

pub const LayerDecision = struct {
    attn_sharded: bool = false,
    mlp_sharded: bool = false,
    moe_sharded: bool = false,
    shared_expert_sharded: bool = false,
    kv_head_div: u32 = 1,
};

pub const ByteSplit = struct {
    replicated_bytes: u64 = 0,
    sharded_bytes: u64 = 0,
    untied_head_bytes: u64 = 0,
};

/// Pure per-layer TP placement and memory-billing plan shared by loaders and `distributed.zig`.
pub const TpPlacement = struct {
    world_size: u32 = 1,
    valid: bool = false,
    any_sharded: bool = false,
    lm_head_rank0_only: bool = false,
    n_layers: u32 = 0,
    layers: [max_layers]LayerDecision = @splat(.{}),
    replicated_elems: u128 = 0,
    sharded_elems: u128 = 0,
    untied_head_elems: u128 = 0,
    total_kv_heads_full: u64 = 0,
    total_kv_heads_local: u64 = 0,

    pub fn plan(spec: ModelSpec) TpPlacement {
        var out: TpPlacement = .{ .world_size = spec.world_size };
        if (spec.world_size < 2 or spec.hidden_size == 0 or spec.num_hidden_layers == 0 or spec.num_hidden_layers > max_layers or spec.vocab_size == 0) {
            return out;
        }
        if (spec.layers.len > 0 and spec.layers.len != spec.num_hidden_layers) {
            return out;
        }
        const n = spec.world_size;
        const n_layers = spec.num_hidden_layers;
        const quantized = spec.quant_bits > 0;
        const col_quantum: u64 = if (quantized)
            (std.math.mul(u64, n, quantStride(if (spec.quant_group_size > 0) spec.quant_group_size else 64)) catch return out)
        else
            n;

        var layer_specs: [max_layers]LayerSpec = undefined;
        for (0..n_layers) |i| {
            layer_specs[i] = if (spec.layers.len > 0) spec.layers[i] else .{
                .mixer = .attention,
                .heads = spec.num_attention_heads,
                .kv_heads = spec.num_key_value_heads,
                .head_dim = spec.head_dim,
                .kv_source = null,
                .mlp_intermediate = if (spec.num_experts == 0) spec.intermediate_size else 0,
                .num_experts = spec.num_experts,
                .moe_intermediate = spec.moe_intermediate_size,
                .shared_expert_intermediate = spec.shared_expert_intermediate_size,
            };
        }

        // Pass 1: individual layer attention eligibility.
        var raw_attn: [max_layers]bool = @splat(false);
        for (0..n_layers) |i| {
            const ls = layer_specs[i];
            if (ls.mixer != .attention) continue;
            if (ls.heads == 0 or ls.kv_heads == 0 or ls.head_dim == 0) continue;
            if (ls.heads % ls.kv_heads != 0) continue;
            if (ls.heads % n != 0 or ls.kv_heads % n != 0) continue;
            const o_in = @as(u64, ls.heads) * @as(u64, ls.head_dim);
            if (o_in == 0 or o_in % col_quantum != 0) continue;
            raw_attn[i] = true;
        }

        // Pass 2: shared-KV source and ALL transitive consumers must agree (fixpoint over chains, cycles, and head_dim/kv_heads).
        var group_attn = raw_attn;
        var changed = true;
        while (changed) {
            changed = false;
            for (0..n_layers) |i| {
                const ls = layer_specs[i];
                const src_idx = ls.kv_source orelse continue;
                const valid_edge = src_idx < n_layers and src_idx != i and
                    layer_specs[src_idx].mixer == .attention and
                    ls.kv_heads == layer_specs[src_idx].kv_heads and
                    ls.head_dim == layer_specs[src_idx].head_dim;
                if (!valid_edge) {
                    if (group_attn[i]) {
                        group_attn[i] = false;
                        changed = true;
                    }
                    if (src_idx < n_layers and group_attn[src_idx]) {
                        group_attn[src_idx] = false;
                        changed = true;
                    }
                } else if (group_attn[i] != group_attn[src_idx]) {
                    group_attn[i] = false;
                    group_attn[src_idx] = false;
                    changed = true;
                }
            }
        }

        // Pass 3: finalize per-layer decisions and exact element counts for billing.
        out.valid = true;
        out.n_layers = n_layers;
        out.lm_head_rank0_only = !spec.tie_word_embeddings;
        const h: u128 = spec.hidden_size;
        const v: u128 = spec.vocab_size;
        out.replicated_elems += v * h; // embed_tokens replicated on every rank
        if (out.lm_head_rank0_only) {
            out.untied_head_elems += v * h;
        }

        for (0..n_layers) |i| {
            const ls = layer_specs[i];
            var dec: LayerDecision = .{};
            dec.attn_sharded = group_attn[i];
            dec.kv_head_div = if (dec.attn_sharded) n else 1;

            if (ls.mlp_intermediate > 0 and ls.mlp_intermediate % col_quantum == 0) {
                dec.mlp_sharded = true;
            }
            if (ls.num_experts > 0 and ls.moe_intermediate > 0 and ls.moe_intermediate % col_quantum == 0) {
                dec.moe_sharded = true;
            }
            if (ls.shared_expert_intermediate > 0 and ls.shared_expert_intermediate % col_quantum == 0) {
                dec.shared_expert_sharded = true;
            }

            if (dec.attn_sharded or dec.mlp_sharded or dec.moe_sharded or dec.shared_expert_sharded) {
                out.any_sharded = true;
            }
            out.layers[i] = dec;

            // Norms are always replicated.
            out.replicated_elems += 2 * h;

            // Mixer element accounting.
            switch (ls.mixer) {
                .attention => {
                    const q_w: u128 = @as(u128, ls.heads) * ls.head_dim;
                    const kv_w: u128 = if (ls.kv_source == null) @as(u128, ls.kv_heads) * ls.head_dim else 0;
                    const attn_elems: u128 = q_w * h + 2 * kv_w * h + h * q_w;
                    if (dec.attn_sharded) out.sharded_elems += attn_elems else out.replicated_elems += attn_elems;
                    if (ls.kv_source == null and ls.kv_heads > 0) {
                        out.total_kv_heads_full += ls.kv_heads;
                        out.total_kv_heads_local += ls.kv_heads / dec.kv_head_div;
                    }
                },
                .gdn, .mamba2, .gated_conv, .other_replicated => {
                    // Hybrid mixers are explicitly classified as replicated (never divided by N).
                    out.replicated_elems += 4 * h * h;
                },
            }

            // Dense MLP element accounting.
            if (ls.mlp_intermediate > 0) {
                const mlp_elems: u128 = 3 * h * ls.mlp_intermediate;
                if (dec.mlp_sharded) out.sharded_elems += mlp_elems else out.replicated_elems += mlp_elems;
            }

            // MoE element accounting (router always replicated; experts split intermediate width).
            if (ls.num_experts > 0 and ls.moe_intermediate > 0) {
                out.replicated_elems += @as(u128, ls.num_experts) * h; // router
                const moe_elems: u128 = @as(u128, ls.num_experts) * 3 * h * ls.moe_intermediate;
                if (dec.moe_sharded) out.sharded_elems += moe_elems else out.replicated_elems += moe_elems;
            }
            if (ls.shared_expert_intermediate > 0) {
                const se_elems: u128 = 3 * h * ls.shared_expert_intermediate;
                if (dec.shared_expert_sharded) out.sharded_elems += se_elems else out.replicated_elems += se_elems;
            }
        }
        return out;
    }

    /// Whether TP can shard at least one sublayer of this model.
    pub fn canServe(self: *const TpPlacement) bool {
        return self.valid and self.any_sharded;
    }

    pub fn layer(self: *const TpPlacement, idx: u32) LayerDecision {
        if (!self.valid or idx >= self.n_layers) return .{};
        return self.layers[idx];
    }

    /// Effective uniform KV head divisor across all KV-owning attention layers.
    /// Returns `world_size` when every KV-owning attention layer is sharded, else 1.
    pub fn uniformKvHeadDiv(self: *const TpPlacement) u32 {
        if (!self.valid or self.total_kv_heads_full == 0) return 1;
        if (self.total_kv_heads_local * self.world_size == self.total_kv_heads_full) return self.world_size;
        return 1;
    }

    /// Scales a full-model `kv_bytes_per_token` down to this rank's local KV bytes per token.
    pub fn localKvBytesPerToken(self: *const TpPlacement, full_kv_bytes: u64) u64 {
        if (!self.valid or self.total_kv_heads_full == 0 or self.total_kv_heads_local == 0) return full_kv_bytes;
        return @intCast((@as(u128, full_kv_bytes) * self.total_kv_heads_local + self.total_kv_heads_full - 1) / self.total_kv_heads_full);
    }

    /// Breaks `whole` total model weight bytes into replicated, sharded, and rank-0-only untied head bytes.
    pub fn splitBytes(self: *const TpPlacement, whole: u64) ByteSplit {
        const total = self.replicated_elems + self.sharded_elems + self.untied_head_elems;
        if (!self.canServe() or total == 0) {
            return .{ .replicated_bytes = whole };
        }
        const rep: u64 = @intCast(@as(u128, whole) * self.replicated_elems / total);
        const sh: u64 = @intCast(@as(u128, whole) * self.sharded_elems / total);
        const head: u64 = if (self.untied_head_elems > 0) whole -| rep -| sh else 0;
        const rep_adj: u64 = if (self.untied_head_elems == 0) whole -| sh else rep;
        return .{ .replicated_bytes = rep_adj, .sharded_bytes = sh, .untied_head_bytes = head };
    }

    /// Per-rank weight bytes: `replicated_bytes + sharded_bytes / world_size + (rank == 0 ? untied_head_bytes : 0)`.
    /// Falls back conservatively to `whole` when metadata is missing or unrecognized.
    pub fn rankBytes(self: *const TpPlacement, whole: u64, rank: u32) u64 {
        if (!self.canServe() or self.world_size < 2) return whole;
        const sp = self.splitBytes(whole);
        const sh_part: u64 = (sp.sharded_bytes + self.world_size - 1) / self.world_size;
        return sp.replicated_bytes + sh_part + (if (rank == 0) sp.untied_head_bytes else 0);
    }
};
