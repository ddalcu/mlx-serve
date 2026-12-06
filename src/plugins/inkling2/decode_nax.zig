//! NAX-only multi-lane verify attention for Inkling 2:
//! 1. `decode_quant_split_nax.metal`: 3-lane affine-quantized KV (`BITS = 4|8`, `GS = 32|64|128`) NAX verify
//!    attention with capacity-based strides (30 Metal buffers <= 31), `HALF_Q` (`L <= 8`), `splitKpsNax`,
//!    and branchless coalesced `uint2`/`float4` dequantization.
//! 2. `dense_split_nax.metal`: 8-lane dense KV NAX verify attention with `HALF_Q` and `splitKpsNax`.

const std = @import("std");
const abi = @import("../../abi/plugin.zig");
const mlx = @import("../../mlx/ffi.zig");
const ops = @import("../../mlx/ops.zig");
const device = @import("../../mlx/device.zig");
const log = @import("../../sdk/util/log.zig");
const kernelSource = @import("../../mlx/kernels.zig").source;
const KVCache = @import("../../sdk/kv/cache.zig").KVCache;
const kv_quant = @import("../../sdk/blocks/attention/kv_quant.zig");
const config = @import("config.zig");
const layers = @import("layers.zig");
const kernels = @import("kernels.zig");

const Graph = ops.Graph;
const Array = ops.Array;
const Dtype = ops.Dtype;
const Config = config.Config;
const Layer = layers.Layer;
const Kernel = kernels.Kernel;
const TArg = kernels.TArg;
const unused = kernels.unused;

/// Lanes one dense NAX verify launch serves (`k0..k7, v0..v7`; 29 Metal buffers <= 31).
pub const dense_lanes = 8;

/// Lanes one quantized NAX verify launch serves (`kq/ks/kb/vq/vs/vb` × 3; 30 Metal buffers <= 31).
pub const quant_lanes = 3;

/// Quantized dispatch counter for `decode_quant_split_nax.metal` (test seam).
pub var quant_split_nax_calls: usize = 0;
var quant_split_nax_engaged: bool = false;

pub var dense_split_nax_kernel: Kernel = .{
    .name = "msv_inkling2_dense_split_nax",
    .ins = &.{
        "q", "k0", "k1", "k2", "k3", "k4", "k5", "k6", "k7",
        "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
        "kb", "vb", "rel", "sinks", "GATE", "TMETA", "sizes",
    },
    .outs = &.{ "PART", "ML", "OUT" },
    .source = kernelSource("plugins/inkling2/kernels/dense_split_nax.metal"),
    .header = kernelSource("kernels/common/mpp_tensor_ops.metal"),
    .contiguous = false,
};

pub var quant_split_nax_kernel: Kernel = .{
    .name = "msv_inkling2_decode_quant_split_nax",
    .ins = &.{
        "q",
        "kq0", "kq1", "kq2",
        "ks0", "ks1", "ks2",
        "kb0", "kb1", "kb2",
        "vq0", "vq1", "vq2",
        "vs0", "vs1", "vs2",
        "vb0", "vb1", "vb2",
        "own_k", "own_v", "rel", "sinks", "GATE", "TMETA", "sizes",
    },
    .outs = &.{ "PART", "ML", "OUT" },
    .source = kernelSource("plugins/inkling2/kernels/decode_quant_split_nax.metal"),
    .header = kernelSource("kernels/common/mpp_tensor_ops.metal"),
    .contiguous = false,
};

/// NAX-tuned keys per split for multi-lane verify attention: DIRECT (`splits == 1`) for tiny spans (`<= 64` keys),
/// wider multi-lane splits on short/sliding spans (`<= 1040`) to cut `PART` traffic, and full `128 / 256 / 512`
/// split parallelism on long global spans (`> 1040`) so 2k–16k reads stay bandwidth-saturated.
pub fn splitKpsNax(most: c_int, here: usize) c_int {
    if (most <= 64) return 64;
    const max_splits: c_int = @max(@as(c_int, 16), @divTrunc(@as(c_int, 128), @as(c_int, @intCast(here))));
    const base: c_int = if (most <= 1040)
        (if (here == 1) @as(c_int, 64) else if (here == 2) @as(c_int, 128) else @as(c_int, 256))
    else if (most <= 4096)
        128
    else if (most <= 16384)
        256
    else
        512;
    const floor_kps: c_int = @divTrunc(@divTrunc(most + max_splits - 1, max_splits) + 31, 32) * 32;
    return @max(base, floor_kps);
}

fn floating(dt: Dtype) bool {
    return dt == .float16 or dt == .bfloat16 or dt == .float32;
}

/// 3-lane NAX quantized-KV verify attention (`decode_quant_split_nax.metal`): reads affine-quantized KV triples in
/// place (4- or 8-bit, g32/64/128) with capacity-based strides, `HALF_Q` (`s <= 8`), and `splitKpsNax`.
/// Returns null off NAX, on ineligible shapes/dtypes/capacities, or when packed reads are disabled for this call
/// (`v.packedVerify()` for open draft verifies where `own != null`; `v.packed_reads` when `own == null`).
pub fn splitReadQuant(
    g: *Graph,
    L: *const Layer,
    cfg: *const Config,
    consts: ?*const layers.Consts,
    q_rows: Array,
    rel_states: Array,
    sinks: Array,
    views: []const abi.KvView,
    own: ?[2]Array,
    offsets: []const c_int,
    gate_sigmoid: Array,
    s: c_int,
    tree_meta: ?Array,
) !?Array {
    if (!mlx.streamIsGpu(g.s) or !kernels.enabled() or !device.naxAvailable()) return null;
    const n = views.len;
    if (n == 0 or n > kernels.max_slots or offsets.len != n) return null;
    const dt = ops.dtype(q_rows);
    const heads: c_int = @intCast(cfg.num_attention_heads);
    const kv_heads: c_int = @intCast(cfg.num_key_value_heads);
    const hd: c_int = @intCast(cfg.head_dim);
    const group = @divTrunc(heads, kv_heads);
    if (own) |o| {
        if (s < 2 or s > kernels.open_rows or ops.dtype(o[0]) != dt or ops.dtype(o[1]) != dt) return null;
    } else if (n != 1 or s < kernels.split_from or s > kernels.open_rows) return null;
    if ((dt != .bfloat16 and dt != .float16) or ops.dtype(sinks) != dt) return null;
    if (@rem(hd, 16) != 0 or @rem(heads, kv_heads) != 0 or 32 * group > 1024) return null;
    if (2 * 32 * hd * 2 > 32768) return null;

    const b = views[0].bits;
    const gs = views[0].group_size;
    if ((b != 4 and b != 8) or (gs != 32 and gs != 64 and gs != 128)) return null;
    const gs_c: c_int = @intCast(gs);
    if (@rem(hd, gs_c) != 0 or views[0].k_scales.ctx == null) return null;
    const s_dt = ops.dtype(.{ .ctx = views[0].k_scales.ctx });
    if (!floating(s_dt)) return null;
    const bits: c_int = @intCast(b);
    const li: c_int = @as(c_int, @intCast(n)) * s;
    if (li * heads * hd * 2 < 4096 or (own != null and li * kv_heads * hd * 2 < 4096)) return null;
    const q_w: c_int = @divExact(hd, @divExact(@as(c_int, 32), bits));
    const sc_w: c_int = @divExact(hd, gs_c);

    const window: c_int = if (L.global) 0 else @intCast(cfg.sliding_window);
    const own_rows: c_int = if (own != null) s else 0;
    var cached_arr: [kernels.max_slots]c_int = undefined;
    var keys: [kernels.max_slots]c_int = undefined;
    var first: [kernels.max_slots]c_int = undefined;
    var caps: [kernels.max_slots]c_int = undefined;
    var most: c_int = 0;

    for (views, 0..) |v, i| {
        const allow_packed = if (own != null) v.packedVerify() else v.packed_reads;
        if (!allow_packed or v.bits != b or v.group_size != gs) return null;
        if (v.k_q.ctx == null or v.k_scales.ctx == null or v.k_biases.ctx == null or
            v.v_q.ctx == null or v.v_scales.ctx == null or v.v_biases.ctx == null) return null;
        const kq: Array = .{ .ctx = v.k_q.ctx };
        const ks: Array = .{ .ctx = v.k_scales.ctx };
        const kb_: Array = .{ .ctx = v.k_biases.ctx };
        const vq: Array = .{ .ctx = v.v_q.ctx };
        const vs: Array = .{ .ctx = v.v_scales.ctx };
        const vb_: Array = .{ .ctx = v.v_biases.ctx };
        if (ops.dtype(kq) != .uint32 or ops.dtype(vq) != .uint32) return null;
        if (ops.dtype(ks) != s_dt or ops.dtype(kb_) != s_dt or ops.dtype(vs) != s_dt or ops.dtype(vb_) != s_dt) return null;
        const ksh = ops.shape(kq);
        const vsh = ops.shape(vq);
        const ssh = ops.shape(ks);
        if (ksh.len != 4 or vsh.len != 4 or ssh.len != 4) return null;
        if (ksh[1] != kv_heads or ksh[3] != q_w or vsh[1] != kv_heads or vsh[2] != ksh[2] or vsh[3] != q_w or ssh[2] != ksh[2] or ssh[3] != sc_w) return null;
        const cached = ksh[2];
        if (cached <= 0 or cached * kv_heads * sc_w < 8) return null;
        if (v.capacity < @as(u32, @intCast(cached)) or v.capacity > @as(u32, @intCast(std.math.maxInt(i32)))) return null;
        cached_arr[i] = cached;
        caps[i] = @intCast(v.capacity);
        keys[i] = cached + own_rows;
        first[i] = if (window > 0) @max(0, keys[i] - s - window + 1) else 0;
        most = @max(most, keys[i] - first[i]);
    }

    const q_in = try g.contiguous(q_rows);
    const gate_in = try g.contiguous(gate_sigmoid);
    const proj = if (ops.dtype(L.rel_proj) == dt) L.rel_proj else try g.astype(L.rel_proj, dt);
    const bias = try g.contiguous(try g.matmul(rel_states, proj));
    const own_k, const own_v = if (own) |o| .{ try g.contiguous(o[0]), try g.contiguous(o[1]) } else .{ q_in, q_in };
    const scale_f32: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
    const tmeta = if (tree_meta) |tm| try g.contiguous(tm) else (if (consts != null and consts.?.zero_tmeta.ctx != null)
        consts.?.zero_tmeta
    else
        try g.zeros(&.{ 1, 2 }, .int32));

    var targs = [_]struct { [*:0]const u8, TArg }{
        .{ "T", .{ .dtype = dt } },
        .{ "ST", .{ .dtype = s_dt } },
        .{ "D", .{ .int = hd } },
        .{ "HQ", .{ .int = heads } },
        .{ "HKV", .{ .int = kv_heads } },
        .{ "R", .{ .int = ops.shape(bias)[3] } },
        .{ "WINDOW", .{ .int = window } },
        .{ "GLOBAL", .{ .int = @intFromBool(L.global) } },
        .{ "DIRECT", .{ .int = 0 } },
        .{ "TREE", .{ .int = @intFromBool(tree_meta != null) } },
        .{ "BITS", .{ .int = bits } },
        .{ "GS", .{ .int = gs_c } },
        .{ "HALF_Q", .{ .int = @intFromBool(s <= 8) } },
    };

    var outs: [(kernels.max_slots + quant_lanes - 1) / quant_lanes]Array = undefined;
    var made: usize = 0;
    const batches = (n + quant_lanes - 1) / quant_lanes;
    var rem = n;
    var left = batches;
    var from: usize = 0;
    while (from < n) {
        const here = (rem + left - 1) / left;
        defer {
            from += here;
            rem -= here;
            left -= 1;
        }
        const kps = splitKpsNax(most, here);
        const splits: c_int = @max(1, @divTrunc(most + kps - 1, kps));
        const direct = splits == 1;
        targs[8][1] = .{ .int = @intFromBool(direct) };
        const rows: c_int = @as(c_int, @intCast(here)) * s;

        var sizes: [30]i32 = @splat(0);
        var kq: [quant_lanes]Array = undefined;
        var ks: [quant_lanes]Array = undefined;
        var kb_: [quant_lanes]Array = undefined;
        var vq: [quant_lanes]Array = undefined;
        var vs: [quant_lanes]Array = undefined;
        var vb_: [quant_lanes]Array = undefined;
        for (0..quant_lanes) |z| {
            const i = from + (if (z < here) z else 0);
            const v = views[i];
            kq[z] = .{ .ctx = v.k_q.ctx };
            ks[z] = .{ .ctx = v.k_scales.ctx };
            kb_[z] = .{ .ctx = v.k_biases.ctx };
            vq[z] = .{ .ctx = v.v_q.ctx };
            vs[z] = .{ .ctx = v.v_scales.ctx };
            vb_[z] = .{ .ctx = v.v_biases.ctx };
            if (z >= here) continue;
            sizes[z * 8 ..][0..8].* = .{
                s,
                keys[i],
                first[i],
                cached_arr[i],
                offsets[i],
                @as(c_int, @intCast(i)) * s,
                @as(c_int, @intCast(z)) * s,
                caps[i],
            };
        }
        sizes[24] = kps;
        sizes[25] = @intCast(cfg.log_n_floor);
        sizes[26] = rows;
        sizes[27] = li;
        sizes[28] = @bitCast(scale_f32);
        sizes[29] = @bitCast(cfg.log_alpha);

        const o = try kernels.launchGrid(g, &quant_split_nax_kernel, &.{
            q_in,
            kq[0], kq[1], kq[2],
            ks[0], ks[1], ks[2],
            kb_[0], kb_[1], kb_[2],
            vq[0], vq[1], vq[2],
            vs[0], vs[1], vs[2],
            vb_[0], vb_[1], vb_[2],
            own_k, own_v, bias, sinks, gate_in, tmeta,
            try g.fromSlice(i32, &sizes, &.{30}),
        }, 3, .{
            if (direct) unused else .{ .shape = &.{ splits, rows * heads, hd }, .dtype = .float32 },
            if (direct) unused else .{ .shape = &.{ splits, rows * heads, 2 }, .dtype = .float32 },
            if (direct) .{ .shape = &.{ 1, rows, heads * hd }, .dtype = dt } else unused,
        }, .{ splits * 32 * group, kv_heads, @intCast(here) }, .{ 32 * group, 1, 1 }, &targs);

        quant_split_nax_calls += 1;
        if (!quant_split_nax_engaged) {
            quant_split_nax_engaged = true;
            log.info("[kv-attn] inkling2 decode_quant_split_nax engaged: bits={d} gs={d} D={d} Hq={d} Hkv={d} lanes={d}\n", .{ bits, gs_c, hd, heads, kv_heads, n });
        }

        outs[made] = if (direct) o[2] else blk: {
            const lo: c_int = @as(c_int, @intCast(from)) * s * heads * hd;
            const gate_rows = if (here == n) gate_in else try g.sliceAxis(gate_in, 0, lo, lo + rows * heads * hd);
            break :blk try kernels.splitJoin(g, .{ o[0], o[1] }, gate_rows, rows, dt);
        };
        made += 1;
    }
    return if (made == 1) outs[0] else try g.concat(outs[0..made], 1);
}

/// 8-lane NAX dense verify attention (`dense_split_nax.metal`): serves up to 8 dense slots per launch, specializes
/// `HALF_Q` for `s <= 8`, and uses `splitKpsNax`. Returns null off NAX or on ineligible shapes/dtypes.
pub fn splitReadDense(
    g: *Graph,
    L: *const Layer,
    cfg: *const Config,
    consts: ?*const layers.Consts,
    q_rows: Array,
    rel_states: Array,
    sinks: Array,
    ks: []const Array,
    vs: []const Array,
    caps: []const u32,
    own: ?[2]Array,
    offsets: []const c_int,
    gate_sigmoid: Array,
    s: c_int,
    tree_meta: ?Array,
) !?Array {
    if (!mlx.streamIsGpu(g.s) or !kernels.enabled() or !device.naxAvailable()) return null;
    const n = ks.len;
    if (n == 0 or n > kernels.max_slots or vs.len != n or caps.len != n or offsets.len != n) return null;
    const dt = ops.dtype(q_rows);
    const heads: c_int = @intCast(cfg.num_attention_heads);
    const kv_heads: c_int = @intCast(cfg.num_key_value_heads);
    const hd: c_int = @intCast(cfg.head_dim);
    const group = @divTrunc(heads, kv_heads);
    if (own) |o| {
        if (s < 2 or s > kernels.open_rows or ops.dtype(o[0]) != dt or ops.dtype(o[1]) != dt) return null;
    } else if (n != 1 or s < 2 or s > kernels.open_rows) return null;
    if ((dt != .bfloat16 and dt != .float16) or ops.dtype(sinks) != dt) return null;
    if (@rem(hd, 16) != 0 or @rem(heads, kv_heads) != 0 or 32 * group > 1024) return null;

    const li: c_int = @as(c_int, @intCast(n)) * s;
    if (li * heads * hd * 2 < 4096 or (own != null and li * kv_heads * hd * 2 < 4096)) return null;

    const window: c_int = if (L.global) 0 else @intCast(cfg.sliding_window);
    const own_rows: c_int = if (own != null) s else 0;
    var cached_arr: [kernels.max_slots]c_int = undefined;
    var keys: [kernels.max_slots]c_int = undefined;
    var first: [kernels.max_slots]c_int = undefined;
    var most: c_int = 0;
    for (ks, vs, caps, 0..) |k, v, cap, i| {
        if (ops.dtype(k) != dt or ops.dtype(v) != dt) return null;
        const ksh = ops.shape(k);
        const vsh = ops.shape(v);
        if (ksh.len != 4 or vsh.len != 4 or ksh[3] != hd or vsh[3] != hd) return null;
        const cached = ksh[2];
        if (cap < @as(u32, @intCast(cached)) or cap > @as(u32, @intCast(std.math.maxInt(i32)))) return null;
        // MLX binds small inputs (< 4 KB) in `constant` address space, incompatible with `device` NAX tensors.
        if (cached * kv_heads * hd * 2 < 4096) return null;
        cached_arr[i] = cached;
        keys[i] = cached + own_rows;
        first[i] = if (window > 0) @max(0, keys[i] - s - window + 1) else 0;
        most = @max(most, keys[i] - first[i]);
    }

    const q_in = try g.contiguous(q_rows);
    const gate_in = try g.contiguous(gate_sigmoid);
    const proj = if (ops.dtype(L.rel_proj) == dt) L.rel_proj else try g.astype(L.rel_proj, dt);
    const bias = try g.contiguous(try g.matmul(rel_states, proj));
    const kb, const vb = own orelse .{ ks[0], vs[0] };
    const scale_f32: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
    const tmeta = if (tree_meta) |tm| try g.contiguous(tm) else (if (consts != null and consts.?.zero_tmeta.ctx != null)
        consts.?.zero_tmeta
    else
        try g.zeros(&.{ 1, 2 }, .int32));

    var targs = [_]struct { [*:0]const u8, TArg }{
        .{ "T", .{ .dtype = dt } },
        .{ "D", .{ .int = hd } },
        .{ "HQ", .{ .int = heads } },
        .{ "HKV", .{ .int = kv_heads } },
        .{ "R", .{ .int = ops.shape(bias)[3] } },
        .{ "WINDOW", .{ .int = window } },
        .{ "GLOBAL", .{ .int = @intFromBool(L.global) } },
        .{ "DIRECT", .{ .int = 0 } },
        .{ "TREE", .{ .int = @intFromBool(tree_meta != null) } },
        .{ "HALF_Q", .{ .int = @intFromBool(s <= 8) } },
    };

    var outs: [kernels.max_slots / dense_lanes]Array = undefined;
    var made: usize = 0;
    const batches = (n + dense_lanes - 1) / dense_lanes;
    var rem = n;
    var left = batches;
    var from: usize = 0;
    while (from < n) {
        const here = (rem + left - 1) / left;
        defer {
            from += here;
            rem -= here;
            left -= 1;
        }
        const kps = splitKpsNax(most, here);
        const splits: c_int = @max(1, @divTrunc(most + kps - 1, kps));
        const direct = splits == 1;
        targs[7][1] = .{ .int = @intFromBool(direct) };
        const rows: c_int = @as(c_int, @intCast(here)) * s;

        var sizes: [69]i32 = @splat(0);
        for (0..here) |z| {
            const i = from + z;
            sizes[z * 8 ..][0..8].* = .{
                s,
                keys[i],
                first[i],
                cached_arr[i],
                offsets[i],
                @as(c_int, @intCast(i)) * s,
                @as(c_int, @intCast(z)) * s,
                @intCast(caps[i]),
            };
        }
        sizes[64] = kps;
        sizes[65] = @intCast(cfg.log_n_floor);
        sizes[66] = rows;
        sizes[67] = @bitCast(scale_f32);
        sizes[68] = @bitCast(cfg.log_alpha);

        var in_k: [dense_lanes]Array = undefined;
        var in_v: [dense_lanes]Array = undefined;
        for (0..dense_lanes) |z| {
            const i = from + (if (z < here) z else 0);
            in_k[z] = ks[i];
            in_v[z] = vs[i];
        }

        const o = try kernels.launchGrid(g, &dense_split_nax_kernel, &.{
            q_in,
            in_k[0], in_k[1], in_k[2], in_k[3], in_k[4], in_k[5], in_k[6], in_k[7],
            in_v[0], in_v[1], in_v[2], in_v[3], in_v[4], in_v[5], in_v[6], in_v[7],
            kb, vb, bias, sinks, gate_in, tmeta,
            try g.fromSlice(i32, &sizes, &.{69}),
        }, 3, .{
            if (direct) unused else .{ .shape = &.{ splits, rows * heads, hd }, .dtype = .float32 },
            if (direct) unused else .{ .shape = &.{ splits, rows * heads, 2 }, .dtype = .float32 },
            if (direct) .{ .shape = &.{ 1, rows, heads * hd }, .dtype = dt } else unused,
        }, .{ splits * 32 * group, kv_heads, @intCast(here) }, .{ 32 * group, 1, 1 }, &targs);

        outs[made] = if (direct) o[2] else blk: {
            const lo: c_int = @as(c_int, @intCast(from)) * s * heads * hd;
            const gate_rows = if (here == n) gate_in else try g.sliceAxis(gate_in, 0, lo, lo + rows * heads * hd);
            break :blk try kernels.splitJoin(g, .{ o[0], o[1] }, gate_rows, rows, dt);
        };
        made += 1;
    }
    return if (made == 1) outs[0] else try g.concat(outs[0..made], 1);
}

// ── tests ──

const testing = std.testing;

fn randBuf(a: std.mem.Allocator, n: usize, seed: u64, scale: f32) ![]f32 {
    const buf = try a.alloc(f32, n);
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    for (buf) |*x| x.* = (rng.float(f32) * 2.0 - 1.0) * scale;
    return buf;
}

fn randArray(g: *Graph, shape: []const c_int, dt: Dtype, seed: u64, scale: f32) !Array {
    var n: usize = 1;
    for (shape) |d| n *= @intCast(d);
    const buf = try randBuf(testing.allocator, n, seed, scale);
    defer testing.allocator.free(buf);
    const f = try g.fromSlice(f32, buf, shape);
    return if (dt == .float32) f else g.astype(f, dt);
}

// Bar: 3-lane NAX quantized verify matches `relsplit_nax` quant across 4/8-bit, g32/64/128, 1..8 lanes, global/sliding,
// tree/chain, HALF_Q=0/1, DIRECT/split, and padded cache capacities (`cap > cached`).
test "inkling2 decode_nax: quant_split_nax matches relsplit_nax quant across bit widths, groups, lanes, trees and capacities" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable() or !device.naxAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    var g = Graph.init(testing.allocator, s);
    defer g.deinit();

    const heads: c_int = 24;
    const kv_heads: c_int = 8;
    const hd: c_int = 128;
    const d_rel: c_int = 32;
    const rel_ext: c_int = 64;
    var cfg = std.mem.zeroes(Config);
    cfg.num_attention_heads = @intCast(heads);
    cfg.num_key_value_heads = @intCast(kv_heads);
    cfg.head_dim = @intCast(hd);
    cfg.d_rel = @intCast(d_rel);
    cfg.sliding_window = 1024;
    cfg.log_n_floor = 256;
    cfg.log_alpha = 0.15;

    const Case = struct { n: usize, rows: c_int, cached: c_int, bits: u8, gs: u32, global: bool, tree: bool };
    const cases = [_]Case{
        .{ .n = 1, .rows = 8, .cached = 304, .bits = 8, .gs = 64, .global = false, .tree = true },
        .{ .n = 3, .rows = 6, .cached = 400, .bits = 8, .gs = 64, .global = true, .tree = true },
        .{ .n = 6, .rows = 4, .cached = 1024, .bits = 8, .gs = 64, .global = false, .tree = true },
        .{ .n = 8, .rows = 4, .cached = 1100, .bits = 8, .gs = 32, .global = true, .tree = false },
        .{ .n = 4, .rows = 6, .cached = 600, .bits = 4, .gs = 64, .global = false, .tree = true },
        .{ .n = 3, .rows = 12, .cached = 700, .bits = 4, .gs = 128, .global = true, .tree = false },
    };

    for (cases, 0..) |tc, ci| {
        const seed_base: u64 = 0x51a70000 + ci * 100;
        const li: c_int = @as(c_int, @intCast(tc.n)) * tc.rows;
        const q = try randArray(&g, &.{ 1, li, heads, hd }, .bfloat16, seed_base + 1, 0.4);
        const rel_st = try randArray(&g, &.{ 1, li, heads, d_rel }, .bfloat16, seed_base + 2, 0.3);
        const sinks = try randArray(&g, &.{ 1, li, heads }, .bfloat16, seed_base + 3, 0.5);
        const own_k = try randArray(&g, &.{ 1, kv_heads, li, hd }, .bfloat16, seed_base + 4, 0.4);
        const own_v = try randArray(&g, &.{ 1, kv_heads, li, hd }, .bfloat16, seed_base + 5, 0.4);
        const gate = try g.sigmoid(try randArray(&g, &.{li * heads * hd}, .float32, seed_base + 6, 1.0));
        const rel_proj = try randArray(&g, &.{ d_rel, rel_ext }, .bfloat16, seed_base + 7, 0.25);

        var L: Layer = undefined;
        L.global = tc.global;
        L.rel_proj = rel_proj;

        var caches: [8]KVCache = undefined;
        var views: [8]abi.KvView = undefined;
        var offsets: [8]c_int = undefined;
        var built: usize = 0;
        defer for (0..built) |i| caches[i].deinit();

        const qcfg: kv_quant.KVQuantConfig = .{ .scheme = .affine, .bits = tc.bits, .group_size = tc.gs };
        for (0..tc.n) |i| {
            caches[i] = try KVCache.initWithConfig(testing.allocator, 1, qcfg);
            built = i + 1;
            const len_i: c_int = tc.cached - @as(c_int, @intCast((i % 3) * 17));
            const k_i = try randArray(&g, &.{ 1, kv_heads, len_i, hd }, .bfloat16, seed_base + 20 + i * 2, 0.4);
            const v_i = try randArray(&g, &.{ 1, kv_heads, len_i, hd }, .bfloat16, seed_base + 21 + i * 2, 0.4);
            var dv = try caches[i].update(0, k_i, v_i, s, 0);
            defer dv.deinit();
            const entry = &caches[i].entries[0];
            views[i] = .{
                .packed_reads = true,
                .bits = tc.bits,
                .group_size = tc.gs,
                .capacity = @intCast(KVCache.bufferCapacity(entry.keys)),
                .k_q = .{ .ctx = entry.key_view.ctx },
                .k_scales = .{ .ctx = entry.key_scales_view.ctx },
                .k_biases = .{ .ctx = entry.key_biases_view.ctx },
                .v_q = .{ .ctx = entry.value_view.ctx },
                .v_scales = .{ .ctx = entry.value_scales_view.ctx },
                .v_biases = .{ .ctx = entry.value_biases_view.ctx },
            };
            offsets[i] = len_i;
        }

        var tmeta_opt: ?Array = null;
        if (tc.tree) {
            const tm = try testing.allocator.alloc(i32, @as(usize, @intCast(li)) * 2);
            defer testing.allocator.free(tm);
            for (0..tc.n) |i| {
                for (0..@as(usize, @intCast(tc.rows))) |r| {
                    const idx = (i * @as(usize, @intCast(tc.rows)) + r) * 2;
                    // Branching tree: 0 -> 1 -> 2 -> 3, and 0 -> 4 -> 5, 1 -> 6 -> 7.
                    const depth: i32 = switch (r) {
                        0 => 0,
                        1, 4 => 1,
                        2, 5, 6 => 2,
                        else => 3,
                    };
                    const mask: u32 = switch (r) {
                        0 => 0b0000_0001,
                        1 => 0b0000_0011,
                        2 => 0b0000_0111,
                        3 => 0b0000_1111,
                        4 => 0b0001_0001,
                        5 => 0b0011_0001,
                        6 => 0b0100_0011,
                        else => 0b1100_0011,
                    };
                    tm[idx] = depth;
                    tm[idx + 1] = @bitCast(mask);
                }
            }
            tmeta_opt = try g.fromSlice(i32, tm, &.{ li, 2 });
        }

        const before = quant_split_nax_calls;
        const got_arr = (try splitReadQuant(&g, &L, &cfg, null, q, rel_st, sinks, views[0..tc.n], .{ own_k, own_v }, offsets[0..tc.n], gate, tc.rows, tmeta_opt)) orelse return error.QuantSplitNaxDeclined;
        try testing.expect(quant_split_nax_calls > before);
        const ref_arr = (try kernels.splitReadNaxQuantLanesTree(&g, &L, &cfg, q, rel_st, sinks, views[0..tc.n], .{ own_k, own_v }, offsets[0..tc.n], gate, tc.rows, tmeta_opt)) orelse return error.RelsplitNaxQuantDeclined;

        const got = try g.astype(got_arr, .float32);
        const ref = try g.astype(ref_arr, .float32);
        try ops.evalMany(&.{ got, ref });
        const gd = mlx.mlx_array_data_float32(got).?;
        const rd = mlx.mlx_array_data_float32(ref).?;
        const total = mlx.mlx_array_size(ref);
        try testing.expectEqual(total, mlx.mlx_array_size(got));
        var max_diff: f32 = 0.0;
        for (0..total) |j| {
            try testing.expect(!std.math.isNan(gd[j]));
            max_diff = @max(max_diff, @abs(gd[j] - rd[j]));
        }
        try testing.expect(max_diff <= 2e-2);
    }
}

// Bar: 8-lane NAX dense verify matches `relsplit_nax` across 1/6/8 lanes, global/sliding, tree/chain, HALF_Q=0/1, and padded cap.
test "inkling2 decode_nax: dense_split_nax matches relsplit_nax across lanes, trees and padded capacities" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable() or !device.naxAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    var g = Graph.init(testing.allocator, s);
    defer g.deinit();

    const heads: c_int = 24;
    const kv_heads: c_int = 8;
    const hd: c_int = 128;
    const d_rel: c_int = 32;
    const rel_ext: c_int = 64;
    var cfg = std.mem.zeroes(Config);
    cfg.num_attention_heads = @intCast(heads);
    cfg.num_key_value_heads = @intCast(kv_heads);
    cfg.head_dim = @intCast(hd);
    cfg.d_rel = @intCast(d_rel);
    cfg.sliding_window = 1024;
    cfg.log_n_floor = 256;
    cfg.log_alpha = 0.15;

    const Case = struct { n: usize, rows: c_int, cached: c_int, cap: c_int, global: bool, tree: bool };
    const cases = [_]Case{
        .{ .n = 1, .rows = 8, .cached = 304, .cap = 512, .global = false, .tree = true },
        .{ .n = 6, .rows = 4, .cached = 400, .cap = 512, .global = true, .tree = true },
        .{ .n = 8, .rows = 4, .cached = 1024, .cap = 1280, .global = false, .tree = false },
        .{ .n = 2, .rows = 12, .cached = 600, .cap = 768, .global = true, .tree = false },
    };

    for (cases, 0..) |tc, ci| {
        const seed_base: u64 = 0xde10000 + ci * 100;
        const li: c_int = @as(c_int, @intCast(tc.n)) * tc.rows;
        const q = try randArray(&g, &.{ 1, li, heads, hd }, .bfloat16, seed_base + 1, 0.4);
        const rel_st = try randArray(&g, &.{ 1, li, heads, d_rel }, .bfloat16, seed_base + 2, 0.3);
        const sinks = try randArray(&g, &.{ 1, li, heads }, .bfloat16, seed_base + 3, 0.5);
        const own_k = try randArray(&g, &.{ 1, kv_heads, li, hd }, .bfloat16, seed_base + 4, 0.4);
        const own_v = try randArray(&g, &.{ 1, kv_heads, li, hd }, .bfloat16, seed_base + 5, 0.4);
        const gate = try g.sigmoid(try randArray(&g, &.{li * heads * hd}, .float32, seed_base + 6, 1.0));
        const rel_proj = try randArray(&g, &.{ d_rel, rel_ext }, .bfloat16, seed_base + 7, 0.25);

        var L: Layer = undefined;
        L.global = tc.global;
        L.rel_proj = rel_proj;

        var ks: [8]Array = undefined;
        var vs: [8]Array = undefined;
        var caps: [8]u32 = undefined;
        var offsets: [8]c_int = undefined;
        for (0..tc.n) |i| {
            const len_i: c_int = tc.cached - @as(c_int, @intCast((i % 3) * 17));
            const k_buf = try randArray(&g, &.{ 1, kv_heads, tc.cap, hd }, .bfloat16, seed_base + 20 + i * 2, 0.4);
            const v_buf = try randArray(&g, &.{ 1, kv_heads, tc.cap, hd }, .bfloat16, seed_base + 21 + i * 2, 0.4);
            ks[i] = try g.sliceAxis(k_buf, 2, 0, len_i);
            vs[i] = try g.sliceAxis(v_buf, 2, 0, len_i);
            caps[i] = @intCast(tc.cap);
            offsets[i] = len_i;
        }

        var tmeta_opt: ?Array = null;
        if (tc.tree) {
            const tm = try testing.allocator.alloc(i32, @as(usize, @intCast(li)) * 2);
            defer testing.allocator.free(tm);
            for (0..tc.n) |i| {
                for (0..@as(usize, @intCast(tc.rows))) |r| {
                    const idx = (i * @as(usize, @intCast(tc.rows)) + r) * 2;
                    const depth: i32 = @intCast(@min(r, 3));
                    const mask: u32 = (@as(u32, 1) << @intCast(r + 1)) - 1;
                    tm[idx] = depth;
                    tm[idx + 1] = @bitCast(mask);
                }
            }
            tmeta_opt = try g.fromSlice(i32, tm, &.{ li, 2 });
        }

        const got_arr = (try splitReadDense(&g, &L, &cfg, null, q, rel_st, sinks, ks[0..tc.n], vs[0..tc.n], caps[0..tc.n], .{ own_k, own_v }, offsets[0..tc.n], gate, tc.rows, tmeta_opt)) orelse return error.DenseSplitNaxDeclined;
        const ref_arr = (try kernels.splitReadNaxLanesTree(&g, &L, &cfg, q, rel_st, sinks, ks[0..tc.n], vs[0..tc.n], .{ own_k, own_v }, offsets[0..tc.n], gate, tc.rows, tmeta_opt)) orelse return error.RelsplitNaxDeclined;

        const got = try g.astype(got_arr, .float32);
        const ref = try g.astype(ref_arr, .float32);
        try ops.evalMany(&.{ got, ref });
        const gd = mlx.mlx_array_data_float32(got).?;
        const rd = mlx.mlx_array_data_float32(ref).?;
        const total = mlx.mlx_array_size(ref);
        try testing.expectEqual(total, mlx.mlx_array_size(got));
        var max_diff: f32 = 0.0;
        for (0..total) |j| {
            try testing.expect(!std.math.isNan(gd[j]));
            max_diff = @max(max_diff, @abs(gd[j] - rd[j]));
        }
        try testing.expect(max_diff <= 2e-2);
    }
}

test "inkling2 decode_nax: splitKpsNax keeps DIRECT <=64, wide multi-lane <=1040, full split parallelism at 2k-16k" {
    try testing.expectEqual(@as(c_int, 64), splitKpsNax(48, 1));
    try testing.expectEqual(@as(c_int, 64), splitKpsNax(74, 1));
    try testing.expectEqual(@as(c_int, 128), splitKpsNax(302, 2));
    try testing.expectEqual(@as(c_int, 256), splitKpsNax(302, 4));
    try testing.expectEqual(@as(c_int, 128), splitKpsNax(2048, 4));
    try testing.expectEqual(@as(c_int, 128), splitKpsNax(4096, 4));
    try testing.expectEqual(@as(c_int, 256), splitKpsNax(16384, 1));
    try testing.expectEqual(@as(c_int, 256), splitKpsNax(16384, 2));
}

// Bar: `packed_verify` engages open draft verify (`own != null`) only; single-row `packedRead` (`s == 1`) and
// non-verify `splitReadQuant` (`own == null`) stay gated on `packed_reads` (host 8192 crossover).
test "inkling2 decode_nax: packed_verify engages open verify only while single-row and non-verify reads stay off" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    var g = Graph.init(testing.allocator, s);
    defer g.deinit();

    const heads: c_int = 24;
    const kv_heads: c_int = 8;
    const hd: c_int = 128;
    const d_rel: c_int = 16;
    const rel_ext: c_int = 32;
    const cached: c_int = 304;
    const rows: c_int = 6;

    var cfg: Config = undefined;
    cfg.num_attention_heads = heads;
    cfg.num_key_value_heads = kv_heads;
    cfg.head_dim = hd;
    cfg.sliding_window = 1024;
    cfg.log_n_floor = 128;
    cfg.log_alpha = 0.08;

    const q = try randArray(&g, &.{ 1, rows, heads, hd }, .bfloat16, 0x7101, 0.4);
    const q1 = try randArray(&g, &.{ 1, heads, 1, hd }, .bfloat16, 0x7102, 0.4);
    const bias1 = try randArray(&g, &.{ 1, heads, 1, cached }, .bfloat16, 0x7103, 0.2);
    const rel_st = try randArray(&g, &.{ 1, rows, heads, d_rel }, .bfloat16, 0x7104, 0.3);
    const sinks = try randArray(&g, &.{ 1, rows, heads }, .bfloat16, 0x7105, 0.5);
    const sinks1 = try randArray(&g, &.{heads}, .bfloat16, 0x7106, 0.5);
    const own_k = try randArray(&g, &.{ 1, kv_heads, rows, hd }, .bfloat16, 0x7107, 0.4);
    const own_v = try randArray(&g, &.{ 1, kv_heads, rows, hd }, .bfloat16, 0x7108, 0.4);
    const gate = try g.sigmoid(try randArray(&g, &.{rows * heads * hd}, .float32, 0x7109, 1.0));
    const rel_proj = try randArray(&g, &.{ d_rel, rel_ext }, .bfloat16, 0x710a, 0.25);

    var L: Layer = undefined;
    L.global = true;
    L.rel_proj = rel_proj;

    var cache = try KVCache.initWithConfig(testing.allocator, 1, .{ .scheme = .affine, .bits = 8, .group_size = 64 });
    defer cache.deinit();
    const k0 = try randArray(&g, &.{ 1, kv_heads, cached, hd }, .bfloat16, 0x710b, 0.4);
    const v0 = try randArray(&g, &.{ 1, kv_heads, cached, hd }, .bfloat16, 0x710c, 0.4);
    var dv = try cache.update(0, k0, v0, s, 0);
    defer dv.deinit();
    const entry = &cache.entries[0];

    var view: abi.KvView = .{
        .k = .{ .ctx = dv.k.ctx },
        .v = .{ .ctx = dv.v.ctx },
        .packed_reads = false,
        .packed_verify = true,
        .bits = 8,
        .group_size = 64,
        .capacity = @intCast(KVCache.bufferCapacity(entry.keys)),
        .k_q = .{ .ctx = entry.key_view.ctx },
        .k_scales = .{ .ctx = entry.key_scales_view.ctx },
        .k_biases = .{ .ctx = entry.key_biases_view.ctx },
        .v_q = .{ .ctx = entry.value_view.ctx },
        .v_scales = .{ .ctx = entry.value_scales_view.ctx },
        .v_biases = .{ .ctx = entry.value_biases_view.ctx },
    };
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));

    // Single-row packedRead and non-verify (own == null) splitReadQuant must decline when only packed_verify is set.
    try testing.expect((try layers.packedRead(&g, view, q1, bias1, sinks1, scale)) == null);
    try testing.expect((try splitReadQuant(&g, &L, &cfg, null, q, rel_st, sinks, &.{view}, null, &.{cached}, gate, rows, null)) == null);
    // Open draft verify (own != null) must engage when packed_verify is set.
    const got = (try splitReadQuant(&g, &L, &cfg, null, q, rel_st, sinks, &.{view}, .{ own_k, own_v }, &.{cached}, gate, rows, null)) orelse return error.QuantSplitNaxDeclined;
    try ops.evalMany(&.{got});

    // Non-verify (own == null) engages only when packed_reads itself is true (prompt >= 8192 or --kv-attn-mode fused).
    view.packed_reads = true;
    const got_fused = (try splitReadQuant(&g, &L, &cfg, null, q, rel_st, sinks, &.{view}, null, &.{cached}, gate, rows, null)) orelse return error.QuantSplitNaxDeclined;
    try ops.evalMany(&.{got_fused});

    // When both flags are false (e.g. --kv-attn-mode dense), splitReadQuant must decline.
    view.packed_reads = false;
    view.packed_verify = false;
    try testing.expect((try splitReadQuant(&g, &L, &cfg, null, q, rel_st, sinks, &.{view}, .{ own_k, own_v }, &.{cached}, gate, rows, null)) == null);
}
