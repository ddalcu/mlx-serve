//! Dead-neuron compaction of NemoChonk Flash's MXFP4 routed experts.
//!
//! A channel of an expert is dead when its W2 column is all ±0: its W1 row and that column add nothing to the
//! expert's output, whatever the input. A layer whose experts are mostly that keeps only the live rows and columns.
//! Read in place, the sums run over the same operands in the same order (a dead term is an exact zero): bit for bit the
//! unsorted dense gather. A call too wide for that rebuilds the dense banks and runs the sorted kernels over them.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const Scope = @import("../../mlx/scope.zig").Scope;
const kernelSource = @import("../../mlx/kernels.zig").source;
const KernelCfgCache = @import("../../mlx/kernel_cache.zig").KernelCfgCache;
const log = @import("../../sdk/util/log.zig");
const kernels = @import("kernels.zig");

const Array = mlx.mlx_array;
const gpa = std.heap.c_allocator;

/// A layer packs when this share of its channels (over every expert) is dead.
pub const MIN_DEAD_PERCENT = 10;

/// One layer's experts in compact form.
pub const Bank = struct {
    n_exp: c_int = 0,
    /// Width of the latent a token enters with (W1's input, W2's output rows).
    latent: c_int = 0,
    /// Channels per expert in the dense bank (W1's rows, W2's input).
    inter: c_int = 0,
    /// The widest expert, padded: columns of a compact activation row.
    cap: c_int = 0,
    /// Bytes of the dense banks this replaced.
    dense_bytes: usize = 0,
    /// `[E + 1]` i32: prefix sum of the experts' live widths padded to 8, in rows of `w1`.
    off: Array = .{},
    /// `[E, I / 16]` u32: per span of 16 channels, its live mask << 16 | the rank of its first live channel.
    seg: Array = .{},
    /// `[off[E], L / 8]` u32 and `[off[E], L / 32]` u8: the live channels' W1 rows.
    w1: Array = .{},
    s1: Array = .{},
    /// Flat u32: expert e's block starts at word `off[e] * L / 8` and holds L rows of its live columns' nibbles, in
    /// rank order, `(off[e + 1] - off[e]) / 8` words each; two zero words trail it.
    w2: Array = .{},
    /// W2's own scales `[E, L, I / 32]`: a column's scale group is not the compact one.
    s2: Array = .{},

    pub fn deinit(self: *Bank) void {
        inline for (.{ self.off, self.seg, self.w1, self.s1, self.w2, self.s2 }) |a| if (a.ctx != null) {
            _ = mlx.mlx_array_free(a);
        };
        self.* = .{};
    }

    pub fn bytes(self: *const Bank) usize {
        var n: usize = 0;
        inline for (.{ self.off, self.seg, self.w1, self.s1, self.w2, self.s2 }) |a| n += nbytes(a);
        return n;
    }
};

fn nbytes(a: Array) usize {
    return mlx.mlx_array_size(a) * mlx.mlx_array_itemsize(a);
}

// Dequantization as MLX's `fp_qmv_fast` does it (fp4.h, fp8.h): every kernel below keeps its operand order, so each
// output is the dense gather's bit for bit.
pub const HEADER = kernels.MOE_FUSION_HEADER ++ kernelSource("plugins/nemochonk/kernels/compact_header.metal");

/// Per word of 8 channels, the channels any row of W2 gives a nonzero magnitude (bit j of the low byte).
pub const MASKS_SOURCE = kernelSource("plugins/nemochonk/kernels/compact_masks.metal");

/// W2's live columns, gathered per row into the expert's block (`src[off[e] + rank]` the channel, -1 a pad).
pub const PACK2_SOURCE = kernelSource("plugins/nemochonk/kernels/compact_pack2.metal");

/// The compact W1 rows against the tokens' latents: one 8-row tile per threadgroup, the stock `fp_qmv_fast` lane
/// layout and sums.
pub const UP_SOURCE = kernelSource("plugins/nemochonk/kernels/compact_up.metal");

/// The compact W1 rows with post-w1 BF16 rounding and BF16 clamped_relu2.
pub const UP_ACT_SOURCE = kernelSource("plugins/nemochonk/kernels/compact_up_act.metal");

/// The compact W2 columns against the compact activations: a lane takes a span of 16 channels, rebuilds the span's
/// dense 16 terms (a dead channel is an exact zero) from its mask, and skips it when none is live.
pub const DOWN_SOURCE = kernelSource("plugins/nemochonk/kernels/compact_down.metal");

/// The compact W2 columns with post-w2 BF16 rounding and weighted FP32 reduction across picks.
pub const DOWN_SUM_SOURCE = kernelSource("plugins/nemochonk/kernels/compact_down_sum.metal");

/// The dense W1 rows and scales from the compact ones; a dead channel takes its expert's first row (W2's column
/// there is zero). An expert `need` leaves at 0 is not written.
pub const EXPAND1_SOURCE = kernelSource("plugins/nemochonk/kernels/compact_expand1.metal");

/// The dense W2 words from the compact blocks; a dead channel's nibble is +0.
pub const EXPAND2_SOURCE = kernelSource("plugins/nemochonk/kernels/compact_expand2.metal");

const Int = struct { name: [*:0]const u8, v: c_int };
const Out = struct { shape: []const c_int, dt: mlx.mlx_dtype };

fn kernel(
    comptime name: [*:0]const u8,
    comptime ins: []const [*:0]const u8,
    comptime outs: []const [*:0]const u8,
    comptime src: [*:0]const u8,
) !mlx.mlx_fast_metal_kernel {
    // Reading `name` makes the struct one type per kernel: a struct that captures nothing is shared by every call.
    const Cache = struct {
        const id = name;
        var k: ?mlx.mlx_fast_metal_kernel = null;
    };
    if (Cache.k == null) Cache.k = try kernels.compileKernelEx(name, ins, outs, src, HEADER, true);
    return Cache.k.?;
}

fn newCfg(ints: []const Int, outs: []const Out, grid: [3]c_int, tg: [3]c_int, init: ?f32) !mlx.mlx_fast_metal_kernel_config {
    const c = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
    for (ints) |i| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, i.name, i.v));
    for (outs) |o| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, o.shape.ptr, o.shape.len, o.dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, grid[0], grid[1], grid[2]));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, tg[0], tg[1], tg[2]));
    if (init) |v| try mlx.check(mlx.mlx_fast_metal_kernel_config_set_init_value(c, v));
    return c;
}

fn run(sc: *Scope, k: mlx.mlx_fast_metal_kernel, cfg: mlx.mlx_fast_metal_kernel_config, ins: []const Array, outs: []Array) !void {
    const iv = mlx.mlx_vector_array_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, k, iv, cfg, sc.s));
    for (outs, 0..) |*o, i| {
        var raw = mlx.mlx_array_new();
        o.* = try sc.res(mlx.mlx_vector_array_get(&raw, ov, i), &raw);
    }
}

/// Runs `k` once with a config built for this call.
fn runOnce(sc: *Scope, k: mlx.mlx_fast_metal_kernel, ints: []const Int, outs: []const Out, grid: [3]c_int, tg: [3]c_int, init: ?f32, ins: []const Array, res: []Array) !void {
    const cfg = try newCfg(ints, outs, grid, tg, init);
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try run(sc, k, cfg, ins, res);
}

fn ci(x: usize) c_int {
    return @intCast(x);
}

/// The compact form of one layer's banks, or null when they do not qualify: MXFP4 g32 geometry the kernels cover, no
/// NaN scale, every expert with a live channel, and at least `MIN_DEAD_PERCENT` of the channels dead.
pub fn pack(s: mlx.mlx_stream, w1w: Array, w1s: Array, w2w: Array, w2s: Array) !?Bank {
    if (!kernels.useMetal(s)) return null;
    const a = mlx.getShape(w1w);
    const b = mlx.getShape(w2w);
    if (a.len != 3 or b.len != 3 or mlx.mlx_array_dtype(w1w) != .uint32 or mlx.mlx_array_dtype(w2w) != .uint32 or
        mlx.mlx_array_dtype(w1s) != .uint8 or mlx.mlx_array_dtype(w2s) != .uint8) return null;
    if (a[0] < 1 or @mod(b[1], 512) != 0 or @mod(a[1], 512) != 0 or a[1] > 0xffff or a[2] != @divExact(b[1], 8) or
        b[0] != a[0] or b[2] != @divExact(a[1], 8) or
        !std.mem.eql(c_int, mlx.getShape(w1s), &.{ a[0], a[1], @divExact(b[1], 32) }) or
        !std.mem.eql(c_int, mlx.getShape(w2s), &.{ a[0], b[1], @divExact(a[1], 32) })) return null;
    const n_exp: usize = @intCast(a[0]);
    const inter: usize = @intCast(a[1]);
    const spans = inter / 16;

    var sc = Scope.init(gpa, s);
    defer sc.deinit();
    // A NaN scale (E8M0 255) on a dropped channel would no longer reach the sums.
    inline for (.{ w1s, w2s }) |scales| {
        var raw = mlx.mlx_array_new();
        const top = try sc.res(mlx.mlx_max(&raw, scales, false, s), &raw);
        try mlx.check(mlx.mlx_array_eval(top));
        if (mlx.mlx_array_data_uint8(top).?[0] == 255) return null;
    }

    const masks = try liveMasks(&sc, w2w);
    try mlx.check(mlx.mlx_array_eval(masks));
    const mhost = mlx.mlx_array_data_uint32(masks).?[0 .. n_exp * inter / 8];

    const off = try gpa.alloc(i32, n_exp + 1);
    defer gpa.free(off);
    const seg = try gpa.alloc(u32, n_exp * spans);
    defer gpa.free(seg);
    // Per rank, its channel (`src`, -1 a pad) and its row in the dense W1 (`rows`).
    var src: std.ArrayList(i32) = .empty;
    defer src.deinit(gpa);
    var rows: std.ArrayList(i32) = .empty;
    defer rows.deinit(gpa);
    off[0] = 0;
    var live_total: usize = 0;
    var cap: usize = 0;
    for (0..n_exp) |e| {
        var live: usize = 0;
        for (0..spans) |sp| {
            const m16 = (mhost[e * inter / 8 + 2 * sp] & 0xff) | (mhost[e * inter / 8 + 2 * sp + 1] & 0xff) << 8;
            seg[e * spans + sp] = m16 << 16 | @as(u32, @intCast(live));
            var m = m16;
            while (m != 0) : (m &= m - 1) {
                const c: i32 = ci(sp * 16 + @ctz(m));
                try src.append(gpa, c);
                try rows.append(gpa, ci(e * inter) + c);
            }
            live += @popCount(m16);
        }
        if (live == 0) return null;
        const padded = (live + 7) & ~@as(usize, 7);
        for (live..padded) |_| {
            try src.append(gpa, -1);
            try rows.append(gpa, ci(e * inter));
        }
        off[e + 1] = off[e] + ci(padded);
        live_total += live;
        cap = @max(cap, padded);
    }
    if ((n_exp * inter - live_total) * 100 < n_exp * inter * MIN_DEAD_PERCENT) return null;

    const n_rows = off[n_exp];
    const src_a = try sc.keep(mlx.mlx_array_new_data(src.items.ptr, &[_]c_int{n_rows}, 1, .int32));
    const rows_a = try sc.keep(mlx.mlx_array_new_data(rows.items.ptr, &[_]c_int{n_rows}, 1, .int32));
    const off_a = try sc.keep(mlx.mlx_array_new_data(off.ptr, &[_]c_int{ci(n_exp + 1)}, 1, .int32));
    const w1c = try sc.takeAxis(try sc.reshape(w1w, &.{ a[0] * a[1], a[2] }), rows_a, 0);
    const s1c = try sc.takeAxis(try sc.reshape(w1s, &.{ a[0] * a[1], @divExact(b[1], 32) }), rows_a, 0);
    const w2c = try packW2(&sc, w2w, src_a, off_a, ci(cap));
    const ev = mlx.mlx_vector_array_new_data(&[_]Array{ w1c, s1c, w2c }, 3);
    defer _ = mlx.mlx_vector_array_free(ev);
    try mlx.check(mlx.mlx_eval(ev));

    var bank: Bank = .{ .n_exp = a[0], .latent = b[1], .inter = a[1], .cap = ci(cap), .dense_bytes = nbytes(w1w) + nbytes(w1s) + nbytes(w2w) + nbytes(w2s) };
    errdefer bank.deinit();
    bank.s2 = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_array_set(&bank.s2, w2s));
    bank.off = sc.out(off_a);
    bank.seg = mlx.mlx_array_new_data(seg.ptr, &[_]c_int{ a[0], ci(spans) }, 2, .uint32);
    bank.w1 = sc.out(w1c);
    bank.s1 = sc.out(s1c);
    bank.w2 = sc.out(w2c);
    return bank;
}

/// `[E, I / 8]` u32: per word of W2's 8 channels, the live ones (`MASKS_SOURCE`); `w2w` `[E, L, I / 8]`.
pub fn liveMasks(sc: *Scope, w2w: Array) !Array {
    const b = mlx.getShape(w2w);
    var out: [1]Array = undefined;
    try runOnce(sc, try kernel("nemochonk_compact_masks", &.{"w"}, &.{"out"}, MASKS_SOURCE), &.{ .{ .name = "L", .v = b[1] }, .{ .name = "I", .v = b[2] * 8 } }, &.{.{ .shape = &.{ b[0], b[2] }, .dt = .uint32 }}, .{ b[2], b[0], 1 }, .{ 32, 1, 1 }, null, &.{w2w}, &out);
    return out[0];
}

/// The compact W2 blocks (`Bank.w2`) of `w2w` `[E, L, I / 8]`: `src` names each rank's channel (-1 a pad), `off` each
/// expert's first rank, `cap` the widest expert.
pub fn packW2(sc: *Scope, w2w: Array, src: Array, off: Array, cap: c_int) !Array {
    const b = mlx.getShape(w2w);
    const n_rows = mlx.getShape(src)[0];
    var out: [1]Array = undefined;
    try runOnce(sc, try kernel("nemochonk_compact_pack2", &.{ "w", "src", "off" }, &.{"out"}, PACK2_SOURCE), &.{ .{ .name = "L", .v = b[1] }, .{ .name = "I", .v = b[2] * 8 } }, &.{.{ .shape = &.{n_rows * @divExact(b[1], 8) + 2}, .dt = .uint32 }}, .{ @divExact(cap, 8), b[1], b[0] }, .{ 32, 8, 1 }, 0, &.{ w2w, src, off }, &out);
    return out[0];
}

/// The dense W1 rows and their scales of the experts `need` (one byte an expert) flags.
pub fn expandW1(sc: *Scope, bank: *const Bank, need: Array) ![2]Array {
    const l = bank.latent;
    var out: [2]Array = undefined;
    try runOnce(sc, try kernel("nemochonk_compact_expand1", &.{ "w1", "s1", "seg", "off", "need" }, &.{ "out_w", "out_s" }, EXPAND1_SOURCE), &.{ .{ .name = "L", .v = l }, .{ .name = "I", .v = bank.inter } }, &.{ .{ .shape = &.{ bank.n_exp, bank.inter, @divExact(l, 8) }, .dt = .uint32 }, .{ .shape = &.{ bank.n_exp, bank.inter, @divExact(l, 32) }, .dt = .uint8 } }, .{ @divExact(l, 8), bank.inter, bank.n_exp }, .{ 32, 8, 1 }, null, &.{ bank.w1, bank.s1, bank.seg, bank.off, need }, &out);
    return out;
}

/// The dense W2 words of the experts `need` flags.
pub fn expandW2(sc: *Scope, bank: *const Bank, need: Array) !Array {
    const i = @divExact(bank.inter, 8);
    var out: [1]Array = undefined;
    try runOnce(sc, try kernel("nemochonk_compact_expand2", &.{ "w2", "seg", "off", "need" }, &.{"out"}, EXPAND2_SOURCE), &.{ .{ .name = "L", .v = bank.latent }, .{ .name = "I", .v = bank.inter } }, &.{.{ .shape = &.{ bank.n_exp, bank.latent, i }, .dt = .uint32 }}, .{ i, bank.latent, bank.n_exp }, .{ 32, 8, 1 }, null, &.{ bank.w2, bank.seg, bank.off, need }, &out);
    return out[0];
}

const UpKey = struct { pairs: c_int, cap: c_int, k: c_int, topk: c_int };
const DownKey = struct { n_tok: c_int, topk: c_int, cap: c_int, n: c_int, k: c_int };
var up_cfgs = KernelCfgCache(UpKey, 1, 8){};
var up_act_cfgs = KernelCfgCache(UpKey, 1, 8){};
var down_cfgs = KernelCfgCache(DownKey, 1, 8){};
var down_sum_cfgs = KernelCfgCache(DownKey, 1, 8){};

/// How often each path ran: the decode kernels, and the rebuild a wide batch costs. The first of each says so.
pub var engaged = [_]usize{ 0, 0, 0 };

fn engage(path: usize, comptime msg: []const u8) void {
    engaged[path] += 1;
    if (engaged[path] == 1) log.info("[nemochonk] compact experts: " ++ msg ++ "\n", .{});
}

/// `[n_tok * topk, cap]` bf16: the compact W1 rows against each pair's token latent (`z` `[n_tok, L]`, `ids`
/// `[n_tok, topk]`); the rows past an expert's width are zero.
pub fn up(sc: *Scope, bank: *const Bank, z: Array, ids: Array) !Array {
    const is = mlx.getShape(ids);
    const key: UpKey = .{ .pairs = is[0] * is[1], .cap = bank.cap, .k = bank.latent, .topk = is[1] };
    const cfg = up_cfgs.get(key) orelse blk: {
        const c = try newCfg(&.{ .{ .name = "K", .v = key.k }, .{ .name = "CAP", .v = key.cap }, .{ .name = "TOPK", .v = key.topk } }, &.{.{ .shape = &.{ key.pairs, key.cap }, .dt = .bfloat16 }}, .{ 64, @divExact(key.cap, 8), key.pairs }, .{ 64, 1, 1 }, null);
        up_cfgs.put(key, .{c});
        break :blk [1]mlx.mlx_fast_metal_kernel_config{c};
    };
    var h1: [1]Array = undefined;
    try run(sc, try kernel("nemochonk_compact_up", &.{ "x", "w", "s", "off", "ids" }, &.{"out"}, UP_SOURCE), cfg[0], &.{ z, bank.w1, bank.s1, bank.off, ids }, &h1);
    return h1[0];
}

/// `[n_tok, topk, 1, L]` bf16: the compact W2 columns against the activations `act` `[n_tok * topk, cap]`.
pub fn down(sc: *Scope, bank: *const Bank, act: Array, ids: Array) !Array {
    const is = mlx.getShape(ids);
    const key: DownKey = .{ .n_tok = is[0], .topk = is[1], .cap = bank.cap, .n = bank.latent, .k = bank.inter };
    const cfg = down_cfgs.get(key) orelse blk: {
        const c = try newCfg(&.{ .{ .name = "N", .v = key.n }, .{ .name = "K", .v = key.k }, .{ .name = "CAP", .v = key.cap } }, &.{.{ .shape = &.{ key.n_tok, key.topk, 1, key.n }, .dt = .bfloat16 }}, .{ 64, @divExact(key.n, 8), key.n_tok * key.topk }, .{ 64, 1, 1 }, null);
        down_cfgs.put(key, .{c});
        break :blk [1]mlx.mlx_fast_metal_kernel_config{c};
    };
    var y: [1]Array = undefined;
    try run(sc, try kernel("nemochonk_compact_down", &.{ "hc", "w", "s", "seg", "off", "ids" }, &.{"out"}, DOWN_SOURCE), cfg[0], &.{ act, bank.w2, bank.s2, bank.seg, bank.off, ids }, &y);
    return y[0];
}

/// `[n_tok * topk, cap]` bf16: compact W1 rows with post-w1 BF16 rounding and BF16 clamped_relu2.
pub fn upAct(sc: *Scope, bank: *const Bank, z: Array, ids: Array, clamp: f32) !Array {
    const is = mlx.getShape(ids);
    const key: UpKey = .{ .pairs = is[0] * is[1], .cap = bank.cap, .k = bank.latent, .topk = is[1] };
    const cfg = up_act_cfgs.get(key) orelse blk: {
        const c = try newCfg(&.{ .{ .name = "K", .v = key.k }, .{ .name = "CAP", .v = key.cap }, .{ .name = "TOPK", .v = key.topk } }, &.{.{ .shape = &.{ key.pairs, key.cap }, .dt = .bfloat16 }}, .{ 64, @divExact(key.cap, 8), key.pairs }, .{ 64, 1, 1 }, null);
        up_act_cfgs.put(key, .{c});
        break :blk [1]mlx.mlx_fast_metal_kernel_config{c};
    };
    const pvals = [_]f32{ clamp, 1.0 / clamp };
    const params_a = try sc.keep(mlx.mlx_array_new_data(&pvals, &.{2}, 1, .float32));
    var out: [1]Array = undefined;
    try run(sc, try kernel("nemochonk_compact_up_act", &.{ "x", "w", "s", "off", "ids", "params" }, &.{"out"}, UP_ACT_SOURCE), cfg[0], &.{ z, bank.w1, bank.s1, bank.off, ids, params_a }, &out);
    return out[0];
}

/// `[n_tok, L]` f32: compact W2 columns with post-w2 BF16 rounding and FP32 weighted sum across picks.
pub fn downSum(sc: *Scope, bank: *const Bank, act: Array, ids: Array, wts: Array) !Array {
    const is = mlx.getShape(ids);
    const key: DownKey = .{ .n_tok = is[0], .topk = is[1], .cap = bank.cap, .n = bank.latent, .k = bank.inter };
    const cfg = down_sum_cfgs.get(key) orelse blk: {
        const c = try newCfg(&.{ .{ .name = "N", .v = key.n }, .{ .name = "K", .v = key.k }, .{ .name = "CAP", .v = key.cap }, .{ .name = "PICKS", .v = key.topk } }, &.{.{ .shape = &.{ key.n_tok, key.n }, .dt = .float32 }}, .{ 32 * key.topk, @divExact(key.n, 4), key.n_tok }, .{ 32 * key.topk, 1, 1 }, null);
        down_sum_cfgs.put(key, .{c});
        break :blk [1]mlx.mlx_fast_metal_kernel_config{c};
    };
    var y: [1]Array = undefined;
    try run(sc, try kernel("nemochonk_compact_down_sum", &.{ "hc", "w", "s", "seg", "off", "ids", "wts" }, &.{"out"}, DOWN_SUM_SOURCE), cfg[0], &.{ act, bank.w2, bank.s2, bank.seg, bank.off, ids, wts }, &y);
    return y[0];
}

/// `[n_tok, K, 1, L]` bf16: the experts `ids` pick, applied to `z` `[n_tok, L]` (up, clamped ReLU², down); null for
/// inputs other than a bf16 latent and u32 ids.
pub fn decode(sc: *Scope, bank: *const Bank, z: Array, ids: Array, clamp: f32) !?Array {
    const zs = mlx.getShape(z);
    const is = mlx.getShape(ids);
    if (zs.len != 2 or zs[1] != bank.latent or is.len != 2 or is[0] != zs[0] or is[1] < 1 or
        mlx.mlx_array_dtype(z) != .bfloat16 or mlx.mlx_array_dtype(ids) != .uint32) return null;
    const act = try kernels.clampedRelu2(sc, try up(sc, bank, z, ids), clamp, .bfloat16);
    const y = try down(sc, bank, act, ids);
    engage(0, "decode reads the compact banks in place");
    return y;
}

/// 2-launch fused compact decode + weighted FP32 reduction: `[n_tok, latent]` f32.
/// Matches `decode` -> `astype(f32)` -> `mul(wts)` -> `sum_axis(1)` byte for byte.
pub fn decodeSum(sc: *Scope, bank: *const Bank, z: Array, ids: Array, wts: Array, clamp: f32) !?Array {
    const zs = mlx.getShape(z);
    const is = mlx.getShape(ids);
    const ws = mlx.getShape(wts);
    if (!kernels.useMetal(sc.s) or mlx.noGpuBackend() or mlx.virtualGpu() or
        zs.len != 2 or zs[1] != bank.latent or is.len != 2 or is[0] <= 0 or is[0] != zs[0] or is[1] < 1 or is[1] > 16 or
        bank.cap <= 0 or bank.latent <= 0 or bank.inter <= 0 or
        @rem(bank.cap, 8) != 0 or @rem(bank.latent, 512) != 0 or @rem(bank.inter, 512) != 0 or
        ws.len != 3 or ws[0] != is[0] or ws[1] != is[1] or ws[2] != 1 or
        !std.math.isFinite(clamp) or !(clamp > 0.0) or !std.math.isFinite(1.0 / clamp) or
        @as(i64, is[0]) * @as(i64, is[1]) > 65535 or
        mlx.mlx_array_dtype(z) != .bfloat16 or mlx.mlx_array_dtype(ids) != .uint32 or mlx.mlx_array_dtype(wts) != .float32) return null;
    const act = try upAct(sc, bank, z, ids, clamp);
    const y = try downSum(sc, bank, act, ids, wts);
    engaged[0] += 1;
    engage(2, "fused decodeSum reads the compact banks in place");
    return y;
}

/// The dense banks `pack` replaced, W1 and its scales `[E, I, L / 8]` / `[E, I, L / 32]` and W2 `[E, L, I / 8]`; W2's
/// scales are the bank's own. An expert nothing picks holds whatever the allocation did.
pub const Dense = struct { w1: Array, s1: Array, w2: Array };

/// One byte an expert, 1 where one of the picks `ids` names it.
fn routedFlags(sc: *Scope, ids: Array, n_exp: c_int) !Array {
    var eq = mlx.mlx_array_new();
    const hit = try sc.res(mlx.mlx_equal(&eq, try sc.reshape(ids, &.{ -1, 1 }), try sc.reshape(try sc.arange(0, n_exp, 1), &.{ 1, n_exp }), sc.s), &eq);
    var any = mlx.mlx_array_new();
    return sc.astype(try sc.res(mlx.mlx_any_axes(&any, hit, &[_]c_int{0}, 1, false, sc.s), &any), .uint8);
}

/// Only the experts `picks` (the call's expert ids) names are written: the only ones a gather over them reads.
pub fn expand(sc: *Scope, bank: *const Bank, picks: Array) !Dense {
    const need = try routedFlags(sc, picks, bank.n_exp);
    const w1 = try expandW1(sc, bank, need);
    const w2 = try expandW2(sc, bank, need);
    engage(1, "a wide batch rebuilds the dense experts it routes to");
    return .{ .w1 = w1[0], .s1 = w1[1], .w2 = w2 };
}

// ── Tests ──

const testing = std.testing;
const params = @import("../../sdk/quant/params.zig");
const gatherExpertMm = @import("../../sdk/blocks/moe/experts.zig").gatherExpertMm;
const verifyQmmNaxAvailable = @import("../../sdk/blocks/linear/verify_qmm_nax.zig").verifyQmmNaxAvailable;
const config = @import("config.zig");
const moe = @import("moe.zig");
const weights = @import("weights.zig");

const T_L = 1536;
const T_I = 7168;
const T_K = 10;

/// A bank of `n` experts with planted dead columns: none, half, nine tenths, all but one, a whole half, and a quarter
/// with a few columns live in one row only. Dead columns hold only ±0 nibbles.
const Synth = struct {
    w1w: Array,
    w1s: Array,
    w2w: Array,
    w2s: Array,
    w1w_host: []u32,
    w1s_host: []u8,
    w2w_host: []u32,
    w2s_host: []u8,
    dead: []bool,

    fn deinit(self: *Synth) void {
        inline for (.{ self.w1w, self.w1s, self.w2w, self.w2s }) |x| _ = mlx.mlx_array_free(x);
        gpa.free(self.w1w_host);
        gpa.free(self.w1s_host);
        gpa.free(self.w2w_host);
        gpa.free(self.w2s_host);
        gpa.free(self.dead);
    }

    fn make(n: usize, seed: u64) !Synth {
        var prng = std.Random.DefaultPrng.init(seed);
        const rnd = prng.random();
        const w1w_host = try gpa.alloc(u32, n * T_I * (T_L / 8));
        errdefer gpa.free(w1w_host);
        const w1s_host = try gpa.alloc(u8, n * T_I * (T_L / 32));
        errdefer gpa.free(w1s_host);
        const w2w_host = try gpa.alloc(u32, n * T_L * (T_I / 8));
        errdefer gpa.free(w2w_host);
        const w2s_host = try gpa.alloc(u8, n * T_L * (T_I / 32));
        errdefer gpa.free(w2s_host);
        const dead = try gpa.alloc(bool, n * T_I);
        errdefer gpa.free(dead);
        for (w1w_host) |*v| v.* = rnd.int(u32);
        for (w2w_host) |*v| v.* = rnd.int(u32);
        for (w1s_host) |*v| v.* = 112 + rnd.uintLessThan(u8, 13);
        for (w2s_host) |*v| v.* = 112 + rnd.uintLessThan(u8, 13);
        for (0..n) |e| {
            const d = dead[e * T_I ..][0..T_I];
            for (d, 0..) |*x, c| x.* = switch (e % 6) {
                0 => false,
                1 => rnd.boolean(),
                2 => rnd.uintLessThan(u8, 10) != 0,
                3 => c != 3333,
                4 => c < T_I / 2,
                else => rnd.uintLessThan(u8, 4) == 0,
            };
            for (0..T_L) |r| {
                const row = w2w_host[(e * T_L + r) * (T_I / 8) ..][0 .. T_I / 8];
                for (d, 0..) |x, c| {
                    const sparse = e % 6 == 5 and !x and c % 97 == 7;
                    const sign: u32 = if (rnd.boolean()) 8 else 0;
                    const nib: u32 = if (sparse)
                        (if (r == c * 13 % T_L) 1 + rnd.uintLessThan(u32, 7) else sign)
                    else if (x) sign else continue;
                    const sh: u5 = @intCast(c % 8 * 4);
                    row[c / 8] = row[c / 8] & ~(@as(u32, 15) << sh) | nib << sh;
                }
            }
        }
        const w1w = mlx.mlx_array_new_data(w1w_host.ptr, &[_]c_int{ @intCast(n), T_I, T_L / 8 }, 3, .uint32);
        const w1s = mlx.mlx_array_new_data(w1s_host.ptr, &[_]c_int{ @intCast(n), T_I, T_L / 32 }, 3, .uint8);
        const w2w = mlx.mlx_array_new_data(w2w_host.ptr, &[_]c_int{ @intCast(n), T_L, T_I / 8 }, 3, .uint32);
        const w2s = mlx.mlx_array_new_data(w2s_host.ptr, &[_]c_int{ @intCast(n), T_L, T_I / 32 }, 3, .uint8);
        return .{ .w1w = w1w, .w1s = w1s, .w2w = w2w, .w2s = w2s, .w1w_host = w1w_host, .w1s_host = w1s_host, .w2w_host = w2w_host, .w2s_host = w2s_host, .dead = dead };
    }
};

fn expectBits(want: []const u16, got: []const u16) !void {
    try testing.expectEqual(want.len, got.len);
    for (want, got, 0..) |w, g, i| if (w != g) {
        std.debug.print("first mismatch at {d}: want {x} got {x}\n", .{ i, w, g });
        return error.TestExpectedEqual;
    };
}

fn bf16Host(arr: Array) ![]const u16 {
    try mlx.check(mlx.mlx_array_eval(arr));
    return mlx.mlx_array_data_bfloat16(arr).?[0..mlx.mlx_array_size(arr)];
}

/// The dense gather the compact kernels stand in for: up, clamped ReLU², down, on the whole bank.
fn denseExperts(sc: *Scope, sy: *const Synth, z: Array, ids: Array) !Array {
    const n_tok = mlx.getShape(z)[0];
    const x = try sc.reshape(z, &.{ n_tok, 1, 1, T_L });
    var h1 = mlx.mlx_array_new();
    try gatherExpertMm(&h1, x, sy.w1w, sy.w1s, .{}, .{}, ids, 4, 32, params.QuantMode.mxfp4, false, sc.s);
    const act = try kernels.clampedRelu2(sc, try sc.keep(h1), 16.0, .bfloat16);
    var y2 = mlx.mlx_array_new();
    try gatherExpertMm(&y2, act, sy.w2w, sy.w2s, .{}, .{}, ids, 4, 32, params.QuantMode.mxfp4, false, sc.s);
    return sc.keep(y2);
}

/// Uniform in ±`scale`, rounded to bf16.
fn randomBf16(sc: *Scope, shape: []const c_int, seed: u64, scale: f32) !Array {
    var n: usize = 1;
    for (shape) |d| n *= @intCast(d);
    var prng = std.Random.DefaultPrng.init(seed);
    const host = try gpa.alloc(f32, n);
    defer gpa.free(host);
    for (host) |*v| v.* = (prng.random().float(f32) * 2 - 1) * scale;
    const f = try sc.keep(mlx.mlx_array_new_data(host.ptr, shape.ptr, @intCast(shape.len), .float32));
    return sc.astype(f, .bfloat16);
}

fn randomLatent(sc: *Scope, n_tok: usize, seed: u64) !Array {
    return randomBf16(sc, &.{ @intCast(n_tok), T_L }, seed, 2);
}

fn randomIds(sc: *Scope, n_tok: usize, n_exp: u32, seed: u64) !Array {
    var prng = std.Random.DefaultPrng.init(seed);
    const host = try gpa.alloc(u32, n_tok * T_K);
    defer gpa.free(host);
    for (host) |*v| v.* = prng.random().uintLessThan(u32, n_exp);
    return sc.keep(mlx.mlx_array_new_data(host.ptr, &[_]c_int{ @intCast(n_tok), T_K }, 2, .uint32));
}

test "nemochonk compact: the decode kernels equal the dense gather bit for bit" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    var sy = try Synth.make(6, 11);
    defer sy.deinit();
    var bank = (try pack(s, sy.w1w, sy.w1s, sy.w2w, sy.w2s)) orelse return error.TestUnexpectedResult;
    defer bank.deinit();
    var sc = Scope.init(testing.allocator, s);
    defer sc.deinit();
    // 204 tokens: the widest call an off-NAX Flash reads in place (`total < 4 * 512` pairs).
    for ([_]usize{ 1, 3, 8, 9, 24, 32, 204 }) |n_tok| {
        const z = try randomLatent(&sc, n_tok, 100 + n_tok);
        const ids = try randomIds(&sc, n_tok, 6, 200 + n_tok);
        const want = try bf16Host(try denseExperts(&sc, &sy, z, ids));
        const got = try bf16Host((try decode(&sc, &bank, z, ids, 16.0)) orelse return error.TestUnexpectedResult);
        try expectBits(want, got);
    }
}

test "nemochonk compact: expanding a packed bank restores every live channel and zeroes the rest" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    var sy = try Synth.make(6, 12);
    defer sy.deinit();
    var bank = (try pack(s, sy.w1w, sy.w1s, sy.w2w, sy.w2s)) orelse return error.TestUnexpectedResult;
    defer bank.deinit();
    var sc = Scope.init(testing.allocator, s);
    defer sc.deinit();
    const every = [_]u32{ 0, 1, 2, 3, 4, 5 };
    const picks = mlx.mlx_array_new_data(&every, &[_]c_int{every.len}, 1, .uint32);
    defer _ = mlx.mlx_array_free(picks);
    const d = try expand(&sc, &bank, picks);
    try mlx.check(mlx.mlx_array_eval(d.w2));
    const got = mlx.mlx_array_data_uint32(d.w2).?[0..sy.w2w_host.len];
    for (0..6) |e| for (0..T_L) |r| {
        const base = (e * T_L + r) * (T_I / 8);
        for (0..T_I / 8) |wi| {
            var want = sy.w2w_host[base + wi];
            for (0..8) |j| {
                if (sy.dead[e * T_I + wi * 8 + j]) want &= ~(@as(u32, 15) << @intCast(j * 4));
            }
            try testing.expectEqual(want, got[base + wi]);
        }
    };
    try mlx.check(mlx.mlx_array_eval(d.w1));
    try mlx.check(mlx.mlx_array_eval(d.s1));
    const got_w1 = mlx.mlx_array_data_uint32(d.w1).?[0..sy.w1w_host.len];
    const got_s1 = mlx.mlx_array_data_uint8(d.s1).?[0..sy.w1s_host.len];
    for (0..6 * T_I) |ch| if (!sy.dead[ch]) {
        try testing.expectEqualSlices(u32, sy.w1w_host[ch * (T_L / 8) ..][0 .. T_L / 8], got_w1[ch * (T_L / 8) ..][0 .. T_L / 8]);
        try testing.expectEqualSlices(u8, sy.w1s_host[ch * (T_L / 32) ..][0 .. T_L / 32], got_s1[ch * (T_L / 32) ..][0 .. T_L / 32]);
    };
}

fn slab(comptime T: type, a: Array, e: usize, per: usize) []const T {
    const p = if (T == u32) mlx.mlx_array_data_uint32(a).? else mlx.mlx_array_data_uint8(a).?;
    return p[e * per ..][0..per];
}

test "nemochonk compact: expanding for some picks writes the experts they name as a full expand does" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    var sy = try Synth.make(8, 17);
    defer sy.deinit();
    var bank = (try pack(s, sy.w1w, sy.w1s, sy.w2w, sy.w2s)) orelse return error.TestUnexpectedResult;
    defer bank.deinit();
    var sc = Scope.init(testing.allocator, s);
    defer sc.deinit();
    const every = [_]u32{ 0, 1, 2, 3, 4, 5, 6, 7 };
    const all = mlx.mlx_array_new_data(&every, &[_]c_int{every.len}, 1, .uint32);
    defer _ = mlx.mlx_array_free(all);
    const some = [_]u32{ 1, 6, 6, 3 };
    const picks = mlx.mlx_array_new_data(&some, &[_]c_int{ 2, 2 }, 2, .uint32);
    defer _ = mlx.mlx_array_free(picks);
    const full = try expand(&sc, &bank, all);
    const part = try expand(&sc, &bank, picks);
    const ev = mlx.mlx_vector_array_new_data(&[_]Array{ full.w1, full.s1, full.w2, part.w1, part.s1, part.w2 }, 6);
    defer _ = mlx.mlx_vector_array_free(ev);
    try mlx.check(mlx.mlx_eval(ev));
    for ([_]usize{ 1, 3, 6 }) |e| {
        try testing.expectEqualSlices(u32, slab(u32, full.w1, e, T_I * T_L / 8), slab(u32, part.w1, e, T_I * T_L / 8));
        try testing.expectEqualSlices(u8, slab(u8, full.s1, e, T_I * T_L / 32), slab(u8, part.s1, e, T_I * T_L / 32));
        try testing.expectEqualSlices(u32, slab(u32, full.w2, e, T_L * T_I / 8), slab(u32, part.w2, e, T_L * T_I / 8));
    }
}

test "nemochonk compact: a layer packs only when its scales are finite and enough of it is dead" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    var sy = try Synth.make(6, 13);
    defer sy.deinit();
    var ok = (try pack(s, sy.w1w, sy.w1s, sy.w2w, sy.w2s)) orelse return error.TestUnexpectedResult;
    ok.deinit();
    // A NaN scale (E8M0 255) on a dropped channel's row would vanish from the sums.
    sy.w1s_host[5] = 255;
    const nan_w1s = mlx.mlx_array_new_data(sy.w1s_host.ptr, &[_]c_int{ 6, T_I, T_L / 32 }, 3, .uint8);
    defer _ = mlx.mlx_array_free(nan_w1s);
    try testing.expect((try pack(s, sy.w1w, nan_w1s, sy.w2w, sy.w2s)) == null);
    // A bank with every column live has nothing to drop.
    var full = try Synth.make(1, 14);
    defer full.deinit();
    try testing.expect((try pack(s, full.w1w, full.w1s, full.w2w, full.w2s)) == null);
}

test "nemochonk compact: a latent that is not a multiple of 512 stays dense" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    // Nano's 768 with half its channels dead: the kernels' 512-wide stripes do not cover it.
    const lat = 768;
    const n = 2;
    const w1w = try testing.allocator.alloc(u32, n * T_I * (lat / 8));
    defer testing.allocator.free(w1w);
    const w1s = try testing.allocator.alloc(u8, n * T_I * (lat / 32));
    defer testing.allocator.free(w1s);
    const w2w = try testing.allocator.alloc(u32, n * lat * (T_I / 8));
    defer testing.allocator.free(w2w);
    const w2s = try testing.allocator.alloc(u8, n * lat * (T_I / 32));
    defer testing.allocator.free(w2s);
    @memset(w1w, 0x11111111);
    @memset(w1s, 127);
    @memset(w2s, 127);
    for (w2w, 0..) |*v, i| v.* = if (i % (T_I / 8) < T_I / 16) 0 else 0x11111111;
    const a1w = mlx.mlx_array_new_data(w1w.ptr, &[_]c_int{ n, T_I, lat / 8 }, 3, .uint32);
    defer _ = mlx.mlx_array_free(a1w);
    const a1s = mlx.mlx_array_new_data(w1s.ptr, &[_]c_int{ n, T_I, lat / 32 }, 3, .uint8);
    defer _ = mlx.mlx_array_free(a1s);
    const a2w = mlx.mlx_array_new_data(w2w.ptr, &[_]c_int{ n, lat, T_I / 8 }, 3, .uint32);
    defer _ = mlx.mlx_array_free(a2w);
    const a2s = mlx.mlx_array_new_data(w2s.ptr, &[_]c_int{ n, lat, T_I / 32 }, 3, .uint8);
    defer _ = mlx.mlx_array_free(a2s);
    try testing.expect((try pack(mlx.gpuStream(), a1w, a1s, a2w, a2s)) == null);
}

test "nemochonk compact: a layer's MoE forward matches the dense layer's at every width, bit for bit" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    // 24 experts: a 9-token call reads in place off NAX too. The last 8 are never routed to, so a rebuild leaves them be.
    const n_exp = 24;
    const hid = 64;
    var sy = try Synth.make(n_exp, 15);
    defer sy.deinit();
    var bias: [n_exp]f32 = undefined;
    for (&bias, 0..) |*b, i| b.* = if (i < n_exp - 8) 0.01 * @as(f32, @floatFromInt(i)) else -1e4;
    var bank = (try pack(s, sy.w1w, sy.w1s, sy.w2w, sy.w2s)) orelse return error.TestUnexpectedResult;
    defer bank.deinit();
    var sc = Scope.init(testing.allocator, s);
    defer sc.deinit();
    const cfg: config.Config = .{ .num_experts = n_exp, .num_experts_per_tok = T_K, .moe_latent_size = T_L, .moe_intermediate_size = T_I, .hidden_size = hid, .router_bias_space = .logit };
    const ones: [T_L]u16 = @splat(0x3f80);
    const mxfp4: weights.ExpertBank = .{ .bits = 4, .group_size = 32, .mode = .mxfp4 };
    const dense: weights.MoeWeights = .{
        .gate_f32_t = try sc.astype(try randomBf16(&sc, &.{ hid, n_exp }, 21, 1), .float32),
        .router_biases = try sc.keep(mlx.mlx_array_new_data(&bias, &[_]c_int{n_exp}, 1, .float32)),
        .down_proj = .{ .w = try randomBf16(&sc, &.{ hid, T_L }, 23, 0.1) },
        .expert_norm = try sc.keep(mlx.mlx_array_new_data(&ones, &[_]c_int{T_L}, 1, .bfloat16)),
        .up_proj = .{ .w = try randomBf16(&sc, &.{ T_L, hid }, 24, 0.1) },
        .w1 = .{ .w = sy.w1w, .s = sy.w1s, .bits = 4, .group_size = 32, .mode = .mxfp4 },
        .w2 = .{ .w = sy.w2w, .s = sy.w2s, .bits = 4, .group_size = 32, .mode = .mxfp4 },
    };
    var packed_w = dense;
    packed_w.w1 = mxfp4;
    packed_w.w2 = mxfp4;
    packed_w.compact = bank;
    const nax = verifyQmmNaxAvailable();
    for ([_]c_int{ 1, 3, 8, 9, 24, 32, 33, 64 }) |n_tok| {
        const x = try randomBf16(&sc, &.{ 1, n_tok, hid }, @intCast(30 + n_tok), 1);
        const want = try bf16Host(try moe.forwardMoe(&sc, &cfg, &dense, x, x));
        const before = engaged;
        const got = try bf16Host(try moe.forwardMoe(&sc, &cfg, &packed_w, x, x));
        // A compact layer reads in place where the dense one does, else it runs the dense path over rebuilt dense banks.
        const in_place = moe.readsInPlace(n_tok, T_K, n_exp, nax or n_tok <= moe.expertRunsMaxTokens());
        try testing.expectEqual(in_place, engaged[0] > before[0]);
        try testing.expectEqual(!in_place, engaged[1] > before[1]);
        try expectBits(want, got);
    }
}

test "nemochonk compact: a layer read from a pack keeps only its compact form" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const resident = @import("../../sdk/weights/resident.zig");
    const s = mlx.gpuStream();
    var sy = try Synth.make(6, 16);
    defer sy.deinit();
    var res = resident.Resident.adopt(resident.Weights.init(testing.allocator));
    defer res.deinit();
    inline for (.{ .{ "w1", "w1w", "w1s" }, .{ "w2", "w2w", "w2s" } }) |proj| {
        inline for (.{ .{ "weight", proj[1] }, .{ "scales", proj[2] } }) |leaf| {
            var shared = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_array_set(&shared, @field(sy, leaf[1])));
            try res.weights.put("layers.6.switch_mlp." ++ proj[0] ++ "." ++ leaf[0], shared);
        }
    }
    const src = res.source();
    const cfg: config.Config = .{ .num_experts = 6 };
    const r = weights.Reader.init(&src, &cfg, s);
    var mw: weights.MoeWeights = .{};
    defer mw.deinit();
    mw.w1 = try r.loadExpertBank(&.{"layers.6"}, "w1", T_L);
    mw.w2 = try r.loadExpertBank(&.{"layers.6"}, "w2", T_I);
    try testing.expect(try weights.compactBanks(&r, &mw, &.{"layers.6"}) > 0);
    try testing.expect(mw.compact != null and mw.w1.w.ctx == null and mw.w2.w.ctx == null);
    try testing.expectEqual(0, res.weights.map.count());
}

test "nemochonk compact: 2-launch fused decodeSum matches compact.decode bit for bit" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    const bytes = @import("../../sdk/testing/kernel_contract/metal.zig").bytes;
    var sy = try Synth.make(16, 16);
    defer sy.deinit();
    var bank = (try pack(s, sy.w1w, sy.w1s, sy.w2w, sy.w2s)) orelse return error.TestUnexpectedResult;
    defer bank.deinit();
    for ([_]c_int{ 1, 4, 8 }) |n_tok| {
        var sc = Scope.init(testing.allocator, s);
        defer sc.deinit();
        const z = try randomBf16(&sc, &.{ n_tok, T_L }, @intCast(500 + n_tok), 0.7);
        const ids_buf = try sc.a.alloc(u32, @intCast(n_tok * T_K));
        defer sc.a.free(ids_buf);
        for (ids_buf, 0..) |*v, i| v.* = @intCast((i * 7 + 3) % 16);
        const ids = try sc.keep(mlx.mlx_array_new_data(ids_buf.ptr, &.{ n_tok, T_K }, 2, .uint32));
        const w_buf = try sc.a.alloc(f32, @intCast(n_tok * T_K));
        defer sc.a.free(w_buf);
        for (w_buf, 0..) |*v, i| v.* = 0.05 + 0.01 * @as(f32, @floatFromInt(i % 9));
        const wts = try sc.keep(mlx.mlx_array_new_data(w_buf.ptr, &.{ n_tok, T_K, 1 }, 3, .float32));
        const y_raw = (try decode(&sc, &bank, z, ids, 16.0)).?;
        const y_f32 = try sc.reshape(try sc.astype(y_raw, .float32), &.{ n_tok, T_K, T_L });
        var sum_raw = mlx.mlx_array_new();
        const ref = try sc.res(mlx.mlx_sum_axis(&sum_raw, try sc.mul(y_f32, wts), 1, false, s), &sum_raw);
        const before = engaged[2];
        const got = (try decodeSum(&sc, &bank, z, ids, wts, 16.0)).?;
        try testing.expectEqual(before + 1, engaged[2]);
        try testing.expectEqualSlices(u8, try bytes(ref), try bytes(got));
    }
}
