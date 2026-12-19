//! Dead-neuron compaction of NemoChonk Flash's MXFP4 routed experts.
//!
//! A channel of an expert is dead when its W2 column is all ±0: its W1 row and that column add nothing to the
//! expert's output, whatever the input. A layer whose experts are mostly that keeps only the live rows and columns.
//! Read in place, the sums run over the same operands in the same order (a dead term is an exact zero): bit for bit the
//! unsorted dense gather. A call too wide for that rebuilds the dense banks and runs the sorted kernels over them.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const Scope = @import("../../mlx/scope.zig").Scope;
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
pub const HEADER: [:0]const u8 =
    \\inline float dq4(uint x) {
    \\    return float(as_type<half>(ushort(((x & 7u) << 9) | ((x & 8u) << 12))) * 16384.0h);
    \\}
    \\inline float e8m0f(uint b) {
    \\    return as_type<float>(b == 0u ? 0x400000u : b == 255u ? 0x7fc00000u : b << 23);
    \\}
;

/// Per word of 8 channels, the channels any row of W2 gives a nonzero magnitude (bit j of the low byte).
const MASKS_SOURCE: [:0]const u8 =
    \\const uint wi = thread_position_in_grid.x, e = thread_position_in_grid.y;
    \\auto col = w + size_t(e) * L * (I / 8) + wi;
    \\uint acc = 0u;
    \\for (uint r = 0; r < L; ++r) acc |= col[size_t(r) * (I / 8)] & 0x77777777u;
    \\const uint nz = (acc | (acc >> 1) | (acc >> 2)) & 0x11111111u;
    \\uint m = 0u;
    \\for (uint j = 0; j < 8; ++j) m |= ((nz >> (4 * j)) & 1u) << j;
    \\out[size_t(e) * (I / 8) + wi] = m;
;

/// W2's live columns, gathered per row into the expert's block (`src[off[e] + rank]` the channel, -1 a pad).
const PACK2_SOURCE: [:0]const u8 =
    \\const uint wi = thread_position_in_grid.x, r = thread_position_in_grid.y, e = thread_position_in_grid.z;
    \\const int base = off[e];
    \\const uint words = uint(off[e + 1] - base) >> 3;
    \\if (wi >= words) return;
    \\auto row = w + (size_t(e) * L + r) * (I / 8);
    \\uint word = 0u;
    \\for (uint j = 0; j < 8; ++j) {
    \\    const int c = src[base + 8 * wi + j];
    \\    if (c >= 0) word |= ((row[c >> 3] >> ((c & 7) * 4)) & 0xfu) << (4 * j);
    \\}
    \\out[size_t(base) * (L / 8) + size_t(r) * words + wi] = word;
;

/// The compact W1 rows against the tokens' latents: one 8-row tile per threadgroup, the stock `fp_qmv_fast` lane
/// layout and sums.
pub const UP_SOURCE: [:0]const u8 =
    \\const uint p = threadgroup_position_in_grid.z, lane = thread_index_in_simdgroup;
    \\const uint row0 = threadgroup_position_in_grid.y * 8 + simdgroup_index_in_threadgroup * 4;
    \\const uint e = ids[p];
    \\const int base = off[e];
    \\const size_t orow = size_t(p) * CAP + row0;
    \\if (row0 >= uint(off[e + 1] - base)) {
    \\    if (lane < 4) out[orow + lane] = bfloat(0.0f);
    \\    return;
    \\}
    \\auto wp = w + size_t(base + row0) * (K / 8) + 2 * lane;
    \\auto sp = s + size_t(base + row0) * (K / 32) + lane / 2;
    \\auto xp = x + size_t(p / TOPK) * K + 16 * lane;
    \\float sums[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    \\for (uint k = 0; k < K / 512; ++k) {
    \\    float v[16];
    \\    for (uint j = 0; j < 16; ++j) v[j] = float(xp[512 * k + j]);
    \\    for (uint r = 0; r < 4; ++r) {
    \\        const uint w0 = wp[r * (K / 8) + 64 * k], w1 = wp[r * (K / 8) + 64 * k + 1];
    \\        float accum = 0.0f;
    \\        accum += (v[0] * dq4(w0) + v[1] * dq4(w0 >> 4) + v[2] * dq4(w0 >> 8) + v[3] * dq4(w0 >> 12));
    \\        accum += (v[4] * dq4(w0 >> 16) + v[5] * dq4(w0 >> 20) + v[6] * dq4(w0 >> 24) + v[7] * dq4(w0 >> 28));
    \\        accum += (v[8] * dq4(w1) + v[9] * dq4(w1 >> 4) + v[10] * dq4(w1 >> 8) + v[11] * dq4(w1 >> 12));
    \\        accum += (v[12] * dq4(w1 >> 16) + v[13] * dq4(w1 >> 20) + v[14] * dq4(w1 >> 24) + v[15] * dq4(w1 >> 28));
    \\        sums[r] += e8m0f(sp[r * (K / 32) + 16 * k]) * accum;
    \\    }
    \\}
    \\for (uint r = 0; r < 4; ++r) {
    \\    const float u = simd_sum(sums[r]);
    \\    if (lane == 0) out[orow + r] = bfloat(u);
    \\}
;

/// The compact W2 columns against the compact activations: a lane takes a span of 16 channels, rebuilds the span's
/// dense 16 terms (a dead channel is an exact zero) from its mask, and skips it when none is live.
pub const DOWN_SOURCE: [:0]const u8 =
    \\const uint p = threadgroup_position_in_grid.z, lane = thread_index_in_simdgroup;
    \\const uint row0 = threadgroup_position_in_grid.y * 8 + simdgroup_index_in_threadgroup * 4;
    \\const uint e = ids[p];
    \\const int base = off[e];
    \\const uint words = uint(off[e + 1] - base) >> 3;
    \\auto wb = w + size_t(base) * (N / 8) + size_t(row0) * words;
    \\auto sb = s + (size_t(e) * N + row0) * (K / 32) + lane / 2;
    \\auto spans = seg + size_t(e) * (K / 16);
    \\auto hr = hc + size_t(p) * CAP;
    \\float sums[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    \\for (uint k = 0; k < K / 512; ++k) {
    \\    const uint span = spans[32 * k + lane];
    \\    const uint mask = span >> 16, beg = span & 0xffffu;
    \\    if (mask == 0u) continue;
    \\    float a[16];
    \\    uint t[16];
    \\    uint n = 0u;
    \\    #pragma unroll
    \\    for (uint j = 0; j < 16; ++j) {
    \\        const bool live = ((mask >> j) & 1u) != 0u;
    \\        t[j] = n;
    \\        a[j] = live ? float(hr[beg + n]) : 0.0f;
    \\        n += live ? 1u : 0u;
    \\    }
    \\    const uint sh = (beg & 7u) * 4u;
    \\    for (uint r = 0; r < 4; ++r) {
    \\        auto wp = wb + size_t(r) * words + (beg >> 3);
    \\        const uint w0 = wp[0], w1 = wp[1], w2 = wp[2];
    \\        const uint lo = (w0 >> sh) | ((w1 << 1) << (31u - sh));
    \\        const uint hi = (w1 >> sh) | ((w2 << 1) << (31u - sh));
    \\        float d[16];
    \\        #pragma unroll
    \\        for (uint j = 0; j < 16; ++j) {
    \\            const uint nib = t[j] < 8u ? (lo >> (4u * t[j])) : (hi >> (4u * (t[j] - 8u)));
    \\            d[j] = ((mask >> j) & 1u) != 0u ? dq4(nib) : 0.0f;
    \\        }
    \\        float accum = 0.0f;
    \\        accum += (a[0] * d[0] + a[1] * d[1] + a[2] * d[2] + a[3] * d[3]);
    \\        accum += (a[4] * d[4] + a[5] * d[5] + a[6] * d[6] + a[7] * d[7]);
    \\        accum += (a[8] * d[8] + a[9] * d[9] + a[10] * d[10] + a[11] * d[11]);
    \\        accum += (a[12] * d[12] + a[13] * d[13] + a[14] * d[14] + a[15] * d[15]);
    \\        sums[r] += e8m0f(sb[r * (K / 32) + 16 * k]) * accum;
    \\    }
    \\}
    \\for (uint r = 0; r < 4; ++r) {
    \\    const float u = simd_sum(sums[r]);
    \\    if (lane == 0) out[size_t(p) * N + row0 + r] = bfloat(u);
    \\}
;

/// The dense W1 rows and scales from the compact ones; a dead channel takes its expert's first row (W2's column
/// there is zero). An expert `need` leaves at 0 is not written.
const EXPAND1_SOURCE: [:0]const u8 =
    \\const uint wi = thread_position_in_grid.x, c = thread_position_in_grid.y, e = thread_position_in_grid.z;
    \\if (need[e] == 0) return;
    \\const uint span = seg[size_t(e) * (I / 16) + (c >> 4)], bit = c & 15u;
    \\const bool live = ((span >> 16) >> bit) & 1u;
    \\const uint rank = live ? (span & 0xffffu) + popcount((span >> 16) & ((1u << bit) - 1u)) : 0u;
    \\const size_t row = size_t(off[e]) + rank, dst = size_t(e) * I + c;
    \\out_w[dst * (L / 8) + wi] = w1[row * (L / 8) + wi];
    \\if (wi < L / 32) out_s[dst * (L / 32) + wi] = s1[row * (L / 32) + wi];
;

/// The dense W2 words from the compact blocks; a dead channel's nibble is +0.
const EXPAND2_SOURCE: [:0]const u8 =
    \\const uint wi = thread_position_in_grid.x, r = thread_position_in_grid.y, e = thread_position_in_grid.z;
    \\if (need[e] == 0) return;
    \\const uint span = seg[size_t(e) * (I / 16) + (wi >> 1)], half8 = (wi & 1u) * 8u;
    \\const uint mask = (span >> 16) >> half8;
    \\uint rank = (span & 0xffffu) + popcount((span >> 16) & ((1u << half8) - 1u));
    \\const int base = off[e];
    \\const uint words = uint(off[e + 1] - base) >> 3;
    \\auto row = w2 + size_t(base) * (L / 8) + size_t(r) * words;
    \\uint word = 0u;
    \\for (uint j = 0; j < 8; ++j) {
    \\    if (((mask >> j) & 1u) == 0u) continue;
    \\    word |= ((row[rank >> 3] >> ((rank & 7u) * 4u)) & 0xfu) << (4 * j);
    \\    ++rank;
    \\}
    \\out[(size_t(e) * L + r) * (I / 8) + wi] = word;
;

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
    const lat: usize = @intCast(b[1]);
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

    var masks: [1]Array = undefined;
    try runOnce(&sc, try kernel("nemochonk_compact_masks", &.{"w"}, &.{"out"}, MASKS_SOURCE), &.{ .{ .name = "L", .v = ci(lat) }, .{ .name = "I", .v = ci(inter) } }, &.{.{ .shape = &.{ ci(n_exp), ci(inter / 8) }, .dt = .uint32 }}, .{ ci(inter / 8), ci(n_exp), 1 }, .{ 32, 1, 1 }, null, &.{w2w}, &masks);
    try mlx.check(mlx.mlx_array_eval(masks[0]));
    const mhost = mlx.mlx_array_data_uint32(masks[0]).?[0 .. n_exp * inter / 8];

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
    var w2c: [1]Array = undefined;
    try runOnce(&sc, try kernel("nemochonk_compact_pack2", &.{ "w", "src", "off" }, &.{"out"}, PACK2_SOURCE), &.{ .{ .name = "L", .v = ci(lat) }, .{ .name = "I", .v = ci(inter) } }, &.{.{ .shape = &.{n_rows * ci(lat / 8) + 2}, .dt = .uint32 }}, .{ ci(cap / 8), ci(lat), ci(n_exp) }, .{ 32, 8, 1 }, 0, &.{ w2w, src_a, off_a }, &w2c);
    const ev = mlx.mlx_vector_array_new_data(&[_]Array{ w1c, s1c, w2c[0] }, 3);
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
    bank.w2 = sc.out(w2c[0]);
    return bank;
}

const UpKey = struct { pairs: c_int, cap: c_int, k: c_int, topk: c_int };
const DownKey = struct { n_tok: c_int, topk: c_int, cap: c_int, n: c_int, k: c_int };
var up_cfgs = KernelCfgCache(UpKey, 1, 8){};
var down_cfgs = KernelCfgCache(DownKey, 1, 8){};

/// How often each path ran: the decode kernels, and the rebuild a wide batch costs. The first of each says so.
pub var engaged = [_]usize{ 0, 0 };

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
    const e: usize = @intCast(bank.n_exp);
    const l: usize = @intCast(bank.latent);
    const i: usize = @intCast(bank.inter);
    const ints: []const Int = &.{ .{ .name = "L", .v = bank.latent }, .{ .name = "I", .v = bank.inter } };
    const need = try routedFlags(sc, picks, bank.n_exp);
    var w1: [2]Array = undefined;
    try runOnce(sc, try kernel("nemochonk_compact_expand1", &.{ "w1", "s1", "seg", "off", "need" }, &.{ "out_w", "out_s" }, EXPAND1_SOURCE), ints, &.{ .{ .shape = &.{ bank.n_exp, bank.inter, ci(l / 8) }, .dt = .uint32 }, .{ .shape = &.{ bank.n_exp, bank.inter, ci(l / 32) }, .dt = .uint8 } }, .{ ci(l / 8), ci(i), ci(e) }, .{ 32, 8, 1 }, null, &.{ bank.w1, bank.s1, bank.seg, bank.off, need }, &w1);
    var w2: [1]Array = undefined;
    try runOnce(sc, try kernel("nemochonk_compact_expand2", &.{ "w2", "seg", "off", "need" }, &.{"out"}, EXPAND2_SOURCE), ints, &.{.{ .shape = &.{ bank.n_exp, bank.latent, ci(i / 8) }, .dt = .uint32 }}, .{ ci(i / 8), ci(l), ci(e) }, .{ 32, 8, 1 }, null, &.{ bank.w2, bank.seg, bank.off, need }, &w2);
    engage(1, "a wide batch rebuilds the dense experts it routes to");
    return .{ .w1 = w1[0], .s1 = w1[1], .w2 = w2[0] };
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
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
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
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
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
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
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
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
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
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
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
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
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
        // A compact layer reads in place where the dense one does, else the stock sorted path runs over rebuilt dense banks.
        const in_place = moe.readsInPlace(n_tok, T_K, n_exp, nax);
        try testing.expectEqual(in_place, engaged[0] > before[0]);
        try testing.expectEqual(!in_place, engaged[1] > before[1]);
        try expectBits(want, got);
    }
}

test "nemochonk compact: a layer read from a pack keeps only its compact form" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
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
