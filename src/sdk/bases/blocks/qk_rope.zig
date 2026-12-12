//! The rotary angle rows the fused q/k norm+RoPE kernels read, cached per model so every layer of one forward shares
//! one table, and the hd-256 kernel's call as the dense decoder makes it.
//! copied_from: sdk/blocks/attention/proj.zig (`qkAngleRowsFor`), engines/mlx/forward/dense.zig (the hd-256
//! `fusedQkNormRope256` decode arm).

const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const ops = @import("../../../mlx/ops.zig");
const qk_norm_rope = @import("../../blocks/rope/qk_norm_rope.zig");

const block = @import("../block.zig");

const Array = ops.Array;
const Graph = ops.Graph;
const Ctx = block.Ctx;

/// One table per rope family (0 = base theta, 1 = the scaled spectrum: YaRN, a global layer), rebuilt when its key
/// moves. Owned by the model; free with `deinit`.
pub const AngleCache = struct {
    slots: [2]Slot = .{ .{}, .{} },

    const Slot = struct { arr: Array = .{ .ctx = null }, offset: c_int = 0, rd: c_int = 0, rows: c_int = 0, mscale: f32 = 0, scale: f32 = 0 };

    pub fn deinit(self: *AngleCache) void {
        for (&self.slots) |*s| if (s.arr.ctx != null) {
            _ = mlx.mlx_array_free(s.arr);
            s.* = .{};
        };
    }

    /// `[rows * rd]` cos|sin rows for positions `offset..offset+rows`, borrowed from the cache.
    pub fn rowsFor(self: *AngleCache, s: ops.Stream, family: usize, rd: c_int, base: mlx.mlx_optional_float, freqs: Array, offset: c_int, rows: c_int, mscale: f32, scale: f32) !Array {
        const slot = &self.slots[family];
        if (slot.arr.ctx != null and slot.offset == offset and slot.rd == rd and slot.rows == rows and slot.mscale == mscale and slot.scale == scale) return slot.arr;
        if (slot.arr.ctx != null) _ = mlx.mlx_array_free(slot.arr);
        slot.arr = .{ .ctx = null };
        slot.arr = try qk_norm_rope.ropeAngleRows(s, rd, base, freqs, offset, rows, std.heap.c_allocator, mscale, scale);
        slot.* = .{ .arr = slot.arr, .offset = offset, .rd = rd, .rows = rows, .mscale = mscale, .scale = scale };
        return slot.arr;
    }
};

/// The angle rows from `cache`, or built once per forward when the model keeps none.
pub fn angles(c: *const Ctx, cache: ?*AngleCache, family: usize, rd: c_int, base: mlx.mlx_optional_float, freqs: Array, offset: c_int, rows: c_int, mscale: f32, scale: f32) !Array {
    const g = c.g;
    if (cache) |ac| return ac.rowsFor(g.s, family, rd, base, freqs, offset, rows, mscale, scale);
    const theta: i64 = if (base.has_value) @as(u32, @bitCast(base.value)) else -1;
    const key: block.Memo.Key = .{ .what = .angles, .n = .{ rd, theta, @intCast(@intFromPtr(freqs.ctx)), offset, rows, @as(u32, @bitCast(mscale)), @as(u32, @bitCast(scale)) } };
    if (c.recall(key)) |m| return m;
    return c.remember(key, try g.adopt(try qk_norm_rope.ropeAngleRows(g.s, rd, base, freqs, offset, rows, std.heap.c_allocator, mscale, scale)));
}

/// The batched-rows `offsets` row the dyn table and `ropeDyn` read, built once per forward (the
/// same `positions` slice rides every layer). Null past `max_slots`.
pub fn dynOffsets(c: *const Ctx, max_slots: usize) !?Array {
    const g = c.g;
    const key: block.Memo.Key = .{ .what = .offsets, .n = .{ @intCast(@intFromPtr(c.positions.ptr)), @intCast(c.positions.len), c.slots, 0, 0, 0, 0 } };
    if (c.recall(key)) |m| return m;
    var off_buf: [128]i32 = undefined;
    if (c.positions.len > @min(max_slots, off_buf.len)) return null;
    for (c.positions, 0..) |p, i| off_buf[i] = @intCast(p);
    return try c.remember(key, try g.fromSlice(i32, off_buf[0..c.positions.len], &.{c.slots}));
}

/// The per-slot angle table `ropeDyn` stamps the real tensors with (slot i's row j at
/// `offsets[i]+j`), probed once per forward instead of once per layer. Null when the probe fails.
pub fn dynAngles(c: *const Ctx, rd: c_int, base: mlx.mlx_optional_float, freqs: Array, offsets: Array, scale: f32) !?Array {
    const g = c.g;
    const theta: i64 = if (base.has_value) @as(u32, @bitCast(base.value)) else -1;
    const key: block.Memo.Key = .{ .what = .angles_dyn, .n = .{ rd, theta, @intCast(@intFromPtr(freqs.ctx)), @intCast(@intFromPtr(offsets.ctx)), c.slots, c.rows, @as(u32, @bitCast(scale)) } };
    if (c.recall(key)) |m| return m;
    const tab = qk_norm_rope.ropeAngleRowsDyn(g.s, rd, base, freqs, offsets, c.slots, c.rows, std.heap.c_allocator, scale) catch return null;
    return try c.remember(key, try g.adopt(tab));
}

/// q, k (and a normed v) normed, transposed to `[1, H, S, 256]` and rotated in one dispatch; null when the kernel
/// declines (the caller keeps the composed chain). The outputs are owned by `g`; the third is null without `v`.
pub fn fused256(g: *Graph, q: Array, k: Array, v: Array, q_norm: Array, k_norm: Array, v_norm: Array, ang: Array, eps_arr: Array, hq: c_int, hk: c_int, seq: c_int, rd: c_int) !?[3]Array {
    const r = (qk_norm_rope.fusedQkNormRope256(g.s, q, k, v, q_norm, k_norm, v_norm, ang, eps_arr, hq, hk, seq, rd) catch null) orelse return null;
    var out: [3]Array = undefined;
    for (r, 0..) |a, i| out[i] = if (a.ctx == null) a else g.adopt(a) catch |e| {
        for (r[i + 1 ..]) |b| if (b.ctx != null) {
            _ = mlx.mlx_array_free(b);
        };
        return e;
    };
    return out;
}

/// The hd-128 sibling: one dispatch norms, transposes and ropes q and k for a
/// single decode row. No v stage — the caller keeps v on the composed path.
pub fn fused128(g: *Graph, q: Array, k: Array, q_norm: Array, k_norm: Array, ang: Array, ms: ?Array, eps_arr: Array, hq: c_int, hk: c_int, rd: c_int) !?[2]Array {
    const r = (qk_norm_rope.fusedQkNormRope(g.s, q, k, q_norm, k_norm, ang, ms, eps_arr, hq, hk, rd) catch null) orelse return null;
    var out: [2]Array = undefined;
    for (r, 0..) |a, i| out[i] = if (a.ctx == null) a else g.adopt(a) catch |e| {
        for (r[i + 1 ..]) |b| if (b.ctx != null) {
            _ = mlx.mlx_array_free(b);
        };
        return e;
    };
    return out;
}
/// The hd-128 multi-row sibling: one dispatch norms, transposes and ropes q
/// and k for S in 1..32 verify-width rows. No v stage — the caller keeps v on
/// the composed path.
pub fn fused128Rows(g: *Graph, q: Array, k: Array, q_norm: Array, k_norm: Array, ang: Array, ms: ?Array, eps_arr: Array, hq: c_int, hk: c_int, seq: c_int, rd: c_int) !?[2]Array {
    const r = (qk_norm_rope.fusedQkNormRope128Wide(g.s, q, k, q_norm, k_norm, ang, ms, eps_arr, hq, hk, seq, rd) catch null) orelse return null;
    var out: [2]Array = undefined;
    for (r, 0..) |a, i| out[i] = if (a.ctx == null) a else g.adopt(a) catch |e| {
        for (r[i + 1 ..]) |b| if (b.ctx != null) {
            _ = mlx.mlx_array_free(b);
        };
        return e;
    };
    return out;
}
