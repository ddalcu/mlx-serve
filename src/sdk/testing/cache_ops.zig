//! The test cache conformance runs a plugin through (the kit's `KVCache` behind the kit's own `CacheOps` adapter, as
//! the engine holds a slot) and `expectConforms`, the behaviour every `CacheOps` owes.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const abi = @import("../../abi/plugin.zig");

const Allocator = std.mem.Allocator;
const Array = mlx.mlx_array;

/// One slot's state, held as the engine holds it: the kit's `KVCache` (reserved capacity, grown only by
/// `KVCache.capacityFor`, rings by `updateSliding`) and one recurrent `Entry` per layer, through the kit's own adapter
/// (`kv/cache_ops.zig`). No second model of the cache: an append within capacity writes in place.
pub const TestCache = struct {
    a: Allocator,
    kv: *KVCache,
    entries: []Entry,
    slot: Adapter.Slot = undefined,

    pub fn init(a: Allocator, n_layers: usize) !TestCache {
        const kv = try a.create(KVCache);
        errdefer a.destroy(kv);
        kv.* = try KVCache.initWithConfig(a, @intCast(n_layers), .dense);
        errdefer kv.deinit();
        const entries = try a.alloc(Entry, n_layers);
        @memset(entries, .{});
        return .{ .a = a, .kv = kv, .entries = entries };
    }

    pub fn deinit(self: *TestCache) void {
        for (self.entries) |*e| inline for (.{ &e.conv_state, &e.ssm_state, &e.spec_state_seq, &e.spec_conv_input, &e.spec_state_in, &e.spec_prework.k, &e.spec_prework.v, &e.spec_prework.gb }) |x| {
            if (x.ctx != null) _ = mlx.mlx_array_free(x.*);
        };
        self.a.free(self.entries);
        self.kv.deinit();
        self.a.destroy(self.kv);
    }

    /// Reserves `rows` rows of KV capacity, as the engine reserves a request's rows: an append within them grows
    /// nothing.
    pub fn reserve(self: *TestCache, rows: usize) void {
        self.kv.reserve(rows);
    }

    pub fn handle(self: *TestCache) abi.Handle {
        self.slot = .{ .kv = self.kv, .ssm = self.entries };
        return self.slot.handle();
    }

    /// The bytes layer `layer` holds, each buffer at MLX's allocation size as the price counts it: its K and V buffers
    /// at their capacity (`cap` rows; a ring's at its own) and its recurrent state (conv and ssm, the copy a checkpoint
    /// takes), and the ring rows the layer keeps (0 = none).
    pub fn held(self: *const TestCache, layer: usize) struct { kv: u64, state: u64, ring: u32, cap: u64 } {
        const e = &self.kv.entries[layer];
        var kv: u64 = 0;
        if (e.initialized) inline for (.{ e.keys, e.values, e.keys_scales, e.keys_biases, e.values_scales, e.values_biases }) |x| {
            kv += sdk_cache.bufferBytes(x);
        };
        const st = &self.entries[layer];
        return .{
            .kv = kv,
            .state = sdk_cache.bufferBytes(st.conv_state) + sdk_cache.bufferBytes(st.ssm_state),
            .ring = @intCast(e.keep),
            .cap = if (e.initialized) KVCache.bufferCapacity(e.keys) else 0,
        };
    }

    /// Layer `layer`'s conv state slot (a test that drops or swaps it).
    pub fn conv(self: *TestCache, layer: usize) *Array {
        return &self.entries[layer].conv_state;
    }

    /// Layer `dst` reads layer `src`'s KV from here on (a test that makes two layers share keys): it takes a reference
    /// to each of `src`'s buffers and its rows.
    pub fn shareKv(self: *TestCache, dst: usize, src: usize) !void {
        const from = &self.kv.entries[src];
        const to = &self.kv.entries[dst];
        sdk_cache.freeKVEntry(to);
        to.* = sdk_cache.newEmptyKVEntry();
        inline for (.{ "keys", "values", "keys_scales", "keys_biases", "values_scales", "values_biases" }) |f| {
            if (@field(from, f).ctx != null) try mlx.check(mlx.mlx_array_set(&@field(to, f), @field(from, f)));
        }
        to.offset = from.offset;
        to.base = from.base;
        to.keep = from.keep;
        to.window = from.window;
        to.initialized = from.initialized;
    }
};

const sdk_cache = @import("../kv/cache.zig");
const KVCache = sdk_cache.KVCache;
const kv_ops = @import("../kv/cache_ops.zig");
const Entry = kv_ops.Entry;
const Adapter = kv_ops.For(Entry);

/// The test cache's `CacheOps`: the kit's adapter over `KVCache`, as the engine and a plugin-driven trunk use it.
/// The kit's adapter over the test cache's own slots. They are not the engine's `cache_ops.Slot` (its entries are
/// another type), so the table does not claim `sdk_slots`: an in-tree model that reads an engine slot directly
/// (qwen4_exp) keeps its own caches here instead of reading this slot as one.
pub const ops: abi.CacheOps = blk: {
    var o = Adapter.ops;
    o.sdk_slots = false;
    break :blk o;
};

fn mx(a: abi.Array) Array {
    return .{ .ctx = a.ctx };
}

fn ab(a: Array) abi.Array {
    return .{ .ctx = a.ctx };
}

// ── conformance ──

const testing = std.testing;

/// Layers the conformance caches must have.
pub const LAYERS = 2;

fn iota(s: mlx.mlx_stream, base: f32, sh: []const c_int) !Array {
    var n: c_int = 1;
    for (sh) |d| n *= d;
    var r = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(r);
    try mlx.check(mlx.mlx_arange(&r, base, base + @as(f64, @floatFromInt(n)), 1, .float32, s));
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_reshape(&out, r, sh.ptr, sh.len, s));
    return out;
}

fn expectSame(s: mlx.mlx_stream, got: abi.Array, want: Array) !void {
    try testing.expectEqualSlices(c_int, mlx.getShape(want), mlx.getShape(mx(got)));
    var eq = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(eq);
    try mlx.check(mlx.mlx_array_equal(&eq, mx(got), want, false, s));
    try mlx.check(mlx.mlx_array_eval(eq));
    var b = false;
    try mlx.check(mlx.mlx_array_item_bool(&b, eq));
    try testing.expect(b);
}

fn concat2(s: mlx.mlx_stream, a: Array, b: Array) !Array {
    const v = mlx.mlx_vector_array_new_data(&[_]Array{ a, b }, 2);
    defer _ = mlx.mlx_vector_array_free(v);
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_concatenate_axis(&out, v, 2, s));
    return out;
}

/// The behaviour every `CacheOps` owes, on two fresh dense caches of `LAYERS` layers with recurrent state.
pub fn expectConforms(o: *const abi.CacheOps, h1: abi.Handle, h2: abi.Handle) !void {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const as: abi.Stream = .{ .ctx = s.ctx };
    try testing.expectEqual(@as(u64, 0), o.len(h1, 0));
    try testing.expect(o.state(h1, 0, .conv).ctx == null and o.state(h1, 1, .ssm).ctx == null);

    // Two appends: the view is the whole history, `keep` its tail, and the other layer stays empty.
    const k1 = try iota(s, 0, &.{ 1, 2, 3, 4 });
    defer _ = mlx.mlx_array_free(k1);
    const k2 = try iota(s, 100, &.{ 1, 2, 2, 4 });
    defer _ = mlx.mlx_array_free(k2);
    var out: abi.KvView = .{};
    try testing.expect(o.append(h1, 0, ab(k1), ab(k1), 0, as, &out).isOk());
    try expectSame(s, out.k, k1);
    o.release(&out);
    try testing.expect(o.append(h1, 0, ab(k2), ab(k2), 0, as, &out).isOk());
    const both = try concat2(s, k1, k2);
    defer _ = mlx.mlx_array_free(both);
    try expectSame(s, out.k, both);
    try expectSame(s, out.v, both);
    o.release(&out);
    try testing.expectEqual(@as(u64, 5), o.len(h1, 0));
    try testing.expectEqual(@as(u64, 0), o.len(h1, 1));
    try testing.expect(o.view(h1, 0, as, &out).isOk());
    try expectSame(s, out.k, both);
    o.release(&out);

    // `keep` hands back the newest rows only, on a plain and on a ring append.
    const k3 = try iota(s, 200, &.{ 1, 2, 1, 4 });
    defer _ = mlx.mlx_array_free(k3);
    try testing.expect(o.append_ring(h2, 0, ab(both), ab(both), 3, 2, 4, as, &out).isOk());
    try testing.expectEqualSlices(c_int, &.{ 1, 2, 3, 4 }, mlx.getShape(mx(out.k)));
    o.release(&out);
    try testing.expect(o.append(h1, 0, ab(k3), ab(k3), 2, as, &out).isOk());
    try testing.expectEqualSlices(c_int, &.{ 1, 2, 2, 4 }, mlx.getShape(mx(out.k)));
    o.release(&out);
    try testing.expectEqual(@as(u64, 6), o.len(h1, 0));

    // Stacked rows: slot i gets row i.
    const st = try iota(s, 300, &.{ 2, 2, 1, 4 });
    defer _ = mlx.mlx_array_free(st);
    const hs = [_]abi.Handle{ h1, h2 };
    try testing.expect(o.append_rows(&hs, 2, 1, ab(st), ab(st), 0, as).isOk());
    for (hs, 0..) |h, i| {
        try testing.expectEqual(@as(u64, 1), o.len(h, 1));
        try testing.expect(o.view(h, 1, as, &out).isOk());
        var row = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(row);
        const r: c_int = @intCast(i);
        try mlx.check(mlx.mlx_slice(&row, st, &[_]c_int{ r, 0, 0, 0 }, 4, &[_]c_int{ r + 1, 2, 1, 4 }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, s));
        try expectSame(s, out.k, row);
        o.release(&out);
    }

    // States round-trip per layer and slot, and a write keeps its own reference.
    {
        const c = try iota(s, 7, &.{ 1, 3, 4 });
        try testing.expect(o.set_state(h1, 1, .conv, ab(c)).isOk());
        _ = mlx.mlx_array_free(c);
    }
    const c_again = try iota(s, 7, &.{ 1, 3, 4 });
    defer _ = mlx.mlx_array_free(c_again);
    try expectSame(s, o.state(h1, 1, .conv), c_again);
    try testing.expect(o.state(h2, 1, .conv).ctx == null);
    try testing.expect(o.set_state(h1, 1, .ssm, ab(k1)).isOk());
    try expectSame(s, o.state(h1, 1, .ssm), k1);

    // State rows: null until every cache holds one, then stacked on the batch axis (axis 1 for a state sequence),
    // and a stacked write hands each cache its row.
    try testing.expect(o.state_rows(&hs, 2, 1, .conv, as).ctx == null);
    for ([_]abi.StateSlot{ .conv, .state_seq }) |slot| {
        const ax: usize = if (slot == .state_seq) 1 else 0;
        var sh = [_]c_int{ 3, 1, 4 };
        sh[ax] = 2;
        const stacked = try iota(s, 500, &sh);
        defer _ = mlx.mlx_array_free(stacked);
        try testing.expect(o.set_state_rows(&hs, 2, 0, slot, ab(stacked), as).isOk());
        for (hs, 0..) |h, i| {
            var start = [_]c_int{ 0, 0, 0 };
            var stop = sh;
            start[ax] = @intCast(i);
            stop[ax] = @intCast(i + 1);
            var row = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(row);
            try mlx.check(mlx.mlx_slice(&row, stacked, &start, 3, &stop, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
            try expectSame(s, o.state(h, 0, slot), row);
        }
        const back = o.state_rows(&hs, 2, 0, slot, as);
        defer _ = mlx.mlx_array_free(mx(back));
        try expectSame(s, back, stacked);
    }
}

// ── tests ──

test "bases cache ops: the plain test cache passes its own conformance checks" {
    var c1 = try TestCache.init(testing.allocator, LAYERS);
    defer c1.deinit();
    var c2 = try TestCache.init(testing.allocator, LAYERS);
    defer c2.deinit();
    try expectConforms(&ops, c1.handle(), c2.handle());
}

test "bases cache ops: an append within the reserved capacity writes in place and allocates nothing new" {
    if (mlx.virtualGpu() or mlx.noGpuBackend()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    var cache = try TestCache.init(testing.allocator, 1);
    defer cache.deinit();
    cache.reserve(1024);
    const h = cache.handle();
    const as: abi.Stream = .{ .ctx = s.ctx };
    var out: abi.KvView = .{};
    // 600 rows of one 64-wide f32 head, then 3 more: the first write allocates the whole reserved capacity.
    const k1 = try iota(s, 0, &.{ 1, 1, 600, 64 });
    defer _ = mlx.mlx_array_free(k1);
    try testing.expect(ops.append(h, 0, ab(k1), ab(k1), 0, as, &out).isOk());
    ops.release(&out);
    const e = &cache.kv.entries[0];
    try mlx.check(mlx.mlx_array_eval(e.keys));
    try mlx.check(mlx.mlx_array_eval(e.values));
    const before = cache.held(0);
    try testing.expectEqual(@as(u64, 1024), before.cap);
    // Each buffer at MLX's allocation size: 1,024 rows x 64 x f32 is 16 pages a side.
    try testing.expectEqual(@as(u64, 2 * 1024 * 64 * 4), before.kv);
    const kp = @intFromPtr(mlx.mlx_array_data_uint32(e.keys));
    const vp = @intFromPtr(mlx.mlx_array_data_uint32(e.values));
    const k2 = try iota(s, 9, &.{ 1, 1, 3, 64 });
    defer _ = mlx.mlx_array_free(k2);
    try testing.expect(ops.append(h, 0, ab(k2), ab(k2), 0, as, &out).isOk());
    ops.release(&out);
    try mlx.check(mlx.mlx_array_eval(e.keys));
    try mlx.check(mlx.mlx_array_eval(e.values));
    // The same buffers, the same bytes: the rows went in place, no copy of the history.
    try testing.expectEqual(kp, @intFromPtr(mlx.mlx_array_data_uint32(e.keys)));
    try testing.expectEqual(vp, @intFromPtr(mlx.mlx_array_data_uint32(e.values)));
    try testing.expectEqual(before.kv, cache.held(0).kv);
    try testing.expectEqual(@as(u64, 603), ops.len(h, 0));
}
