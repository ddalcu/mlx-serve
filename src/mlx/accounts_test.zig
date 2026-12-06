//! The account recorder (`accounts.zig`) against the patched MLX allocator on Metal. Off (the default) it records
//! nothing. On (`MLX_SERVE_ACCOUNTS=1` in the test process): the accounts always sum to MLX's active memory less the
//! wide reserve's idle buffers, a buffer stays in the account it was allocated or last moved to, a reused pool
//! buffer's extra length is slack, the CPU stream's dispatched tasks allocate in the caller's account, a free on another
//! thread leaves the right account, buffers MLX did not allocate are skipped by a move, and a wide reserve buffer
//! counts in an account only while a request holds it. Each test skips under the other setting.

const std = @import("std");
const builtin = @import("builtin");
const testing = std.testing;
const io = std.testing.io;
const env = @import("../env.zig");
const mlx = @import("ffi.zig");
const accounts = @import("accounts.zig");

const A = mlx.mlx_array;

// The host's alloc shim (`sdk/weights/streamed/csrc/mlx_alloc_shim.cpp`, macOS): one fresh allocator buffer as an
// evaluated array, and a no-copy alias over another array's pages that MLX's allocator never sees.
extern fn dsv41_alloc_uninit(out: *A, shape: [*]const c_int, ndim: usize, dtype: mlx.mlx_dtype) c_int;
extern fn dsv41_alloc_alias(out: *A, base: A, offset: u64, shape: [*]const c_int, ndim: usize, dtype: mlx.mlx_dtype) c_int;
extern "c" fn mlx_linalg_svd(res: *mlx.mlx_vector_array, a: A, compute_uv: bool, s: mlx.mlx_stream) c_int;

/// The tests drive Metal and the alloc shim, which only the macOS graph compiles in.
const metal = builtin.os.tag == .macos;
const page = std.heap.page_size_min;

/// An evaluated [bytes] u8 array over one fresh allocator buffer, allocated in the calling thread's account.
fn uninit(bytes: usize) !A {
    var a = mlx.mlx_array_new();
    const shape = [_]c_int{@intCast(bytes)};
    if (dsv41_alloc_uninit(&a, &shape, 1, .uint8) != 0) {
        _ = mlx.mlx_array_free(a);
        return error.AllocUninit;
    }
    return a;
}

fn expectBalanced() !void {
    const t = accounts.totals();
    try testing.expectEqual(t.active, t.accounts);
}

/// Waits until the accounts in [lo, hi) hold nothing: a GPU command buffer's completion handler frees its arrays on
/// Metal's thread, shortly after the wait returns.
fn expectEmptied(lo: u32, hi: u32) !void {
    var held: u64 = 0;
    for (0..2000) |_| {
        held = 0;
        for (@as(usize, lo)..hi) |id| held += accounts.stat(@intCast(id)).held();
        if (held == 0) return;
        std.Io.sleep(io, .fromMilliseconds(1), .awake) catch {};
    }
    std.debug.print("accounts [{d}, {d}) still hold {d} bytes\n", .{ lo, hi, held });
    return error.AccountsNotEmptied;
}

/// Raises MLX's pool limit so freed buffers stay pooled and later allocations reuse them; `restore` puts it back.
const PoolLimit = struct {
    prev: usize = 0,
    fn raise() !PoolLimit {
        var p: PoolLimit = .{};
        try mlx.check(mlx.mlx_set_cache_limit(&p.prev, 4 << 30));
        return p;
    }
    fn restore(p: PoolLimit) void {
        var tmp: usize = 0;
        _ = mlx.mlx_set_cache_limit(&tmp, p.prev);
    }
};

test "mlx accounts: random allocations, ops, frees, moves and closes keep every byte in its account" {
    if (comptime !metal) return error.SkipZigTest;
    if (!accounts.on()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const pool = try PoolLimit.raise();
    defer pool.restore();
    const gpu = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(gpu);
    const cpu = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(cpu);

    const lo: u32 = 100;
    const hi: u32 = 132;
    for (lo..hi) |id| _ = accounts.raw.close(@intCast(id), accounts.unscoped);
    const misses0 = accounts.misses();

    const Live = struct { a: A, owner: u32 };
    var live: std.ArrayList(Live) = .empty;
    defer {
        for (live.items) |l| _ = mlx.mlx_array_free(l.a);
        live.deinit(testing.allocator);
    }
    // Sizes on both sides of one page and of the 256-byte heap cut, close enough together that the pool hands back
    // longer buffers.
    const sizes = [_]usize{ 100, 255, 300, 1000, 4000, page, page + 1, 2 * page + 1, 3 * page, 3 * page + 100, 5 * page, 64 * page + 7 };
    var prng = std.Random.DefaultPrng.init(0x5eed_acc7);
    const r = prng.random();
    var counts: [5]usize = @splat(0);

    for (0..3000) |_| {
        const action = r.uintLessThan(u32, 100);
        const s = lo + r.uintLessThan(u32, hi - lo);
        if (action < 35 or live.items.len < 4) {
            if (live.items.len >= 64) continue;
            const prev = accounts.raw.enter(s);
            const a = uninit(sizes[r.uintLessThan(usize, sizes.len)]);
            accounts.raw.leave(prev);
            try live.append(testing.allocator, .{ .a = try a, .owner = s });
            counts[0] += 1;
        } else if (action < 55) {
            if (live.items.len >= 64) continue;
            const x = live.items[r.uintLessThan(usize, live.items.len)].a;
            var y = mlx.mlx_array_new();
            const prev = accounts.raw.enter(s);
            const rc = mlx.mlx_add(&y, x, x, if (r.boolean()) gpu else cpu);
            const ev = if (rc == 0) mlx.mlx_array_eval(y) else rc;
            accounts.raw.leave(prev);
            if (rc != 0 or ev != 0) {
                _ = mlx.mlx_array_free(y);
                return error.MlxError;
            }
            try live.append(testing.allocator, .{ .a = y, .owner = s });
            counts[1] += 1;
        } else if (action < 80) {
            const l = live.swapRemove(r.uintLessThan(usize, live.items.len));
            _ = mlx.mlx_array_free(l.a);
            counts[2] += 1;
        } else if (action < 95) {
            var picked: [4]A = undefined;
            var idx: [4]usize = undefined;
            const k = 1 + r.uintLessThan(usize, 4);
            for (0..k) |j| {
                idx[j] = r.uintLessThan(usize, live.items.len);
                picked[j] = live.items[idx[j]].a;
            }
            _ = try accounts.raw.moveArrays(picked[0..k], s);
            for (idx[0..k]) |i| live.items[i].owner = s;
            counts[3] += 1;
        } else {
            const heir = if (s + 1 < hi) s + 1 else lo;
            _ = accounts.raw.close(s, heir);
            for (live.items) |*l| {
                if (l.owner == s) l.owner = heir;
            }
            const st = accounts.stat(s);
            try testing.expectEqual(@as(u64, 0), st.held() + st.buffers + st.peak);
            counts[4] += 1;
        }
        try expectBalanced();
        for (live.items) |l| try testing.expectEqual(@as(?u32, l.owner), accounts.owner(l.a));
        // Every live array's buffer is counted in its account (more may be there: buffers still pending a free).
        var want: [hi - lo]u64 = @splat(0);
        for (live.items) |l| want[l.owner - lo] += 1;
        for (lo..hi) |id| try testing.expect(accounts.stat(@intCast(id)).buffers >= want[id - lo]);
    }
    for (live.items) |l| _ = mlx.mlx_array_free(l.a);
    live.clearRetainingCapacity();
    try mlx.check(mlx.mlx_synchronize(gpu));
    try mlx.check(mlx.mlx_synchronize(cpu));
    try expectEmptied(lo, hi);
    try expectBalanced();
    try testing.expectEqual(misses0, accounts.misses());
    std.debug.print("mlx accounts: random sequence: {d} allocations, {d} ops, {d} frees, {d} moves, {d} closes\n", .{ counts[0], counts[1], counts[2], counts[3], counts[4] });
}

test "mlx accounts: a reused larger pool buffer puts its extra length in slack" {
    if (comptime !metal) return error.SkipZigTest;
    if (!accounts.on()) return error.SkipZigTest;
    const pool = try PoolLimit.raise();
    defer pool.restore();
    try testing.expectEqual(@as(u64, 2 * page), accounts.sizedBytes(page + 1));
    const id: u32 = 140;
    _ = accounts.raw.close(id, accounts.unscoped);
    try mlx.check(mlx.mlx_clear_cache());

    // Fresh buffers: sized is the request under the backend's rule, no slack. Below the heap cut, between it and a
    // page, and above a page.
    for ([_]usize{ 100, 1000, 3 * page + 100 }) |bytes| {
        const prev = accounts.raw.enter(id);
        const a = try uninit(bytes);
        accounts.raw.leave(prev);
        const st = accounts.stat(id);
        std.debug.print("mlx accounts: fresh {d} B: sized {d} slack {d}\n", .{ bytes, st.sized, st.slack });
        try testing.expectEqual(accounts.sizedBytes(bytes), st.sized);
        try testing.expectEqual(@as(u64, 0), st.slack);
        try testing.expectEqual(@as(u64, 1), st.buffers);
        _ = mlx.mlx_array_free(a);
        try testing.expectEqual(@as(u64, 0), accounts.stat(id).held());
    }
    // The 4-page buffer is pooled now. A 2-page-and-a-byte request (3 pages) takes it back: one page of slack.
    const prev = accounts.raw.enter(id);
    const b = try uninit(2 * page + 1);
    accounts.raw.leave(prev);
    defer _ = mlx.mlx_array_free(b);
    const st = accounts.stat(id);
    std.debug.print("mlx accounts: reused for {d} B: sized {d} slack {d}\n", .{ 2 * page + 1, st.sized, st.slack });
    try testing.expectEqual(accounts.sizedBytes(2 * page + 1), st.sized);
    try testing.expectEqual(@as(u64, page), st.slack);
    try testing.expectEqual(@as(u64, 4 * page), st.peak);
    try expectBalanced();
}

test "mlx accounts: an svd on the cpu stream allocates its workspace in the caller's account" {
    if (comptime !metal) return error.SkipZigTest;
    if (!accounts.on()) return error.SkipZigTest;
    const cpu = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(cpu);
    const n = 128;
    var key = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(key);
    try mlx.check(mlx.mlx_random_key(&key, 7));
    var a = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(a);
    try mlx.check(mlx.mlx_random_normal(&a, &[_]c_int{ n, n }, 2, .float32, 0, 1, key, cpu));
    try mlx.check(mlx.mlx_array_eval(a));

    const id: u32 = 141;
    _ = accounts.raw.close(id, accounts.unscoped);
    // An empty pool: every buffer below is fresh, so the slot holds no slack and its peak is exact.
    try mlx.check(mlx.mlx_clear_cache());
    var res = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(res);
    const prev = accounts.raw.enter(id);
    const rc = mlx_linalg_svd(&res, a, true, cpu);
    const ev = if (rc == 0) mlx.mlx_eval(res) else rc;
    accounts.raw.leave(prev);
    try mlx.check(rc);
    try mlx.check(ev);
    try mlx.check(mlx.mlx_synchronize(cpu));

    try testing.expectEqual(@as(usize, 3), mlx.mlx_vector_array_size(res));
    for (0..3) |i| {
        var o = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(o);
        try mlx.check(mlx.mlx_vector_array_get(&o, res, i));
        try testing.expectEqual(@as(?u32, id), accounts.owner(o));
    }
    // On the caller: u, s, vt and the input's copy. In the dispatched task, on the stream's thread: LAPACK's int
    // workspace (8 K ints) and its float workspace. Both counted here only if the task ran in the caller's account.
    const square = accounts.sizedBytes(n * n * 4);
    const caller = 3 * square + accounts.sizedBytes(n * 4);
    const st = accounts.stat(id);
    std.debug.print("mlx accounts: svd {d}x{d}: peak {d}, caller-side {d}, held {d}\n", .{ n, n, st.peak, caller, st.held() });
    try testing.expect(st.peak >= caller + accounts.sizedBytes(8 * n * 4));
    try expectBalanced();
}

test "mlx accounts: a free on another thread subtracts from the buffer's account" {
    if (comptime !metal) return error.SkipZigTest;
    if (!accounts.on()) return error.SkipZigTest;
    const id: u32 = 142;
    const other: u32 = 143;
    _ = accounts.raw.close(id, accounts.unscoped);
    _ = accounts.raw.close(other, accounts.unscoped);
    const prev = accounts.raw.enter(id);
    const a = try uninit(5 * page);
    accounts.raw.leave(prev);
    try testing.expectEqual(@as(u64, 1), accounts.stat(id).buffers);
    try testing.expect(accounts.stat(id).held() >= 5 * page);

    const T = struct {
        fn run(x: A, in: u32, seen: *u32) void {
            const p = accounts.raw.enter(in);
            defer accounts.raw.leave(p);
            seen.* = accounts.current();
            _ = mlx.mlx_array_free(x);
        }
    };
    var seen: u32 = 0;
    const t = try std.Thread.spawn(.{}, T.run, .{ a, other, &seen });
    t.join();
    try testing.expectEqual(other, seen);
    try testing.expectEqual(prev, accounts.current());
    const st = accounts.stat(id);
    try testing.expectEqual(@as(u64, 0), st.held() + st.buffers);
    try testing.expectEqual(@as(u64, 0), accounts.stat(other).held());
    try expectBalanced();
}

test "mlx accounts: a move skips a no-copy alias that MLX's allocator did not make" {
    if (comptime !metal) return error.SkipZigTest;
    if (!accounts.on()) return error.SkipZigTest;
    const id: u32 = 144;
    const to: u32 = 145;
    _ = accounts.raw.close(id, accounts.unscoped);
    _ = accounts.raw.close(to, accounts.unscoped);
    const prev = accounts.raw.enter(id);
    const base = try uninit(4 * page);
    accounts.raw.leave(prev);
    defer _ = mlx.mlx_array_free(base);
    var alias = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(alias);
    try testing.expectEqual(@as(c_int, 0), dsv41_alloc_alias(&alias, base, 0, &[_]c_int{4 * page}, 1, .uint8));

    try testing.expectEqual(@as(?u32, null), accounts.owner(alias));
    try testing.expectEqual(@as(u64, 0), try accounts.raw.moveArrays(&.{alias}, to));
    try testing.expectEqual(@as(u64, 0), accounts.stat(to).buffers);
    const held = accounts.stat(id).held();
    try testing.expectEqual(held, try accounts.raw.moveArrays(&.{ alias, base, base }, to));
    try testing.expectEqual(@as(?u32, to), accounts.owner(base));
    try testing.expectEqual(@as(u64, 0), accounts.stat(id).held());
    try testing.expectEqual(@as(u64, 1), accounts.stat(to).buffers);
    // An unevaluated array has no buffer: skipped too.
    const gpu = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(gpu);
    var lazy = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(lazy);
    try mlx.check(mlx.mlx_add(&lazy, base, base, gpu));
    try testing.expectEqual(@as(?u32, null), accounts.owner(lazy));
    try testing.expectEqual(@as(u64, 0), try accounts.raw.moveArrays(&.{lazy}, id));
    try expectBalanced();
}

test "mlx accounts: a wide reserve buffer counts in its user's account while in use and in no account while idle" {
    if (comptime !metal) return error.SkipZigTest;
    if (!accounts.on()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const w = mlx.WideReserve.lookup() orelse return error.NoWideReserve;
    const MiB: usize = 1 << 20;
    const sizes = [_]usize{16 * MiB};
    const id: u32 = 152;
    _ = accounts.raw.close(id, accounts.unscoped);
    const misses0 = accounts.misses();
    try mlx.check(mlx.mlx_clear_cache()); // a cached buffer of the size would serve the request before the reserve
    defer _ = w.arm(0, null, 0);
    if (w.arm(16 * MiB, &sizes, sizes.len) != 0) return error.WideReserveArmFailed;

    // Armed and idle: active to MLX, in no account.
    try testing.expectEqual(16 * MiB, w.stats().idle);
    try expectBalanced();
    {
        const prev = accounts.raw.enter(id);
        const a = uninit(16 * MiB);
        accounts.raw.leave(prev);
        const x = try a;
        defer _ = mlx.mlx_array_free(x);
        // In use: the account that took it holds it.
        try testing.expectEqual(@as(usize, 1), w.stats().hits);
        try testing.expectEqual(@as(usize, 0), w.stats().idle);
        try testing.expectEqual(@as(?u32, id), accounts.owner(x));
        try testing.expectEqual(@as(u64, 16 * MiB), accounts.stat(id).held());
        try expectBalanced();
    }
    // Back in the reserve: idle, so out of the account that used it.
    try testing.expectEqual(16 * MiB, w.stats().idle);
    try testing.expectEqual(@as(u64, 0), accounts.stat(id).held());
    try testing.expectEqual(@as(u64, 0), accounts.stat(id).buffers);
    try expectBalanced();
    // Taken again by another account: only that one holds it.
    const other: u32 = 153;
    _ = accounts.raw.close(other, accounts.unscoped);
    {
        const prev = accounts.raw.enter(other);
        const a = uninit(16 * MiB);
        accounts.raw.leave(prev);
        const x = try a;
        defer _ = mlx.mlx_array_free(x);
        try testing.expectEqual(@as(usize, 2), w.stats().hits);
        try testing.expectEqual(@as(u64, 16 * MiB), accounts.stat(other).held());
        try testing.expectEqual(@as(u64, 0), accounts.stat(id).held());
        try expectBalanced();
    }
    // Disarmed: the idle buffer leaves active memory; no free was a miss.
    try testing.expectEqual(@as(c_int, 0), w.arm(0, null, 0));
    try testing.expectEqual(@as(u64, 0), accounts.stat(other).held());
    try expectBalanced();
    try testing.expectEqual(misses0, accounts.misses());
}

test "mlx accounts: with the accounts lever on, an allocation counts in the account its thread entered" {
    if (comptime !metal) return error.SkipZigTest;
    if (!env.on(.MLX_SERVE_ACCOUNTS)) return error.SkipZigTest;
    try testing.expect(accounts.on());
    const id: u32 = 150;
    _ = accounts.raw.close(id, accounts.unscoped);
    const prev = accounts.raw.enter(id);
    try testing.expectEqual(id, accounts.current());
    const a = uninit(5 * page);
    accounts.raw.leave(prev);
    const x = try a;
    const st = accounts.stat(id);
    std.debug.print("mlx accounts: lever on: {d} B in account {d}: sized {d}, slack {d}, buffers {d}\n", .{ 5 * page, id, st.sized, st.slack, st.buffers });
    try testing.expectEqual(@as(?u32, id), accounts.owner(x));
    try testing.expectEqual(accounts.sizedBytes(5 * page), st.sized);
    try testing.expectEqual(@as(u64, 1), st.buffers);
    try expectBalanced();
    _ = mlx.mlx_array_free(x);
    try testing.expectEqual(@as(u64, 0), accounts.stat(id).held());
    try testing.expectEqual(@as(u64, 0), accounts.misses());
}

test "mlx accounts: with the accounts lever off, the allocator records nothing" {
    if (comptime !metal) return error.SkipZigTest;
    if (env.on(.MLX_SERVE_ACCOUNTS)) return error.SkipZigTest;
    try testing.expect(!accounts.on());
    try testing.expectEqual(@as(c_int, 0), accounts.shim.mlx_account_enabled());
    const id: u32 = 151;
    const prev = accounts.raw.enter(id);
    try testing.expectEqual(accounts.unscoped, accounts.current());
    const a = uninit(5 * page);
    accounts.raw.leave(prev);
    const x = try a;
    defer _ = mlx.mlx_array_free(x);
    const t = accounts.totals();
    std.debug.print("mlx accounts: lever off: {d} B allocated, MLX active {d}, accounts hold {d}\n", .{ 5 * page, t.active, t.accounts });
    try testing.expectEqual(@as(?u32, null), accounts.owner(x));
    try testing.expect(t.active >= 5 * page);
    try testing.expectEqual(@as(u64, 0), t.accounts);
    try testing.expectEqual(@as(u64, 0), accounts.stat(id).buffers + accounts.stat(accounts.unscoped).buffers);
}
