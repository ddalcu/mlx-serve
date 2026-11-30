//! MLX allocator cache limit

const std = @import("std");
const env = @import("../env.zig");
const mlx = @import("ffi.zig");
const log = @import("../sdk/util/log.zig");
const metrics = @import("../sdk/util/system.zig");
const testing = std.testing;

/// PURE (unit-testable): the cap to put on MLX's reclaimable buffer pool for a
/// machine with `total_ram` bytes of physical memory. 0 when the RAM query
/// failed — never clamp on bad data.
///
/// MLX's own default is `min(1.5 x working_set, 0.95 x RAM)` with a GC limit at
/// `0.95 x working_set` (`backend/metal/allocator.cpp`) — ~121 GB / ~91 GB on a
/// 128 GB Mac, i.e. it does not trim until the machine is already dead. Freed
/// buffers are parked in that pool instead of going back to the OS, so anything
/// that frees never-repeating sizes in a loop (KV growth, decode transients)
/// grows the process footprint without moving `active_bytes` at all. Issue #110:
/// 81.4 GB in Activity Monitor against 19.6 GB in the panel.
///
/// RAM/16 is big enough for the step-to-step buffer reuse the pool exists for
/// (8 GB on a 128 GB Mac) and small enough that it can never be the footprint.
/// The 2 GB floor keeps 8/16 GB machines from thrashing the allocator.
pub fn mlxCacheLimitBytes(total_ram: u64) u64 {
    if (total_ram == 0) return 0;
    const GB: u64 = 1 << 30;
    return @max(2 * GB, @min(8 * GB, total_ram / 16));
}

/// PURE: resolve the cap from `MLX_SERVE_CACHE_LIMIT` (bytes) over the
/// RAM-proportional default. `0` means "leave MLX's default alone" — the
/// same-boot A/B off-switch. Anything unparseable falls through to the default
/// rather than silently disabling the cap.
pub fn mlxCacheLimitFromEnv(raw: ?[]const u8, total_ram: u64) u64 {
    return mlxCacheLimitOn(raw, total_ram, @import("build_options").ios);
}

/// The iOS value of the one pool limit: under iOS jetsam ceilings pool growth DURING a diffusion denoise loop is what
/// kills the app, and 384 MB keeps step-to-step buffer reuse while returning everything else to the OS as it frees.
pub const ios_pool_limit_bytes: u64 = 384 << 20;

/// PURE: the one pool limit on a platform (`ios`), the env override first.
pub fn mlxCacheLimitOn(raw: ?[]const u8, total_ram: u64, ios: bool) u64 {
    if (raw) |v| {
        const trimmed = std.mem.trim(u8, v, " \t\r\n");
        if (std.fmt.parseInt(u64, trimmed, 10) catch null) |n| return n;
    }
    if (ios) return ios_pool_limit_bytes;
    return mlxCacheLimitBytes(total_ram);
}

// ── the one pool limit ──
//
// The engine is the only code that sets MLX's buffer-pool limit (`mlx_set_cache_limit`), here; it records the limit it
// set, which the reserve's pool room reads (`memory_ceiling.poolRoomNow`). A plugin asks through the host's `pool`
// hook: a raise inside its job's or slot's claim, or a keep that parks named buffers in the pool past the limit.

/// The limit MLX's pool holds now as this file last set it; 0 = none set (MLX's own default).
var pool_limit: std.atomic.Value(u64) = .init(0);

/// The pool limit the engine set, 0 when it set none.
pub fn poolLimit() u64 {
    return pool_limit.load(.acquire);
}

/// The one setter: MLX's pool limit becomes `bytes`; returns the limit before (MLX's own when none was set).
pub fn setPoolLimit(bytes: u64) u64 {
    var prev: usize = 0;
    _ = mlx.mlx_set_cache_limit(&prev, @intCast(@min(bytes, std.math.maxInt(usize))));
    pool_limit.store(bytes, .release);
    return prev;
}

/// A raise of the pool limit to at least `bytes` for one job or slot (inside its claim); `restore` puts the limit
/// before it back. A raise never lowers a higher limit.
pub const PoolRaise = struct {
    prev: u64,
    raised: bool,

    pub fn restore(r: PoolRaise) void {
        if (r.raised) _ = setPoolLimit(r.prev);
    }
};

pub fn raisePool(bytes: u64) PoolRaise {
    const now = poolLimit();
    if (now != 0 and now >= bytes) return .{ .prev = now, .raised = false };
    const prev = setPoolLimit(bytes);
    return .{ .prev = if (now != 0) now else prev, .raised = true };
}

/// A keep: frees `xs` into MLX's pool even past its limit (the limit is lifted while they are freed, then put back), so
/// the next forward of the same sizes reuses their buffers. Their bytes are the caller's prompt class: its claim, which
/// its work account no longer holds once they are freed, keeps them reserved.
pub fn keepInPool(xs: []const mlx.mlx_array) void {
    if (xs.len == 0) return;
    const limit = poolLimit();
    var prev: usize = 0;
    const lifted = mlx.mlx_set_cache_limit(&prev, std.math.maxInt(usize)) == 0;
    // The last array freed is the newest in the pool, the last a trim would take.
    var i = xs.len;
    while (i > 0) {
        i -= 1;
        if (xs[i].ctx != null) _ = mlx.mlx_array_free(xs[i]);
    }
    if (lifted) {
        var tmp: usize = 0;
        _ = mlx.mlx_set_cache_limit(&tmp, if (limit != 0) @intCast(@min(limit, std.math.maxInt(usize))) else prev);
    }
}

/// Impure wrapper: apply the cap to the live MLX allocator. Called ONCE from
/// `main()`, above every subcommand branch — not per serve path, because a
/// hand-rolled per-path config is exactly how `runHeadlessServe` (the mode the
/// app always launches) came to silently eat the `--pld*` flags.
///
/// Never RAISES a tighter existing cap: `scheduler.runGenRequests` drops the pool
/// to 1 GB on small-RAM machines during media gen, and iOS boots at 384 MB.
pub fn applyMlxCacheLimit() void {
    const cap = mlxCacheLimitFromEnv(env.span(.MLX_SERVE_CACHE_LIMIT), metrics.getTotalMemBytes());
    if (cap == 0) return;
    const prev = setPoolLimit(cap);
    if (prev < cap) {
        _ = setPoolLimit(prev);
        return;
    }
    log.info("[mem] MLX buffer-pool cap {d} MB (was {d} MB)\n", .{ cap >> 20, prev >> 20 });
}

/// v0.33 routes a large affine qmm to an int8 MMA path; pin to fp until the contract proves it.
/// Every production entry point (main, iOS) calls this so a new one cannot miss the pin.
/// The test process sets the variable unconditionally (it must win over an operator value).
pub fn applyMlxInt8Pin() void {
    if (env.get(.MLX_ENABLE_INT8_QMM) == null) env.set(.MLX_ENABLE_INT8_QMM, "0");
}

// ── tests ──

test "mlxCacheLimitBytes: RAM-proportional cap, 2 GB floor, 8 GB ceiling" {
    const GB: u64 = 1 << 30;
    // MLX's own default is min(1.5 x working_set, 0.95 x RAM) — ~121 GB on a
    // 128 GB Mac (`backend/metal/allocator.cpp`), i.e. it will not trim until
    // the machine is already dead. RAM/16 keeps the pool big enough for
    // step-to-step buffer reuse without letting it become the footprint.
    try testing.expectEqual(8 * GB, mlxCacheLimitBytes(128 * GB));
    try testing.expectEqual(4 * GB, mlxCacheLimitBytes(64 * GB));
    try testing.expectEqual(2 * GB, mlxCacheLimitBytes(32 * GB)); // 2 GB exactly
    try testing.expectEqual(2 * GB, mlxCacheLimitBytes(16 * GB)); // floor
    try testing.expectEqual(2 * GB, mlxCacheLimitBytes(8 * GB)); // floor
    // Ceiling holds above 128 GB (Mac Studio / M3 Ultra 512 GB).
    try testing.expectEqual(8 * GB, mlxCacheLimitBytes(512 * GB));
    // A failed `hw.memsize` read is 0 — never clamp on bad data.
    try testing.expectEqual(@as(u64, 0), mlxCacheLimitBytes(0));
}

test "mlxCacheLimitFromEnv: explicit bytes win, 0 disables, garbage falls through" {
    const GB: u64 = 1 << 30;
    // The A/B off-switch: MLX_SERVE_CACHE_LIMIT=0 leaves MLX's default in
    // place so the pre-#110 behavior stays reachable in a same-boot A/B.
    try testing.expectEqual(@as(u64, 0), mlxCacheLimitFromEnv("0", 128 * GB));
    try testing.expectEqual(@as(u64, 3 * GB), mlxCacheLimitFromEnv("3221225472", 128 * GB));
    // Unset or unparseable → the RAM-proportional default.
    try testing.expectEqual(8 * GB, mlxCacheLimitFromEnv(null, 128 * GB));
    try testing.expectEqual(8 * GB, mlxCacheLimitFromEnv("lots", 128 * GB));
    try testing.expectEqual(8 * GB, mlxCacheLimitFromEnv("", 128 * GB));
}

test "the test process runs under the server's MLX buffer-pool cap" {
    const cap = mlxCacheLimitFromEnv(env.span(.MLX_SERVE_CACHE_LIMIT), metrics.getTotalMemBytes());
    if (cap == 0) return error.SkipZigTest;
    var now: usize = 0;
    _ = mlx.mlx_set_cache_limit(&now, cap);
    defer _ = mlx.mlx_set_cache_limit(&now, now);
    try testing.expect(now <= cap);
}
