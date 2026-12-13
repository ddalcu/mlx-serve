//! MLX's buffer-pool cap, moved for one scope and put back.

const std = @import("std");
const mlx = @import("ffi.zig");
const rule = @import("../sdk/media/pool.zig");
const Shared = @import("../sdk/util/shared.zig").Shared;

/// Process-wide pool cap coordinator shared across `-Dunits` objects (e.g. `engine_unit`
/// and `unit_acemusic`) so scoped media-job lowers and persistent SSM group raises never
/// clobber each other or capture a temporary lowered cap as the permanent baseline.
const PoolCapState = struct {
    lower_depth: u32 = 0,
    base_cap: usize = 0,
    base_valid: bool = false,
    persistent_raise: usize = 0,
    /// Published lock-free for connection-thread admission bills (`memory_ceiling.ceilingFor`).
    reserve_bytes: std.atomic.Value(u64) = .init(0),

    fn syncReserve(self: *PoolCapState) void {
        const bytes: u64 = if (self.lower_depth > 0 or !self.base_valid) 0 else self.persistent_raise;
        self.reserve_bytes.store(bytes, .release);
    }
};

pub const poolCap_shared = Shared(PoolCapState, "mlx_pool_cap", .{}, @This());

inline fn capState() *PoolCapState {
    return poolCap_shared.get();
}

/// True while a scoped media job currently holds a lowered cache cap.
pub fn isLowered() bool {
    return capState().lower_depth > 0;
}

/// Warm SSM pool target currently reserved against admission ceilings (0 when no persistent
/// raise is active or a scoped media job lowered the cap). Thread-safe for connection threads.
pub fn warmPoolReserveBytes() u64 {
    return capState().reserve_bytes.load(.acquire);
}

/// Apply or clear a persistent buffer-pool raise (e.g. for live SSM groups). While a
/// scoped `Cap.lower` is active, records the target without raising MLX's cap; the
/// media job's final `restore()` applies `@max(base_cap, persistent_raise)`.
pub fn setPersistentRaise(target: usize) bool {
    const st = capState();
    defer st.syncReserve();
    const effective = if (st.base_valid and target <= st.base_cap) 0 else target;
    if (effective == 0) {
        st.persistent_raise = 0;
        if (st.lower_depth > 0 or !st.base_valid) return false;
        var t: usize = 0;
        _ = mlx.mlx_set_cache_limit(&t, st.base_cap);
        _ = mlx.mlx_clear_cache();
        st.base_valid = false;
        st.base_cap = 0;
        return false;
    }
    if (st.lower_depth > 0) {
        st.persistent_raise = effective;
        return true;
    }
    if (!st.base_valid) {
        var prev: usize = 0;
        if (mlx.mlx_set_cache_limit(&prev, effective) != 0) return false;
        if (prev >= effective) {
            var t: usize = 0;
            _ = mlx.mlx_set_cache_limit(&t, prev);
            return false;
        }
        st.base_cap = prev;
        st.base_valid = true;
        st.persistent_raise = effective;
        return true;
    }
    st.persistent_raise = effective;
    var t: usize = 0;
    _ = mlx.mlx_set_cache_limit(&t, @max(st.base_cap, effective));
    return true;
}

/// The cap a media job runs under: lowered on a small-RAM Mac (`rule.SMALL_RAM_CAP`), else left alone.
pub fn forMediaJob(total_ram: u64) Cap {
    return if (rule.smallRam(total_ram)) Cap.lower(rule.SMALL_RAM_CAP) else .{};
}

pub const Cap = struct {
    prev: usize = 0,
    moved: bool = false,
    raised: bool = false,

    /// Lowers the cap to `bytes`; a tighter one stays, and the scope still pins `lower_depth`
    /// so concurrent persistent raises cannot lift the cap above `bytes` until `restore()`.
    pub fn lower(bytes: usize) Cap {
        var prev: usize = 0;
        if (mlx.mlx_set_cache_limit(&prev, bytes) != 0) return .{};
        if (prev <= bytes) {
            var t: usize = 0;
            _ = mlx.mlx_set_cache_limit(&t, prev);
        }
        const st = capState();
        if (st.lower_depth == 0 and !st.base_valid) {
            st.base_cap = prev;
            st.base_valid = true;
        }
        st.lower_depth += 1;
        st.syncReserve();
        return .{ .prev = prev, .moved = true, .raised = false };
    }

    /// Raises the cap to `bytes`; a looser one stays.
    pub fn raise(bytes: usize) Cap {
        return set(bytes, true);
    }

    fn set(bytes: usize, up: bool) Cap {
        var prev: usize = 0;
        if (mlx.mlx_set_cache_limit(&prev, bytes) != 0) return .{};
        if (if (up) prev >= bytes else prev <= bytes) {
            var t: usize = 0;
            _ = mlx.mlx_set_cache_limit(&t, prev);
            return .{};
        }
        return .{ .prev = prev, .moved = true, .raised = up };
    }

    /// Puts the cap back; a raised pool's buffers go back to the OS.
    pub fn restore(self: Cap) void {
        if (!self.moved) return;
        var t: usize = 0;
        if (!self.raised) {
            const st = capState();
            defer st.syncReserve();
            if (st.lower_depth > 0) st.lower_depth -= 1;
            if (st.lower_depth == 0) {
                const target = if (st.base_valid) @max(st.base_cap, st.persistent_raise) else self.prev;
                _ = mlx.mlx_set_cache_limit(&t, target);
                if (st.persistent_raise == 0) {
                    st.base_valid = false;
                    st.base_cap = 0;
                }
                return;
            }
        }
        _ = mlx.mlx_set_cache_limit(&t, self.prev);
        if (self.raised) _ = mlx.mlx_clear_cache();
    }
};

// ── tests ──

const testing = std.testing;
const GB: u64 = 1 << 30;

fn capNow() usize {
    var c: usize = 0;
    _ = mlx.mlx_set_cache_limit(&c, 0);
    var t: usize = 0;
    _ = mlx.mlx_set_cache_limit(&t, c);
    return c;
}

fn capSet(v: usize) void {
    var t: usize = 0;
    _ = mlx.mlx_set_cache_limit(&t, v);
}

test "pool cap: lower and raise move the cap one way only, restore puts it back" {
    const orig = capNow();
    defer capSet(orig);
    capSet(8 << 30);
    const up = Cap.raise(32 << 30);
    try testing.expectEqual(@as(usize, 32 << 30), capNow());
    up.restore();
    try testing.expectEqual(@as(usize, 8 << 30), capNow());
    const kept = Cap.raise(4 << 30);
    try testing.expectEqual(@as(usize, 8 << 30), capNow());
    kept.restore();
    const down = Cap.lower(1 << 30);
    try testing.expectEqual(@as(usize, 1 << 30), capNow());
    down.restore();
    try testing.expectEqual(@as(usize, 8 << 30), capNow());
    const tighter = Cap.lower(16 << 30);
    try testing.expectEqual(@as(usize, 8 << 30), capNow());
    tighter.restore();
    try testing.expectEqual(@as(usize, 8 << 30), capNow());
}

test "pool cap: a lift inside a small-RAM media job leaves the job's cap" {
    const orig = capNow();
    defer capSet(orig);
    capSet(2 << 30);
    const job = forMediaJob(16 * GB);
    try testing.expectEqual(@as(usize, rule.SMALL_RAM_CAP), capNow());
    const lift = Cap.raise(rule.liftBytes(30 * GB, 16 * GB, 30 * GB));
    try testing.expectEqual(@as(usize, rule.SMALL_RAM_CAP), capNow());
    lift.restore();
    job.restore();
    try testing.expectEqual(@as(usize, 2 << 30), capNow());
    const roomy = forMediaJob(64 * GB);
    try testing.expectEqual(@as(usize, 2 << 30), capNow());
    roomy.restore();
}

test "pool cap: restoring a raised cap returns its buffers to the OS" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const orig = capNow();
    defer capSet(orig);
    capSet(0);
    _ = mlx.mlx_clear_cache();
    const up = Cap.raise(1 << 30);
    const s = mlx.gpuStream();
    var x = mlx.mlx_array_new();
    _ = mlx.mlx_arange(&x, 0, 16 << 20, 1, mlx.mlx_dtype.float32, s);
    _ = mlx.mlx_array_eval(x);
    _ = mlx.mlx_array_free(x);
    _ = mlx.mlx_synchronize(s);
    var cached: usize = 0;
    _ = mlx.mlx_get_cache_memory(&cached);
    try testing.expect(cached >= 64 << 20);
    up.restore();
    _ = mlx.mlx_get_cache_memory(&cached);
    try testing.expectEqual(@as(usize, 0), cached);
    try testing.expectEqual(@as(usize, 0), capNow());
}

test "pool cap: persistent SSM raise respects an active media-job lower and restores cleanly" {
    const orig = capNow();
    const orig_state = capState().*;
    defer {
        capState().* = orig_state;
        capSet(orig);
    }
    capState().* = .{};
    capSet(8 << 30);

    // Media job lowers to 2 GiB; chat starts a 16 GiB SSM group at a media boundary.
    const media = Cap.lower(2 << 30);
    try testing.expect(isLowered());
    try testing.expectEqual(@as(usize, 2 << 30), capNow());
    try testing.expect(setPersistentRaise(16 << 30));
    try testing.expectEqual(@as(u64, 0), warmPoolReserveBytes());
    // Media cap stays enforced until the media job ends.
    try testing.expectEqual(@as(usize, 2 << 30), capNow());
    media.restore();
    try testing.expect(!isLowered());
    // After media ends, the deferred SSM raise activates and is billed to admission.
    try testing.expectEqual(@as(usize, 16 << 30), capNow());
    try testing.expectEqual(@as(u64, 16 << 30), warmPoolReserveBytes());
    // After SSM model unload, the original 8 GiB process cap (not 2 GiB) is restored.
    _ = setPersistentRaise(0);
    try testing.expectEqual(@as(usize, 8 << 30), capNow());
    try testing.expectEqual(@as(u64, 0), warmPoolReserveBytes());

    // Reverse: SSM active before media job, and SSM unloads while media job still runs.
    try testing.expect(setPersistentRaise(16 << 30));
    try testing.expectEqual(@as(usize, 16 << 30), capNow());
    const media2 = Cap.lower(2 << 30);
    try testing.expectEqual(@as(usize, 2 << 30), capNow());
    _ = setPersistentRaise(0);
    try testing.expectEqual(@as(usize, 2 << 30), capNow());
    media2.restore();
    try testing.expectEqual(@as(usize, 8 << 30), capNow());

    // Equal baseline (e.g. 32 GiB Mac at 2 GiB cap): lower(2 GiB) still blocks raises until restore.
    capSet(2 << 30);
    const media_eq = Cap.lower(2 << 30);
    try testing.expect(isLowered());
    try testing.expect(setPersistentRaise(16 << 30));
    try testing.expectEqual(@as(usize, 2 << 30), capNow());
    media_eq.restore();
    try testing.expectEqual(@as(usize, 16 << 30), capNow());
    _ = setPersistentRaise(0);
    try testing.expectEqual(@as(usize, 2 << 30), capNow());

    // Overlapping owners A(16 GiB) + B(4 GiB) on 8 GiB base: releasing A during media clears
    // the deferred raise because B fits under the 8 GiB baseline.
    capSet(8 << 30);
    try testing.expect(setPersistentRaise(16 << 30));
    const media3 = Cap.lower(2 << 30);
    try testing.expectEqual(@as(usize, 2 << 30), capNow());
    _ = setPersistentRaise(4 << 30);
    media3.restore();
    try testing.expectEqual(@as(usize, 8 << 30), capNow());
}
