//! One owner per `mlx_array` handle. A handle is owned from the statement that makes it: a local is guarded on the
//! next line by `defer own.drop(&x)`, never by `errdefer`. Ownership moves only as a `Moved` (`take`), into a `List`,
//! a `Slot` or a receiver that consumes it on success and on failure. A receiver that owns what it gets takes `Moved`,
//! so passing it a bare `Array` does not compile.

const std = @import("std");
const mlx = @import("ffi.zig");

pub const Array = mlx.mlx_array;

/// A handle in transit. Only `take` builds one. Whoever receives it owns it, on success and on failure.
pub const Moved = struct {
    in_transit: Array,

    /// The bare handle, owned by whoever gets it: a receiver's guarded local, a return, or a call that consumes it.
    pub fn unwrap(m: Moved) Array {
        return m.in_transit;
    }
};

/// `x`'s handle as a move. `x` is null from here, so its guard frees nothing.
pub fn take(x: *Array) Moved {
    const m: Moved = .{ .in_transit = x.* };
    x.* = .{};
    return m;
}

/// Frees the handle `x` holds, if any, and nulls `x`. The one guard: `defer own.drop(&x)` on the line after it is made.
pub fn drop(x: *Array) void {
    const h = x.*;
    x.* = .{};
    if (h.ctx == null) return;
    _ = mlx.mlx_array_free(h);
}

/// Owned handles: an inline buffer first, a heap list past it. `deinit` frees every one.
pub const List = struct {
    pub const INLINE = 64;
    buf: [INLINE]Array = undefined,
    n: usize = 0,
    heap: std.ArrayList(Array) = .empty,

    /// Takes `m`, freeing it here when the list cannot grow. The result is a borrow.
    pub fn add(l: *List, a: std.mem.Allocator, m: Moved) !Array {
        var x = m.in_transit;
        if (l.n < INLINE) {
            l.buf[l.n] = x;
            l.n += 1;
        } else l.heap.append(a, x) catch |e| {
            own_drop(&x);
            return e;
        };
        return x;
    }

    /// Frees `x` now and takes it out of the list (newest first); false when the list does not hold it.
    pub fn drop(l: *List, x: Array) bool {
        var i = l.heap.items.len;
        while (i > 0) {
            i -= 1;
            if (l.heap.items[i].ctx != x.ctx) continue;
            var h = l.heap.swapRemove(i);
            own_drop(&h);
            return true;
        }
        i = l.n;
        while (i > 0) {
            i -= 1;
            if (l.buf[i].ctx != x.ctx) continue;
            var h = l.buf[i];
            l.n -= 1;
            l.buf[i] = l.buf[l.n];
            if (l.heap.pop()) |last| {
                l.buf[l.n] = last;
                l.n += 1;
            }
            own_drop(&h);
            return true;
        }
        return false;
    }

    pub fn len(l: *const List) usize {
        return l.n + l.heap.items.len;
    }

    pub fn deinit(l: *List, a: std.mem.Allocator) void {
        for (l.buf[0..l.n]) |*x| own_drop(x);
        for (l.heap.items) |*x| own_drop(x);
        l.heap.deinit(a);
        l.* = .{};
    }
};

/// `drop` as `List` reaches it past its own `drop`.
const own_drop = drop;

/// An owned record field: one handle or none. Read it with `get`; never write `held` directly.
pub const Slot = struct {
    held: Array = .{},

    /// A borrow of the handle (null when empty).
    pub fn get(s: Slot) Array {
        return s.held;
    }

    /// Holds `m` from here, after freeing the handle held before.
    pub fn set(s: *Slot, m: Moved) void {
        std.debug.assert(m.in_transit.ctx == null or m.in_transit.ctx != s.held.ctx);
        own_drop(&s.held);
        s.held = m.in_transit;
    }

    /// The handle as a move; the slot is empty after.
    pub fn take(s: *Slot) Moved {
        return own_take(&s.held);
    }

    pub fn deinit(s: *Slot) void {
        own_drop(&s.held);
    }
};

const own_take = take;

// ── tests ──

const testing = std.testing;

fn handle(v: f32) Array {
    return mlx.mlx_array_new_float(v);
}

test "own: take moves the handle and nulls its source; drop frees and nulls" {
    var x = handle(1);
    defer drop(&x);
    const held = x.ctx;
    const m = take(&x);
    try testing.expectEqual(@as(?*anyopaque, null), x.ctx);
    var y = m.unwrap();
    defer drop(&y);
    try testing.expectEqual(held, y.ctx);
    drop(&y);
    try testing.expectEqual(@as(?*anyopaque, null), y.ctx);
}

test "own: a List consumes a handle it cannot hold, and frees the rest at deinit" {
    var fa = testing.FailingAllocator.init(testing.allocator, .{ .fail_index = 0 });
    var l: List = .{};
    defer l.deinit(fa.allocator());
    for (0..List.INLINE) |i| {
        var x = handle(@floatFromInt(i));
        defer drop(&x);
        _ = try l.add(fa.allocator(), take(&x));
        try testing.expectEqual(@as(?*anyopaque, null), x.ctx);
    }
    var spill = handle(-1);
    defer drop(&spill);
    try testing.expectError(error.OutOfMemory, l.add(fa.allocator(), take(&spill)));
    try testing.expectEqual(@as(?*anyopaque, null), spill.ctx);
    try testing.expectEqual(@as(usize, List.INLINE), l.len());
    try testing.expect(l.drop(l.buf[3]));
    try testing.expectEqual(@as(usize, List.INLINE - 1), l.len());
    var stranger = handle(7);
    defer drop(&stranger);
    try testing.expect(!l.drop(stranger));
}

test "own: Slot.set replaces the held handle; take empties the slot" {
    var s: Slot = .{};
    defer s.deinit();
    var a = handle(1);
    defer drop(&a);
    var b = handle(2);
    defer drop(&b);
    const b_ctx = b.ctx;
    s.set(take(&a));
    s.set(take(&b));
    try testing.expectEqual(b_ctx, s.get().ctx);
    var out = s.take().unwrap();
    defer drop(&out);
    try testing.expectEqual(b_ctx, out.ctx);
    try testing.expectEqual(@as(?*anyopaque, null), s.get().ctx);
}
