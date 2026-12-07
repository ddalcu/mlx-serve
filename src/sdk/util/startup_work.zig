//! Start-up work still owed after a model reports loaded: work that would slow a request sent beside it (the idle
//! warm-up, the native drafter's round timing, a plugin's background page-cache warm). `/health` answers `warming`
//! until none is left, so a client that waits for `ok` measures the model, not its start-up. One count per step:
//! whoever starts one calls `begin`, and every way it can end (done, failed, cut short, dropped) calls `end` once.

const std = @import("std");
const log = @import("log.zig");

const State = struct { pending: std.atomic.Value(u32) = .init(0) };
pub const shared = @import("shared.zig").Shared(State, "startup_work", .{}, @This());

pub fn begin() void {
    _ = shared.get().pending.fetchAdd(1, .acq_rel);
}

pub fn end() void {
    const p = &shared.get().pending;
    var n = p.load(.acquire);
    while (n > 0) : (n = p.load(.acquire)) {
        if (p.cmpxchgWeak(n, n - 1, .acq_rel, .acquire) == null) break;
    }
    if (n == 1) log.info("Start-up work done: /health reports ok.\n", .{});
}

/// Steps begun and not yet ended.
pub fn pending() u32 {
    return shared.get().pending.load(.acquire);
}

test "startup_work: each begin holds the count until its end, and an extra end never wraps" {
    const base = pending();
    begin();
    begin();
    try std.testing.expectEqual(base + 2, pending());
    end();
    try std.testing.expectEqual(base + 1, pending());
    end();
    try std.testing.expectEqual(base, pending());
    if (base == 0) {
        end();
        try std.testing.expectEqual(@as(u32, 0), pending());
    }
}
