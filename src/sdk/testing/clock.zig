//! Test clocks: an `Io` that does everything another does, its clocks read at a rate the test chooses. Test-only.

const std = @import("std");

/// The clock a decode a test compares against a tape runs on: every reading is one instant, so a policy that learns
/// from round times (DSpark's drafting backoff, MTP's cost EMAs) takes the same branch on every machine and load.
pub const Frozen = Scaled(0);

/// `base` with its clocks read `rate` times as fast as the machine's: 0 freezes them; a large rate is a machine that
/// much slower. Keep the value in place while its `io()` is in use: the `Io` points at its table.
pub fn Scaled(comptime rate: i64) type {
    return struct {
        base: std.Io,
        vtable: std.Io.VTable,

        pub fn init(base: std.Io) @This() {
            var vt = base.vtable.*;
            vt.now = now;
            return .{ .base = base, .vtable = vt };
        }

        pub fn io(self: *const @This()) std.Io {
            return .{ .userdata = self.base.userdata, .vtable = &self.vtable };
        }

        fn now(userdata: ?*anyopaque, clock: std.Io.Clock) std.Io.Timestamp {
            if (rate == 0) return .zero;
            const t = std.Io.Threaded.global_single_threaded.io().vtable.now(userdata, clock);
            return .{ .nanoseconds = t.nanoseconds * rate };
        }
    };
}
