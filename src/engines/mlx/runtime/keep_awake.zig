//! Keeps one CPU core busy while a single request decodes with long steps on an M5 Ultra or M3 Ultra.
//! When all cores sleep during the GPU work, macOS lowers the memory speed and a long step runs at about half speed.
//! A short step never lets the cores sleep, and two or more decoding requests keep the memory fast on their own.
const std = @import("std");
const builtin = @import("builtin");
const env = @import("../../../env.zig");
const log = @import("../../../sdk/util/log.zig");
const chipBrand = @import("../../../sdk/ane/offload.zig").chipBrand;

/// A single-request step at least this long, timed with the core idle, turns the spinner on.
pub const ON_STEP_NS: u64 = 20 * std.time.ns_per_ms;
/// A spinning core shortens the step, so it stays on until a step is shorter than this.
pub const OFF_STEP_NS: u64 = ON_STEP_NS / 2;
/// One stalled tick (a prefill, a first-use compile) counts as no longer than this.
const MAX_STEP_NS: u64 = 100 * std.time.ns_per_ms;

var want = std.atomic.Value(bool).init(false);
var wake: std.Io.Event = .unset;
var spawned = std.atomic.Value(bool).init(false);
var last_tick: ?std.Io.Timestamp = null;
var step_ns: u64 = 0;

/// True for a single decoding row with long steps on an M5 Ultra or M3 Ultra, the chips measured. `step` is the
/// recent step time (0 = not yet timed). `MLX_SERVE_KEEP_AWAKE=1` turns it on for every single row, `=0` turns it off.
pub fn wanted(rows: usize, step: u64, spinning: bool, chip: []const u8, setting: ?[]const u8) bool {
    if (rows != 1) return false;
    const s = setting orelse "auto";
    if (std.mem.eql(u8, s, "0")) return false;
    if (std.mem.eql(u8, s, "1")) return true;
    const auto_chip = std.mem.indexOf(u8, chip, "M5 Ultra") != null or std.mem.indexOf(u8, chip, "M3 Ultra") != null;
    if (!auto_chip) return false;
    return step >= if (spinning) OFF_STEP_NS else ON_STEP_NS;
}

/// Inference-thread only: a decode tick of `rows` rows is about to run.
pub fn tick(io: std.Io, rows: usize) void {
    if (comptime builtin.os.tag != .macos) return;
    if (rows != 1) return park(io);
    const now = std.Io.Timestamp.now(io, .awake);
    if (last_tick) |t| {
        const dt: u64 = @min(MAX_STEP_NS, @as(u64, @intCast(@max(0, t.durationTo(now).nanoseconds))));
        step_ns = if (step_ns == 0) dt else (step_ns * 3 + dt) / 4;
    }
    last_tick = now;
    setActive(io, wanted(rows, step_ns, want.load(.monotonic), chipBrand(), env.span(.MLX_SERVE_KEEP_AWAKE)));
}

/// Inference-thread only: no request decodes, so the next one starts its step timing afresh.
pub fn park(io: std.Io) void {
    last_tick = null;
    step_ns = 0;
    setActive(io, false);
}

fn setActive(io: std.Io, on: bool) void {
    if (comptime builtin.os.tag != .macos) return;
    if (on and !want.swap(true, .acq_rel)) wake.set(io);
    if (!on) want.store(false, .release);
    if (!on or spawned.cmpxchgStrong(false, true, .acq_rel, .monotonic) != null) return;
    const t = std.Thread.spawn(.{}, spin, .{io}) catch return spawned.store(false, .release);
    t.detach();
    log.info("[keep-awake] spinner started\n", .{});
}

fn spin(io: std.Io) void {
    // A spinning efficiency core does not keep the memory fast, so ask for a performance core.
    if (comptime builtin.os.tag == .macos) _ = std.c.pthread_set_qos_class_self_np(.USER_INTERACTIVE, 0);
    while (true) {
        while (want.load(.acquire)) std.atomic.spinLoopHint();
        wake.reset();
        // If setActive(true) ran between the loop and the reset, spin again instead of waiting.
        if (want.load(.acquire)) continue;
        wake.waitTimeout(io, .{ .duration = .{ .raw = .fromMilliseconds(1000), .clock = .awake } }) catch {};
    }
}

test "keep-awake spins for one long-step row on an M5 Ultra or M3 Ultra and follows MLX_SERVE_KEEP_AWAKE" {
    const t = std.testing;
    const long = 45 * std.time.ns_per_ms;
    try t.expect(wanted(1, long, false, "Apple M5 Ultra", null));
    try t.expect(wanted(1, long, false, "Apple M5 Ultra", "auto"));
    try t.expect(wanted(1, long, false, "Apple M3 Ultra", null));
    try t.expect(wanted(1, long, false, "Apple M3 Ultra", "auto"));
    try t.expect(!wanted(1, long, false, "Apple M3 Max", null));
    try t.expect(!wanted(1, long, false, "Apple M3", null));
    try t.expect(!wanted(1, long, false, "Apple M5 Max", null));
    try t.expect(!wanted(1, long, false, "Apple M5", null));
    try t.expect(!wanted(1, long, false, "Apple M4 Ultra", null));
    try t.expect(!wanted(2, long, false, "Apple M5 Ultra", null));
    try t.expect(!wanted(0, long, false, "Apple M5 Ultra", null));
    try t.expect(!wanted(1, 0, false, "Apple M5 Ultra", null));
    try t.expect(!wanted(1, long, false, "Apple M5 Ultra", "0"));
    try t.expect(wanted(1, 0, false, "Apple M5 Max", "1"));
    try t.expect(!wanted(4, long, false, "Apple M5 Max", "1"));
}

test "keep-awake skips short steps, and a spinning core stays on until steps fall below the lower bar" {
    const t = std.testing;
    try t.expect(!wanted(1, 5_500_000, false, "Apple M5 Ultra", null));
    try t.expect(!wanted(1, 13 * std.time.ns_per_ms, false, "Apple M5 Ultra", null));
    try t.expect(wanted(1, 37 * std.time.ns_per_ms, false, "Apple M5 Ultra", null));
    try t.expect(wanted(1, ON_STEP_NS, false, "Apple M5 Ultra", null));
    try t.expect(wanted(1, OFF_STEP_NS + 1, true, "Apple M5 Ultra", null));
    try t.expect(!wanted(1, OFF_STEP_NS + 1, false, "Apple M5 Ultra", null));
    try t.expect(!wanted(1, OFF_STEP_NS - 1, true, "Apple M5 Ultra", null));
}
