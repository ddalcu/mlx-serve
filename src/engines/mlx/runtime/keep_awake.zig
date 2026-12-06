//! Keeps one CPU core busy while a single request decodes.
//! When all cores sleep during the GPU work, macOS lowers the memory speed and the decode runs at about half speed.
//! Two or more decoding requests keep the memory fast on their own.
const std = @import("std");
const builtin = @import("builtin");
const env = @import("../../../env.zig");
const log = @import("../../../sdk/util/log.zig");
const chipBrand = @import("../../../sdk/ane/offload.zig").chipBrand;

var want = std.atomic.Value(bool).init(false);
var wake: std.Io.Event = .unset;
var spawned = false;

/// True for one decoding row on an M5. `MLX_SERVE_KEEP_AWAKE=1` turns it on for every chip, `=0` turns it off.
pub fn wanted(rows: usize, chip: []const u8, setting: ?[]const u8) bool {
    if (rows != 1) return false;
    const s = setting orelse "auto";
    if (std.mem.eql(u8, s, "0")) return false;
    if (std.mem.eql(u8, s, "1")) return true;
    return std.mem.indexOf(u8, chip, "M5") != null;
}

/// Inference-thread only: a decode tick of `rows` rows is about to run.
pub fn tick(io: std.Io, rows: usize) void {
    setActive(io, wanted(rows, chipBrand(), env.span(.MLX_SERVE_KEEP_AWAKE)));
}

/// Inference-thread only.
pub fn setActive(io: std.Io, on: bool) void {
    if (comptime builtin.os.tag != .macos) return;
    if (on and !want.swap(true, .acq_rel)) wake.set(io);
    if (!on) want.store(false, .release);
    if (!on or spawned) return;
    const t = std.Thread.spawn(.{}, spin, .{io}) catch return;
    t.detach();
    spawned = true;
    log.info("[keep-awake] spinner started\n", .{});
}

fn spin(io: std.Io) void {
    while (true) {
        while (want.load(.acquire)) std.atomic.spinLoopHint();
        wake.reset();
        // If setActive(true) ran between the loop and the reset, spin again instead of waiting.
        if (want.load(.acquire)) continue;
        wake.waitTimeout(io, .{ .duration = .{ .raw = .fromMilliseconds(1000), .clock = .awake } }) catch {};
    }
}

test "keep-awake is on for one decoding row on an M5 and follows MLX_SERVE_KEEP_AWAKE" {
    const t = std.testing;
    try t.expect(wanted(1, "Apple M5 Ultra", null));
    try t.expect(wanted(1, "Apple M5 Max", "auto"));
    try t.expect(!wanted(2, "Apple M5 Ultra", null));
    try t.expect(!wanted(0, "Apple M5 Ultra", null));
    try t.expect(!wanted(1, "Apple M4 Max", null));
    try t.expect(!wanted(1, "Apple M5 Ultra", "0"));
    try t.expect(wanted(1, "Apple M3 Ultra", "1"));
    try t.expect(!wanted(4, "Apple M3 Ultra", "1"));
}
