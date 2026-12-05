//! The server's `Host` table: the process's table (`sdk/host_process.zig`, its one builder) with what only the server
//! has: `--metrics`' counters and the Neural Engine (`plugin_ane.zig`).

const std = @import("std");
const abi = @import("../abi/host.zig");
const table = @import("../sdk/host_process.zig");
const metrics = @import("metrics/metrics.zig");

/// The table's options in the server: `m` = `--metrics` (null = off).
pub fn options(allocator: std.mem.Allocator, m: ?*metrics.Metrics) table.Options {
    return .{ .allocator = allocator, .counter = if (m != null) &counter else null, .counter_ctx = m, .ane = @import("plugin_ane.zig").table() };
}

/// The process's `Host` table, built and published at the server's start, before any plugin code runs.
pub fn processHost() *const abi.Host {
    return table.install(options(std.heap.c_allocator, null));
}

fn counter(ctx: ?*anyopaque, name: []const u8) ?*u64 {
    const m: *metrics.Metrics = @ptrCast(@alignCast(ctx.?));
    const info = @typeInfo(metrics.Metrics).@"struct";
    inline for (info.field_names, info.field_types) |f, T| {
        if (T == metrics.Counter and std.mem.eql(u8, f, name)) return &@field(m, f).value.raw;
    }
    return null;
}

const testing = std.testing;
const sdk = @import("../sdk/host.zig");

test {
    _ = table;
    _ = @import("no_globals.zig");
    // HostGpu.alias's GPU checks (behind _GPU_WINDOW_LOCKED) and command_buffer_limits' round trip.
    _ = @import("host_gpu_alias_test.zig");
}

test "builtin host: metrics are no-ops when off and reach the named counter when on" {
    var off: table.Builtin = undefined;
    off.init(options(testing.allocator, null));
    defer off.deinit();
    const h_off = try sdk.Host.of(off.host());
    const c_off = h_off.counter("generation_tokens_total");
    try testing.expect(c_off.word == null);
    c_off.add(5); // nothing to write

    var m = metrics.Metrics.init();
    var on: table.Builtin = undefined;
    on.init(options(testing.allocator, &m));
    defer on.deinit();
    const h = try sdk.Host.of(on.host());
    const c = h.counter("generation_tokens_total");
    c.add(3);
    c.add(4);
    try testing.expectEqual(@as(u64, 7), m.generation_tokens_total.load());
    try testing.expect(h.counter("no_such_counter").word == null);
    try testing.expect(h.counter("requests_running").word == null); // a gauge, not a counter
}
