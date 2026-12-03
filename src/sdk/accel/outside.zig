//! Outside accelerator plugins (`abi/accel.zig`) as a model reaches them: the tables the host loaded (`register`) and
//! the one that claims a model (`claimant`). The host asks it at parse (`engines/mlx/plugin/config.zig`
//! `parseWithAccel`), a model at load.

const std = @import("std");
const abi = @import("../../abi/accel.zig");
const common = @import("../../abi/common.zig");
const log = @import("../util/log.zig");

const max_tables = 16;
const Tables = struct { items: [max_tables]*const abi.AccelTable = undefined, n: usize = 0 };
/// Set once at startup by the host's plugin loader, before any load; read-only after.
pub const tables = @import("../util/shared.zig").Shared(Tables, "outside_accel_tables", .{});

pub fn register(t: *const abi.AccelTable) void {
    const s = tables.get();
    if (s.n == max_tables) return log.warn("[plugins] {s}: more than {d} accelerator plugins, not served\n", .{ t.name.slice(), max_tables });
    s.items[s.n] = t;
    s.n += 1;
}

/// The loaded table that claims the model of `model_type` (`config_json` beside): the highest claim; null when none
/// claims or two tie (a tie is logged with both names, and neither serves).
pub fn claimant(model_type: []const u8, config_json: []const u8) ?*const abi.AccelTable {
    const s = tables.get();
    var claims: [max_tables]common.Claim = undefined;
    for (s.items[0..s.n], claims[0..s.n]) |t, *c| c.* = t.claims(.of(model_type), .of(config_json));
    const i = (common.pick(claims[0..s.n]) catch {
        var top: u8 = 0;
        for (claims[0..s.n]) |c| top = @max(top, @backingInt(c));
        var first: ?usize = null;
        for (claims[0..s.n], 0..) |c, k| if (@backingInt(c) == top) {
            const f = first orelse {
                first = k;
                continue;
            };
            log.warn("[plugins] two accelerator plugins claim {s} equally ({s}, {s}): neither serves it\n", .{ model_type, s.items[f].name.slice(), s.items[k].name.slice() });
            break;
        };
        return null;
    }) orelse return null;
    return s.items[i];
}

/// A test's registry, restored by the returned value's `restore`.
pub fn swapForTest(with: []const *const abi.AccelTable) Tables {
    const s = tables.get();
    const saved = s.*;
    s.n = 0;
    for (with) |t| register(t);
    return saved;
}

pub fn restoreForTest(saved: Tables) void {
    tables.get().* = saved;
}

// ── tests ──

const testing = std.testing;

fn testTable(comptime name: []const u8, comptime claim: common.Claim) abi.AccelTable {
    const F = struct {
        fn claims(_: common.Str, _: common.Str) callconv(.c) common.Claim {
            return claim;
        }
    };
    return .{ .name = .of(name), .claims = &F.claims, .schedules = undefined, .bill = undefined, .open = undefined, .attach = undefined, .close = undefined };
}

test "accel outside: the highest claim serves; an equal claim serves neither" {
    const by_type = testTable("a", .by_type);
    const by_marker = testTable("b", .by_marker);
    const other = testTable("c", .by_marker);
    const none = testTable("d", .no);
    const original = swapForTest(&.{ &by_type, &by_marker, &none });
    defer restoreForTest(original);
    try testing.expectEqual(@as(?*const abi.AccelTable, &by_marker), claimant("inkling2_loop", "{}"));
    _ = swapForTest(&.{ &by_marker, &other });
    try testing.expect(claimant("inkling2_loop", "{}") == null);
    _ = swapForTest(&.{&none});
    try testing.expect(claimant("inkling2_loop", "{}") == null);
}
