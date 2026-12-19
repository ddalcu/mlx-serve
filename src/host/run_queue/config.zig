//! `~/.mlx-serve/run-queue.json`: which models prod takes as a lab run left them, and the run queue's times.
//! Every key is optional; an absent or invalid one keeps its default.

const std = @import("std");
const runs = @import("runs.zig");
const log = @import("../../sdk/util/log.zig");

pub const FILE_NAME = "run-queue.json";

/// A daily window in local minutes since midnight; `end < start` wraps past midnight.
pub const Window = struct {
    start: u16,
    end: u16,

    pub fn contains(w: Window, minute: u16) bool {
        return if (w.start <= w.end) minute >= w.start and minute < w.end else minute >= w.start or minute < w.end;
    }

    /// "HH:MM-HH:MM".
    pub fn parse(s: []const u8) ?Window {
        const dash = std.mem.indexOfScalar(u8, s, '-') orelse return null;
        return .{ .start = clock(s[0..dash]) orelse return null, .end = clock(s[dash + 1 ..]) orelse return null };
    }

    fn clock(s: []const u8) ?u16 {
        const colon = std.mem.indexOfScalar(u8, s, ':') orelse return null;
        const h = std.fmt.parseInt(u16, s[0..colon], 10) catch return null;
        const m = std.fmt.parseInt(u16, s[colon + 1 ..], 10) catch return null;
        return if (h < 24 and m < 60) h * 60 + m else null;
    }
};

pub const Config = struct {
    arena: std.heap.ArenaAllocator,
    /// Model ids prod uses as a run loaded them, when the context is at least `prod_min_ctx`.
    prod_accepts: []const []const u8 = &.{},
    prod_min_ctx: u32 = 0,
    policy: runs.Policy = .{},
    /// When `POST /v1/lab/exclusive` is refused.
    exclusive_blocked: []const Window = &.{},
    /// An exclusive hold ends by itself after this long.
    exclusive_ttl_ms: i64 = 3_600_000,
    /// How long a prod request queues behind an exclusive hold before its 503.
    exclusive_wait_ms: i64 = 90_000,

    pub fn defaults(gpa: std.mem.Allocator) Config {
        return .{ .arena = .init(gpa) };
    }

    pub fn deinit(c: *Config) void {
        c.arena.deinit();
    }

    pub fn parse(gpa: std.mem.Allocator, bytes: []const u8) !Config {
        var c = defaults(gpa);
        errdefer c.deinit();
        const a = c.arena.allocator();
        const root = try std.json.parseFromSliceLeaky(std.json.Value, a, bytes, .{});
        const obj = switch (root) {
            .object => |o| o,
            else => return error.RunQueueConfigNotObject,
        };
        if (obj.get("prod_accepts")) |v| if (v == .array) {
            var ids: std.ArrayList([]const u8) = .empty;
            for (v.array.items) |id| if (id == .string) try ids.append(a, id.string);
            c.prod_accepts = ids.items;
        };
        if (nonNegInt(obj, "prod_min_ctx")) |n| c.prod_min_ctx = @intCast(@min(n, std.math.maxInt(u32)));
        if (nonNegInt(obj, "wait_cap_secs")) |n| c.policy.wait_cap_ms = n * 1000;
        if (nonNegInt(obj, "run_grace_secs")) |n| c.policy.grace_ms = n * 1000;
        if (nonNegInt(obj, "exclusive_ttl_secs")) |n| c.exclusive_ttl_ms = n * 1000;
        if (nonNegInt(obj, "exclusive_wait_secs")) |n| c.exclusive_wait_ms = n * 1000;
        if (obj.get("exclusive_blocked")) |v| if (v == .array) {
            var ws: std.ArrayList(Window) = .empty;
            for (v.array.items) |w| if (w == .string) {
                try ws.append(a, Window.parse(w.string) orelse return error.RunQueueBadWindow);
            };
            c.exclusive_blocked = ws.items;
        };
        return c;
    }

    /// The file at `path`; missing or unreadable is the defaults, logged when it exists but is refused.
    pub fn load(gpa: std.mem.Allocator, io: std.Io, path: []const u8) Config {
        const body = std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(1 << 20)) catch |err| {
            if (err != error.FileNotFound) log.warn("[run-queue] {s}: {s}; using defaults\n", .{ path, @errorName(err) });
            return defaults(gpa);
        };
        defer gpa.free(body);
        return parse(gpa, body) catch |err| {
            log.warn("[run-queue] {s}: {s}; using defaults\n", .{ path, @errorName(err) });
            return defaults(gpa);
        };
    }

    pub fn acceptsForProd(c: *const Config, model_id: []const u8, ctx: u32) bool {
        if (ctx < c.prod_min_ctx) return false;
        for (c.prod_accepts) |id| if (std.mem.eql(u8, id, model_id)) return true;
        return false;
    }

    pub fn exclusiveBlocked(c: *const Config, minute: u16) bool {
        for (c.exclusive_blocked) |w| if (w.contains(minute)) return true;
        return false;
    }
};

/// A non-negative integer key, capped at 86.4M; null when absent or not one.
fn nonNegInt(obj: std.json.ObjectMap, key: []const u8) ?i64 {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .integer => |i| if (i >= 0) @min(i, 86_400 * 1000) else null,
        else => null,
    };
}

const t = std.testing;

test "run queue config: durations have defaults, the site's windows, floor and models do not" {
    var c = Config.defaults(t.allocator);
    defer c.deinit();
    try t.expectEqual(@as(i64, 90_000), c.policy.wait_cap_ms);
    try t.expectEqual(@as(i64, 5_000), c.policy.grace_ms);
    try t.expectEqual(@as(i64, 90_000), c.exclusive_wait_ms);
    try t.expectEqual(@as(i64, 3_600_000), c.exclusive_ttl_ms);
    try t.expectEqual(@as(u32, 0), c.prod_min_ctx);
    try t.expect(!c.exclusiveBlocked(20 * 60 + 45));
    try t.expect(!c.acceptsForProd("anything", 1 << 20)); // nothing accepted until the file lists it
}

test "run queue config: every time and the accepts list come from the file" {
    var c = try Config.parse(t.allocator,
        \\{"prod_accepts": ["Qwen3.6-35B-A3B-MLX-4bit"], "prod_min_ctx": 32768, "wait_cap_secs": 30,
        \\ "run_grace_secs": 2, "exclusive_ttl_secs": 600, "exclusive_wait_secs": 45,
        \\ "exclusive_blocked": ["20:45-21:30", "23:30-00:15"]}
    );
    defer c.deinit();
    try t.expectEqual(@as(i64, 30_000), c.policy.wait_cap_ms);
    try t.expectEqual(@as(i64, 2_000), c.policy.grace_ms);
    try t.expectEqual(@as(i64, 600_000), c.exclusive_ttl_ms);
    try t.expectEqual(@as(i64, 45_000), c.exclusive_wait_ms);
    try t.expect(c.exclusiveBlocked(20 * 60 + 45) and !c.exclusiveBlocked(21 * 60 + 30));
    try t.expect(c.exclusiveBlocked(23 * 60 + 45) and c.exclusiveBlocked(5) and !c.exclusiveBlocked(12 * 60));
    try t.expect(c.acceptsForProd("Qwen3.6-35B-A3B-MLX-4bit", 32768));
    try t.expect(!c.acceptsForProd("Qwen3.6-35B-A3B-MLX-4bit", 32767));
}

test "run queue config: a bad value keeps its default, a bad window refuses the file" {
    var c = try Config.parse(t.allocator, "{\"wait_cap_secs\": -1, \"run_grace_secs\": \"5\"}");
    defer c.deinit();
    try t.expectEqual(@as(i64, 90_000), c.policy.wait_cap_ms);
    try t.expectEqual(@as(i64, 5_000), c.policy.grace_ms);
    try t.expectError(error.RunQueueBadWindow, Config.parse(t.allocator, "{\"exclusive_blocked\": [\"25:00-26:00\"]}"));
    try t.expectError(error.RunQueueConfigNotObject, Config.parse(t.allocator, "[]"));
}

test "run queue config: a missing file is the defaults, a bad one is the defaults and a warning" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const n = try tmp.dir.realPath(t.io, &buf);
    const path = try std.fs.path.join(t.allocator, &.{ buf[0..n], FILE_NAME });
    defer t.allocator.free(path);
    var missing = Config.load(t.allocator, t.io, path);
    defer missing.deinit();
    try t.expectEqual(@as(usize, 0), missing.prod_accepts.len);
    try tmp.dir.writeFile(t.io, .{ .sub_path = FILE_NAME, .data = "{\"exclusive_blocked\": [\"x\"]}" });
    var bad = Config.load(t.allocator, t.io, path);
    defer bad.deinit();
    try t.expectEqual(@as(usize, 0), bad.exclusive_blocked.len);
    try tmp.dir.writeFile(t.io, .{ .sub_path = FILE_NAME, .data = "{\"prod_accepts\": [\"m\"], \"prod_min_ctx\": 8}" });
    var good = Config.load(t.allocator, t.io, path);
    defer good.deinit();
    try t.expect(good.acceptsForProd("m", 8));
}
