//! Shared CLI launch state and spec resolution for looped-depth adapters (`--loop`, `--loop-depth`, `--loopcd-*`).
//! Strictly MLX-free so the host, engine, and MLX-free plugin config units can read it.

const std = @import("std");
const os_mutex = @import("../util/os_mutex.zig");
const shared = @import("../util/shared.zig");

pub const CdRef = enum { first, prev };

pub const LaunchConfig = struct {
    path: []const u8 = "",
    off: bool = false,
    depth: ?u32 = null,
    cd_omega: ?f32 = null,
    cd_ref: ?CdRef = null,
};

pub const LoopSpec = struct {
    path: []const u8,
    depth: ?u32 = null,
    cd_omega: ?f32 = null,
    cd_ref: ?CdRef = null,
    owned_path: ?[]u8 = null,

    pub fn deinit(self: *LoopSpec, allocator: std.mem.Allocator) void {
        if (self.owned_path) |p| allocator.free(p);
        self.owned_path = null;
        self.path = "";
    }
};

const MAX_PATH = 4096;

const LaunchState = struct {
    mu: os_mutex.Mutex = .{},
    model_dir_buf: [MAX_PATH]u8 = undefined,
    model_dir_len: usize = 0,
    path_buf: [MAX_PATH]u8 = undefined,
    path_len: usize = 0,
    off: bool = false,
    depth: ?u32 = null,
    cd_omega: ?f32 = null,
    cd_ref: ?CdRef = null,
};

pub const launch_shared = shared.Shared(LaunchState, "loop_launch", .{}, @This());

pub fn parseDepth(raw: []const u8) !u32 {
    const d = std.fmt.parseInt(u32, raw, 10) catch return error.LoopDepthInvalid;
    if (d < 1 or d > 8) return error.LoopDepthInvalid;
    return d;
}

pub fn parseCdOmega(raw: []const u8) !f32 {
    const w = std.fmt.parseFloat(f32, raw) catch return error.InvalidLoopCd;
    if (!std.math.isFinite(w) or w < 0) return error.InvalidLoopCd;
    return w;
}

pub fn parseCdRef(raw: []const u8) !CdRef {
    return std.meta.stringToEnum(CdRef, raw) orelse error.InvalidLoopCd;
}

/// Startup (`main.zig`): store the parsed loop launch config for `model_dir`.
/// Passing an empty `model_dir` clears the stored launch state.
pub fn setLaunch(model_dir: []const u8, cfg: LaunchConfig) void {
    const st = launch_shared.get();
    st.mu.lock();
    defer st.mu.unlock();
    if (model_dir.len == 0) {
        st.model_dir_len = 0;
        st.path_len = 0;
        st.off = false;
        st.depth = null;
        st.cd_omega = null;
        st.cd_ref = null;
        return;
    }
    if (model_dir.len > MAX_PATH or cfg.path.len > MAX_PATH) @panic("loop_launch: path exceeds MAX_PATH");
    @memcpy(st.model_dir_buf[0..model_dir.len], model_dir);
    st.model_dir_len = model_dir.len;
    @memcpy(st.path_buf[0..cfg.path.len], cfg.path);
    st.path_len = cfg.path.len;
    st.off = cfg.off;
    st.depth = cfg.depth;
    st.cd_omega = cfg.cd_omega;
    st.cd_ref = cfg.cd_ref;
}

/// What the launch configured for a load of `model_dir`, copying `path` into caller-owned `buf`
/// under lock; returns `null` when unset, for another model, or when `buf.len < path.len`.
pub fn launchFor(buf: []u8, model_dir: []const u8) ?LaunchConfig {
    var stored_buf: [MAX_PATH]u8 = undefined;
    var stored_len: usize = 0;
    var path_len: usize = 0;
    var off: bool = false;
    var depth: ?u32 = null;
    var cd_omega: ?f32 = null;
    var cd_ref: ?CdRef = null;
    {
        const st = launch_shared.get();
        st.mu.lock();
        defer st.mu.unlock();
        if (st.model_dir_len == 0) return null;
        if (st.path_len > buf.len) return null;
        stored_len = st.model_dir_len;
        @memcpy(stored_buf[0..stored_len], st.model_dir_buf[0..stored_len]);
        path_len = st.path_len;
        @memcpy(buf[0..path_len], st.path_buf[0..path_len]);
        off = st.off;
        depth = st.depth;
        cd_omega = st.cd_omega;
        cd_ref = st.cd_ref;
    }
    if (!dirMatches(stored_buf[0..stored_len], model_dir)) return null;
    return .{
        .path = buf[0..path_len],
        .off = off,
        .depth = depth,
        .cd_omega = cd_omega,
        .cd_ref = cd_ref,
    };
}

/// Layout-namespace suffix for the launch's loop config on `model_dir` (`"loop-launch-<16-hex>"`),
/// or `null` when off, absent, or `depth == 1`.
pub fn launchNamespace(buf: []u8, model_dir: []const u8) ?[]const u8 {
    var stored_buf: [MAX_PATH]u8 = undefined;
    var stored_len: usize = 0;
    var path_buf: [MAX_PATH]u8 = undefined;
    var path_len: usize = 0;
    var off: bool = false;
    var depth: ?u32 = null;
    var cd_omega: ?f32 = null;
    var cd_ref: ?CdRef = null;
    {
        const st = launch_shared.get();
        st.mu.lock();
        defer st.mu.unlock();
        if (st.model_dir_len == 0) return null;
        stored_len = st.model_dir_len;
        @memcpy(stored_buf[0..stored_len], st.model_dir_buf[0..stored_len]);
        path_len = st.path_len;
        @memcpy(path_buf[0..path_len], st.path_buf[0..path_len]);
        off = st.off;
        depth = st.depth;
        cd_omega = st.cd_omega;
        cd_ref = st.cd_ref;
    }
    if (!dirMatches(stored_buf[0..stored_len], model_dir)) return null;
    if (off or depth == 1) return null;
    const path = path_buf[0..path_len];
    if (path.len == 0 and depth == null and cd_omega == null and cd_ref == null) return null;

    var h = std.hash.Wyhash.init(0x6c6f_6f70_6e73);
    h.update(path);
    h.update("\x00");
    if (depth) |d| {
        h.update(&.{1});
        h.update(&std.mem.toBytes(d));
    } else {
        h.update(&.{0});
    }
    if (cd_omega) |w| {
        // Normalize -0.0 to +0.0 so both hash identically.
        const nw: f32 = if (w == 0) 0 else w;
        h.update(&.{1});
        h.update(&std.mem.toBytes(nw));
    } else {
        h.update(&.{0});
    }
    if (cd_ref) |r| {
        h.update(&.{ 1, @intFromEnum(r) });
    } else {
        h.update(&.{0});
    }
    if (path.len > 0) {
        hashWeightsStat(&h, path);
    } else {
        h.update(&.{0});
    }
    return std.fmt.bufPrint(buf, "loop-launch-{x:0>16}", .{h.final()}) catch null;
}

fn hashWeightsStat(h: *std.hash.Wyhash, path: []const u8) void {
    var wbuf: [MAX_PATH + 64]u8 = undefined;
    const weights_path = if (std.mem.endsWith(u8, path, ".safetensors"))
        path
    else
        std.fmt.bufPrint(&wbuf, "{s}/loop_adapter_mlx.safetensors", .{trimSlash(path)}) catch {
            h.update(&.{0});
            return;
        };
    const io = std.Io.Threaded.global_single_threaded.io();
    const st = std.Io.Dir.cwd().statFile(io, weights_path, .{}) catch {
        h.update(&.{0});
        return;
    };
    h.update(&.{1});
    h.update(&std.mem.toBytes(st.size));
    h.update(&std.mem.toBytes(st.mtime.nanoseconds));
}

fn trimSlash(p: []const u8) []const u8 {
    var s = p;
    while (s.len > 1 and s[s.len - 1] == '/') s = s[0 .. s.len - 1];
    return s;
}

fn dirMatches(stored: []const u8, asked: []const u8) bool {
    if (std.mem.eql(u8, trimSlash(stored), trimSlash(asked))) return true;
    var sb: [std.fs.max_path_bytes]u8 = undefined;
    var ab: [std.fs.max_path_bytes]u8 = undefined;
    const io = std.Io.Threaded.global_single_threaded.io();
    const cwd = std.Io.Dir.cwd();
    const s = cwd.realPathFile(io, stored, &sb) catch return false;
    const a = cwd.realPathFile(io, asked, &ab) catch return false;
    return std.mem.eql(u8, sb[0..s], ab[0..a]);
}

/// Resolve the active loop adapter spec with precedence:
/// CLI (`cli`) > `settings_json` (`"loop"`, `"loop_depth"`, `"loopcd"`) > `<model_dir>/loop/loop_adapter_mlx.json`.
/// Partial CLI overrides (`depth`, `cd_omega`, `cd_ref`) apply even when `--loop` is omitted.
/// Relative `"loop"` paths in `settings_json` resolve against `model_dir`.
pub fn resolveLoopSpec(
    allocator: std.mem.Allocator,
    cli: ?LaunchConfig,
    settings_json: []const u8,
    model_dir: []const u8,
) !?LoopSpec {
    if (cli) |c| if (c.off) return null;

    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();

    var settings_off = false;
    var settings_path: ?[]const u8 = null;
    var settings_depth: ?u32 = null;
    var settings_omega: ?f32 = null;
    var settings_ref: ?CdRef = null;

    if (settings_json.len > 0) {
        const doc = std.json.parseFromSliceLeaky(std.json.Value, aa, settings_json, .{}) catch return error.InvalidLoopSetting;
        if (doc != .object) return error.InvalidLoopSetting;
        const obj = doc.object;

        if (obj.get("loop")) |lv| switch (lv) {
            .null => {},
            .bool => |b| {
                if (!b) settings_off = true else return error.InvalidLoopSetting;
            },
            .string => |s| {
                if (std.mem.eql(u8, s, "off")) {
                    settings_off = true;
                } else if (std.mem.eql(u8, s, "auto")) {
                    // Explicit "auto" falls back to <model_dir>/loop/loop_adapter_mlx.json.
                } else if (s.len == 0) {
                    return error.InvalidLoopSetting;
                } else {
                    settings_path = s;
                }
            },
            else => return error.InvalidLoopSetting,
        };

        if (obj.get("loop_depth")) |dv| switch (dv) {
            .null => {},
            .integer => |v| {
                if (v < 1 or v > 8) return error.LoopDepthInvalid;
                settings_depth = @intCast(v);
            },
            else => return error.LoopDepthInvalid,
        };

        if (obj.get("loopcd")) |cv| switch (cv) {
            .null => {},
            .string => |s| {
                if (std.mem.eql(u8, s, "off")) {
                    settings_omega = 0.0;
                } else if (std.mem.eql(u8, s, "hidden")) {
                    // Mode marker only; keep manifest omega/ref defaults.
                } else {
                    return error.InvalidLoopCd;
                }
            },
            .object => |co| {
                var mode_off = false;
                var seen_omega = false;
                var seen_ref = false;
                var it = co.iterator();
                while (it.next()) |kv| {
                    const k = kv.key_ptr.*;
                    const v = kv.value_ptr.*;
                    if (std.mem.eql(u8, k, "mode")) {
                        if (v != .string) return error.InvalidLoopCd;
                        if (std.mem.eql(u8, v.string, "off")) {
                            mode_off = true;
                        } else if (!std.mem.eql(u8, v.string, "hidden")) {
                            return error.InvalidLoopCd;
                        }
                    } else if (std.mem.eql(u8, k, "omega")) {
                        const w: f32 = switch (v) {
                            .float => |f| @floatCast(f),
                            .integer => |i| @floatFromInt(i),
                            else => return error.InvalidLoopCd,
                        };
                        if (!std.math.isFinite(w) or w < 0) return error.InvalidLoopCd;
                        settings_omega = w;
                        seen_omega = true;
                    } else if (std.mem.eql(u8, k, "ref")) {
                        if (v != .string) return error.InvalidLoopCd;
                        settings_ref = try parseCdRef(v.string);
                        seen_ref = true;
                    } else {
                        return error.InvalidLoopCd;
                    }
                }
                if (mode_off) {
                    if (seen_omega or seen_ref) return error.InvalidLoopCd;
                    settings_omega = 0.0;
                }
            },
            else => return error.InvalidLoopCd,
        };
    }

    const cli_path = if (cli) |c| c.path else "";
    const resolved_path: []u8 = if (cli_path.len > 0)
        try allocator.dupe(u8, cli_path)
    else if (settings_off)
        return null
    else if (settings_path) |sp| blk: {
        if (std.fs.path.isAbsolute(sp)) break :blk try allocator.dupe(u8, sp);
        if (model_dir.len == 0) return error.InvalidLoopSetting;
        break :blk try std.fs.path.join(allocator, &.{ trimSlash(model_dir), sp });
    } else blk: {
        if (model_dir.len == 0) return null;
        const manifest = try std.fs.path.join(allocator, &.{ trimSlash(model_dir), "loop", "loop_adapter_mlx.json" });
        defer allocator.free(manifest);
        const io = std.Io.Threaded.global_single_threaded.io();
        std.Io.Dir.cwd().access(io, manifest, .{}) catch return null;
        break :blk try std.fs.path.join(allocator, &.{ trimSlash(model_dir), "loop" });
    };

    const depth = (if (cli) |c| c.depth else null) orelse settings_depth;
    const cd_omega = (if (cli) |c| c.cd_omega else null) orelse settings_omega;
    const cd_ref = (if (cli) |c| c.cd_ref else null) orelse settings_ref;

    return .{
        .path = resolved_path,
        .depth = depth,
        .cd_omega = cd_omega,
        .cd_ref = cd_ref,
        .owned_path = resolved_path,
    };
}

// ── Tests ──

const testing = std.testing;

test "loop_launch: setLaunch keys per model_dir" {
    defer setLaunch("", .{});
    var buf1: [256]u8 = undefined;
    var buf2: [256]u8 = undefined;
    var small_buf: [4]u8 = undefined;

    setLaunch("/models/base", .{
        .path = "/abs/loop",
        .off = false,
        .depth = 3,
        .cd_omega = 0.15,
        .cd_ref = .first,
    });
    const got = launchFor(&buf1, "/models/base") orelse return error.TestUnexpectedResult;
    try testing.expectEqualStrings("/abs/loop", got.path);
    try testing.expect(!got.off);
    try testing.expectEqual(@as(?u32, 3), got.depth);
    try testing.expectEqual(@as(?f32, 0.15), got.cd_omega);
    try testing.expectEqual(@as(?CdRef, .first), got.cd_ref);
    try testing.expect(launchFor(&buf2, "/models/base/") != null);
    try testing.expect(launchFor(&buf2, "/models/other") == null);
    try testing.expect(launchFor(&small_buf, "/models/base") == null);

    // Subsequent setLaunch must not mutate previously returned got.path.
    setLaunch("/models/base", .{ .path = "/abs/second", .depth = 2 });
    try testing.expectEqualStrings("/abs/loop", got.path);
    const second = launchFor(&buf2, "/models/base") orelse return error.TestUnexpectedResult;
    try testing.expectEqualStrings("/abs/second", second.path);

    setLaunch("/models/base", .{ .off = true });
    const off_cfg = launchFor(&buf2, "/models/base") orelse return error.TestUnexpectedResult;
    try testing.expect(off_cfg.off);

    setLaunch("", .{});
    try testing.expect(launchFor(&buf2, "/models/base") == null);
}

test "loop_launch: launchNamespace changes with depth, omega, and rewritten weights" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const root = pbuf[0..try tmp.dir.realPath(io, &pbuf)];
    try tmp.dir.createDirPath(io, "a");
    try tmp.dir.createDirPath(io, "b");
    try tmp.dir.writeFile(io, .{ .sub_path = "a/loop_adapter_mlx.json", .data = "{\"format\":\"mlx_serve_looped_qwen4_exp_v1\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "a/loop_adapter_mlx.safetensors", .data = "aaaa" });
    try tmp.dir.writeFile(io, .{ .sub_path = "b/loop_adapter_mlx.safetensors", .data = "aaaa" });
    const dir_a = try std.fs.path.join(testing.allocator, &.{ root, "a" });
    defer testing.allocator.free(dir_a);
    const dir_b = try std.fs.path.join(testing.allocator, &.{ root, "b" });
    defer testing.allocator.free(dir_b);
    defer setLaunch("", .{});

    var b0: [64]u8 = undefined;
    var b1: [64]u8 = undefined;
    var b2: [64]u8 = undefined;
    var b3: [64]u8 = undefined;
    var b4: [64]u8 = undefined;
    var b5: [64]u8 = undefined;
    var b6: [64]u8 = undefined;
    var b7: [64]u8 = undefined;
    var b8: [64]u8 = undefined;

    setLaunch("/models/base", .{ .path = dir_a, .depth = 3, .cd_omega = 0.15, .cd_ref = .first });
    const ns0 = launchNamespace(&b0, "/models/base") orelse return error.TestUnexpectedResult;
    try testing.expect(std.mem.startsWith(u8, ns0, "loop-launch-"));
    try testing.expectEqual(@as(usize, "loop-launch-".len + 16), ns0.len);
    for (ns0["loop-launch-".len..]) |ch| {
        try testing.expect((ch >= '0' and ch <= '9') or (ch >= 'a' and ch <= 'f'));
    }
    try testing.expectEqualStrings(ns0, launchNamespace(&b1, "/models/base").?);

    // Depth change moves namespace.
    setLaunch("/models/base", .{ .path = dir_a, .depth = 2, .cd_omega = 0.15, .cd_ref = .first });
    try testing.expect(!std.mem.eql(u8, ns0, launchNamespace(&b2, "/models/base").?));

    // Omega change moves namespace.
    setLaunch("/models/base", .{ .path = dir_a, .depth = 3, .cd_omega = 0.30, .cd_ref = .first });
    try testing.expect(!std.mem.eql(u8, ns0, launchNamespace(&b3, "/models/base").?));

    // CdRef change moves namespace.
    setLaunch("/models/base", .{ .path = dir_a, .depth = 3, .cd_omega = 0.15, .cd_ref = .prev });
    try testing.expect(!std.mem.eql(u8, ns0, launchNamespace(&b4, "/models/base").?));

    // Path change moves namespace.
    setLaunch("/models/base", .{ .path = dir_b, .depth = 3, .cd_omega = 0.15, .cd_ref = .first });
    try testing.expect(!std.mem.eql(u8, ns0, launchNamespace(&b5, "/models/base").?));

    // Partial CLI override without --loop (path == "") produces non-null namespace when depth != 1 or cd_* set.
    setLaunch("/models/base", .{ .depth = 3 });
    const ns_partial = launchNamespace(&b6, "/models/base") orelse return error.TestUnexpectedResult;
    try testing.expect(std.mem.startsWith(u8, ns_partial, "loop-launch-"));
    setLaunch("/models/base", .{ .cd_omega = 0.2 });
    try testing.expect(launchNamespace(&b6, "/models/base") != null);

    // Weights size change with unchanged mtime moves namespace.
    setLaunch("/models/base", .{ .path = dir_a, .depth = 3, .cd_omega = 0.15, .cd_ref = .first });
    const orig_mtime = blk: {
        const f0 = try tmp.dir.openFile(io, "a/loop_adapter_mlx.safetensors", .{ .mode = .read_only });
        defer f0.close(io);
        break :blk (try f0.stat(io)).mtime;
    };
    try tmp.dir.writeFile(io, .{ .sub_path = "a/loop_adapter_mlx.safetensors", .data = "aaaaaa" });
    {
        const f_sz = try tmp.dir.openFile(io, "a/loop_adapter_mlx.safetensors", .{ .mode = .read_write });
        defer f_sz.close(io);
        try f_sz.setTimestamps(io, .{ .modify_timestamp = .{ .new = orig_mtime } });
    }
    const ns_resized = launchNamespace(&b7, "/models/base") orelse return error.TestUnexpectedResult;
    try testing.expect(!std.mem.eql(u8, ns0, ns_resized));

    // Rewritten weights file at same path + same size with updated mtime moves namespace.
    try tmp.dir.writeFile(io, .{ .sub_path = "a/loop_adapter_mlx.safetensors", .data = "bbbbbb" });
    const f = try tmp.dir.openFile(io, "a/loop_adapter_mlx.safetensors", .{ .mode = .read_write });
    defer f.close(io);
    const st = try f.stat(io);
    try f.setTimestamps(io, .{ .modify_timestamp = .{ .new = .{ .nanoseconds = st.mtime.nanoseconds + std.time.ns_per_s } } });
    try testing.expect(!std.mem.eql(u8, ns_resized, launchNamespace(&b8, "/models/base").?));
}

test "loop_launch: off flag suppresses namespace" {
    defer setLaunch("", .{});
    var buf: [64]u8 = undefined;

    // Absent launch -> null.
    try testing.expect(launchNamespace(&buf, "/models/base") == null);

    // Inactive empty config -> null.
    setLaunch("/models/base", .{});
    try testing.expect(launchNamespace(&buf, "/models/base") == null);

    // Explicit off -> null.
    setLaunch("/models/base", .{ .path = "/abs/loop", .off = true, .depth = 3 });
    try testing.expect(launchNamespace(&buf, "/models/base") == null);

    // depth == 1 -> null.
    setLaunch("/models/base", .{ .path = "/abs/loop", .off = false, .depth = 1 });
    try testing.expect(launchNamespace(&buf, "/models/base") == null);

    // Different model_dir -> null even when base is active.
    setLaunch("/models/base", .{ .path = "/abs/loop", .off = false, .depth = 3 });
    try testing.expect(launchNamespace(&buf, "/models/base") != null);
    try testing.expect(launchNamespace(&buf, "/models/other") == null);
}

test "loop_launch: resolveLoopSpec precedence, partial CLI overrides, relative settings paths, and auto-detect" {
    const io = std.Io.Threaded.global_single_threaded.io();
    const a = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const root = pbuf[0..try tmp.dir.realPath(io, &pbuf)];

    try tmp.dir.createDirPath(io, "model/loop");
    try tmp.dir.createDirPath(io, "model/alt_loop");
    try tmp.dir.createDirPath(io, "cli_loop");
    try tmp.dir.createDirPath(io, "plain_model");
    try tmp.dir.writeFile(io, .{ .sub_path = "model/loop/loop_adapter_mlx.json", .data = "{}" });

    const model_dir = try std.fs.path.join(a, &.{ root, "model" });
    defer a.free(model_dir);
    const plain_dir = try std.fs.path.join(a, &.{ root, "plain_model" });
    defer a.free(plain_dir);
    const cli_dir = try std.fs.path.join(a, &.{ root, "cli_loop" });
    defer a.free(cli_dir);
    const expected_auto = try std.fs.path.join(a, &.{ model_dir, "loop" });
    defer a.free(expected_auto);
    const expected_alt = try std.fs.path.join(a, &.{ model_dir, "alt_loop" });
    defer a.free(expected_alt);

    // 1. Auto-detect <model>/loop/loop_adapter_mlx.json
    {
        var spec = (try resolveLoopSpec(a, null, "", model_dir)) orelse return error.TestUnexpectedResult;
        defer spec.deinit(a);
        try testing.expectEqualStrings(expected_auto, spec.path);
        try testing.expectEqual(@as(?u32, null), spec.depth);
    }

    // 2. Plain model with no sidecar -> null even with partial CLI overrides.
    try testing.expect((try resolveLoopSpec(a, .{ .depth = 3, .cd_omega = 0.2 }, "", plain_dir)) == null);

    // 3. Partial CLI overrides apply over auto-detect when --loop is omitted.
    {
        var spec = (try resolveLoopSpec(a, .{ .depth = 2, .cd_omega = 0.25, .cd_ref = .prev }, "", model_dir)) orelse return error.TestUnexpectedResult;
        defer spec.deinit(a);
        try testing.expectEqualStrings(expected_auto, spec.path);
        try testing.expectEqual(@as(?u32, 2), spec.depth);
        try testing.expectEqual(@as(?f32, 0.25), spec.cd_omega);
        try testing.expectEqual(@as(?CdRef, .prev), spec.cd_ref);
    }

    // 4. Relative path in model-settings.json resolves against model_dir and beats auto-detect; CLI partial overrides win.
    {
        const settings = "{\"loop\":\"alt_loop\",\"loop_depth\":2,\"loopcd\":{\"omega\":0.1,\"ref\":\"prev\"}}";
        var s1 = (try resolveLoopSpec(a, null, settings, model_dir)) orelse return error.TestUnexpectedResult;
        defer s1.deinit(a);
        try testing.expectEqualStrings(expected_alt, s1.path);
        try testing.expectEqual(@as(?u32, 2), s1.depth);
        try testing.expectEqual(@as(?f32, 0.1), s1.cd_omega);
        try testing.expectEqual(@as(?CdRef, .prev), s1.cd_ref);

        var s2 = (try resolveLoopSpec(a, .{ .depth = 3, .cd_omega = 0.15 }, settings, model_dir)) orelse return error.TestUnexpectedResult;
        defer s2.deinit(a);
        try testing.expectEqualStrings(expected_alt, s2.path);
        try testing.expectEqual(@as(?u32, 3), s2.depth);
        try testing.expectEqual(@as(?f32, 0.15), s2.cd_omega);
        try testing.expectEqual(@as(?CdRef, .prev), s2.cd_ref);
    }

    // 5. settings "loop": "off" / false suppress auto-detect; "auto" falls back; "/abs/path" stays verbatim; CLI --loop beats settings "off".
    try testing.expect((try resolveLoopSpec(a, null, "{\"loop\":\"off\"}", model_dir)) == null);
    try testing.expect((try resolveLoopSpec(a, null, "{\"loop\":false}", model_dir)) == null);
    {
        var s_auto = (try resolveLoopSpec(a, null, "{\"loop\":\"auto\"}", model_dir)) orelse return error.TestUnexpectedResult;
        defer s_auto.deinit(a);
        try testing.expectEqualStrings(expected_auto, s_auto.path);
    }
    {
        var s_abs = (try resolveLoopSpec(a, null, "{\"loop\":\"/abs/loop/dir\"}", model_dir)) orelse return error.TestUnexpectedResult;
        defer s_abs.deinit(a);
        try testing.expectEqualStrings("/abs/loop/dir", s_abs.path);
    }
    {
        var spec = (try resolveLoopSpec(a, .{ .path = cli_dir }, "{\"loop\":\"off\"}", model_dir)) orelse return error.TestUnexpectedResult;
        defer spec.deinit(a);
        try testing.expectEqualStrings(cli_dir, spec.path);
    }

    // 6. CLI --loop off beats settings and auto-detect.
    try testing.expect((try resolveLoopSpec(a, .{ .off = true }, "{\"loop\":\"alt_loop\",\"loop_depth\":3}", model_dir)) == null);

    // 7. depth == 1 still returns spec for sidecar validation.
    {
        var spec = (try resolveLoopSpec(a, .{ .depth = 1 }, "", model_dir)) orelse return error.TestUnexpectedResult;
        defer spec.deinit(a);
        try testing.expectEqual(@as(?u32, 1), spec.depth);
    }

    // 8. loopcd string forms ("off", "hidden") and {"mode":"off"} alone.
    {
        var s_off = (try resolveLoopSpec(a, null, "{\"loopcd\":\"off\"}", model_dir)) orelse return error.TestUnexpectedResult;
        defer s_off.deinit(a);
        try testing.expectEqual(@as(?f32, 0.0), s_off.cd_omega);

        var s_hid = (try resolveLoopSpec(a, null, "{\"loopcd\":\"hidden\"}", model_dir)) orelse return error.TestUnexpectedResult;
        defer s_hid.deinit(a);
        try testing.expectEqual(@as(?f32, null), s_hid.cd_omega);
        try testing.expectEqual(@as(?CdRef, null), s_hid.cd_ref);

        var s_moff = (try resolveLoopSpec(a, null, "{\"loopcd\":{\"mode\":\"off\"}}", model_dir)) orelse return error.TestUnexpectedResult;
        defer s_moff.deinit(a);
        try testing.expectEqual(@as(?f32, 0.0), s_moff.cd_omega);
    }

    // 9. Invalid settings values (including empty loop, relative loop with empty model_dir, and "mode":"off" paired with omega/ref in either key order).
    try testing.expectError(error.InvalidLoopSetting, resolveLoopSpec(a, null, "{\"loop\":\"\"}", model_dir));
    try testing.expectError(error.InvalidLoopSetting, resolveLoopSpec(a, null, "{\"loop\":\"alt_loop\"}", ""));
    try testing.expectError(error.LoopDepthInvalid, resolveLoopSpec(a, null, "{\"loop_depth\":9}", model_dir));
    try testing.expectError(error.LoopDepthInvalid, resolveLoopSpec(a, null, "{\"loop_depth\":0}", model_dir));
    try testing.expectError(error.InvalidLoopCd, resolveLoopSpec(a, null, "{\"loopcd\":{\"omega\":-0.1}}", model_dir));
    try testing.expectError(error.InvalidLoopCd, resolveLoopSpec(a, null, "{\"loopcd\":{\"ref\":\"last\"}}", model_dir));
    try testing.expectError(error.InvalidLoopCd, resolveLoopSpec(a, null, "{\"loopcd\":{\"mode\":\"off\",\"omega\":0.2}}", model_dir));
    try testing.expectError(error.InvalidLoopCd, resolveLoopSpec(a, null, "{\"loopcd\":{\"omega\":0.2,\"mode\":\"off\"}}", model_dir));
    try testing.expectError(error.InvalidLoopCd, resolveLoopSpec(a, null, "{\"loopcd\":{\"mode\":\"off\",\"ref\":\"prev\"}}", model_dir));
    try testing.expectError(error.InvalidLoopCd, resolveLoopSpec(a, null, "{\"loopcd\":{\"ref\":\"first\",\"mode\":\"off\"}}", model_dir));
}

test "loop_launch: CLI flag parsers validate bounds and syntax" {
    try testing.expectEqual(@as(u32, 1), try parseDepth("1"));
    try testing.expectEqual(@as(u32, 8), try parseDepth("8"));
    try testing.expectError(error.LoopDepthInvalid, parseDepth("0"));
    try testing.expectError(error.LoopDepthInvalid, parseDepth("9"));
    try testing.expectError(error.LoopDepthInvalid, parseDepth("abc"));

    try testing.expectEqual(@as(f32, 0.0), try parseCdOmega("0"));
    try testing.expectEqual(@as(f32, 0.15), try parseCdOmega("0.15"));
    try testing.expectError(error.InvalidLoopCd, parseCdOmega("-0.1"));
    try testing.expectError(error.InvalidLoopCd, parseCdOmega("nan"));
    try testing.expectError(error.InvalidLoopCd, parseCdOmega("inf"));
    try testing.expectError(error.InvalidLoopCd, parseCdOmega("bad"));

    try testing.expectEqual(CdRef.first, try parseCdRef("first"));
    try testing.expectEqual(CdRef.prev, try parseCdRef("prev"));
    try testing.expectError(error.InvalidLoopCd, parseCdRef("last"));
    try testing.expectError(error.InvalidLoopCd, parseCdRef(""));
}
