//! Shared CLI/settings types and precedence resolver for looped-depth adapters (`CdRef`, `LaunchConfig`, `LoopSpec`).
//! Strictly free of MLX and `Shared` (`@import("root")`), so plugin `config.zig` closure checks stay green.

const std = @import("std");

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

pub const Forwarded = struct {
    cli: ?LaunchConfig = null,
    model_dir: []const u8 = "",
};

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

pub fn trimSlash(p: []const u8) []const u8 {
    var s = p;
    while (s.len > 1 and s[s.len - 1] == '/') s = s[0 .. s.len - 1];
    return s;
}

/// Extract optional `"model_dir"` and host-forwarded `"cli_loop"` from `settings_json`.
/// Borrowed slices live in `arena_alloc`.
pub fn parseForwarded(arena_alloc: std.mem.Allocator, settings_json: []const u8) !Forwarded {
    if (settings_json.len == 0) return .{};
    const doc = std.json.parseFromSliceLeaky(std.json.Value, arena_alloc, settings_json, .{}) catch return error.InvalidLoopSetting;
    if (doc != .object) return error.InvalidLoopSetting;
    const obj = doc.object;
    var out: Forwarded = .{};
    if (obj.get("model_dir")) |mv| if (mv == .string) {
        out.model_dir = mv.string;
    };
    if (obj.get("cli_loop")) |cv| {
        if (cv != .object) return error.InvalidLoopSetting;
        const co = cv.object;
        var cli: LaunchConfig = .{};
        if (co.get("path")) |pv| if (pv == .string) {
            cli.path = pv.string;
        };
        if (co.get("off")) |ov| if (ov == .bool) {
            cli.off = ov.bool;
        };
        if (co.get("depth")) |dv| if (dv == .integer) {
            if (dv.integer < 1 or dv.integer > 8) return error.LoopDepthInvalid;
            cli.depth = @intCast(dv.integer);
        };
        if (co.get("cd_omega")) |wv| {
            const w: f32 = switch (wv) {
                .float => |f| @floatCast(f),
                .integer => |i| @floatFromInt(i),
                else => return error.InvalidLoopCd,
            };
            if (!std.math.isFinite(w) or w < 0) return error.InvalidLoopCd;
            cli.cd_omega = w;
        }
        if (co.get("cd_ref")) |rv| {
            if (rv != .string) return error.InvalidLoopCd;
            cli.cd_ref = try parseCdRef(rv.string);
        }
        out.cli = cli;
    }
    return out;
}

/// Return whether CLI or settings explicitly disabled loop auto-detection.
pub fn isExplicitlyOff(cli: ?LaunchConfig, settings_json: []const u8) !bool {
    if (cli) |c| if (c.off) return true;
    const cli_path = if (cli) |c| c.path else "";
    if (cli_path.len > 0) return false;
    if (settings_json.len == 0) return false;
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const doc = std.json.parseFromSliceLeaky(std.json.Value, arena.allocator(), settings_json, .{}) catch return error.InvalidLoopSetting;
    if (doc != .object) return error.InvalidLoopSetting;
    if (doc.object.get("loop")) |lv| switch (lv) {
        .bool => |b| return !b,
        .string => |s| return std.mem.eql(u8, s, "off"),
        else => {},
    };
    return false;
}

pub const LoopOverrides = struct {
    off: bool = false,
    settings_path: ?[]const u8 = null,
    depth: ?u32 = null,
    cd_omega: ?f32 = null,
    cd_ref: ?CdRef = null,
};

/// Parse `"loop"`, `"loop_depth"`, `"loopcd"` from `settings_json` and merge `cli` on top.
pub fn parseSettingsAndCli(
    aa: std.mem.Allocator,
    cli: ?LaunchConfig,
    settings_json: []const u8,
) !LoopOverrides {
    if (cli) |c| if (c.off) return .{ .off = true };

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
    return .{
        .off = settings_off and cli_path.len == 0,
        .settings_path = settings_path,
        .depth = (if (cli) |c| c.depth else null) orelse settings_depth,
        .cd_omega = (if (cli) |c| c.cd_omega else null) orelse settings_omega,
        .cd_ref = (if (cli) |c| c.cd_ref else null) orelse settings_ref,
    };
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
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();

    const parsed = try parseSettingsAndCli(aa, cli, settings_json);
    if (parsed.off) return null;

    const cli_path = if (cli) |c| c.path else "";
    const resolved_path: []u8 = if (cli_path.len > 0)
        try allocator.dupe(u8, cli_path)
    else if (parsed.settings_path) |sp| blk: {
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

    return .{
        .path = resolved_path,
        .depth = parsed.depth,
        .cd_omega = parsed.cd_omega,
        .cd_ref = parsed.cd_ref,
        .owned_path = resolved_path,
    };
}
