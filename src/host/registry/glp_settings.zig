//! A model's GLP vector in `~/.mlx-serve/model-settings.json`: `"glp": {"path", "alpha"?, "enabled"?}`. The app edits
//! that file; a load reads it here and arms the model unless `"enabled": false`.
const std = @import("std");
const log = @import("../../sdk/util/log.zig");
const model_settings = @import("model_settings.zig");
const glp = @import("../../sdk/weights/glp.zig");

/// The vector the model's saved settings arm it with, at their alpha (else the file's own); null when they name none
/// or disable it (`"enabled": false`). One that cannot be read refuses the load by name: an enabled vector is never
/// silently skipped.
pub fn savedArm(model_dir: []const u8, io: std.Io, allocator: std.mem.Allocator) !?glp.Armed {
    var settings = model_settings.settingsForPack(allocator, io, model_dir);
    defer settings.deinit(allocator);
    const raw = settings.glp orelse return null;
    const parsed = std.json.parseFromSlice(struct { path: []const u8, alpha: ?f32 = null, enabled: bool = true }, allocator, raw, .{ .ignore_unknown_fields = true }) catch {
        log.err("[glp] {s}: its saved GLP vector is malformed; fix or remove it in Model Settings\n", .{model_dir});
        return error.GlpUnsupported;
    };
    defer parsed.deinit();
    if (!parsed.value.enabled) return null;
    const v = try allocator.create(glp.Vector);
    errdefer allocator.destroy(v);
    var why: [512]u8 = undefined;
    v.* = glp.read(allocator, io, parsed.value.path, &why) catch |e| {
        if (e == error.OutOfMemory) return error.OutOfMemory;
        log.err("[glp] {s}: its saved vector cannot apply: {s}; fix or remove it in Model Settings\n", .{ model_dir, std.mem.sliceTo(&why, 0) });
        return error.GlpUnsupported;
    };
    v.allocator = allocator;
    return .{ .vector = v, .alpha = parsed.value.alpha orelse v.alpha_default };
}

// ── tests ──

const testing = std.testing;
const glp_file = @import("../../sdk/testing/glp_file.zig");
const env = @import("../../env.zig");

test "savedArm: a model's saved vector arms its load at the saved alpha; none arms nothing; one that cannot be read refuses" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = testing.io;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var root: [std.fs.max_path_bytes]u8 = undefined;
    const dir = try a.dupe(u8, root[0..try tmp.dir.realPath(io, &root)]);
    try tmp.dir.writeFile(io, .{ .sub_path = "v.gguf", .data = try glp_file.vector(a, "v", &.{ 1, 2 }, 4, 1) });
    try tmp.dir.createDirPath(io, ".mlx-serve");
    const saved = env.override(.HOME, (try a.dupeSentinel(u8, dir, 0)).ptr);
    defer saved.restore();
    const file = ".mlx-serve/model-settings.json";
    try tmp.dir.writeFile(io, .{ .sub_path = file, .data = try std.fmt.allocPrint(a, "{{\"{s}\":{{\"glp\":{{\"path\":\"{s}/v.gguf\",\"alpha\":1.5}}}}}}", .{ dir, dir }) });
    const armed = (try savedArm(dir, io, a)).?;
    try testing.expectEqual(@as(f32, 1.5), armed.alpha);
    try testing.expectEqualSlices(u32, &.{ 1, 2 }, armed.vector.layers);
    try tmp.dir.writeFile(io, .{ .sub_path = file, .data = try std.fmt.allocPrint(a, "{{\"{s}\":{{\"glp\":{{\"path\":\"{s}/v.gguf\",\"alpha\":1.5,\"enabled\":false}}}}}}", .{ dir, dir }) });
    try testing.expect((try savedArm(dir, io, a)) == null);
    try tmp.dir.writeFile(io, .{ .sub_path = file, .data = try std.fmt.allocPrint(a, "{{\"{s}\":{{\"glp\":{{\"path\":\"{s}/gone.gguf\",\"enabled\":false}}}}}}", .{ dir, dir }) });
    try testing.expect((try savedArm(dir, io, a)) == null);
    try tmp.dir.writeFile(io, .{ .sub_path = file, .data = try std.fmt.allocPrint(a, "{{\"{s}\":{{\"glp\":{{\"path\":\"{s}/gone.gguf\"}}}}}}", .{ dir, dir }) });
    try testing.expectError(error.GlpUnsupported, savedArm(dir, io, a));
    try tmp.dir.writeFile(io, .{ .sub_path = file, .data = "{}" });
    try testing.expect((try savedArm(dir, io, a)) == null);
}
