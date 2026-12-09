//! DeepSeek-V4.1's image hooks through the engine's media adapter (`PluginMedia`), as a request runs them: its
//! `prepare` answers with host bytes (float32, a row per ViT grid cell), and the tower must receive them as the pixels
//! the release's processor made. A separate file: the engine is outside the plugin's -Dunits closure.

const std = @import("std");
const testing = std.testing;
const abi = @import("../../abi/plugin.zig");
const mlx = @import("../../mlx/ffi.zig");
const PluginMedia = @import("../../engines/mlx/plugin/media.zig").PluginMedia;
const config = @import("config.zig");
const media = @import("media.zig");
const vision = @import("vision.zig");

/// Stands in for the tower: records the pixels it is handed, then answers the image's span, one row per position.
const Tower = struct {
    var want: []const u8 = &.{};
    var calls: usize = 0;
    var grid: [3]u32 = .{ 0, 0, 0 };
    var dtype: ?mlx.mlx_dtype = null;
    var shape: [2]c_int = .{ 0, 0 };
    var same: bool = false;

    fn tower(_: *anyopaque, item: *const abi.MediaItem, out: *abi.Array) callconv(.c) abi.Verdict {
        calls += 1;
        grid = item.grid;
        const x: mlx.mlx_array = .{ .ctx = item.pixels.ctx };
        if (x.ctx == null) return abi.Verdict.refuse(.failed, "the tower got no pixels");
        if (mlx.mlx_array_ndim(x) != 2 or mlx.mlx_array_eval(x) != 0) return abi.Verdict.refuse(.failed, "the pixels are not rows");
        const dt = mlx.mlx_array_dtype(x);
        dtype = dt;
        shape = .{ mlx.mlx_array_shape(x)[0], mlx.mlx_array_shape(x)[1] };
        const data = if (dt == .float32) mlx.mlx_array_data_float32(x) else null;
        if (data) |d| same = std.mem.eql(u8, std.mem.sliceAsBytes(d[0..mlx.mlx_array_size(x)]), want);
        const zero: [1024]f32 = @splat(0);
        if (item.rows > zero.len) return abi.Verdict.refuse(.failed, "a span past the release's token budget");
        out.* = .{ .ctx = mlx.mlx_array_new_data(&zero, &[_]c_int{ @intCast(item.rows), 1 }, 2, .float32).ctx };
        return .ok;
    }
};

test "deepseek_v41 media: an image's host-byte pixels reach the tower through PluginMedia, a float32 row per grid cell" {
    // The release's processor: patch 14, downsample 3, 1,024 image tokens, 295,936 minimum pixels, no ratio cap.
    var c: config.Config = .{ .image_token_id = 7, .vision_patch_size = 14, .dv_downsample = 3, .dv_max_image_tokens = 1024, .dv_min_pixels = 295936, .dv_max_wh_ratio = 0 };
    var p: abi.Parsed = .{ .private = &c };
    p.placeholder_ids.image = c.image_token_id;
    const hooks: abi.MediaHooks = .{ .tower = &Tower.tower, .prepare = &media.prepare, .placeholder_rows = &media.placeholderRows };
    var model: u8 = 0;
    var pm: PluginMedia = .{ .hooks = &hooks, .model = &model, .parsed = &p, .a = testing.allocator };
    defer pm.deinit();

    // A 64 x 48 image, scaled up to the minimum pixels and letterboxed as the processor does.
    var rgb: [64 * 48 * 3]u8 = undefined;
    for (&rgb, 0..) |*v, i| v.* = @truncate(i * 7);
    const px = try vision.preprocess(testing.allocator, &rgb, 48, 64, c.vision_patch_size, c.dv_downsample, c.dv_max_image_tokens, c.dv_min_pixels, c.dv_max_wh_ratio);
    defer testing.allocator.free(px.bytes);
    Tower.want = px.bytes;
    Tower.calls = 0;

    const rows = try pm.encode(.{ .kind = .image, .rgb = .of(&rgb), .width = 64, .height = 48, .frames = 1 }, 1, 0, null);
    defer _ = mlx.mlx_array_free(rows);
    try testing.expectEqual(@as(usize, 1), Tower.calls);
    try testing.expectEqual([3]u32{ 1, px.grid_h, px.grid_w }, Tower.grid);
    try testing.expectEqual(@as(?mlx.mlx_dtype, .float32), Tower.dtype);
    try testing.expectEqual([2]c_int{ @intCast(px.grid_h * px.grid_w), 3 * 14 * 14 }, Tower.shape);
    try testing.expect(Tower.same);

    // The tower's rows and the placeholder run are the image's span.
    const span = media.spanRows(&c, px.grid_h, px.grid_w);
    try testing.expectEqual(@as(usize, 3), mlx.mlx_array_ndim(rows));
    try testing.expectEqual(@as(c_int, @intCast(span)), mlx.mlx_array_shape(rows)[1]);
    const run = pm.run(1).?;
    try testing.expectEqual(span, run.len);
    for (run) |id| try testing.expectEqual(c.image_token_id, id);
}
