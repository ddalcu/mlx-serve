//! A load's projection joins free their sources at the join (`sdk/blocks/linear/fused_rows.zig`): a model keeps one copy
//! of its joined rows. Metal: the filter `load join` runs under the GPU lock.

const std = @import("std");
const testing = std.testing;
const mlx = @import("../../mlx/ffi.zig");
const abi = @import("../../abi/plugin.zig");
const model_cfg = @import("../../sdk/config/model.zig");
const sdk = @import("../../sdk/root.zig");
const resident = @import("../../sdk/weights/resident.zig");
const kda_fixture = @import("../../sdk/bases/kda_hybrid/fixture.zig");

/// The buffer behind `x`, evaluated first (a row view evaluates onto its join's buffer, allocating nothing).
fn dataOf(x: mlx.mlx_array) ![*]const u8 {
    try mlx.check(mlx.mlx_array_eval(x));
    return mlx.mlx_array_data_uint8(x) orelse error.NoData;
}

test "load join: a glm5_next load holds one copy of each KDA layer's q|k|v, the rows of its 4-way join" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const glm = @import("plugin.zig");
    const kda_trunk = @import("../../sdk/bases/kda_hybrid/trunk.zig");
    const a = testing.allocator;
    const io = testing.io;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const files = try kda_fixture.glmFiles(arena.allocator(), 7);
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    for (files) |f| try tmp.dir.writeFile(io, .{ .sub_path = f.name, .data = f.bytes });
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = buf[0..try tmp.dir.realPath(io, &buf)];
    var cfg = try model_cfg.parseConfigLegacy(io, a, dir);
    defer cfg.deinit(a);
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var res = resident.Resident.adopt(try model_cfg.loadModelWeights(io, a, dir, &cfg, false));
    var res_live = true;
    defer if (res_live) res.deinit();
    const mem: sdk.fixture.MemDir = .{ .files = files };
    const pd = mem.packDir();
    var parsed: abi.Parsed = .{};
    try testing.expect(glm.table.parse(&pd, .of(files[0].bytes), .{}, null, false, &parsed).isOk());
    defer glm.table.free_parsed(&parsed);
    const src = res.source();
    var why: abi.Verdict = .{};
    const m = glm.table.load(&.{ .model_dir = .of(dir), .dir = &pd, .parsed = &parsed, .stream = .{ .ctx = s.ctx }, .weights = &src }, &why) orelse return error.PluginLoad;
    defer glm.table.unload(m);
    res.deinit();
    res_live = false;
    // A KDA layer's q|k|v rows: 3 x (2 heads x 128) over a 256 hidden, packed 8 a word.
    const C = 3 * kda_fixture.glm.HV * kda_fixture.glm.DK;
    const cols = kda_fixture.glm.H / 8;
    const tm: *kda_trunk.Model = @ptrCast(@alignCast(m));
    var copies: usize = 0;
    for (tm.owned.items) |x| {
        if (mlx.mlx_array_dtype(x) != .uint32 or !std.mem.eql(c_int, mlx.getShape(x), &.{ C, cols })) continue;
        const p = try dataOf(x);
        // A view of a join: a wider array of the model's own starts at the same address.
        const viewed = for (tm.owned.items) |y| {
            const sh = mlx.getShape(y);
            if (sh.len == 2 and sh[0] > C and sh[1] == cols and mlx.mlx_array_dtype(y) == .uint32 and try dataOf(y) == p) break true;
        } else false;
        if (!viewed) copies += 1;
    }
    try testing.expectEqual(@as(usize, 0), copies);
}
