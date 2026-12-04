//! A load's projection joins free their sources at the join (`sdk/blocks/linear/fused_rows.zig`): on real buffers, the
//! engine's tensor map holds row views of each join in place of the tensors it read, and a model keeps one copy of its
//! joined rows. Metal: the filter `load join` runs under the GPU lock.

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

test "load join: a qwen3_5 load's joins leave the map row views, and the MTP NAX trunk fingerprint reads the same" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const qwen3_5 = @import("../../plugins/qwen3_5/plugin.zig");
    const nax = @import("spec/mtp_nax_profile.zig");
    const a = testing.allocator;
    const io = testing.io;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const fx = try qwen3_5.conformanceFixture(arena.allocator());
    // The pack's projections at 4-bit, group 64: every one the fingerprint reads, so it answers true.
    const config_json = try std.fmt.allocPrint(arena.allocator(), "{{\"quantization\":{{\"group_size\":64,\"bits\":4}},{s}", .{fx.files[0].bytes[1..]});
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = config_json });
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = fx.files[1].bytes });
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = buf[0..try tmp.dir.realPath(io, &buf)];
    var cfg = try model_cfg.parseConfigFromJson(a, config_json);
    defer cfg.deinit(a);
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var w = try model_cfg.loadModelWeights(io, a, dir, &cfg, false);
    {
        var names: std.ArrayList([]const u8) = .empty;
        var it = w.map.keyIterator();
        while (it.next()) |k| if (std.mem.endsWith(u8, k.*, ".weight") and std.mem.indexOf(u8, k.*, "_proj") != null and std.mem.indexOf(u8, k.*, ".layers.") != null and mlx.mlx_array_ndim(w.get(k.*).?) == 2)
            try names.append(arena.allocator(), try arena.allocator().dupe(u8, k.*));
        for (names.items) |n| {
            var bf = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(bf);
            try mlx.check(mlx.mlx_astype(&bf, w.get(n).?, .bfloat16, s));
            var q = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(q);
            try mlx.check(mlx.mlx_quantize(&q, bf, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(4), "affine", .{}, s));
            const base = n[0 .. n.len - "weight".len];
            for ([_][]const u8{ "weight", "scales", "biases" }, 0..) |leaf, i| {
                var x = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_vector_array_get(&x, q, i));
                try mlx.check(mlx.mlx_array_eval(x));
                try w.put(try std.fmt.allocPrint(arena.allocator(), "{s}{s}", .{ base, leaf }), x);
            }
        }
    }
    var res = resident.Resident.adopt(w);
    defer res.deinit();
    // The prefix the loader keyed the pack's tensors under.
    const prefix = for ([_][]const u8{ "language_model.model", "model.language_model", "model" }) |p| {
        var nb: [96]u8 = undefined;
        if (res.weights.get(try std.fmt.bufPrint(&nb, "{s}.layers.0.mlp.up_proj.weight", .{p})) != null) break p;
    } else return error.NoLayerPrefix;
    const trunk: nax.TrunkSource = .{ .weights = .{ .w = &res.weights, .prefix = prefix } };
    try testing.expect(nax.trunkMatches(&cfg, trunk, false));
    var watched: [3][]const u8 = undefined;
    for (&watched, [_][]const u8{ "linear_attn.in_proj_z.weight", "mlp.up_proj.scales", "mlp.down_proj.weight" }) |*n, leaf| n.* = try std.fmt.allocPrint(arena.allocator(), "{s}.layers.0.{s}", .{ prefix, leaf });
    var before: [watched.len][*]const u8 = undefined;
    for (watched, &before) |n, *p| p.* = try dataOf(res.weights.get(n) orelse return error.MissingWeight);

    const files = [_]sdk.fixture.File{.{ .name = "config.json", .bytes = config_json }};
    const mem: sdk.fixture.MemDir = .{ .files = &files };
    const pd = mem.packDir();
    var parsed: abi.Parsed = .{};
    try testing.expect(qwen3_5.table.parse(&pd, .of(config_json), .{}, null, false, &parsed).isOk());
    defer qwen3_5.table.free_parsed(&parsed);
    const src = res.source();
    var why: abi.Verdict = .{};
    const m = qwen3_5.table.load(&.{ .model_dir = .of(dir), .dir = &pd, .parsed = &parsed, .stream = .{ .ctx = s.ctx }, .weights = &src }, &why) orelse return error.PluginLoad;
    defer qwen3_5.table.unload(m);
    // The joined tensors are row views of their joins now, the unjoined one is where it was.
    try testing.expect(try dataOf(res.weights.get(watched[0]).?) != before[0]);
    try testing.expect(try dataOf(res.weights.get(watched[1]).?) != before[1]);
    try testing.expectEqual(before[2], try dataOf(res.weights.get(watched[2]).?));
    try testing.expect(nax.trunkMatches(&cfg, trunk, false));
}

test "load join: a glm5_next load holds one copy of each KDA layer's q|k|v, the rows of its 4-way join" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const glm = @import("../../plugins/glm5_next/plugin.zig");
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
