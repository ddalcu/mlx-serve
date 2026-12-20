//! The MLX pack source (`streamed/mlx_pack.zig`, `Streamed.openPack`) over a tiny two-shard pack: every routed expert's
//! nine parts, as the slot rows hold them after a fetch, equal the tensors `mlx_load_safetensors` reads, for experts
//! stacked on axis 0 and one tensor per expert, at two affine widths, with evictions; the bill counts the slot rows,
//! not the experts; a truncated or malformed shard is refused by name. Owns tests and the pack writer.

const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const ops = @import("../../../mlx/ops.zig");
const fixture = @import("../../bases/proof/fixture.zig");
const streamed = @import("../streamed.zig");
const expert_io = @import("expert/io.zig");

const testing = std.testing;

fn waitSpecLanded(n: usize) !void {
    const deadline = std.Io.Clock.awake.now(testing.io).toNanoseconds() + 2 * std.time.ns_per_s;
    while (true) {
        var st: [expert_io.spec_state_w * expert_io.max_spec]i64 = @splat(0);
        const slots: usize = @intCast(@max(0, expert_io.test_abi.abi.q3ld_spec_state(&st)));
        var landed: usize = 0;
        for (0..slots) |i| if (st[i * expert_io.spec_state_w] == 3) {
            landed += 1;
        };
        if (landed >= n) return;
        if (std.Io.Clock.awake.now(testing.io).toNanoseconds() >= deadline) return error.TestUnexpectedResult;
        testing.io.sleep(.fromMilliseconds(1), .awake) catch {};
    }
}

pub const E = 6;
const H: c_int = 128;
const I: c_int = 64;
const shard_names = [2][]const u8{ "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors" };
const projs = [_][]const u8{ "gate_proj", "up_proj", "down_proj" };
const parts = [_][]const u8{ "weight", "scales", "biases" };

/// A two-shard pack in `dir`: layer 0's experts stacked, 4-bit group 64 (gate and up in the first shard, down in the
/// second); layer 1's one tensor per expert, 8-bit group 32, in the second; a shared expert and an MTP head's experts
/// beside them (neither routed here). The index names every tensor's shard.
pub fn writePack(dir: []const u8) !void {
    const a = testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const ar = arena.allocator();
    var shards = [2]fixture.Pack{ fixture.Pack.init(0x5a1), fixture.Pack.init(0x5a2) };
    defer for (&shards) |*p| p.deinit();
    var index: std.Io.Writer.Allocating = .init(ar);
    try index.writer.writeAll("{\"metadata\":{},\"weight_map\":{");
    var first = true;
    const W = struct {
        fn put(sh: *fixture.Pack, idx: *std.Io.Writer, fst: *bool, file: []const u8, base: []const u8, shape: []const c_int, bits: c_int, gs: c_int) !void {
            try sh.affine(base, shape, bits, gs);
            for (parts) |part| {
                try idx.print("{s}\"{s}.{s}\":\"{s}\"", .{ if (fst.*) "" else ",", base, part, file });
                fst.* = false;
            }
        }
    };
    for (projs, 0..) |proj, pi| {
        const s: usize = if (pi == 2) 1 else 0;
        const shape: [3]c_int = if (pi == 2) .{ E, H, I } else .{ E, I, H };
        try W.put(&shards[s], &index.writer, &first, shard_names[s], try std.fmt.allocPrint(ar, "model.layers.0.mlp.switch_mlp.{s}", .{proj}), &shape, 4, 64);
        try W.put(&shards[0], &index.writer, &first, shard_names[0], try std.fmt.allocPrint(ar, "mtp.layers.0.mlp.switch_mlp.{s}", .{proj}), &shape, 4, 64);
        try W.put(&shards[0], &index.writer, &first, shard_names[0], try std.fmt.allocPrint(ar, "model.layers.0.mlp.shared_expert.{s}", .{proj}), shape[1..], 4, 64);
        for (0..E) |e| try W.put(&shards[1], &index.writer, &first, shard_names[1], try std.fmt.allocPrint(ar, "model.layers.1.mlp.experts.{d}.{s}", .{ e, proj }), shape[1..], 8, 32);
    }
    try index.writer.writeAll("}}");
    const io = std.Io.Threaded.global_single_threaded.io();
    var d = try std.Io.Dir.openDirAbsolute(io, dir, .{});
    defer d.close(io);
    try d.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = index.written() });
    const meta = mlx.mlx_map_string_to_string_new();
    defer _ = mlx.mlx_map_string_to_string_free(meta);
    for (shards, shard_names) |p, name| {
        const file = try std.fmt.allocPrintSentinel(ar, "{s}/{s}", .{ dir, name }, 0);
        try mlx.check(mlx.mlx_save_safetensors(file.ptr, p.map, meta));
    }
}

/// A one-shard DeepSeek V4 pack in `dir` as its release ships the experts: two routed layers, MXFP4 (`w1`/`w3`/`w2`
/// weight and E8M0 scales, no biases), stacked on axis 0, and a shared expert beside them (not routed).
fn writeMxPack(dir: []const u8) !void {
    var p = fixture.Pack.init(0x5a3);
    defer p.deinit();
    var buf: [128]u8 = undefined;
    for (0..2) |layer| for ([_][]const u8{ "w1", "w3", "w2" }, 0..) |w, pi| {
        const shape: [3]c_int = if (pi == 2) .{ E, H, I } else .{ E, I, H };
        try p.quantize(try std.fmt.bufPrint(&buf, "language_model.layers.{d}.ffn.experts.{s}", .{ layer, w }), &shape, "mxfp4", 4, 32);
        try p.quantize(try std.fmt.bufPrint(&buf, "language_model.layers.{d}.ffn.shared_experts.{s}", .{ layer, w }), shape[1..], "mxfp4", 4, 32);
    };
    var nb: [600]u8 = undefined;
    const meta = mlx.mlx_map_string_to_string_new();
    defer _ = mlx.mlx_map_string_to_string_free(meta);
    try mlx.check(mlx.mlx_save_safetensors(try std.fmt.bufPrintSentinel(&nb, "{s}/model.safetensors", .{dir}, 0), p.map, meta));
}

/// The pack's tensors as MLX reads them, every shard in one map.
const Loaded = struct {
    maps: [2]mlx.mlx_map_string_to_array,

    fn init(dir: []const u8) !Loaded {
        var l: Loaded = undefined;
        const s = mlx.mlx_default_cpu_stream_new();
        defer _ = mlx.mlx_stream_free(s);
        for (&l.maps, shard_names) |*m, name| {
            var buf: [600]u8 = undefined;
            m.* = mlx.mlx_map_string_to_array_new();
            const meta = mlx.mlx_map_string_to_string_new();
            defer _ = mlx.mlx_map_string_to_string_free(meta);
            var mt = meta;
            try mlx.check(mlx.mlx_load_safetensors(m, &mt, try std.fmt.bufPrintSentinel(&buf, "{s}/{s}", .{ dir, name }, 0), s));
        }
        return l;
    }

    fn deinit(l: *Loaded) void {
        for (l.maps) |m| _ = mlx.mlx_map_string_to_array_free(m);
    }

    /// Expert `e`'s component `c` of routed layer `layer` (`[out, cols]`), owned by `g`.
    fn part(l: *const Loaded, g: *ops.Graph, layer: usize, e: usize, c: usize) !mlx.mlx_array {
        var nb: [128]u8 = undefined;
        const name = if (layer == 0)
            try std.fmt.bufPrintSentinel(&nb, "model.layers.0.mlp.switch_mlp.{s}.{s}", .{ projs[c / 3], parts[c % 3] }, 0)
        else
            try std.fmt.bufPrintSentinel(&nb, "model.layers.1.mlp.experts.{d}.{s}.{s}", .{ e, projs[c / 3], parts[c % 3] }, 0);
        for (l.maps) |m| {
            var a = mlx.mlx_array_new();
            if (mlx.mlx_map_string_to_array_get(&a, m, name.ptr) != 0 or a.ctx == null) continue;
            const t = try g.adopt(a);
            return if (layer == 0) g.take(t, try g.fromSlice(u32, &.{@intCast(e)}, &.{1}), 0) else g.reshape(t, &.{ 1, ops.shape(t)[0], ops.shape(t)[1] });
        }
        return error.MissingWeight;
    }

    /// The bytes of every tensor whose name contains `needle`.
    fn bytes(l: *const Loaded, needles: []const []const u8) u64 {
        var n: u64 = 0;
        for (l.maps) |m| {
            const it = mlx.mlx_map_string_to_array_iterator_new(m);
            defer _ = mlx.mlx_map_string_to_array_iterator_free(it);
            var key: ?[*:0]const u8 = null;
            var v = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(v);
            while (mlx.mlx_map_string_to_array_iterator_next(&key, &v, it) == 0) {
                const k = std.mem.span(key.?);
                if (std.mem.startsWith(u8, k, "mtp.")) continue;
                for (needles) |nd| if (std.mem.indexOf(u8, k, nd) != null) {
                    n += mlx.mlx_array_size(v) * mlx.mlx_array_itemsize(v);
                    break;
                };
            }
        }
        return n;
    }
};

fn tmpPack(tmp: *testing.TmpDir, buf: []u8) ![]const u8 {
    const dir = buf[0..try tmp.dir.realPath(std.testing.io, buf)];
    try writePack(dir);
    return dir;
}

/// Every pair of `ids` (routed layer `layer`) as its slot holds it, against the pack's tensors.
fn expectFetched(sw: *streamed.Streamed, l: *const Loaded, layer: u32, ids: []const u16) !void {
    const r = sw.routedSource();
    const f = try r.math.trunk(r.ctx, layer, ids, &.{}).get();
    var g = ops.Graph.init(testing.allocator, fixture.stream());
    defer g.deinit();
    for (ids, f.kind, f.row) |e, k, row| {
        const bk = f.banks[k].?;
        const arrs = [_]mlx.mlx_array{ bk.gate.w, bk.gate.scales, bk.gate.biases, bk.up.w, bk.up.scales, bk.up.biases, bk.down.w, bk.down.scales, bk.down.biases };
        for (arrs, 0..) |arr, c| {
            const got = try g.take(arr, try g.fromSlice(u32, &.{row}, &.{1}), 0);
            try ops.expectBitEqual(got, try l.part(&g, layer, e, c));
        }
    }
    try r.settle();
}

// ── tests ──

test "mlx pack: a fetch's slot rows hold each expert's nine parts as the pack's tensors do, stacked and per expert, two widths, two shards, with evictions" {
    if (!streamed.built or mlx.noGpuBackend()) return error.SkipZigTest;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const dir = try tmpPack(&tmp, &buf);
    var l = try Loaded.init(dir);
    defer l.deinit();
    var sw = try streamed.Streamed.openPack(testing.allocator, dir, fixture.stream(), 2);
    defer sw.close();
    try testing.expectEqual(@as(?u32, 0), sw.layerOf("model.layers.0.mlp"));
    try testing.expectEqual(@as(?u32, 1), sw.layerOf("model.layers.1.mlp"));
    try testing.expectEqual(@as(?u32, null), sw.layerOf("mtp.layers.0.mlp"));
    const calls = [_][]const u16{ &.{ 0, 5, 3, 3, 1 }, &.{ 2, 4 }, &.{ 5, 0, 1, 2, 3, 4, 4 }, &.{1} };
    for (calls) |ids| for ([_]u32{ 0, 1 }) |layer| try expectFetched(&sw, &l, layer, ids);
    const st = sw.src.stats();
    try testing.expect(st.expert_cache_evictions > 0 and st.expert_cache_hits > 0);
}

test "mlx pack: an MXFP4 pack (DeepSeek V4's release experts) streams each expert's weight and E8M0 scales, no biases" {
    if (!streamed.built or mlx.noGpuBackend()) return error.SkipZigTest;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const dir = buf[0..try tmp.dir.realPath(std.testing.io, &buf)];
    try writeMxPack(dir);
    var map = mlx.mlx_map_string_to_array_new();
    defer _ = mlx.mlx_map_string_to_array_free(map);
    {
        const cpu = mlx.mlx_default_cpu_stream_new();
        defer _ = mlx.mlx_stream_free(cpu);
        var meta = mlx.mlx_map_string_to_string_new();
        defer _ = mlx.mlx_map_string_to_string_free(meta);
        var nb: [600]u8 = undefined;
        try mlx.check(mlx.mlx_load_safetensors(&map, &meta, try std.fmt.bufPrintSentinel(&nb, "{s}/model.safetensors", .{dir}, 0), cpu));
    }
    var sw = try streamed.Streamed.openPack(testing.allocator, dir, fixture.stream(), 2);
    defer sw.close();
    try testing.expectEqual(@as(?u32, 1), sw.layerOf("language_model.layers.1.ffn"));
    var g = ops.Graph.init(testing.allocator, fixture.stream());
    defer g.deinit();
    const r = sw.routedSource();
    for ([_][]const u16{ &.{ 0, 5, 3, 3, 1 }, &.{ 2, 4 }, &.{ 5, 0, 1, 2, 3, 4, 4 } }) |ids| for ([_]u32{ 0, 1 }) |layer| {
        const f = try r.math.trunk(r.ctx, layer, ids, &.{}).get();
        for (ids, f.kind, f.row) |e, k, row| {
            const bk = f.banks[k].?;
            for ([_]streamed.Proj{ bk.gate, bk.up, bk.down }, [_][]const u8{ "w1", "w3", "w2" }) |p, w| {
                try testing.expect(p.biases.ctx == null);
                for ([_]mlx.mlx_array{ p.w, p.scales }, [_][]const u8{ "weight", "scales" }) |arr, part| {
                    var nb: [128]u8 = undefined;
                    var want = mlx.mlx_array_new();
                    try testing.expectEqual(@as(c_int, 0), mlx.mlx_map_string_to_array_get(&want, map, try std.fmt.bufPrintSentinel(&nb, "language_model.layers.{d}.ffn.experts.{s}.{s}", .{ layer, w, part }, 0)));
                    const one = try g.take(try g.adopt(want), try g.fromSlice(u32, &.{e}, &.{1}), 0);
                    try ops.expectBitEqual(try g.take(arr, try g.fromSlice(u32, &.{row}, &.{1}), 0), one);
                }
            }
        }
        try r.settle();
    };
    const b = try streamed.Streamed.packBytes(testing.allocator, dir, .{ .rows = 2 });
    // A record is one expert's six parts: 4-bit words and one E8M0 scale per 32 weights, for gate, up and down.
    const rec: u64 = 3 * (@as(u64, @intCast(H * I)) / 2 + @as(u64, @intCast(H * I)) / 32);
    try testing.expectEqual(2 * E * rec, b.experts);
    try testing.expectEqual(2 * 2 * rec + 48 * rec, b.slots);
}

test "mlx pack: streaming bills the slot rows and drops the routed experts' bytes" {
    if (!streamed.built) return error.SkipZigTest;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const dir = try tmpPack(&tmp, &buf);
    var l = try Loaded.init(dir);
    defer l.deinit();
    const b = try streamed.Streamed.packBytes(testing.allocator, dir, .{ .rows = 2 });
    try testing.expectEqual(l.bytes(&.{ ".switch_mlp.", ".experts." }), b.experts);
    // A record is one expert's nine parts; each layer holds 2 rows, each geometry 48 transient rows.
    const rec0 = l.bytes(&.{"layers.0.mlp.switch_mlp."}) / E;
    const rec1 = l.bytes(&.{"layers.1.mlp.experts."}) / E;
    try testing.expectEqual(2 * (rec0 + rec1) + 48 * (rec0 + rec1), b.slots);
    try testing.expectEqual(b.slots, (try streamed.Streamed.packBytes(testing.allocator, dir, .{ .rows = 2 })).slots);
}

test "mlx pack: a truncated shard and a malformed header are refused by name" {
    if (!streamed.built) return error.SkipZigTest;
    const io = std.testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const dir = try tmpPack(&tmp, &buf);
    const whole = try tmp.dir.readFileAlloc(io, shard_names[1], testing.allocator, .unlimited);
    defer testing.allocator.free(whole);
    try tmp.dir.writeFile(io, .{ .sub_path = shard_names[1], .data = whole[0 .. whole.len - 100] });
    try testing.expectError(error.StreamedPackTruncated, streamed.Streamed.packBytes(testing.allocator, dir, .{ .rows = 2 }));
    var bad: [18]u8 = undefined;
    std.mem.writeInt(u64, bad[0..8], 10, .little);
    @memcpy(bad[8..], "not json!!");
    try tmp.dir.writeFile(io, .{ .sub_path = shard_names[1], .data = &bad });
    try testing.expectError(error.StreamedPackHeader, streamed.Streamed.packBytes(testing.allocator, dir, .{ .rows = 2 }));
}

test "mlx pack: a pack opened on a CPU stream is refused by name (its reads land behind Metal events)" {
    if (!streamed.built) return error.SkipZigTest;
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = std.testing.tmpDir(.{});
    defer td.cleanup();
    var buf: [512]u8 = undefined;
    const dir = buf[0..try td.dir.realPath(io, &buf)];
    try writePack(dir);
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    try std.testing.expectError(error.StreamedNeedsGpuStream, streamed.Streamed.openPack(std.testing.allocator, dir, s, 2));
}

test "mlx pack: three distinct expert geometries stream bit-exact and bill every geometry's scratch" {
    if (!streamed.built or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const dir = buf[0..try tmp.dir.realPath(std.testing.io, &buf)];
    var p = fixture.Pack.init(0x5a4);
    defer p.deinit();
    // Three layers with three distinct bit/group geometries (mirrors DeepSeek-V4.1 R205-T6).
    const specs = [3][2]struct { bits: c_int, gs: c_int }{
        .{ .{ .bits = 3, .gs = 64 }, .{ .bits = 3, .gs = 64 } },
        .{ .{ .bits = 2, .gs = 64 }, .{ .bits = 3, .gs = 64 } },
        .{ .{ .bits = 4, .gs = 64 }, .{ .bits = 4, .gs = 64 } },
    };
    var nb: [128]u8 = undefined;
    for (specs, 0..) |sp, layer| for ([_][]const u8{ "w1", "w3", "w2" }, 0..) |w, pi| {
        const shape: [3]c_int = if (pi == 2) .{ E, H, I } else .{ E, I, H };
        const q = if (pi == 2) sp[1] else sp[0];
        try p.affine(try std.fmt.bufPrint(&nb, "language_model.layers.{d}.ffn.experts.{s}", .{ layer, w }), &shape, q.bits, q.gs);
    };
    var file_buf: [600]u8 = undefined;
    const file = try std.fmt.bufPrintSentinel(&file_buf, "{s}/model.safetensors", .{dir}, 0);
    const meta = mlx.mlx_map_string_to_string_new();
    defer _ = mlx.mlx_map_string_to_string_free(meta);
    try mlx.check(mlx.mlx_save_safetensors(file.ptr, p.map, meta));

    var map = mlx.mlx_map_string_to_array_new();
    defer _ = mlx.mlx_map_string_to_array_free(map);
    {
        const cpu = mlx.mlx_default_cpu_stream_new();
        defer _ = mlx.mlx_stream_free(cpu);
        var mt = mlx.mlx_map_string_to_string_new();
        defer _ = mlx.mlx_map_string_to_string_free(mt);
        try mlx.check(mlx.mlx_load_safetensors(&map, &mt, file.ptr, cpu));
    }

    var sw = try streamed.Streamed.openPack(testing.allocator, dir, fixture.stream(), 2);
    defer sw.close();
    var g = ops.Graph.init(testing.allocator, fixture.stream());
    defer g.deinit();
    const r = sw.routedSource();
    // 5 distinct experts against 2 persistent rows forces transient spills across all three geometries.
    for ([_][]const u16{ &.{ 0, 5, 3, 1, 4 }, &.{ 2, 0, 4 } }) |ids| for (0..3) |layer| {
        const f = try r.math.trunk(r.ctx, @intCast(layer), ids, &.{}).get();
        for (ids, f.kind, f.row) |e, k, row| {
            const bk = f.banks[k].?;
            for ([_]streamed.Proj{ bk.gate, bk.up, bk.down }, [_][]const u8{ "w1", "w3", "w2" }) |pr, w| {
                for ([_]mlx.mlx_array{ pr.w, pr.scales, pr.biases }, parts) |arr, part| {
                    var want = mlx.mlx_array_new();
                    try testing.expectEqual(@as(c_int, 0), mlx.mlx_map_string_to_array_get(&want, map, try std.fmt.bufPrintSentinel(&nb, "language_model.layers.{d}.ffn.experts.{s}.{s}", .{ layer, w, part }, 0)));
                    const one = try g.take(try g.adopt(want), try g.fromSlice(u32, &.{e}, &.{1}), 0);
                    try ops.expectBitEqual(try g.take(arr, try g.fromSlice(u32, &.{row}, &.{1}), 0), one);
                }
            }
        }
        try r.settle();
    };

    const bill = try streamed.Streamed.packBytes(testing.allocator, dir, .{ .rows = 2 });
    var recs: u64 = 0;
    for (0..3) |layer| for ([_][]const u8{ "w1", "w3", "w2" }) |w| for (parts) |part| {
        var v = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(v);
        try testing.expectEqual(@as(c_int, 0), mlx.mlx_map_string_to_array_get(&v, map, try std.fmt.bufPrintSentinel(&nb, "language_model.layers.{d}.ffn.experts.{s}.{s}", .{ layer, w, part }, 0)));
        recs += mlx.mlx_array_size(v) * mlx.mlx_array_itemsize(v) / E;
    };
    try testing.expectEqual(E * recs, bill.experts);
    try testing.expectEqual((2 + 48) * recs, bill.slots);
}

test "mlx pack: F16 scale/bias packs convert on miss to BF16 bit-equal to MLX cast across hits and evictions" {
    // Bar: F16-scale packs convert only on miss (never double-convert on hit) and match MLX's F16->BF16 cast bit-for-bit.
    if (!streamed.built or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const ar = arena.allocator();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const dir = buf[0..try tmp.dir.realPath(testing.io, &buf)];

    var p = fixture.Pack.init(0x5f16);
    defer p.deinit();
    var prng = std.Random.DefaultPrng.init(0x5f16);
    for (projs, 0..) |proj, pi| {
        const shape: [3]c_int = if (pi == 2) .{ E, H, I } else .{ E, I, H };
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(shape[2])));
        const n_el: usize = @intCast(shape[0] * shape[1] * shape[2]);
        const vals = try ar.alloc(f16, n_el);
        for (vals) |*v| v.* = @floatCast(prng.random().floatNorm(f32) * scale);
        const d = mlx.mlx_array_new_data(vals.ptr, &shape, 3, .float16);
        defer _ = mlx.mlx_array_free(d);
        var triple = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(triple);
        try mlx.check(mlx.mlx_quantize(&triple, d, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(4), "affine", .{}, p.s));
        for (parts, 0..) |part, ci| {
            var arr = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(arr);
            try mlx.check(mlx.mlx_vector_array_get(&arr, triple, ci));
            try mlx.check(mlx.mlx_array_eval(arr));
            if (ci != 0) try testing.expectEqual(mlx.mlx_dtype.float16, mlx.mlx_array_dtype(arr));
            try p.put(try std.fmt.allocPrint(ar, "model.layers.0.mlp.switch_mlp.{s}.{s}", .{ proj, part }), arr);
        }
    }
    const meta = mlx.mlx_map_string_to_string_new();
    defer _ = mlx.mlx_map_string_to_string_free(meta);
    const file = try std.fmt.allocPrintSentinel(ar, "{s}/model.safetensors", .{dir}, 0);
    try mlx.check(mlx.mlx_save_safetensors(file.ptr, p.map, meta));

    const cpu = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(cpu);
    var ref_map = mlx.mlx_map_string_to_array_new();
    defer _ = mlx.mlx_map_string_to_array_free(ref_map);
    var mt = meta;
    try mlx.check(mlx.mlx_load_safetensors(&ref_map, &mt, file.ptr, cpu));

    var sw = try streamed.Streamed.openPack(testing.allocator, dir, fixture.stream(), 2);
    defer sw.close();
    const r = sw.routedSource();
    // Repeat ids across calls so both misses (converted in-place) and resident hits (must NOT re-convert) execute.
    for ([_][]const u16{ &.{ 0, 1 }, &.{ 0, 1 }, &.{ 2, 3 }, &.{ 0, 2 }, &.{ 4, 5 }, &.{ 4, 5 } }) |ids| {
        const f = try r.math.trunk(r.ctx, 0, ids, &.{}).get();
        var g = ops.Graph.init(testing.allocator, fixture.stream());
        defer g.deinit();
        for (ids, f.kind, f.row) |e, k, row| {
            const bk = f.banks[k].?;
            const arrs = [_]mlx.mlx_array{ bk.gate.w, bk.gate.scales, bk.gate.biases, bk.up.w, bk.up.scales, bk.up.biases, bk.down.w, bk.down.scales, bk.down.biases };
            for (arrs, 0..) |arr, c| {
                const got = try g.take(arr, try g.fromSlice(u32, &.{row}, &.{1}), 0);
                var nb: [128]u8 = undefined;
                const name = try std.fmt.bufPrintSentinel(&nb, "model.layers.0.mlp.switch_mlp.{s}.{s}", .{ projs[c / 3], parts[c % 3] }, 0);
                var raw = mlx.mlx_array_new();
                try testing.expectEqual(@as(c_int, 0), mlx.mlx_map_string_to_array_get(&raw, ref_map, name.ptr));
                const t = try g.take(try g.adopt(raw), try g.fromSlice(u32, &.{@intCast(e)}, &.{1}), 0);
                const want = if (c % 3 == 0) t else try g.astype(t, .bfloat16);
                try ops.expectBitEqual(got, want);
            }
        }
        try r.settle();
    }
    const st = sw.src.stats();
    try testing.expect(st.expert_cache_evictions > 0 and st.expert_cache_hits > 0);
}

test "mlx pack: mismatched weight/scales/biases shapes are refused by name" {
    // Bar: a short bias bank whose row count disagrees with weights/scales fails open-time validation with StreamedPackShape.
    if (!streamed.built) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const ar = arena.allocator();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const dir = buf[0..try tmp.dir.realPath(testing.io, &buf)];

    var p = fixture.Pack.init(0x5bad);
    defer p.deinit();
    for (projs, 0..) |proj, pi| {
        const shape: [3]c_int = if (pi == 2) .{ E, H, I } else .{ E, I, H };
        try p.affine(try std.fmt.allocPrint(ar, "model.layers.0.mlp.switch_mlp.{s}", .{proj}), &shape, 4, 64);
    }
    // Replace gate_proj.biases with a 1-row tensor ([E, 1, H/64]) that has a valid safetensors byte length.
    var short_b = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(short_b);
    const short_shape = [_]c_int{ E, 1, @divExact(H, 64) };
    try mlx.check(mlx.mlx_zeros(&short_b, &short_shape, 3, .bfloat16, p.s));
    try mlx.check(mlx.mlx_array_eval(short_b));
    try p.put("model.layers.0.mlp.switch_mlp.gate_proj.biases", short_b);

    const meta = mlx.mlx_map_string_to_string_new();
    defer _ = mlx.mlx_map_string_to_string_free(meta);
    const file = try std.fmt.allocPrintSentinel(ar, "{s}/model.safetensors", .{dir}, 0);
    try mlx.check(mlx.mlx_save_safetensors(file.ptr, p.map, meta));
    try testing.expectError(error.StreamedPackShape, streamed.Streamed.packBytes(testing.allocator, dir, .{ .rows = 2 }));

    // Equally mismatched scales AND biases: 3 cols does not divide the 16 packed u32 weight cols.
    var bad_s = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(bad_s);
    const bad_col_shape = [_]c_int{ E, I, 3 };
    try mlx.check(mlx.mlx_zeros(&bad_s, &bad_col_shape, 3, .bfloat16, p.s));
    try mlx.check(mlx.mlx_array_eval(bad_s));
    try p.put("model.layers.0.mlp.switch_mlp.gate_proj.scales", bad_s);
    try p.put("model.layers.0.mlp.switch_mlp.gate_proj.biases", bad_s);
    try mlx.check(mlx.mlx_save_safetensors(file.ptr, p.map, meta));
    try testing.expectError(error.StreamedPackShape, streamed.Streamed.packBytes(testing.allocator, dir, .{ .rows = 2 }));

    // Evenly dividing cols with an impossible affine u32-per-group ratio (16 / 16 = 1 < min 2).
    var bad_ratio = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(bad_ratio);
    const bad_ratio_shape = [_]c_int{ E, I, 16 };
    try mlx.check(mlx.mlx_zeros(&bad_ratio, &bad_ratio_shape, 3, .bfloat16, p.s));
    try mlx.check(mlx.mlx_array_eval(bad_ratio));
    try p.put("model.layers.0.mlp.switch_mlp.gate_proj.scales", bad_ratio);
    try p.put("model.layers.0.mlp.switch_mlp.gate_proj.biases", bad_ratio);
    try mlx.check(mlx.mlx_save_safetensors(file.ptr, p.map, meta));
    try testing.expectError(error.StreamedPackShape, streamed.Streamed.packBytes(testing.allocator, dir, .{ .rows = 2 }));

    // Ratio-valid (32 u32/group) yet undersized against in_dim=256 (implied gs=256): both preflight bill and openPack refuse.
    {
        var p2 = fixture.Pack.init(0x5bae);
        defer p2.deinit();
        const big_h: c_int = 256;
        const big_i: c_int = 128;
        for (projs, 0..) |proj, pi| {
            const shape: [3]c_int = if (pi == 2) .{ E, big_h, big_i } else .{ E, big_i, big_h };
            try p2.affine(try std.fmt.allocPrint(ar, "model.layers.0.mlp.switch_mlp.{s}", .{proj}), &shape, 4, 128);
        }
        var half_s = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(half_s);
        const half_shape = [_]c_int{ E, big_i, 1 };
        try mlx.check(mlx.mlx_zeros(&half_s, &half_shape, 3, .bfloat16, p2.s));
        try mlx.check(mlx.mlx_array_eval(half_s));
        try p2.put("model.layers.0.mlp.switch_mlp.gate_proj.scales", half_s);
        try p2.put("model.layers.0.mlp.switch_mlp.gate_proj.biases", half_s);
        try mlx.check(mlx.mlx_save_safetensors(file.ptr, p2.map, meta));
        try testing.expectError(error.StreamedPackShape, streamed.Streamed.packBytes(testing.allocator, dir, .{ .rows = 2 }));
        if (!mlx.noGpuBackend() and !mlx.virtualGpu()) {
            try testing.expectError(error.StreamedPackShape, streamed.Streamed.openPack(testing.allocator, dir, fixture.stream(), 2));
        }
    }
}

test "mlx pack: scatter lookahead is opt-in, adopts landed affine/F16/MXFP4 records, and serves bit-exact rows" {
    if (!streamed.built or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const ar = arena.allocator();
    const s = fixture.stream();
    const n_exp: c_int = 10;

    // 1) Affine (BF16 scales/biases) AND Affine with F16 scales/biases (converted in-place on adopted miss).
    for ([_]bool{ false, true }) |disk_f16| {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        var buf: [512]u8 = undefined;
        const dir = buf[0..try tmp.dir.realPath(testing.io, &buf)];

        var p = fixture.Pack.init(if (disk_f16) 0x5a78 else 0x5a77);
        defer p.deinit();
        const ref_map = mlx.mlx_map_string_to_array_new();
        defer _ = mlx.mlx_map_string_to_array_free(ref_map);
        for (0..2) |li| {
            for (projs, 0..) |proj, pi| {
                const shape: [3]c_int = if (pi == 2) .{ n_exp, H, I } else .{ n_exp, I, H };
                const base = try std.fmt.allocPrint(ar, "model.layers.{d}.mlp.switch_mlp.{s}", .{ li, proj });
                try p.affine(base, &shape, 4, 64);
                if (disk_f16) {
                    for ([_][]const u8{ "scales", "biases" }) |sb| {
                        const k = try std.fmt.allocPrintSentinel(ar, "{s}.{s}", .{ base, sb }, 0);
                        var bf = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(bf);
                        try testing.expectEqual(@as(c_int, 0), mlx.mlx_map_string_to_array_get(&bf, p.map, k.ptr));
                        var f16_arr = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(f16_arr);
                        try mlx.check(mlx.mlx_astype(&f16_arr, bf, .float16, p.s));
                        try mlx.check(mlx.mlx_array_eval(f16_arr));
                        try p.put(k, f16_arr);
                        var rt = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(rt);
                        try mlx.check(mlx.mlx_astype(&rt, f16_arr, .bfloat16, p.s));
                        try mlx.check(mlx.mlx_array_eval(rt));
                        _ = mlx.mlx_map_string_to_array_insert(ref_map, k.ptr, rt);
                    }
                }
            }
        }
        const meta = mlx.mlx_map_string_to_string_new();
        defer _ = mlx.mlx_map_string_to_string_free(meta);
        const file = try std.fmt.allocPrintSentinel(ar, "{s}/model.safetensors", .{dir}, 0);
        try mlx.check(mlx.mlx_save_safetensors(file.ptr, p.map, meta));

        // Bar: default openPack keeps lookahead off so non-predictor models pay zero speculative overhead.
        if (!disk_f16) {
            var sw_off = try streamed.Streamed.openPack(testing.allocator, dir, s, 4);
            defer sw_off.close();
            try testing.expect(!sw_off.routedSource().lookahead);
        }

        // Bar: opt-in scatter lookahead lands predicted experts, adopts all 4 ranges, and serves bit-exact BF16 rows.
        var sw = try streamed.Streamed.openPackWithLookahead(testing.allocator, dir, s, 4, true);
        defer sw.close();
        const r = sw.routedSource();
        try testing.expect(r.lookahead);
        var scores: [10]f32 = @splat(-10.0);
        scores[2] = 10.0;
        scores[3] = 9.0;
        _ = try r.math.trunk(r.ctx, 0, &.{ 0, 1 }, &scores).get();
        try r.settle();
        try waitSpecLanded(2);
        const got = try r.math.trunk(r.ctx, 1, &.{ 2, 3 }, &.{}).get();
        var g = ops.Graph.init(testing.allocator, s);
        defer g.deinit();
        for ([_]usize{ 2, 3 }, 0..) |e, idx| {
            const banks = got.banks[got.kind[idx]].?;
            const row = got.row[idx];
            for (projs, [_]streamed.Proj{ banks.gate, banks.up, banks.down }) |proj, pr| {
                for (parts, [_]mlx.mlx_array{ pr.w, pr.scales, pr.biases }) |part, arr| {
                    const key = try std.fmt.allocPrintSentinel(ar, "model.layers.1.mlp.switch_mlp.{s}.{s}", .{ proj, part }, 0);
                    var ref = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(ref);
                    const src_map = if (disk_f16 and !std.mem.eql(u8, part, "weight")) ref_map else p.map;
                    try testing.expectEqual(@as(c_int, 0), mlx.mlx_map_string_to_array_get(&ref, src_map, key.ptr));
                    const want = try g.take(ref, try g.fromSlice(u32, &.{@intCast(e)}, &.{1}), 0);
                    const actual = try g.take(arr, try g.fromSlice(u32, &.{row}, &.{1}), 0);
                    try ops.expectBitEqual(actual, want);
                }
            }
        }
        try r.settle();
        const st = sw.src.stats();
        try testing.expect(st.spec_issued >= 2);
        try testing.expect(st.claimed >= 2);
        try testing.expect(st.adopt_ranges >= 4);
    }

    // 2) MXFP4 6-component scatter lookahead adoption + bit-exact rows.
    {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        var buf: [512]u8 = undefined;
        const dir = buf[0..try tmp.dir.realPath(testing.io, &buf)];
        var p = fixture.Pack.init(0x5a79);
        defer p.deinit();
        for (0..2) |li| {
            for ([_][]const u8{ "w1", "w3", "w2" }, 0..) |wname, pi| {
                const shape: [3]c_int = if (pi == 2) .{ n_exp, H, I } else .{ n_exp, I, H };
                const base = try std.fmt.allocPrint(ar, "language_model.layers.{d}.ffn.experts.{s}", .{ li, wname });
                try p.quantize(base, &shape, "mxfp4", 4, 32);
            }
        }
        const meta = mlx.mlx_map_string_to_string_new();
        defer _ = mlx.mlx_map_string_to_string_free(meta);
        const file = try std.fmt.allocPrintSentinel(ar, "{s}/model.safetensors", .{dir}, 0);
        try mlx.check(mlx.mlx_save_safetensors(file.ptr, p.map, meta));

        var sw = try streamed.Streamed.openPackWithLookahead(testing.allocator, dir, s, 4, true);
        defer sw.close();
        const r = sw.routedSource();
        try testing.expect(r.lookahead);
        var scores: [10]f32 = @splat(-10.0);
        scores[2] = 10.0;
        scores[3] = 9.0;
        _ = try r.math.trunk(r.ctx, 0, &.{ 0, 1 }, &scores).get();
        try r.settle();
        try waitSpecLanded(2);
        const got = try r.math.trunk(r.ctx, 1, &.{ 2, 3 }, &.{}).get();
        var g = ops.Graph.init(testing.allocator, s);
        defer g.deinit();
        for ([_]usize{ 2, 3 }, 0..) |e, idx| {
            const banks = got.banks[got.kind[idx]].?;
            const row = got.row[idx];
            for ([_][]const u8{ "w1", "w3", "w2" }, [_]streamed.Proj{ banks.gate, banks.up, banks.down }) |wname, pr| {
                try testing.expect(pr.biases.ctx == null);
                for ([_][]const u8{ "weight", "scales" }, [_]mlx.mlx_array{ pr.w, pr.scales }) |part, arr| {
                    const key = try std.fmt.allocPrintSentinel(ar, "language_model.layers.1.ffn.experts.{s}.{s}", .{ wname, part }, 0);
                    var ref = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(ref);
                    try testing.expectEqual(@as(c_int, 0), mlx.mlx_map_string_to_array_get(&ref, p.map, key.ptr));
                    const want = try g.take(ref, try g.fromSlice(u32, &.{@intCast(e)}, &.{1}), 0);
                    const actual = try g.take(arr, try g.fromSlice(u32, &.{row}, &.{1}), 0);
                    try ops.expectBitEqual(actual, want);
                }
            }
        }
        try r.settle();
        const st = sw.src.stats();
        try testing.expect(st.spec_issued >= 2);
        try testing.expect(st.claimed >= 2);
        try testing.expect(st.adopt_ranges >= 4);
    }
}
