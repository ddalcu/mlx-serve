//! Both projection tile lists and every routed slot against a stable host sort.
const std = @import("std");
const dz = @import("../deepseek_v41.zig");
const mlx = @import("../../../mlx/ffi.zig");
const kit = @import("../../deepseek_v4/contract_kit.zig");
const kc = @import("../../../sdk/testing/kernel_contract/root.zig");
const nax = @import("../../../sdk/blocks/moe/gather_qmm_nax.zig");
const csort = @import("moe_csort.zig");
const Shape = kit.Shape;

const Scatter = struct {
    pub const Params = struct {};

    pub fn geometry(_: Params, s: Shape) ?kit.metal.Geometry {
        if (s.rows == 0 or s.n == 0 or s.n > csort.max_experts or s.k == 0) return null;
        const n: c_int = @intCast(s.rows * s.k);
        const e: c_int = @intCast(s.n);
        const bm = csort.Widths.forBanks(n, e, 5120, 1152, true);
        const blocks = @divTrunc(n + 255, 256);
        var g = kit.metal.Geometry{ .grid = .{ @min(blocks, 64) * 256, 1, 1 }, .tg = .{ 256, 1, 1 } };
        for ([_]c_int{ n, n, n, n, 4 * nax.Tiles.capacity(n, e, bm.gate), 1, 4 * nax.Tiles.capacity(n, e, bm.down), 1 }) |size| g.out(&.{size}, .uint32);
        g.int("E", e);
        g.int("TOPK", s.k);
        g.int("GU", bm.gate);
        g.int("DN", bm.down);
        return g;
    }

    pub fn fill(k: anytype, f: kit.Fill, rng: std.Random) !void {
        const s = k.shape;
        const n = s.rows * s.k;
        const ids = try k.add(.uint32, &.{n});
        const words = try k.add(.uint32, &.{n});
        const counts = try k.add(.uint32, &.{((n + 255) / 256) * s.n});
        for (ids, words, 0..) |*id, *word, i| {
            const e = if (rng.boolean()) s.n - 1 else rng.uintLessThan(usize, s.n);
            id.* = @floatFromInt(e);
            counts[(i / 256) * s.n + e] += 1;
            word.* = @floatFromInt(rng.int(u32));
        }
        if (f == .nonfinite) @memcpy(words[0..4], &[4]f64{ 0x7fc01234, 0x7f800000, 0xff800000, 0x80000000 });
    }

    pub fn count(p: Params, s: Shape) usize {
        const g = geometry(p, s).?;
        var words: usize = 0;
        for (g.outs[0..g.n_outs]) |o| words += @intCast(o.shape[0]);
        return words;
    }

    fn less(ids: []const f64, a: usize, b: usize) bool {
        return ids[a] < ids[b];
    }

    pub fn compute(k: anytype, out: []f64, _: []f64, _: kit.Sum) !void {
        const n = k.in(0).len;
        const order = try k.scratch().alloc(usize, n);
        defer k.scratch().free(order);
        for (order, 0..) |*slot, i| slot.* = i;
        std.sort.block(usize, order, k.in(0), less);
        for (order, 0..) |slot, i| {
            out[i] = @floatFromInt(slot / k.shape.k);
            out[n + i] = k.in(0)[slot];
            out[2 * n + i] = k.in(1)[slot];
            out[3 * n + slot] = @floatFromInt(i);
        }
        const bm = csort.Widths.forBanks(@intCast(n), @intCast(k.shape.n), 5120, 1152, true);
        var at: usize = 4 * n;
        for ([_]c_int{ bm.gate, bm.down }) |width| {
            const capacity: usize = @intCast(nax.Tiles.capacity(@intCast(n), @intCast(k.shape.n), width));
            const tiles = out[at..][0 .. 4 * capacity];
            @memset(tiles, 0);
            var live: usize = 0;
            var row: usize = 0;
            while (row < n) {
                const e = out[n + row];
                var len: usize = 1;
                while (len < @as(usize, @intCast(width)) and row + len < n and out[n + row + len] == e) len += 1;
                @memcpy(tiles[4 * live ..][0..4], &[4]f64{ @floatFromInt(row), e, @floatFromInt(len), 0 });
                live += 1;
                row += len;
            }
            at += tiles.len;
            out[at] = @floatFromInt(live);
            at += 1;
        }
    }

    pub fn replaced(k: anytype) ![]const u8 {
        const s = k.shape;
        var sc = dz.Scope.init(k.scratch(), k.rig.stream());
        defer sc.deinit();
        const shape = [_]c_int{ @intCast(s.rows), @intCast(s.k) };
        const ids = try sc.reshape(k.args[0], &shape);
        const weights = try sc.reshape(try sc.view(k.args[1], .float32), &shape);
        const r = try dz.sortRoutes(&sc, try sc.zeros(&.{ shape[0], 1 }, .bfloat16), ids, weights);
        const n: c_int = @intCast(s.rows * s.k);
        const e: c_int = @intCast(s.n);
        const bm = csort.Widths.forBanks(n, e, 5120, 1152, true);
        var out: [8]mlx.mlx_array = undefined;
        out[0..4].* = .{ r.rows, r.sidx, r.w_sorted, r.inv };
        if (!@import("../../../mlx/device.zig").naxAvailable()) {
            // These devices run the argsorts alone. Enumerate the descriptor words on the host.
            _ = try k.rig.bytesOf(out[0..4]);
            const w = try k.scratch().alloc(f64, count(k.p, s));
            defer k.scratch().free(w);
            try compute(k, w, &.{}, .{});
            const written = k.rig.scratch.items.len / 4;
            try k.rig.scratch.resize(k.scratch(), 4 * w.len);
            for (w[written..], written..) |v, i| std.mem.writeInt(u32, k.rig.scratch.items[4 * i ..][0..4], @intFromFloat(v), .little);
            return k.rig.scratch.items;
        }
        for ([_]c_int{ bm.gate, bm.down }, [_]usize{ 4, 6 }) |width, at| {
            const t = try nax.scanTiles(r.sidx, n, e, width, sc.s);
            defer t.deinit();
            try mlx.check(mlx.mlx_array_eval(t.count));
            const live = (mlx.mlx_array_data_uint32(t.count) orelse return error.NoData)[0];
            const used = try sc.slice(t.tiles, 0, 0, 4 * live);
            const pad = try sc.zeros(&.{4 * (t.max_tiles - @as(c_int, @intCast(live)))}, .uint32);
            out[at] = try sc.concat(&.{ used, pad }, 0);
            out[at + 1] = try sc.keep(sc.out(t.count));
        }
        return k.rig.bytesOf(&out);
    }

    pub fn check(k: anytype, _: kit.spec.Gate) !?[]const u8 {
        const want = try k.scratch().alloc(f64, count(k.p, k.shape));
        defer k.scratch().free(want);
        try compute(k, want, &.{}, .{});
        const got = std.mem.bytesAsSlice(u32, k.rig.outputBytes());
        for (want, got, 0..) |w, v, i| if (v != @as(u32, @intFromFloat(w)))
            return try std.fmt.bufPrint(&k.msg, "word {d} is {d}, expected {d}", .{ i, v, w });
        return null;
    }
};

fn depth(_: Shape) usize {
    return 0;
}

const launch = kit.metal.Launch{
    .name = "dsv41_moe_csort",
    .inputs = &csort.inputs,
    .outputs = &csort.outputs,
    .source = csort.scatter_source,
    .header = csort.scatter_header,
    .tg_bytes = 4 * csort.max_experts + 4 * 256 + 16 * 8,
    .m1 = 256,
    .m2 = 256,
};

pub fn register(set: *kc.Set) !void {
    try kit.add(set, Scatter, &launch, .{}, .{
        .name = "dsv41 MoE counting sort scatter",
        .accum = .none,
        .depth = depth,
        .out = .u32,
        .replaces = "stable MLX argsorts and both NAX tile scans",
        .nan = .{ .stated = "routing weight words keep NaN payloads, infinity signs and negative zero" },
        .served = &.{ .{ .rows = 8192, .n = 384, .k = 6 }, .{ .rows = 16384, .n = 384, .k = 6 }, .{ .rows = 32768, .n = 384, .k = 6 }, .{ .rows = 3927, .n = 384, .k = 6 }, .{ .rows = 171, .n = csort.max_experts, .k = 6 } },
    });
}

test "dsv41 MoE counting sort reference keeps duplicate slots and skips empty experts" {
    const s: Shape = .{ .rows = 2, .n = 4, .k = 3 };
    const Oracle = struct {
        shape: Shape,

        pub fn in(_: @This(), i: usize) []const f64 {
            return if (i == 0) &.{ 3, 0, 3, 3, 2, 0 } else &.{ 10, 11, 12, 13, 14, 15 };
        }

        pub fn scratch(_: @This()) std.mem.Allocator {
            return std.testing.allocator;
        }
    };
    const out = try std.testing.allocator.alloc(f64, Scatter.count(.{}, s));
    defer std.testing.allocator.free(out);
    try Scatter.compute(Oracle{ .shape = s }, out, &.{}, .{});
    try std.testing.expectEqualSlices(f64, &.{ 0, 1, 1, 0, 0, 1 }, out[0..6]);
    try std.testing.expectEqualSlices(f64, &.{ 0, 0, 2, 3, 3, 3 }, out[6..12]);
    try std.testing.expectEqualSlices(f64, &.{ 11, 15, 14, 10, 12, 13 }, out[12..18]);
    try std.testing.expectEqualSlices(f64, &.{ 3, 0, 4, 5, 2, 1 }, out[18..24]);
    for ([_]usize{ 24, 45 }) |at| {
        try std.testing.expectEqualSlices(f64, &.{ 0, 0, 2, 0, 2, 2, 1, 0, 3, 3, 3, 0 }, out[at..][0..12]);
        try std.testing.expectEqual(@as(f64, 3), out[at + 20]);
    }
}
