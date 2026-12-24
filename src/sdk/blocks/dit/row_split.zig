//! A DiT step split by rows across a Thunderbolt group of 2..8 Macs. Every Mac holds the whole DiT and runs its own
//! share of the sequence through every block; a block's attention reads every row's keys and values, which the group
//! all_gathers once per block (`gatherKv`). Shares follow each Mac's measured speed (`chooseShares`).
//! MLX's sdpa returns no log-sum-exp, so a Mac cannot attend to its own keys while the others' arrive and merge the
//! parts after: each block waits for its gather.
const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const device = @import("../../../mlx/device.zig");
const abi = @import("../../../abi/plugin.zig");
const io_util = @import("../../util/io_util.zig");

const S = mlx.mlx_stream;

/// The engine's largest group (`distributed.max_ranks`).
pub const max_ranks = 8;
/// Rows a speed calibration runs: enough that attention is part of the cost.
pub const CALIB_ROWS: u32 = 2048;
/// What one block's swap costs beyond its bytes: two evals and the collective's handshake.
const BLOCK_SYNC_US: f64 = 500;
/// A split must make a step at least this much faster, or the job runs on rank 0 alone.
const MIN_GAIN: f64 = 1.15;

/// Rank `r` runs rows `[at[r], at[r + 1])`; every rank holds at least one.
pub const Shares = struct {
    n: u32,
    at: [max_ranks + 1]u32 = @splat(0),

    pub fn rows(self: *const Shares) u32 {
        return self.at[self.n];
    }
    pub fn count(self: *const Shares, r: u32) u32 {
        return self.at[r + 1] - self.at[r];
    }
    pub fn widest(self: *const Shares) u32 {
        var w: u32 = 0;
        for (0..self.n) |r| w = @max(w, self.count(@intCast(r)));
        return w;
    }
};

/// This Mac's rows of a split step, set around its blocks. MLX tiles a narrow product (a LoRA's rank-r `x@A`) by
/// row count, and two tilings round differently: one over `mine` rows runs as over the `whole` sequence
/// (`matmulAsWhole`), so every Mac's rows come out as one Mac's do.
pub const Share = struct { mine: usize, whole: usize };
pub const share_shared = @import("../../util/shared.zig").Shared(?Share, "dit_row_split_share", null, @This());
pub inline fn share() *?Share {
    return share_shared.get();
}

/// The row count a kernel over `rows` rows picks its path by.
pub fn judged(rows: usize) usize {
    const sh = share().* orelse return rows;
    return if (rows == sh.mine) sh.whole else rows;
}

/// `x @ w` over a share's rows, rounded as over the whole sequence's. MLX sums a product's K in another order at few
/// rows: on NAX below 2048 (more K splits per threadgroup of a narrow product) or a third of K (split K), without
/// NAX while K is at least the row count (split K). Zero rows appended past that, or up to the whole's count if that
/// is fewer, make the share tile as the whole does; a share past it already runs as it is.
pub fn matmulAsWhole(x: mlx.mlx_array, w: mlx.mlx_array, s: S) !mlx.mlx_array {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    const d = mlx.getShape(x);
    const in = d[d.len - 1];
    const rows: usize = mlx.mlx_array_size(x) / @as(usize, @intCast(in));
    const k: usize = @intCast(in);
    const tiled_alike = if (device.naxAvailable()) @max(2048, k / 3 + 1) else k + 1;
    const whole = @min(judged(rows), @max(rows, tiled_alike));
    if (whole == rows) {
        try mlx.check(mlx.mlx_matmul(&out, x, w, s));
        return out;
    }
    var flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(flat);
    try mlx.check(mlx.mlx_reshape(&flat, x, &[_]c_int{ @intCast(rows), in }, 2, s));
    var z = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(z);
    try mlx.check(mlx.mlx_zeros(&z, &[_]c_int{ @intCast(whole - rows), in }, 2, mlx.mlx_array_dtype(x), s));
    const padded = try cat(&.{ flat, z }, 0, s);
    defer _ = mlx.mlx_array_free(padded);
    var y = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_matmul(&y, padded, w, s));
    const r = mlx.getShape(w)[1];
    var mine = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(mine);
    try mlx.check(mlx.mlx_slice(&mine, y, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ @intCast(rows), r }, 2, &[_]c_int{ 1, 1 }, 2, s));
    var shape: [8]c_int = undefined;
    @memcpy(shape[0..d.len], d);
    shape[d.len - 1] = r;
    try mlx.check(mlx.mlx_reshape(&out, mine, &shape, d.len, s));
    return out;
}

/// Each rank's rows, by speed, or null when splitting would not make a step `MIN_GAIN` faster than rank 0 alone.
/// `calib_us[r]`: rank r's time for `CALIB_ROWS` rows through every block; a step is priced linearly in rows from it
/// (attention grows faster, so a big canvas gains more than this predicts). `link`: bytes per microsecond a rank
/// receives during an all_gather (`measureGather`); each block every rank receives the others' widest share.
pub fn chooseShares(rows: u32, calib_us: []const u64, link: f64, kv_row_bytes: u64, blocks: u32) ?Shares {
    const n: u32 = @intCast(calib_us.len);
    if (n < 2 or n > max_ranks or link <= 0 or rows < n) return null;
    var total: f64 = 0;
    for (calib_us) |us| {
        if (us == 0) return null;
        total += 1 / @as(f64, @floatFromInt(us));
    }
    const nf: f64 = @floatFromInt(rows);
    var sh: Shares = .{ .n = n };
    var cum: f64 = 0;
    for (1..n) |r| {
        cum += 1 / @as(f64, @floatFromInt(calib_us[r - 1]));
        const at: u32 = @intFromFloat(@round(nf * cum / total));
        sh.at[r] = std.math.clamp(at, sh.at[r - 1] + 1, rows - (n - @as(u32, @intCast(r))));
    }
    sh.at[n] = rows;
    const calib: f64 = @floatFromInt(CALIB_ROWS);
    const solo = @as(f64, @floatFromInt(calib_us[0])) * nf / calib;
    var slowest: f64 = 0;
    for (0..n) |r| slowest = @max(slowest, @as(f64, @floatFromInt(calib_us[r])) * @as(f64, @floatFromInt(sh.count(@intCast(r)))) / calib);
    const recv: f64 = @as(f64, @floatFromInt(n - 1)) * @as(f64, @floatFromInt(sh.widest())) * @as(f64, @floatFromInt(kv_row_bytes));
    const swap = @as(f64, @floatFromInt(blocks)) * (recv / link + BLOCK_SYNC_US);
    return if (solo >= (slowest + swap) * MIN_GAIN) sh else null;
}

/// Every row's keys and values from this rank's `[1, H, mine, hd]` pair, in rank order. all_gather wants equal shapes,
/// so each share pads to the widest (and the padding is cut out).
pub fn gatherKv(ops: abi.DistOps, sh: *const Shares, k: mlx.mlx_array, v: mlx.mlx_array, s: S) ![2]mlx.mlx_array {
    const nmax: c_int = @intCast(sh.widest());
    const mine: c_int = @intCast(sh.count(ops.rank));
    var kv = try cat(&.{ k, v }, 0, s);
    defer _ = mlx.mlx_array_free(kv);
    if (mine < nmax) {
        const d = mlx.getShape(kv);
        var z = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(z);
        try mlx.check(mlx.mlx_zeros(&z, &[_]c_int{ d[0], d[1], nmax - mine, d[3] }, 4, mlx.mlx_array_dtype(kv), s));
        const padded = try cat(&.{ kv, z }, 2, s);
        _ = mlx.mlx_array_free(kv);
        kv = padded;
    }
    // Evaluated before the swap and the swap before anything reads it: a lazy collective inside a GPU command buffer
    // can wait on the very buffer that feeds it.
    try mlx.check(mlx.mlx_array_eval(kv));
    var got: abi.Array = .{};
    const verdict = ops.all_gather(ops.ctx, .{ .ctx = kv.ctx }, &got);
    if (!verdict.isOk()) return error.DistGatherFailed;
    const g: mlx.mlx_array = .{ .ctx = got.ctx };
    defer _ = mlx.mlx_array_free(g);
    try mlx.check(mlx.mlx_array_eval(g));
    var parts: [max_ranks]mlx.mlx_array = undefined;
    var out: [2]mlx.mlx_array = undefined;
    for (0..2) |i| {
        for (0..sh.n) |r| parts[r] = try slice4(g, @intCast(2 * r + i), @intCast(sh.count(@intCast(r))), s);
        defer for (parts[0..sh.n]) |p| {
            _ = mlx.mlx_array_free(p);
        };
        out[i] = try cat(parts[0..sh.n], 2, s);
    }
    return out;
}

/// Bytes per microsecond a rank receives through an all_gather of 16 MB per rank, the best of three: every rank of
/// the group runs it at once.
pub fn measureGather(ops: abi.DistOps, io: std.Io) !f64 {
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const n: c_int = 8 << 20;
    var x = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x);
    try mlx.check(mlx.mlx_ones(&x, &[_]c_int{n}, 1, .bfloat16, s));
    try mlx.check(mlx.mlx_array_eval(x));
    var best: u64 = std.math.maxInt(u64);
    for (0..4) |i| {
        var sw = io_util.Stopwatch.init(io);
        var got: abi.Array = .{};
        if (!ops.all_gather(ops.ctx, .{ .ctx = x.ctx }, &got).isOk()) return error.DistGatherFailed;
        const g: mlx.mlx_array = .{ .ctx = got.ctx };
        defer _ = mlx.mlx_array_free(g);
        try mlx.check(mlx.mlx_array_eval(g));
        if (i > 0) best = @min(best, sw.read() / 1000); // the first sets the link up
    }
    const recv = @as(u64, @intCast(n)) * 2 * (ops.world_size - 1);
    return @as(f64, @floatFromInt(recv)) / @as(f64, @floatFromInt(@max(best, 1)));
}

/// Test seam: `n` ranks of a group simulated in one process, run one after another, each through `ops(r)`. A gather
/// answers with every rank's latest input at the same call of its forward, so a forward that gathers `c` times is
/// exact on its `c + 1`th pass over every rank (each pass makes one more call's inputs current); `pass` starts one.
pub const SimGroup = struct {
    n: u32,
    a: std.mem.Allocator,
    slots: [max_ranks]std.ArrayList(mlx.mlx_array) = @splat(.empty),
    calls: [max_ranks]usize = @splat(0),
    ranks: [max_ranks]Rank = undefined,

    const Rank = struct { g: *SimGroup, r: u32 };

    pub fn init(self: *SimGroup) void {
        for (0..self.n) |r| self.ranks[r] = .{ .g = self, .r = @intCast(r) };
    }

    pub fn deinit(self: *SimGroup) void {
        for (self.slots[0..self.n]) |*l| {
            for (l.items) |x| _ = mlx.mlx_array_free(x);
            l.deinit(self.a);
        }
    }

    pub fn pass(self: *SimGroup) void {
        self.calls = @splat(0);
    }

    pub fn ops(self: *SimGroup, r: u32) abi.DistOps {
        return .{ .ctx = &self.ranks[r], .rank = r, .world_size = self.n, .all_sum = &unsupported, .all_gather = &gather };
    }

    fn unsupported(_: ?*anyopaque, _: abi.Array, _: *abi.Array) callconv(.c) abi.Verdict {
        return .{ .code = .failed, .why = abi.Str.of("SimGroup has no all_sum") };
    }

    fn gather(ctx: ?*anyopaque, x: abi.Array, out: *abi.Array) callconv(.c) abi.Verdict {
        const rk: *Rank = @ptrCast(@alignCast(ctx.?));
        const o = rk.g.gatherAt(rk.r, .{ .ctx = x.ctx }) catch |e| return .{ .code = .failed, .why = abi.Str.of(@errorName(e)) };
        out.* = .{ .ctx = o.ctx };
        return .ok;
    }

    fn gatherAt(self: *SimGroup, r: u32, x: mlx.mlx_array) !mlx.mlx_array {
        const i = self.calls[r];
        self.calls[r] += 1;
        const mine = &self.slots[r];
        if (mine.items.len == i) try mine.append(self.a, mlx.mlx_array_new());
        try mlx.check(mlx.mlx_array_set(&mine.items[i], x));
        const s = mlx.mlx_default_cpu_stream_new();
        defer _ = mlx.mlx_stream_free(s);
        var parts: [max_ranks]mlx.mlx_array = undefined;
        var owned: [max_ranks]bool = @splat(false);
        defer for (0..self.n) |q| if (owned[q]) {
            _ = mlx.mlx_array_free(parts[q]);
        };
        for (0..self.n) |q| {
            if (self.slots[q].items.len > i) {
                parts[q] = self.slots[q].items[i];
            } else {
                parts[q] = mlx.mlx_array_new();
                owned[q] = true;
                const d = mlx.getShape(x);
                try mlx.check(mlx.mlx_zeros(&parts[q], d.ptr, d.len, mlx.mlx_array_dtype(x), s));
            }
        }
        return cat(parts[0..self.n], 0, s);
    }
};

fn cat(arrs: []const mlx.mlx_array, axis: c_int, s: S) !mlx.mlx_array {
    const vec = mlx.mlx_vector_array_new_data(arrs.ptr, arrs.len);
    defer _ = mlx.mlx_vector_array_free(vec);
    var o = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_concatenate_axis(&o, vec, axis, s));
    return o;
}

/// `g[i:i+1, :, :n]` of a gathered `[2 * ranks, H, widest, hd]`.
fn slice4(g: mlx.mlx_array, i: c_int, n: c_int, s: S) !mlx.mlx_array {
    const sh = mlx.getShape(g);
    const start = [_]c_int{ i, 0, 0, 0 };
    const stop = [_]c_int{ i + 1, sh[1], n, sh[3] };
    const step: [4]c_int = @splat(1);
    var o = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_slice(&o, g, &start, 4, &stop, 4, &step, 4, s));
    return o;
}

// ── tests ──

const testing = std.testing;

test "chooseShares: a pair of twins halves the rows; a slower Mac, a slow link or a small canvas stays alone" {
    const kv: u64 = 2 * 56 * 128 * 2;
    try testing.expectEqual(@as(u32, 15000), chooseShares(30000, &.{ 600_000, 600_000 }, 9000, kv, 50).?.at[1]);
    try testing.expectEqual(@as(?Shares, null), chooseShares(30000, &.{ 600_000, 600_000 }, 2000, kv, 50));
    try testing.expectEqual(@as(?Shares, null), chooseShares(30000, &.{ 600_000, 1_800_000 }, 9000, kv, 50));
    try testing.expect(chooseShares(30000, &.{ 900_000, 600_000 }, 9000, kv, 50).?.at[1] < 15000);
    try testing.expectEqual(@as(?Shares, null), chooseShares(64, &.{ 600_000, 600_000 }, 9000, kv, 50));
}

test "chooseShares: past a pair each Mac takes rows by its speed, and every extra Mac must still pay" {
    const kv: u64 = 2 * 56 * 128 * 2;
    // Four twins: a quarter each.
    const four = chooseShares(40000, &.{ 600_000, 600_000, 600_000, 600_000 }, 9000, kv, 50).?;
    try testing.expectEqualSlices(u32, &.{ 0, 10000, 20000, 30000, 40000 }, four.at[0..5]);
    // A rank at twice the time takes half the rows of each other one.
    const mixed = chooseShares(50000, &.{ 600_000, 600_000, 1_200_000 }, 9000, kv, 50).?;
    try testing.expectEqualSlices(u32, &.{ 0, 20000, 40000, 50000 }, mixed.at[0..4]);
    // Eight Macs over a small canvas: each block's sync costs more than the rows it saves.
    try testing.expectEqual(@as(?Shares, null), chooseShares(200, &(@as([8]u64, @splat(600_000))), 9000, kv, 50));
    try testing.expect(chooseShares(4000, &(@as([8]u64, @splat(600_000))), 9000, kv, 50) != null);
    // Every rank keeps a row, however slow.
    const tiny = chooseShares(3, &.{ 1, 1_000_000_000, 1_000_000_000 }, 1e12, 1, 1);
    if (tiny) |t| for (0..3) |r| try testing.expect(t.count(@intCast(r)) >= 1);
}

/// One toy DiT block over `x` `[n, d]`: `x + sdpa(x·Wq, every row's x·Wk, every row's x·Wv)`.
fn toyBlock(x: mlx.mlx_array, w: [3]mlx.mlx_array, split: ?struct { ops: abi.DistOps, sh: *const Shares }, s: S) !mlx.mlx_array {
    const d = mlx.getShape(x);
    var qkv: [3]mlx.mlx_array = undefined;
    for (0..3) |i| {
        var p = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(p);
        try mlx.check(mlx.mlx_matmul(&p, x, w[i], s));
        qkv[i] = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_reshape(&qkv[i], p, &[_]c_int{ 1, 1, d[0], d[1] }, 4, s));
    }
    defer for (qkv) |p| {
        _ = mlx.mlx_array_free(p);
    };
    const kv: [2]mlx.mlx_array = if (split) |sp| try gatherKv(sp.ops, sp.sh, qkv[1], qkv[2], s) else .{ qkv[1], qkv[2] };
    defer if (split != null) for (kv) |p| {
        _ = mlx.mlx_array_free(p);
    };
    var o = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(o);
    try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&o, qkv[0], kv[0], kv[1], 0.25, "", .{ .ctx = null }, .{ .ctx = null }, false, s));
    var flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(flat);
    try mlx.check(mlx.mlx_reshape(&flat, o, d.ptr, 2, s));
    var y = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_add(&y, x, flat, s));
    return y;
}

test "row split: three and five simulated Macs, uneven shares, run two blocks exactly as one Mac does" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const rows: u32 = 23;
    const dim: c_int = 16;
    var key = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(key);
    try mlx.check(mlx.mlx_random_key(&key, 7));
    var x = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x);
    try mlx.check(mlx.mlx_random_normal(&x, &[_]c_int{ @intCast(rows), dim }, 2, .float32, 0, 1, key, s));
    var w: [3]mlx.mlx_array = undefined;
    for (&w, 0..) |*m, i| {
        var ki = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ki);
        try mlx.check(mlx.mlx_random_key(&ki, 11 + i));
        m.* = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_random_normal(m, &[_]c_int{ dim, dim }, 2, .float32, 0, 0.3, ki, s));
    }
    defer for (w) |m| {
        _ = mlx.mlx_array_free(m);
    };
    const blocks = 2;
    var want = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_array_set(&want, x));
    defer _ = mlx.mlx_array_free(want);
    for (0..blocks) |_| {
        const y = try toyBlock(want, w, null, s);
        _ = mlx.mlx_array_free(want);
        want = y;
    }

    for ([_][]const u32{ &.{ 0, 9, 13, 23 }, &.{ 0, 2, 7, 12, 21, 23 } }) |at| {
        var sh: Shares = .{ .n = @intCast(at.len - 1) };
        @memcpy(sh.at[0..at.len], at);
        var g: SimGroup = .{ .n = sh.n, .a = testing.allocator };
        g.init();
        defer g.deinit();
        var outs: [max_ranks]mlx.mlx_array = @splat(.{ .ctx = null });
        defer for (outs[0..sh.n]) |o| if (o.ctx != null) {
            _ = mlx.mlx_array_free(o);
        };
        for (0..blocks + 1) |_| {
            g.pass();
            for (0..sh.n) |r| {
                var h = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_slice(&h, x, &[_]c_int{ @intCast(sh.at[r]), 0 }, 2, &[_]c_int{ @intCast(sh.at[r + 1]), dim }, 2, &[_]c_int{ 1, 1 }, 2, s));
                for (0..blocks) |_| {
                    const y = try toyBlock(h, w, .{ .ops = g.ops(@intCast(r)), .sh = &sh }, s);
                    _ = mlx.mlx_array_free(h);
                    h = y;
                }
                if (outs[r].ctx != null) _ = mlx.mlx_array_free(outs[r]);
                outs[r] = h;
            }
        }
        const got = try cat(outs[0..sh.n], 0, s);
        defer _ = mlx.mlx_array_free(got);
        // CUDA's f32 matmul keeps TF32 bits, and rounds a share and the whole apart.
        const bar: f32 = if (mlx.cudaAvailable()) 1e-2 else 1e-5;
        try testing.expect(try @import("../../testing/parity.zig").maxAbsDiffF32(got, want, s) < bar);
    }
}
