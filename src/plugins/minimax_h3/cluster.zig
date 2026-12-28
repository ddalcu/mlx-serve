//! MiniMax-H3 across a Thunderbolt group of 2..8 Macs: every Mac holds the whole DiT and each sampling step's rows are
//! split between them (`sdk/blocks/dit/row_split.zig`). A block runs on a Mac's own rows; its attention reads every
//! row's keys and values, gathered once per block. Worth it only while the swaps cost less than the rows they move:
//! `row_split.chooseShares` decides per job.
const std = @import("std");
const env = @import("../../env.zig");
const mlx = @import("../../mlx/ffi.zig");
const abi = @import("../../abi/plugin.zig");
const log = @import("../../sdk/util/log.zig");
const io_util = @import("../../sdk/util/io_util.zig");
const wire = @import("../../sdk/util/wire.zig");
const row_split = @import("../../sdk/blocks/dit/row_split.zig");
const h3 = @import("h3.zig");
const config = @import("config.zig");

const S = mlx.mlx_stream;
const CALIB_ROWS = row_split.CALIB_ROWS;

/// One job's split: rank r runs rows `shares.at[r]..shares.at[r + 1]`.
pub const RowSplit = struct {
    link: *const wire.Link,
    ops: abi.DistOps,
    shares: row_split.Shares,
    /// Rank 0: a step's rows are out and not all back, so the workers are in its gathers.
    in_step: bool = false,

    /// Every row's keys and values from this Mac's `[1, H, n, hd]` pair, in rank order.
    pub fn gatherKv(self: *const RowSplit, k: mlx.mlx_array, v: mlx.mlx_array, s: S) ![2]mlx.mlx_array {
        return row_split.gatherKv(self.ops, &self.shares, k, v, s);
    }

    /// This Mac's rows round as one Mac's over the whole sequence do (`row_split.share`). Returns what to restore.
    pub fn judgeWhole(self: *const RowSplit) ?row_split.Share {
        const prev = row_split.share().*;
        row_split.share().* = .{ .mine = self.shares.count(self.ops.rank), .whole = self.shares.rows() };
        return prev;
    }

    /// Rank 0, each step: hands each worker its rows and what modulates them, and returns this Mac's rows with their
    /// runs and RoPE rows.
    pub fn shareRows(self: *RowSplit, h: mlx.mlx_array, t_emb: mlx.mlx_array, runs: []const h3.ModRun, rope: h3.RopeTables, refresh: bool, a: std.mem.Allocator, s: S) !Mine {
        if (t_emb.ctx == null) return error.H3SplitNeedsTimeEmbedding;
        const sh = &self.shares;
        const te = mlx.getShape(t_emb);
        const half = mlx.getShape(rope.cos)[3];
        self.in_step = true;
        for (1..sh.n) |k| {
            const lo = sh.at[k];
            const hi = sh.at[k + 1];
            const theirs = try localRuns(a, runs, lo, hi);
            defer a.free(theirs);
            try self.link.sendOp(.{ wire.OP_H3_STEP, 0, 0, @intCast(theirs.len), @intFromBool(refresh), te[0], te[1], half }, @intCast(k));
            const flat = try a.alloc(i32, theirs.len * 3);
            defer a.free(flat);
            for (theirs, 0..) |r, i| flat[i * 3 ..][0..3].* = .{ @intCast(r.start), @intCast(r.end), @intCast(r.mod_row) };
            const runs_a = mlx.mlx_array_new_data(flat.ptr, &[_]c_int{@intCast(flat.len)}, 1, .int32);
            defer _ = mlx.mlx_array_free(runs_a);
            const hk = try sliceAxis(h, 0, @intCast(lo), @intCast(hi), s);
            defer _ = mlx.mlx_array_free(hk);
            const ck = try sliceAxis(rope.cos, 1, @intCast(lo), @intCast(hi), s);
            defer _ = mlx.mlx_array_free(ck);
            const sk = try sliceAxis(rope.sin, 1, @intCast(lo), @intCast(hi), s);
            defer _ = mlx.mlx_array_free(sk);
            for ([_]mlx.mlx_array{ hk, t_emb, runs_a, ck, sk }) |x| try self.link.sendNow(x, @intCast(k));
        }
        const cut: c_int = @intCast(sh.at[1]);
        var m: Mine = .{ .h = try sliceAxis(h, 0, 0, cut, s), .runs = &.{}, .rope = undefined };
        errdefer _ = mlx.mlx_array_free(m.h);
        m.runs = try localRuns(a, runs, 0, sh.at[1]);
        errdefer a.free(m.runs);
        m.rope = .{ .cos = try sliceAxis(rope.cos, 1, 0, cut, s), .sin = try sliceAxis(rope.sin, 1, 0, cut, s) };
        return m;
    }

    /// Rank 0, each step: this Mac's output rows followed by each worker's.
    pub fn collectRows(self: *RowSplit, mine: mlx.mlx_array, s: S) !mlx.mlx_array {
        try mlx.check(mlx.mlx_array_eval(mine));
        const hidden = mlx.getShape(mine)[1];
        var parts: [row_split.max_ranks]mlx.mlx_array = undefined;
        parts[0] = mine;
        var got: usize = 1;
        defer for (parts[1..got]) |p| {
            _ = mlx.mlx_array_free(p);
        };
        for (1..self.shares.n) |k| {
            parts[k] = try self.link.recvNow(&.{ @intCast(self.shares.count(@intCast(k))), hidden }, mlx.mlx_array_dtype(mine), @intCast(k));
            got += 1;
        }
        self.in_step = false;
        return cat(parts[0..self.shares.n], 0, s);
    }
};

/// This Mac's part of a step.
pub const Mine = struct {
    h: mlx.mlx_array,
    runs: []h3.ModRun,
    rope: h3.RopeTables,

    pub fn deinit(self: *Mine, a: std.mem.Allocator) void {
        if (self.h.ctx != null) _ = mlx.mlx_array_free(self.h);
        a.free(self.runs);
        self.rope.deinit();
    }
};

/// The modulation runs over rows `[lo, hi)`, renumbered from `lo`.
pub fn localRuns(a: std.mem.Allocator, runs: []const h3.ModRun, lo: u32, hi: u32) ![]h3.ModRun {
    var out: std.ArrayList(h3.ModRun) = .empty;
    errdefer out.deinit(a);
    for (runs) |r| {
        const st = @max(r.start, lo);
        const en = @min(r.end, hi);
        if (st < en) try out.append(a, .{ .start = st - lo, .end = en - lo, .mod_row = r.mod_row });
    }
    return out.toOwnedSlice(a);
}

/// Microseconds for every block over `CALIB_ROWS` rows: what `row_split.chooseShares` weighs the Macs by.
pub fn calibrate(model: *const h3.Model, io: std.Io, s: S) !u64 {
    const rows: c_int = @intCast(CALIB_ROWS);
    const hidden: c_int = @intCast(model.cfg.hidden_size);
    const half: c_int = @intCast(model.cfg.rotDim() / 2);
    var key = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(key);
    try mlx.check(mlx.mlx_random_key(&key, 0));
    const t_emb = try model.timeEmbedAs(&.{.same(500.0)}, s);
    defer _ = mlx.mlx_array_free(t_emb);
    var rope: h3.RopeTables = .{ .cos = mlx.mlx_array_new(), .sin = mlx.mlx_array_new() };
    defer rope.deinit();
    try mlx.check(mlx.mlx_ones(&rope.cos, &[_]c_int{ 1, rows, 1, half }, 4, model.dtype, s));
    try mlx.check(mlx.mlx_zeros(&rope.sin, &[_]c_int{ 1, rows, 1, half }, 4, model.dtype, s));
    const runs = [_]h3.ModRun{.{ .start = 0, .end = CALIB_ROWS, .mod_row = 0 }};
    var best: u64 = std.math.maxInt(u64);
    for (0..3) |i| {
        var h = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(h);
        try mlx.check(mlx.mlx_random_normal(&h, &[_]c_int{ rows, hidden }, 2, model.dtype, 0, 1, key, s));
        try mlx.check(mlx.mlx_array_eval(h));
        var sw = io_util.Stopwatch.init(io);
        try model.runBlocks(&h, t_emb, .{ .ctx = null }, &runs, rope, null, null, true, s);
        try mlx.check(mlx.mlx_array_eval(h));
        const us = sw.read() / 1000;
        if (i > 0) best = @min(best, us); // the first run compiles kernels
    }
    return best;
}

/// What a job on this Mac reads and keeps of the engine's group (`distributed.planRows`).
pub const Pair = struct {
    link: *const wire.Link,
    ops: abi.DistOps,
    host_calib_us: *u64,
    link_bytes_per_us: *f64,
    exchanges: *u64,
    /// Each worker's calibration time, by rank (entry 0 unused).
    worker_calib_us: [row_split.max_ranks]u64 = @splat(0),
    /// The least free memory of any worker, less what its model holds.
    worker_free_mib: u64,
};

/// The engine's cluster, set by `distributed.zig` when this server leads a group.
const Hooks = struct {
    /// Whether the group serves the pack at `dir`.
    serves: ?*const fn (dir: []const u8) bool = null,
    /// Every worker told to load the group's video model whole, and ready.
    plan_rows: ?*const fn (dir: []const u8, hidden: i32, blocks: i32) anyerror!Pair = null,
    /// What the last video job did with the worker (`/props` cluster "last_job").
    note_job: ?*const fn (split: [2]u32, line: []const u8) void = null,
};
pub const hooks_shared = @import("../../sdk/util/shared.zig").Shared(Hooks, "h3_cluster", .{}, @This());
pub inline fn hooks() *Hooks {
    return hooks_shared.get();
}

fn noteJob(split: [2]u32, comptime fmt: []const u8, args: anytype) void {
    var buf: [160]u8 = undefined;
    if (hooks().note_job) |f| f(split, std.fmt.bufPrint(&buf, fmt, args) catch "");
}

/// The job this Mac starts with the worker, or null (with the reason in `/props`) when this
/// job runs here alone.
pub const Job = struct {
    split: RowSplit,

    pub fn end(self: *Job) void {
        // A step that failed halfway leaves the workers in its gathers, where END never arrives.
        if (self.split.in_step) return self.split.link.drop();
        self.split.link.sendOpAll(.{ wire.OP_H3_END, 0, 0, 0, 0, 0, 0, 0 }) catch {};
    }
};

pub fn begin(pack_dir: []const u8, io: std.Io, model: *h3.Model, turbo: bool, user_loras: usize, rows: u32, bcast: bool, s: S) !?Job {
    const h = hooks();
    if (!(if (h.serves) |f| f(pack_dir) else false)) return null;
    const name = std.fs.path.basename(pack_dir);
    if (user_loras > 0) return alone("the request's LoRAs live on this Mac only", .{});
    const p = h.plan_rows.?(pack_dir, @intCast(model.cfg.hidden_size), @intCast(model.blocks.len)) catch |err| switch (err) {
        error.DistWorkerNotJoined => return alone("the worker Mac has not joined", .{}),
        error.DistWorkerLoadFailed => return alone("the worker could not load {s}", .{name}),
        else => return err,
    };
    const n = p.link.size;
    // The worker gathers once per load: a calibration that failed here must not gather again without it.
    if (p.link_bytes_per_us.* == 0) p.link_bytes_per_us.* = try row_split.measureGather(p.ops, io);
    if (p.host_calib_us.* == 0) {
        p.host_calib_us.* = try calibrate(model, io, s);
        log.info("[h3-split] this Mac: {d} us per {d}-row pass, the workers: {any} us; {d:.1} GB/s into each Mac\n", .{ p.host_calib_us.*, CALIB_ROWS, p.worker_calib_us[1..n], p.link_bytes_per_us.* / 1000 });
    }
    // Each worker reads every row's keys, so its step needs about what this Mac's would.
    const bcast_row: u64 = if (bcast) @as(u64, model.blocks.len) * model.cfg.hidden_size * 2 else 0;
    const need_mib = config.activationBytes(rows, bcast_row) >> 20;
    const free_mib = p.worker_free_mib;
    if (need_mib > free_mib) return alone("{d}-row steps need {d} MiB on each worker, and one has {d} MiB free", .{ rows, need_mib, free_mib });
    const kv_row: u64 = 2 * @as(u64, model.cfg.num_attention_heads) * model.cfg.attention_head_dim * 2;
    var calib = p.worker_calib_us;
    calib[0] = p.host_calib_us.*;
    // Diagnostic: diag h3-split-share=<0..1> keeps that share of the rows here and splits the rest evenly, paying or not.
    const shares = forcedShares(rows, n) orelse row_split.chooseShares(rows, calib[0..n], p.link_bytes_per_us.*, kv_row, @intCast(model.blocks.len)) orelse
        return alone("{d} rows: the swaps would cost more than the workers save", .{rows});
    var bounds: [row_split.max_ranks + 1]i32 = undefined;
    for (0..n + 1) |r| bounds[r] = @intCast(shares.at[r]);
    const bounds_a = mlx.mlx_array_new_data(&bounds, &[_]c_int{@intCast(n + 1)}, 1, .int32);
    defer _ = mlx.mlx_array_free(bounds_a);
    for (1..n) |k| {
        try p.link.sendOp(.{ wire.OP_H3_JOB, @intFromBool(turbo), @intFromBool(bcast), @intCast(n), 0, 0, 0, 0 }, @intCast(k));
        try p.link.sendNow(bounds_a, @intCast(k));
    }
    const here = shares.count(0);
    noteJob(.{ here, rows - here }, "split {d}/{d} rows over {d} Macs", .{ here, rows - here, n });
    log.info("[h3-split] {d} rows over {d} Macs: {d} here, row bounds {any}\n", .{ rows, n, here, shares.at[0 .. n + 1] });
    p.exchanges.* += 1;
    return .{ .split = .{ .link = p.link, .ops = p.ops, .shares = shares } };
}

/// `diag h3-split-share=<f>`: this Mac keeps that share of `rows`, the workers split the rest evenly.
fn forcedShares(rows: u32, n: u32) ?row_split.Shares {
    const v = env.span(.H3_SPLIT_SHARE) orelse return null;
    const f = std.fmt.parseFloat(f64, v) catch return null;
    if (rows < n) return null;
    var sh: row_split.Shares = .{ .n = n };
    sh.at[1] = std.math.clamp(@as(u32, @intFromFloat(@as(f64, @floatFromInt(rows)) * f)), 1, rows - (n - 1));
    for (2..n) |r| sh.at[r] = sh.at[1] + @as(u32, @intCast((rows - sh.at[1]) * (r - 1) / (n - 1)));
    sh.at[n] = rows;
    return sh;
}

fn alone(comptime fmt: []const u8, args: anytype) ?Job {
    noteJob(.{ 0, 0 }, "alone: " ++ fmt, args);
    log.info("[h3-split] this job runs here alone: " ++ fmt ++ "\n", args);
    return null;
}

/// A worker's side: loads the whole DiT from `dir`, reports its speed, then runs its rows of every step until rank 0
/// stops it.
pub fn serveWorker(allocator: std.mem.Allocator, io: std.Io, link: *const wire.Link, ops: abi.DistOps, dir: []const u8, hidden: i32, blocks: i32) !bool {
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const dit = try std.fs.path.join(allocator, &.{ dir, "transformer.safetensors" });
    defer allocator.free(dit);
    // The pack's own geometry, as rank 0 loads it: a published default (an eps, a two-time gate) would compute other rows.
    var cbuf: [1 << 16]u8 = undefined;
    const geo = try @import("config.zig").geometry(allocator, try @import("../../sdk/media/config_fields.zig").read(io, &cbuf, dir, "config.json"));
    var model = try h3.loadDit(allocator, dit, geo.dit, .bfloat16, s);
    defer model.deinit();
    if (model.cfg.hidden_size != hidden or model.blocks.len != blocks) return error.DistModelMismatch;
    try model.evalWeights();
    var stack: @import("../../sdk/weights/lora.zig").Stack = .{ .allocator = allocator };
    defer stack.deinit();
    var turbo_bound = false;
    const calib = try calibrate(&model, io, s);
    var active: usize = 0;
    _ = mlx.mlx_get_active_memory(&active);
    try link.sendOp(.{ wire.MAGIC, 0, @intCast(active >> 20), @intCast(calib), 0, 0, 0, 0 }, 0);
    log.info("[dist] worker ready ({d} MiB resident, {d} us per {d}-row pass)\n", .{ active >> 20, calib, CALIB_ROWS });
    _ = try row_split.measureGather(ops, io);

    var bcast: ?h3.AttnBroadcast = null;
    defer if (bcast) |*b| b.deinit();
    var steps: u64 = 0;
    var shares: row_split.Shares = .{ .n = 0 };
    while (true) {
        const m = try link.recvOp(0);
        switch (m[0]) {
            wire.OP_STOP => break,
            wire.OP_RELEASE => return true,
            wire.OP_H3_JOB => {
                const turbo = m[1] != 0;
                if (turbo != turbo_bound) {
                    const lora = try std.fs.path.join(allocator, &.{ dir, "turbo_lora.safetensors" });
                    defer allocator.free(lora);
                    const paths: []const []const u8 = if (turbo) &.{lora} else &.{};
                    const scales: []const f32 = if (turbo) &.{1.0} else &.{};
                    try h3.bindLoras(allocator, &stack, &model, paths, scales, turbo);
                    turbo_bound = turbo;
                }
                if (bcast) |*b| b.deinit();
                bcast = if (m[2] != 0) try h3.AttnBroadcast.init(allocator, model.blocks.len) else null;
                const n: u32 = @intCast(m[3]);
                if (n != link.size) return error.DistBadMessage;
                const bounds_a = try link.recvNow(&.{@intCast(n + 1)}, .int32, 0);
                defer _ = mlx.mlx_array_free(bounds_a);
                const bounds = (mlx.mlx_array_data_int32(bounds_a) orelse return error.DistBadMessage)[0 .. n + 1];
                shares = .{ .n = n };
                for (bounds, 0..) |b, r| shares.at[r] = @intCast(b);
            },
            wire.OP_H3_END => {
                if (bcast) |*b| b.deinit();
                bcast = null;
                _ = mlx.mlx_clear_cache();
                log.info("[dist] worker: video job done after {d} steps\n", .{steps});
                steps = 0;
            },
            wire.OP_H3_STEP => {
                if (shares.n == 0) return error.DistBadMessage;
                const n1: c_int = @intCast(shares.count(link.rank));
                const dt = model.dtype;
                var h = try link.recvNow(&.{ n1, @intCast(model.cfg.hidden_size) }, dt, 0);
                defer _ = mlx.mlx_array_free(h);
                const t_emb = try link.recvNow(&.{ m[5], m[6] }, dt, 0);
                defer _ = mlx.mlx_array_free(t_emb);
                const runs_a = try link.recvNow(&.{m[3] * 3}, .int32, 0);
                defer _ = mlx.mlx_array_free(runs_a);
                var rope: h3.RopeTables = .{
                    .cos = try link.recvNow(&.{ 1, n1, 1, m[7] }, dt, 0),
                    .sin = try link.recvNow(&.{ 1, n1, 1, m[7] }, dt, 0),
                };
                defer rope.deinit();
                const flat = (mlx.mlx_array_data_int32(runs_a) orelse return error.DistBadMessage)[0..@intCast(m[3] * 3)];
                const runs = try allocator.alloc(h3.ModRun, @intCast(m[3]));
                defer allocator.free(runs);
                for (runs, 0..) |*r, i| r.* = .{ .start = @intCast(flat[i * 3]), .end = @intCast(flat[i * 3 + 1]), .mod_row = @intCast(flat[i * 3 + 2]) };
                var split: RowSplit = .{ .link = link, .ops = ops, .shares = shares };
                model.split = &split;
                defer model.split = null;
                try model.runBlocks(&h, t_emb, .{ .ctx = null }, runs, rope, null, if (bcast) |*b| b else null, m[4] != 0, s);
                try mlx.check(mlx.mlx_array_eval(h));
                try link.sendNow(h, 0);
                steps += 1;
            },
            else => return error.DistBadMessage,
        }
    }
    return false;
}

fn cat(arrs: []const mlx.mlx_array, axis: c_int, s: S) !mlx.mlx_array {
    const vec = mlx.mlx_vector_array_new_data(arrs.ptr, arrs.len);
    defer _ = mlx.mlx_vector_array_free(vec);
    var o = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_concatenate_axis(&o, vec, axis, s));
    return o;
}

/// `x[lo:hi]` on `axis`, contiguous.
fn sliceAxis(x: mlx.mlx_array, axis: usize, lo: c_int, hi: c_int, s: S) !mlx.mlx_array {
    const sh = mlx.getShape(x);
    var start: [4]c_int = @splat(0);
    var stop: [4]c_int = undefined;
    const step: [4]c_int = @splat(1);
    @memcpy(stop[0..sh.len], sh);
    start[axis] = lo;
    stop[axis] = hi;
    var v = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(v);
    try mlx.check(mlx.mlx_slice(&v, x, &start, sh.len, &stop, sh.len, &step, sh.len, s));
    var o = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_contiguous(&o, v, false, s));
    return o;
}

test "localRuns clips each run to one Mac's rows and renumbers them" {
    const a = std.testing.allocator;
    const runs = [_]h3.ModRun{ .{ .start = 0, .end = 10, .mod_row = 0 }, .{ .start = 10, .end = 100, .mod_row = 3 }, .{ .start = 100, .end = 120, .mod_row = 6 } };
    const lo = try localRuns(a, &runs, 0, 50);
    defer a.free(lo);
    try std.testing.expectEqualSlices(h3.ModRun, &.{ .{ .start = 0, .end = 10, .mod_row = 0 }, .{ .start = 10, .end = 50, .mod_row = 3 } }, lo);
    const hi = try localRuns(a, &runs, 50, 120);
    defer a.free(hi);
    try std.testing.expectEqualSlices(h3.ModRun, &.{ .{ .start = 0, .end = 50, .mod_row = 3 }, .{ .start = 50, .end = 70, .mod_row = 6 } }, hi);
}

test "row split: a job after a failed calibration runs only the collectives its worker still runs" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = std.testing.allocator;
    const s = mlx.gpuStream();
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var model = try fixtureModel(arena.allocator(), &tmp, s);
    defer model.deinit();

    const Group = struct {
        var gathers: u32 = 0;
        var calib_us: u64 = 0;
        var bytes_per_us: f64 = 0;
        var exchanges: u64 = 0;
        var link: wire.Link = undefined;
        fn echo(_: ?*anyopaque, x: abi.Array, out: *abi.Array) callconv(.c) abi.Verdict {
            gathers += 1;
            var o = mlx.mlx_array_new();
            _ = mlx.mlx_array_set(&o, .{ .ctx = x.ctx });
            out.* = .{ .ctx = o.ctx };
            return .ok;
        }
        fn refuse(_: ?*anyopaque, _: abi.Array, _: *abi.Array) callconv(.c) abi.Verdict {
            return .refuse(.failed, "out of memory");
        }
        fn serves(_: []const u8) bool {
            return true;
        }
        fn plan(_: []const u8, _: i32, _: i32) anyerror!Pair {
            return .{
                .link = &link,
                .ops = .{ .all_sum = echo, .all_gather = echo, .world_size = 2 },
                .host_calib_us = &calib_us,
                .link_bytes_per_us = &bytes_per_us,
                .exchanges = &exchanges,
                .worker_free_mib = 0,
            };
        }
    };
    Group.link = .{ .ctx = undefined, .vt = undefined, .rank = 0, .size = 2 };
    hooks().serves = &Group.serves;
    hooks().plan_rows = &Group.plan;
    defer hooks().* = .{};
    // Calibration runs the DiT's blocks, so a split whose gather is refused fails it.
    var two: row_split.Shares = .{ .n = 2 };
    two.at[1] = CALIB_ROWS;
    two.at[2] = 2 * CALIB_ROWS;
    var broken: RowSplit = .{ .link = &Group.link, .ops = .{ .all_sum = Group.refuse, .all_gather = Group.refuse, .world_size = 2 }, .shares = two };
    model.split = &broken;
    try std.testing.expectError(error.DistGatherFailed, begin("/m/H3", std.testing.io, &model, false, 0, 1000, false, s));
    const first = Group.gathers;
    model.split = null;
    try std.testing.expect(try begin("/m/H3", std.testing.io, &model, false, 0, 1000, false, s) == null);
    try std.testing.expectEqual(first, Group.gathers);
    try std.testing.expect(Group.calib_us > 0);
}

test "row split: a step that fails halfway drops the workers instead of sending END" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = std.testing.allocator;
    const s = mlx.gpuStream();
    const Group = struct {
        var last_op: i32 = 0;
        var dropped: u32 = 0;
        var lost = false;
        fn sendOp(_: *const anyopaque, m: wire.Msg, _: u32) anyerror!void {
            last_op = m[0];
        }
        fn sendNow(_: *const anyopaque, _: mlx.mlx_array, _: u32) anyerror!void {}
        fn recvNow(_: *const anyopaque, shape: []const c_int, dtype: mlx.mlx_dtype, _: u32) anyerror!mlx.mlx_array {
            if (lost) return error.DistPeerGone;
            var x = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_zeros(&x, shape.ptr, shape.len, dtype, mlx.gpuStream()));
            return x;
        }
        fn drop(_: *const anyopaque) void {
            dropped += 1;
        }
        const vt: wire.Link.VTable = .{ .send_op = sendOp, .recv_op = undefined, .send_now = sendNow, .recv_now = recvNow, .drop = drop };
    };
    const link: wire.Link = .{ .ctx = undefined, .vt = &Group.vt, .rank = 0, .size = 2 };
    var two: row_split.Shares = .{ .n = 2 };
    two.at[1] = 2;
    two.at[2] = 4;
    var h = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(h);
    try mlx.check(mlx.mlx_zeros(&h, &[_]c_int{ 4, 8 }, 2, .float32, s));
    var rope: h3.RopeTables = .{ .cos = mlx.mlx_array_new(), .sin = mlx.mlx_array_new() };
    defer rope.deinit();
    try mlx.check(mlx.mlx_zeros(&rope.cos, &[_]c_int{ 1, 4, 1, 4 }, 4, .float32, s));
    try mlx.check(mlx.mlx_zeros(&rope.sin, &[_]c_int{ 1, 4, 1, 4 }, 4, .float32, s));
    const runs = [_]h3.ModRun{.{ .start = 0, .end = 4, .mod_row = 0 }};
    for ([_]bool{ false, true }) |fails| {
        Group.lost = fails;
        var job: Job = .{ .split = .{ .link = &link, .ops = undefined, .shares = two } };
        var mine = try job.split.shareRows(h, h, &runs, rope, true, a, s);
        defer mine.deinit(a);
        if (job.split.collectRows(mine.h, s)) |whole| {
            _ = mlx.mlx_array_free(whole);
        } else |err| try std.testing.expect(fails and err == error.DistPeerGone);
        job.end();
        try std.testing.expectEqual(if (fails) wire.OP_H3_STEP else wire.OP_H3_END, Group.last_op);
        try std.testing.expectEqual(@as(u32, @intFromBool(fails)), Group.dropped);
    }
}

/// The conformance fixture's DiT, one block, from a file under `tmp`.
fn fixtureModel(arena: std.mem.Allocator, tmp: *std.testing.TmpDir, s: S) !h3.Model {
    const dit = try @import("plugin.zig").fixtureDit(arena, true, 1);
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "transformer.safetensors", .data = try dit.bytes() });
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = buf[0..try tmp.dir.realPath(std.testing.io, &buf)];
    const path = try std.fs.path.join(arena, &.{ dir, "transformer.safetensors" });
    // The fixture's geometry (`plugin.conformanceFixture`'s config.json).
    const cfg: h3.Config = .{ .hidden_size = 64, .num_layers = 1, .token_refiner_num_layers = 1, .num_attention_heads = 2, .attention_head_dim = 32, .ffn_hidden_size = 64, .text_dim = 64, .timestep_input_dim = 32, .time_embed_hidden_size = 64, .time_embed_dim = 32, .rope_inv_freq_len = 4 };
    return h3.loadDit(std.testing.allocator, path, cfg, .float32, s);
}

test "row split: H3's blocks over three simulated Macs, uneven shares, equal one Mac's" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = std.testing.allocator;
    const s = mlx.gpuStream();
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var model = try fixtureModel(arena.allocator(), &tmp, s);
    defer model.deinit();

    const rows: u32 = 21;
    const hidden: c_int = @intCast(model.cfg.hidden_size);
    const half: c_int = @intCast(model.cfg.rotDim() / 2);
    var key = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(key);
    try mlx.check(mlx.mlx_random_key(&key, 5));
    var x = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x);
    try mlx.check(mlx.mlx_random_normal(&x, &[_]c_int{ @intCast(rows), hidden }, 2, .float32, 0, 1, key, s));
    var rope: h3.RopeTables = .{ .cos = mlx.mlx_array_new(), .sin = mlx.mlx_array_new() };
    defer rope.deinit();
    for ([_]*mlx.mlx_array{ &rope.cos, &rope.sin }, 6..) |table, seed| {
        try mlx.check(mlx.mlx_random_key(&key, seed));
        try mlx.check(mlx.mlx_random_normal(table, &[_]c_int{ 1, @intCast(rows), 1, half }, 4, .float32, 0, 0.5, key, s));
    }
    const t_emb = try model.timeEmbedAs(&.{ .same(500.0), .same(250.0) }, s);
    defer _ = mlx.mlx_array_free(t_emb);
    const runs = [_]h3.ModRun{ .{ .start = 0, .end = 10, .mod_row = 0 }, .{ .start = 10, .end = rows, .mod_row = 3 } };

    var want = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_array_set(&want, x));
    defer _ = mlx.mlx_array_free(want);
    try model.runBlocks(&want, t_emb, .{ .ctx = null }, &runs, rope, null, null, true, s);

    var sh: row_split.Shares = .{ .n = 3 };
    @memcpy(sh.at[0..4], &[_]u32{ 0, 4, 13, rows });
    var g: row_split.SimGroup = .{ .n = sh.n, .a = a };
    g.init();
    defer g.deinit();
    var outs: [3]mlx.mlx_array = @splat(.{ .ctx = null });
    defer for (outs) |o| if (o.ctx != null) {
        _ = mlx.mlx_array_free(o);
    };
    for (0..model.blocks.len + 1) |_| {
        g.pass();
        for (0..sh.n) |r| {
            const lo: c_int = @intCast(sh.at[r]);
            const hi: c_int = @intCast(sh.at[r + 1]);
            var h = try sliceAxis(x, 0, lo, hi, s);
            var mine: h3.RopeTables = .{ .cos = try sliceAxis(rope.cos, 1, lo, hi, s), .sin = try sliceAxis(rope.sin, 1, lo, hi, s) };
            defer mine.deinit();
            const local = try localRuns(a, &runs, sh.at[r], sh.at[r + 1]);
            defer a.free(local);
            var split: RowSplit = .{ .link = undefined, .ops = g.ops(@intCast(r)), .shares = sh };
            model.split = &split;
            defer model.split = null;
            try model.runBlocks(&h, t_emb, .{ .ctx = null }, local, mine, null, null, true, s);
            if (outs[r].ctx != null) _ = mlx.mlx_array_free(outs[r]);
            outs[r] = h;
        }
    }
    const got = try cat(&outs, 0, s);
    defer _ = mlx.mlx_array_free(got);
    try std.testing.expect(try @import("../../sdk/testing/parity.zig").maxAbsDiffF32(got, want, s) < 1e-4);
}
