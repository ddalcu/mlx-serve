//! The sampling area's kernel contract: keyed Gumbel-max sampling (`msv_keyed_sample`). Its output is a token id,
//! so it checks itself (`check`): against a float64 replay of the rule (temperature, top_k, the top_p nucleus,
//! min_p, the Gumbel draw at the row's position) that accepts only the choices the device's f32 sums and fast-math
//! logs can make near a nucleus edge or a score tie; and its stated non-finite rule. Its f32 sums (the normalizer,
//! the nucleus) feed a choice, not an output, so gate 4 does not apply. Served on every Apple GPU (M1 and up).

const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const kernelSource = @import("../../../mlx/kernels.zig").source;
const kc = @import("../../../sdk/testing/kernel_contract/root.zig");
const ks = @import("keyed_sample.zig");
const gr = @import("gumbel_reject.zig");
const SamplingParams = @import("params.zig").SamplingParams;

const spec = kc.spec;
const metal = kc.metal;
const host = kc.host;
const Shape = spec.Shape;

/// Candidates a row sorts (the wrapper's `CANDIDATES`), and the near window (`NEAR`).
const C = 1024;
const NEAR: f32 = 20;

/// Threadgroup bytes: fsh, fsh2, ush (32 each), hist[256], st[4], ck/ci[C], two atomics.
const launch: metal.Launch = .{
    .name = "msv_keyed_sample",
    .inputs = &.{ "L", "seeds", "positions", "cfg", "kcap" },
    .outputs = &.{"TOK"},
    .source = kernelSource("kernels/sampling/keyed_sample.metal"),
    .header = kernelSource("kernels/sampling/keyed_sample_header.metal"),
    .tg_bytes = 3 * 32 * 4 + 256 * 4 + 16 + 2 * C * 4 + 8,
    .m1 = 1024,
    .m2 = 1024,
};

const NAN_RULE = "a NaN or -Inf logit is never drawn; a row holding +Inf draws a +Inf token";

/// A shape's rows are the rows sampled (positions base, base + 1, ...), `k` the vocabulary.
const Sample = struct {
    rig: metal.Rig,
    launch: *const metal.Launch,
    p: ks.Params,
    dt: mlx.mlx_dtype,
    arena: std.heap.ArenaAllocator,
    shape: Shape = undefined,
    logits: []f64 = &.{},
    base: u32 = 0,
    args: [5]mlx.mlx_array = undefined,
    msg: [160]u8 = undefined,

    fn init(a: std.mem.Allocator, p: ks.Params, dt: mlx.mlx_dtype) Sample {
        return .{ .rig = metal.Rig.init(a), .launch = &launch, .p = p, .dt = dt, .arena = .init(a) };
    }

    pub fn deinit(self: *Sample) void {
        self.rig.deinit();
        self.arena.deinit();
    }

    pub fn geometry(_: *const Sample, shape: Shape) ?metal.Geometry {
        if (shape.rows < 1 or shape.rows > 64) return null;
        var g = metal.Geometry{ .grid = .{ 1024 * @as(c_int, @intCast(shape.rows)), 1, 1 }, .tg = .{ 1024, 1, 1 } };
        g.out(&.{@intCast(shape.rows)}, .uint32);
        g.int("V", shape.k);
        g.int("C", C);
        return g;
    }

    pub fn prepare(self: *Sample, shape: Shape, fill: spec.Fill, seed: u64) !bool {
        if (self.geometry(shape) == null) return false;
        self.shape = shape;
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const rows = shape.rows;
        const v = shape.k;
        // Logits shaped like a model's: a broad body, a few hundred tokens near the top.
        self.logits = try a.alloc(f64, rows * v);
        for (self.logits) |*x| x.* = host.rt(self.dt, rng.floatNorm(f64) * 2 - 4 + @as(f64, if (rng.uintLessThan(u32, 1000) == 0) 8 else 0));
        if (fill == .nonfinite) host.plant(self.logits, rows, v);
        self.base = rng.uintLessThan(u32, 4096);
        const rig = &self.rig;
        rig.reset();
        const seeds = try a.alloc(f64, 2 * rows);
        const pos = try a.alloc(f64, rows);
        for (0..rows) |r| {
            seeds[2 * r] = @floatFromInt(@as(u32, @truncate(self.p.seed)));
            seeds[2 * r + 1] = @floatFromInt(@as(u32, @truncate(self.p.seed >> 32)));
            pos[r] = @floatFromInt(self.base + r);
        }
        const cfg = [_]f64{ 1.0 / @max(self.p.temperature, 1e-6), self.p.top_p, NEAR, self.p.min_p };
        var cfg32: [4]f64 = undefined;
        for (&cfg32, cfg) |*o, x| o.* = host.rt(.float32, x);
        self.args = .{
            try rig.input(self.dt, &.{ @intCast(rows), @intCast(v) }, self.logits),
            try rig.input(.uint32, &.{@intCast(2 * rows)}, seeds),
            try rig.input(.uint32, &.{@intCast(rows)}, pos),
            try rig.input(.float32, &.{4}, &cfg32),
            try rig.input(.uint32, &.{1}, &[_]f64{@floatFromInt(self.p.top_k)}),
        };
        return true;
    }

    pub fn run(self: *Sample) !void {
        try self.rig.launch(self.launch, self.geometry(self.shape).?, &self.args);
    }

    pub fn count(self: *const Sample) usize {
        return self.shape.rows;
    }

    /// No float64 values to compare: the token is checked by `check`.
    pub fn reference(_: *const Sample, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }

    fn token(self: *Sample, r: usize) u32 {
        return std.mem.readInt(u32, self.rig.outputBytes()[4 * r ..][0..4], .little);
    }

    fn fail(self: *Sample, comptime fmt: []const u8, args: anytype) ?[]const u8 {
        return std.fmt.bufPrint(&self.msg, fmt, args) catch "check failed";
    }

    pub fn check(self: *Sample, gate: spec.Gate) !?[]const u8 {
        const v = self.shape.k;
        for (0..self.shape.rows) |r| {
            const row = self.logits[r * v ..][0..v];
            const t = self.token(r);
            if (t >= v) return self.fail("row {d} drew id {d} past the vocabulary", .{ r, t });
            if (gate == .nonfinite) {
                const x = row[t];
                if (std.math.isNan(x) or x == -std.math.inf(f64)) return self.fail("row {d} drew a {d} logit", .{ r, x });
                const has_inf = for (row) |y| {
                    if (y == std.math.inf(f64)) break true;
                } else false;
                if (has_inf and x != std.math.inf(f64)) return self.fail("row {d} holds +Inf but drew {d}", .{ r, x });
                continue;
            }
            if (try self.why(r, row, t)) |msg| return msg;
        }
        return null;
    }

    /// Null when `t` is a choice the rule allows row `r` within the device's arithmetic, else why not.
    fn why(self: *Sample, r: usize, row: []const f64, t: u32) !?[]const u8 {
        const a = self.rig.a;
        const p = self.p;
        const inv_t: f32 = @floatCast(host.rt(.float32, 1.0 / @max(p.temperature, 1e-6)));
        const vals = try a.alloc(f64, row.len);
        defer a.free(vals);
        var m = -std.math.inf(f64);
        for (vals, row) |*o, x| {
            o.* = @as(f32, @floatCast(x)) * inv_t;
            m = @max(m, o.*);
        }
        const ids = try a.alloc(u32, row.len);
        defer a.free(ids);
        for (ids, 0..) |*o, i| o.* = @intCast(i);
        std.mem.sort(u32, ids, vals, struct {
            fn lt(x: []const f64, i: u32, j: u32) bool {
                return x[i] > x[j] or (x[i] == x[j] and i < j);
            }
        }.lt);
        const cap: usize = if (p.top_k == 0 or p.top_k > C) C else p.top_k;
        const n: usize = @min(@min(row.len, C), cap);
        var z: f64 = 0;
        for (vals) |x| z += @exp(x - m);
        var norm = z;
        if (p.top_k != 0) {
            norm = 0;
            for (ids[0..n]) |i| norm += @exp(vals[i] - m);
        }
        // The nucleus and min_p cuts, each as early and as late as the device's sums and logs can put them.
        const eps_p = 1e-4;
        const eps_v = 1e-5 * (1 + @abs(m));
        var lo = n;
        var hi = n;
        if (p.top_p > 0 and p.top_p < 1) {
            var cum: f64 = 0;
            var got_lo = false;
            for (ids[0..n], 0..) |i, j| {
                cum += @exp(vals[i] - m) / norm;
                if (!got_lo and cum >= p.top_p - eps_p) {
                    lo = j + 1;
                    got_lo = true;
                }
                if (cum >= p.top_p + eps_p) {
                    hi = j + 1;
                    break;
                }
            }
        }
        if (p.min_p > 0) {
            const floor_v = m + @log(@as(f64, p.min_p));
            for (ids[0..lo], 0..) |i, j| if (vals[i] < floor_v + eps_v) {
                lo = j;
                break;
            };
            for (ids[0..hi], 0..) |i, j| if (vals[i] < floor_v - eps_v) {
                hi = j;
                break;
            };
        }
        const rank = std.mem.indexOfScalar(u32, ids[0..n], t) orelse return self.fail("row {d} drew {d}, outside the {d} candidates", .{ r, t, n });
        if (rank >= hi) return self.fail("row {d} drew rank {d}, past the nucleus (at most {d})", .{ r, rank, hi });
        const pos: u64 = self.base + r;
        const mine = vals[t] + ks.gumbel(p.seed, pos, t);
        for (ids[0..@max(lo, rank + 1)]) |i| {
            const other = vals[i] + ks.gumbel(p.seed, pos, i);
            if (other > mine + 1e-5 * (1 + @abs(other))) return self.fail("row {d} drew {d} (score {d:.6}) where {d} scores {d:.6}", .{ r, t, mine, i, other });
        }
        return null;
    }

    /// The shipped wrapper on the same rows.
    fn wrapper(self: *Sample) ![]const u8 {
        var pos: [64]u32 = undefined;
        for (pos[0..self.shape.rows], 0..) |*o, r| o.* = self.base + @as(u32, @intCast(r));
        const tok = try ks.sample(self.args[0], self.p, pos[0..self.shape.rows], self.rig.stream());
        defer _ = mlx.mlx_array_free(tok);
        return self.rig.bytesOf(&.{tok});
    }
};

fn depthNone(_: Shape) usize {
    return 0;
}

fn sampleSpec(comptime name: []const u8, served: []const Shape) spec.Spec {
    return .{ .name = name, .accum = .none, .depth = depthNone, .out = .f32, .nan = .{ .stated = NAN_RULE }, .served = served };
}

const qwen35: []const Shape = &.{ .{ .rows = 1, .n = 1, .k = 248320 }, .{ .rows = 4, .n = 1, .k = 248320 } };
const qwen35_verify: []const Shape = &.{ .{ .rows = 2, .n = 1, .k = 248320 }, .{ .rows = 5, .n = 1, .k = 248320 } };
const qwen3: []const Shape = &.{ .{ .rows = 1, .n = 1, .k = 151936 }, .{ .rows = 3, .n = 1, .k = 151936 } };
const dsv41: []const Shape = &.{ .{ .rows = 1, .n = 1, .k = 129280 }, .{ .rows = 4, .n = 1, .k = 129280 } };
const dsv41_verify: []const Shape = &.{ .{ .rows = 2, .n = 1, .k = 129280 }, .{ .rows = 4, .n = 1, .k = 129280 } };

/// Threadgroup bytes: pu[32][32], pf[32][32], su[4], sf[2], pi[32], ck/ce/ci[1024].
const reject_launch: metal.Launch = .{
    .name = "msv_gumbel_reject",
    .inputs = &.{ "v_logits", "d_logits", "draft_ids", "fparams", "uparams", "keys" },
    .outputs = &.{"out"},
    .source = gr.SOURCE,
    .header = gr.HEADER_1024,
    .tg_bytes = 2 * 32 * 32 * 4 + 4 * 4 + 2 * 4 + 32 * 4 + 3 * 1024 * 4,
    .m1 = 1024,
    .m2 = 1024,
};

const Reject = struct {
    rig: metal.Rig,
    launch: *const metal.Launch,
    sp: SamplingParams,
    dt: mlx.mlx_dtype,
    arena: std.heap.ArenaAllocator,
    shape: Shape = undefined,
    logits: []f64 = &.{},
    draft_ids: []u32 = &.{},
    keys: [][6]u32 = &.{},
    args: [6]mlx.mlx_array = undefined,
    msg: [160]u8 = undefined,

    fn init(a: std.mem.Allocator, sp: SamplingParams, dt: mlx.mlx_dtype) Reject {
        return .{ .rig = metal.Rig.init(a), .launch = &reject_launch, .sp = sp, .dt = dt, .arena = .init(a) };
    }

    pub fn deinit(self: *Reject) void {
        self.rig.deinit();
        self.arena.deinit();
    }

    pub fn geometry(self: *const Reject, shape: Shape) ?metal.Geometry {
        if (shape.rows < 1 or shape.rows > gr.MAX_ROWS) return null;
        var g = metal.Geometry{ .grid = .{ 1024 * @as(c_int, @intCast(shape.rows)), 1, 1 }, .tg = .{ 1024, 1, 1 } };
        g.out(&.{ @intCast(shape.rows), 2 }, .uint32);
        g.dtype("T", self.dt);
        g.int("V", shape.k);
        g.int("TG", 1024);
        return g;
    }

    pub fn prepare(self: *Reject, shape: Shape, fill: spec.Fill, seed: u64) !bool {
        if (self.geometry(shape) == null) return false;
        self.shape = shape;
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const rows = shape.rows;
        const v = shape.k;
        self.logits = try a.alloc(f64, rows * v);
        for (self.logits) |*x| x.* = host.rt(self.dt, rng.floatNorm(f64) * 2 - 4 + @as(f64, if (rng.uintLessThan(u32, 1000) == 0) 8 else 0));
        if (fill == .nonfinite) host.plant(self.logits, rows, v);
        const rig = &self.rig;
        rig.reset();
        self.draft_ids = try a.alloc(u32, rows);
        self.keys = try a.alloc([6]u32, rows);
        const dids = try a.alloc(f64, rows);
        const keys = try a.alloc(f64, rows * 6);
        for (0..rows) |r| {
            const did: u32 = @intCast(r % v);
            self.draft_ids[r] = did;
            dids[r] = @floatFromInt(did);
            for (0..6) |k| {
                const kv = rng.int(u32);
                self.keys[r][k] = kv;
                keys[r * 6 + k] = @floatFromInt(kv);
            }
        }
        const min_p = self.sp.min_p orelse 0.0;
        const do_m: u32 = if (min_p > 0.0) 1 else 0;
        const lmp: f64 = if (do_m != 0) @log(@max(min_p, 1e-38)) else -std.math.inf(f64);
        const fparams = [_]f64{ host.rt(.float32, 1.0 / @max(self.sp.temperature, 1e-6)), host.rt(.float32, self.sp.top_p), host.rt(.float32, lmp) };
        const uparams = [_]f64{ @floatFromInt(self.sp.top_k), @floatFromInt(do_m), 0, @floatFromInt(rows) };
        const v_in = try rig.input(self.dt, &.{ @intCast(rows), @intCast(v) }, self.logits);
        self.args = .{
            v_in,
            v_in,
            try rig.input(.uint32, &.{@intCast(rows)}, dids),
            try rig.input(.float32, &.{3}, &fparams),
            try rig.input(.uint32, &.{4}, &uparams),
            try rig.input(.uint32, &.{@intCast(rows * 6)}, keys),
        };
        return true;
    }

    pub fn run(self: *Reject) !void {
        try self.rig.launch(self.launch, self.geometry(self.shape).?, &self.args);
    }

    pub fn wrapper(self: *Reject) ![]const u8 {
        const out = try gr.reject(self.args[0], null, self.draft_ids, 0, self.sp, self.keys, self.rig.stream());
        defer _ = mlx.mlx_array_free(out);
        return self.rig.bytesOf(&.{out});
    }

    pub fn count(self: *const Reject) usize {
        return self.shape.rows * 2;
    }

    pub fn reference(_: *const Reject, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }

    pub fn check(self: *Reject, gate: spec.Gate) ?[]const u8 {
        const bytes = self.rig.outputBytes();
        const rows = self.shape.rows;
        const v = self.shape.k;
        const a = self.arena.allocator();
        const row_f32 = a.alloc(f32, v) catch return "oom";
        for (0..rows) |r| {
            const acc = std.mem.readInt(u32, bytes[8 * r ..][0..4], .little);
            const tok = std.mem.readInt(u32, bytes[8 * r + 4 ..][0..4], .little);
            if (acc > 1) return std.fmt.bufPrint(&self.msg, "row {d}: invalid accept flag {d}", .{ r, acc }) catch "bad accept";
            if (tok >= v) return std.fmt.bufPrint(&self.msg, "row {d}: tok {d} >= V {d}", .{ r, tok, v }) catch "bad tok";
            if (gate == .nonfinite) {
                const row = self.logits[r * v ..][0..v];
                const lv = row[tok];
                if (std.math.isNan(lv) or lv == -std.math.inf(f64)) {
                    var any_valid = false;
                    for (row) |x| {
                        if (!std.math.isNan(x) and x != -std.math.inf(f64)) {
                            any_valid = true;
                            break;
                        }
                    }
                    if (any_valid) return std.fmt.bufPrint(&self.msg, "row {d}: drew nonfinite tok {d}", .{ r, tok }) catch "nonfinite tok";
                }
                const has_inf = for (row) |y| {
                    if (y == std.math.inf(f64)) break true;
                } else false;
                if (has_inf and lv != std.math.inf(f64)) {
                    return std.fmt.bufPrint(&self.msg, "row {d}: holds +Inf but drew {d}", .{ r, lv }) catch "missed +Inf";
                }
            } else {
                for (self.logits[r * v .. (r + 1) * v], row_f32) |x, *o| o.* = @floatCast(x);
                const ref = gr.cpuReferencePointMass(a, row_f32, self.draft_ids[r], r + 1 < rows, self.sp, self.keys[r][4], self.keys[r][5]) catch return "ref oom";
                if (tok != ref.tok or acc != ref.accept) {
                    return std.fmt.bufPrint(&self.msg, "row {d}: got ({d},{d}) want ({d},{d})", .{ r, acc, tok, ref.accept, ref.tok }) catch "mismatch";
                }
            }
        }
        return null;
    }
};

const typical_launch: metal.Launch = .{
    .name = "msv_typical_verify",
    .inputs = &.{ "v_logits", "draft_ids", "mask", "fparams", "uparams", "keys" },
    .outputs = &.{ "corr", "accept_p", "accept_floor" },
    .source = gr.TYPICAL_SOURCE,
    .header = gr.HEADER_1024,
    .tg_bytes = reject_launch.tg_bytes,
    .m1 = 1024,
    .m2 = 1024,
};

const TypicalVerify = struct {
    rig: metal.Rig,
    launch: *const metal.Launch,
    sp: SamplingParams,
    dt: mlx.mlx_dtype,
    has_mask: bool = false,
    delta: f32 = 0.2,
    eps: f32 = 1.0,
    arena: std.heap.ArenaAllocator,
    shape: Shape = undefined,
    logits: []f64 = &.{},
    mask_host: []bool = &.{},
    draft_ids: []u32 = &.{},
    keys: [][2]u32 = &.{},
    args: [6]mlx.mlx_array = undefined,
    msg: [160]u8 = undefined,

    fn init(a: std.mem.Allocator, sp: SamplingParams, dt: mlx.mlx_dtype, has_mask: bool) TypicalVerify {
        return .{ .rig = metal.Rig.init(a), .launch = &typical_launch, .sp = sp, .dt = dt, .has_mask = has_mask, .arena = .init(a) };
    }

    pub fn deinit(self: *TypicalVerify) void {
        self.rig.deinit();
        self.arena.deinit();
    }

    pub fn geometry(self: *const TypicalVerify, shape: Shape) ?metal.Geometry {
        if (shape.rows < 2 or shape.rows > gr.MAX_ROWS) return null;
        const m: c_int = @intCast(shape.rows - 1);
        var g = metal.Geometry{ .grid = .{ 1024 * @as(c_int, @intCast(shape.rows)), 1, 1 }, .tg = .{ 1024, 1, 1 } };
        g.out(&.{@intCast(shape.rows)}, .int32);
        g.out(&.{m}, .float32);
        g.out(&.{m}, .float32);
        g.dtype("T", self.dt);
        g.int("V", shape.k);
        g.int("TG", 1024);
        return g;
    }

    pub fn prepare(self: *TypicalVerify, shape: Shape, fill: spec.Fill, seed: u64) !bool {
        if (self.geometry(shape) == null) return false;
        self.shape = shape;
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const rows = shape.rows;
        const m = rows - 1;
        const v = shape.k;
        self.logits = try a.alloc(f64, rows * v);
        for (self.logits) |*x| x.* = host.rt(self.dt, rng.floatNorm(f64) * 2 - 4 + @as(f64, if (rng.uintLessThan(u32, 1000) == 0) 8 else 0));
        if (fill == .nonfinite) host.plant(self.logits, rows, v);
        const rig = &self.rig;
        rig.reset();
        self.draft_ids = try a.alloc(u32, m);
        self.keys = try a.alloc([2]u32, rows);
        const dids = try a.alloc(f64, m);
        const keys = try a.alloc(f64, rows * 2);
        for (0..m) |r| {
            const did: u32 = @intCast(r % v);
            self.draft_ids[r] = did;
            dids[r] = @floatFromInt(did);
        }
        for (0..rows) |r| {
            for (0..2) |k| {
                const kv = rng.int(u32);
                self.keys[r][k] = kv;
                keys[r * 2 + k] = @floatFromInt(kv);
            }
        }
        const min_p = self.sp.min_p orelse 0.0;
        const do_m: u32 = if (min_p > 0.0) 1 else 0;
        const lmp: f64 = if (do_m != 0) @log(@max(min_p, 1e-38)) else -std.math.inf(f64);
        const fparams = [_]f64{
            host.rt(.float32, 1.0 / @max(self.sp.temperature, 1e-6)),
            host.rt(.float32, self.sp.top_p),
            host.rt(.float32, lmp),
            host.rt(.float32, self.delta),
            host.rt(.float32, self.eps),
        };
        const mask_arr = if (self.has_mask) blk: {
            self.mask_host = try a.alloc(bool, v);
            @memset(self.mask_host, false);
            if (v > 3) {
                self.mask_host[0] = true;
                self.mask_host[1] = true;
                self.mask_host[v - 1] = true;
            }
            const raw = try a.alloc(u8, v);
            for (self.mask_host, raw) |mv, *o| o.* = @intFromBool(mv);
            break :blk try rig.inputRaw(.bool_, &.{@intCast(v)}, raw);
        } else blk: {
            self.mask_host = &.{};
            break :blk try rig.inputRaw(.bool_, &.{1}, &[_]u8{0});
        };
        const uparams = [_]f64{ @floatFromInt(self.sp.top_k), @floatFromInt(do_m), @floatFromInt(@as(u32, @intFromBool(self.has_mask))), @floatFromInt(m) };
        self.args = .{
            try rig.input(self.dt, &.{ @intCast(rows), @intCast(v) }, self.logits),
            try rig.input(.int32, &.{@intCast(m)}, dids),
            mask_arr,
            try rig.input(.float32, &.{5}, &fparams),
            try rig.input(.uint32, &.{4}, &uparams),
            try rig.input(.uint32, &.{@intCast(rows * 2)}, keys),
        };
        return true;
    }

    pub fn run(self: *TypicalVerify) !void {
        try self.rig.launch(self.launch, self.geometry(self.shape).?, &self.args);
    }

    pub fn wrapper(self: *TypicalVerify) ![]const u8 {
        const m: u32 = @intCast(self.shape.rows - 1);
        var sp = self.sp;
        if (self.has_mask) sp.suppress_mask = self.args[2];
        var out = try gr.typicalVerify(self.args[0], self.args[1], m, sp, self.delta, self.eps, self.keys, self.rig.stream());
        defer out.deinit();
        return self.rig.bytesOf(&.{ out.corr_samples, out.accept_p, out.accept_floor });
    }

    pub fn count(self: *const TypicalVerify) usize {
        return self.shape.rows + 2 * (self.shape.rows - 1);
    }

    pub fn reference(_: *const TypicalVerify, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }

    pub fn check(self: *TypicalVerify, gate: spec.Gate) ?[]const u8 {
        const bytes = self.rig.outputBytes();
        const rows = self.shape.rows;
        const m = rows - 1;
        const v = self.shape.k;
        const ap_off = rows * 4;
        const af_off = (rows + m) * 4;
        const a = self.arena.allocator();
        const row_f32 = a.alloc(f32, v) catch return "oom";
        for (0..rows) |r| {
            const tok_i = std.mem.readInt(i32, bytes[4 * r ..][0..4], .little);
            if (tok_i < 0 or @as(usize, @intCast(tok_i)) >= v) return std.fmt.bufPrint(&self.msg, "row {d}: bad tok {d}", .{ r, tok_i }) catch "bad tok";
            const tok: u32 = @intCast(tok_i);
            const ap: f32 = if (r < m) @bitCast(std.mem.readInt(u32, bytes[ap_off + 4 * r ..][0..4], .little)) else 0.0;
            const af: f32 = if (r < m) @bitCast(std.mem.readInt(u32, bytes[af_off + 4 * r ..][0..4], .little)) else 0.0;
            if (r < m) {
                if (!std.math.isFinite(ap) or ap < 0.0 or ap > 1.0001) return std.fmt.bufPrint(&self.msg, "row {d}: bad accept_p {d}", .{ r, ap }) catch "bad accept_p";
                if (!std.math.isFinite(af) or af < 0.0 or af > self.eps + 1e-4) return std.fmt.bufPrint(&self.msg, "row {d}: bad accept_floor {d}", .{ r, af }) catch "bad accept_floor";
            }
            if (gate == .nonfinite) {
                const row = self.logits[r * v ..][0..v];
                const lv = row[tok];
                const masked_tok = self.has_mask and self.mask_host[tok];
                var any_valid = false;
                var has_inf = false;
                for (row, 0..) |x, idx| {
                    if (self.has_mask and self.mask_host[idx]) continue;
                    if (!std.math.isNan(x) and x != -std.math.inf(f64)) any_valid = true;
                    if (x == std.math.inf(f64)) has_inf = true;
                }
                if ((masked_tok or std.math.isNan(lv) or lv == -std.math.inf(f64)) and any_valid) {
                    return std.fmt.bufPrint(&self.msg, "row {d}: drew masked/nonfinite tok {d}", .{ r, tok }) catch "nonfinite tok";
                }
                if (has_inf and (masked_tok or lv != std.math.inf(f64))) {
                    return std.fmt.bufPrint(&self.msg, "row {d}: holds +Inf but drew {d}", .{ r, lv }) catch "missed +Inf";
                }
            } else {
                for (self.logits[r * v .. (r + 1) * v], row_f32) |x, *o| o.* = @floatCast(x);
                const did: u32 = if (r < m) self.draft_ids[r] else 0;
                const mk: ?[]const bool = if (self.has_mask) self.mask_host else null;
                const ref = gr.cpuReferenceTypicalVerify(a, row_f32, mk, did, r < m, self.sp, self.delta, self.eps, self.keys[r][0], self.keys[r][1]) catch return "ref oom";
                if (tok != ref.tok) return std.fmt.bufPrint(&self.msg, "row {d}: tok got {d} want {d}", .{ r, tok, ref.tok }) catch "tok mismatch";
                if (r < m) {
                    if (@abs(ap - ref.accept_p) > 2e-4) return std.fmt.bufPrint(&self.msg, "row {d}: accept_p got {d} want {d}", .{ r, ap, ref.accept_p }) catch "accept_p mismatch";
                    if (@abs(af - ref.accept_floor) > 2e-4) return std.fmt.bufPrint(&self.msg, "row {d}: floor got {d} want {d}", .{ r, af, ref.accept_floor }) catch "floor mismatch";
                }
            }
        }
        return null;
    }
};

const one_row_dsv41: []const Shape = &.{ .{ .rows = 1, .n = 1, .k = 129280 }, .{ .rows = 1, .n = 1, .k = 248320 } };

const one_row_max_launch: metal.Launch = .{
    .name = "msv_gumbel_1row_max",
    .inputs = &.{"logits"},
    .outputs = &.{"block_max"},
    .source = gr.MAX_SOURCE,
    .header = gr.HEADER,
    .tg_bytes = 8 * 4,
    .m1 = 1024,
    .m2 = 1024,
};
const one_row_hist_launch: metal.Launch = .{
    .name = "msv_gumbel_1row_hist",
    .inputs = &.{ "logits", "block_max", "fparams", "uparams", "keys" },
    .outputs = &.{ "row_m", "tg_hist", "tg_best_v", "tg_best_i" },
    .source = gr.HIST_SOURCE,
    .header = gr.HEADER,
    .tg_bytes = 8 * 4 + 8 * 4 + 4 + 32 * 8 * 4,
    .m1 = 1024,
    .m2 = 1024,
};
const one_row_gather_launch: metal.Launch = .{
    .name = "msv_gumbel_1row_gather",
    .inputs = &.{ "logits", "row_m", "tg_hist", "fparams", "uparams" },
    .outputs = &.{ "meta", "cand_k", "cand_e", "cand_i", "tg_rest" },
    .source = gr.GATHER_SOURCE,
    .header = gr.HEADER,
    .tg_bytes = 3 * 4 + 8 * 4 + 8 * 4,
    .m1 = 1024,
    .m2 = 1024,
};
const one_row_final_launch: metal.Launch = .{
    .name = "msv_gumbel_1row_final",
    .inputs = &.{ "logits", "row_m", "meta", "cand_k", "cand_e", "cand_i", "tg_rest", "tg_best_v", "tg_best_i", "fparams", "uparams", "keys" },
    .outputs = &.{"tok"},
    .source = gr.FINAL_SOURCE,
    .header = gr.HEADER_1024,
    .tg_bytes = 2 * 32 * 32 * 4 + 4 * 4 + 2 * 4 + 32 * 4 + 3 * 1024 * 4,
    .m1 = 1024,
    .m2 = 1024,
};
fn hostFloatKey(x: f32) u32 {
    const u: u32 = @bitCast(x);
    return if ((u & 0x8000_0000) != 0) ~u else (u ^ 0x8000_0000);
}

fn hostBlockMax(logits: []const f64, out: *[64]f64) void {
    const v = logits.len;
    const chunk = (v + 63) / 64;
    for (0..64) |g| {
        const g0 = g * chunk;
        const g1 = if (g0 < v) @min(g0 + chunk, v) else g0;
        var mx: f32 = -std.math.inf(f32);
        for (g0..g1) |i| {
            const x: f32 = @floatCast(logits[i]);
            if (!std.math.isNan(x) and x > mx) mx = x;
        }
        out[g] = mx;
    }
}

fn hostDrawVal(raw: f32, inv_t: f32) f32 {
    if (std.math.isNan(raw)) return -std.math.inf(f32);
    if (std.math.isInf(raw) and raw > 0) return std.math.floatMax(f32);
    const x = raw * inv_t;
    if (x == 0.0) return 0.0;
    const max_fin: f32 = @bitCast(@as(u32, 0x7f7f_fffe));
    return @min(x, max_fin);
}

fn hostHist(logits: []const f64, inv_t: f32, row_m: f32, hist: *[64 * 32]u32) void {
    @memset(hist, 0);
    if (!(row_m > -std.math.inf(f32))) return;
    const v = logits.len;
    const chunk = (v + 63) / 64;
    for (0..64) |g| {
        const g0 = g * chunk;
        const g1 = if (g0 < v) @min(g0 + chunk, v) else g0;
        for (g0..g1) |i| {
            const val = hostDrawVal(@floatCast(logits[i]), inv_t);
            if (val > -std.math.inf(f32)) {
                const b: usize = @intFromFloat(@min(row_m - val, 31.0));
                hist[g * 32 + b] += 1;
            }
        }
    }
}

const GatherMeta = struct { route: u32, cut: u32, total: u32 };

fn hostGatherMeta(hist: *const [64 * 32]u32, sp: SamplingParams, vocab: usize, row_m: f32) GatherMeta {
    const do_k = sp.top_k > 0 and sp.top_k < vocab;
    const do_p = sp.top_p < 1.0;
    if ((!do_k and !do_p) or !(row_m > -std.math.inf(f32))) return .{ .route = 0, .cut = 31, .total = 0 };
    var c_all: [32]u32 = @splat(0);
    for (0..64) |g| for (0..32) |b| {
        c_all[b] += hist[g * 32 + b];
    };
    var cc: [32]u32 = undefined;
    var lo: [32]f32 = undefined;
    var up: [32]f32 = undefined;
    var run_c: u32 = 0;
    var all: f32 = 0;
    for (0..32) |b| {
        run_c += c_all[b];
        cc[b] = run_c;
        lo[b] = if (b < 31) @as(f32, @floatFromInt(c_all[b])) * @exp(-@as(f32, @floatFromInt(b + 1))) else 0.0;
        up[b] = @as(f32, @floatFromInt(c_all[b])) * @exp(-@as(f32, @floatFromInt(b)));
        all += up[b];
    }
    var head: f32 = 0;
    var up_pre: f32 = 0;
    const p = @max(sp.top_p, 1.17549435e-38);
    var cut: u32 = 0xFF;
    for (0..32) |b| {
        head += lo[b];
        up_pre += up[b];
        const tail = all - up_pre;
        const enough = if (do_k) cc[b] >= sp.top_k else head * (1.0 - p) >= p * (tail * 1.001 + all * 1e-6);
        if (enough) {
            cut = @intCast(b);
            break;
        }
    }
    const total: u32 = if (cut < 32) cc[cut] else 0;
    const route: u32 = if (cut < 31 and total > 0 and total <= 1024) 1 else 2;
    return .{ .route = route, .cut = cut, .total = total };
}

const max_contract_rows: usize = 8;

const OneRowMax = struct {
    rig: metal.Rig,
    launch: *const metal.Launch,
    dt: mlx.mlx_dtype,
    arena: std.heap.ArenaAllocator,
    shape: Shape = undefined,
    logits: []f64 = &.{},
    row_args: [max_contract_rows][1]mlx.mlx_array = undefined,
    row_bytes: [max_contract_rows][]u8 = undefined,
    msg: [160]u8 = undefined,

    fn init(a: std.mem.Allocator, dt: mlx.mlx_dtype) OneRowMax {
        return .{ .rig = metal.Rig.init(a), .launch = &one_row_max_launch, .dt = dt, .arena = .init(a) };
    }
    pub fn deinit(self: *OneRowMax) void {
        self.rig.deinit();
        self.arena.deinit();
    }
    pub fn geometry(self: *const OneRowMax, shape: Shape) ?metal.Geometry {
        if (shape.rows < 1 or shape.rows > max_contract_rows or shape.k < 8192) return null;
        var g = metal.Geometry{ .grid = .{ 64 * 256, 1, 1 }, .tg = .{ 256, 1, 1 } };
        g.out(&.{64}, .float32);
        g.dtype("T", self.dt);
        g.int("V", shape.k);
        return g;
    }
    pub fn prepare(self: *OneRowMax, shape: Shape, fill: spec.Fill, seed: u64) !bool {
        if (self.geometry(shape) == null) return false;
        self.shape = shape;
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const rows = shape.rows;
        const v = shape.k;
        self.logits = try a.alloc(f64, rows * v);
        for (self.logits) |*x| x.* = host.rt(self.dt, rng.floatNorm(f64) * 2 - 4);
        if (fill == .nonfinite) host.plant(self.logits, rows, v);
        self.rig.reset();
        for (0..rows) |r| {
            self.row_args[r] = .{try self.rig.input(self.dt, &.{@intCast(v)}, self.logits[r * v .. (r + 1) * v])};
            self.row_bytes[r] = &.{};
        }
        return true;
    }
    pub fn run(self: *OneRowMax) !void {
        const a = self.arena.allocator();
        const g = self.geometry(self.shape).?;
        for (0..self.shape.rows) |r| {
            try self.rig.launch(self.launch, g, &self.row_args[r]);
            self.row_bytes[r] = try a.dupe(u8, self.rig.outputBytes());
        }
    }
    pub fn count(self: *const OneRowMax) usize {
        return self.shape.rows * 64;
    }
    pub fn reference(_: *const OneRowMax, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }
    pub fn check(self: *OneRowMax, _: spec.Gate) ?[]const u8 {
        const v = self.shape.k;
        for (0..self.shape.rows) |r| {
            var want: [64]f64 = undefined;
            hostBlockMax(self.logits[r * v .. (r + 1) * v], &want);
            const bytes = self.row_bytes[r];
            for (0..64) |g| {
                const got: f32 = @bitCast(std.mem.readInt(u32, bytes[4 * g ..][0..4], .little));
                const exp: f32 = @floatCast(want[g]);
                if (got != exp) return std.fmt.bufPrint(&self.msg, "row {d} chunk {d}: got {d} want {d}", .{ r, g, got, exp }) catch "max mismatch";
            }
        }
        return null;
    }
};

const OneRowHist = struct {
    rig: metal.Rig,
    launch: *const metal.Launch,
    sp: SamplingParams,
    dt: mlx.mlx_dtype,
    arena: std.heap.ArenaAllocator,
    shape: Shape = undefined,
    logits: []f64 = &.{},
    want_m: [max_contract_rows]f32 = undefined,
    want_hist: [max_contract_rows][64 * 32]u32 = undefined,
    row_args: [max_contract_rows][5]mlx.mlx_array = undefined,
    row_bytes: [max_contract_rows][]u8 = undefined,
    msg: [160]u8 = undefined,

    fn init(a: std.mem.Allocator, sp: SamplingParams, dt: mlx.mlx_dtype) OneRowHist {
        return .{ .rig = metal.Rig.init(a), .launch = &one_row_hist_launch, .sp = sp, .dt = dt, .arena = .init(a) };
    }
    pub fn deinit(self: *OneRowHist) void {
        self.rig.deinit();
        self.arena.deinit();
    }
    pub fn geometry(self: *const OneRowHist, shape: Shape) ?metal.Geometry {
        if (shape.rows < 1 or shape.rows > max_contract_rows or shape.k < 8192) return null;
        var g = metal.Geometry{ .grid = .{ 64 * 256, 1, 1 }, .tg = .{ 256, 1, 1 } };
        g.out(&.{1}, .float32);
        g.out(&.{64 * 32}, .uint32);
        g.out(&.{64}, .float32);
        g.out(&.{64}, .uint32);
        g.unread = (1 << 2) | (1 << 3);
        g.dtype("T", self.dt);
        g.int("V", shape.k);
        return g;
    }
    pub fn prepare(self: *OneRowHist, shape: Shape, fill: spec.Fill, seed: u64) !bool {
        if (self.geometry(shape) == null) return false;
        self.shape = shape;
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const rows = shape.rows;
        const v = shape.k;
        self.logits = try a.alloc(f64, rows * v);
        for (self.logits) |*x| x.* = host.rt(self.dt, rng.floatNorm(f64) * 2 - 4);
        if (fill == .nonfinite) host.plant(self.logits, rows, v);
        const inv_t: f32 = @floatCast(host.rt(.float32, 1.0 / @max(self.sp.temperature, 1e-6)));
        const min_p = self.sp.min_p orelse 0.0;
        const do_m: u32 = if (min_p > 0.0) 1 else 0;
        const lmp: f64 = if (do_m != 0) @log(@max(min_p, 1e-38)) else -std.math.inf(f64);
        const fparams = [_]f64{ inv_t, host.rt(.float32, self.sp.top_p), host.rt(.float32, lmp) };
        const uparams = [_]f64{ @floatFromInt(self.sp.top_k), @floatFromInt(do_m) };
        self.rig.reset();
        const fp_arr = try self.rig.input(.float32, &.{3}, &fparams);
        const up_arr = try self.rig.input(.uint32, &.{2}, &uparams);
        for (0..rows) |r| {
            const rlog = self.logits[r * v .. (r + 1) * v];
            var bm: [64]f64 = undefined;
            hostBlockMax(rlog, &bm);
            var grm: f32 = -std.math.inf(f32);
            for (bm) |x| {
                const xf: f32 = @floatCast(x);
                if (!std.math.isNan(xf) and xf > grm) grm = xf;
            }
            self.want_m[r] = hostDrawVal(grm, inv_t);
            hostHist(rlog, inv_t, self.want_m[r], &self.want_hist[r]);
            const keys = [_]f64{ @floatFromInt(rng.int(u32)), @floatFromInt(rng.int(u32)) };
            self.row_args[r] = .{
                try self.rig.input(self.dt, &.{@intCast(v)}, rlog),
                try self.rig.input(.float32, &.{64}, &bm),
                fp_arr,
                up_arr,
                try self.rig.input(.uint32, &.{2}, &keys),
            };
            self.row_bytes[r] = &.{};
        }
        return true;
    }
    pub fn run(self: *OneRowHist) !void {
        const a = self.arena.allocator();
        const g = self.geometry(self.shape).?;
        for (0..self.shape.rows) |r| {
            try self.rig.launch(self.launch, g, &self.row_args[r]);
            self.row_bytes[r] = try a.dupe(u8, self.rig.outputBytes());
        }
    }
    pub fn count(self: *const OneRowHist) usize {
        return self.shape.rows * (1 + 64 * 32);
    }
    pub fn reference(_: *const OneRowHist, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }
    pub fn check(self: *OneRowHist, _: spec.Gate) ?[]const u8 {
        for (0..self.shape.rows) |r| {
            const bytes = self.row_bytes[r];
            const got_m: f32 = @bitCast(std.mem.readInt(u32, bytes[0..4], .little));
            if (got_m != self.want_m[r]) return std.fmt.bufPrint(&self.msg, "row {d} row_m: got {d} want {d}", .{ r, got_m, self.want_m[r] }) catch "row_m mismatch";
            for (0..64 * 32) |i| {
                const got = std.mem.readInt(u32, bytes[4 + 4 * i ..][0..4], .little);
                const want = self.want_hist[r][i];
                if (got != want) return std.fmt.bufPrint(&self.msg, "row {d} bin {d}: got {d} want {d}", .{ r, i, got, want }) catch "hist bin mismatch";
            }
        }
        return null;
    }
};

const OneRowGather = struct {
    rig: metal.Rig,
    launch: *const metal.Launch,
    sp: SamplingParams,
    dt: mlx.mlx_dtype,
    arena: std.heap.ArenaAllocator,
    shape: Shape = undefined,
    logits: []f64 = &.{},
    row_m: [max_contract_rows]f32 = undefined,
    row_hist: [max_contract_rows][64 * 32]u32 = undefined,
    row_args: [max_contract_rows][5]mlx.mlx_array = undefined,
    row_bytes: [max_contract_rows][]u8 = undefined,
    msg: [160]u8 = undefined,

    fn init(a: std.mem.Allocator, sp: SamplingParams, dt: mlx.mlx_dtype) OneRowGather {
        return .{ .rig = metal.Rig.init(a), .launch = &one_row_gather_launch, .sp = sp, .dt = dt, .arena = .init(a) };
    }
    pub fn deinit(self: *OneRowGather) void {
        self.rig.deinit();
        self.arena.deinit();
    }
    pub fn geometry(self: *const OneRowGather, shape: Shape) ?metal.Geometry {
        if (shape.rows < 1 or shape.rows > max_contract_rows or shape.k < 8192) return null;
        var g = metal.Geometry{ .grid = .{ 64 * 256, 1, 1 }, .tg = .{ 256, 1, 1 } };
        g.out(&.{3}, .uint32);
        g.out(&.{1024}, .uint32);
        g.out(&.{1024}, .float32);
        g.out(&.{1024}, .uint32);
        g.out(&.{64}, .float32);
        g.dtype("T", self.dt);
        g.int("V", shape.k);
        g.int("CAP", 1024);
        return g;
    }
    pub fn prepare(self: *OneRowGather, shape: Shape, fill: spec.Fill, seed: u64) !bool {
        if (self.geometry(shape) == null) return false;
        self.shape = shape;
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const rows = shape.rows;
        const v = shape.k;
        self.logits = try a.alloc(f64, rows * v);
        for (self.logits) |*x| x.* = host.rt(self.dt, rng.floatNorm(f64) * 2 - 4 + @as(f64, if (rng.uintLessThan(u32, 1000) == 0) 8 else 0));
        if (fill == .nonfinite) host.plant(self.logits, rows, v);
        const inv_t: f32 = @floatCast(host.rt(.float32, 1.0 / @max(self.sp.temperature, 1e-6)));
        const min_p = self.sp.min_p orelse 0.0;
        const do_m: u32 = if (min_p > 0.0) 1 else 0;
        const lmp: f64 = if (do_m != 0) @log(@max(min_p, 1e-38)) else -std.math.inf(f64);
        const fparams = [_]f64{ inv_t, host.rt(.float32, self.sp.top_p), host.rt(.float32, lmp) };
        const uparams = [_]f64{ @floatFromInt(self.sp.top_k), @floatFromInt(do_m) };
        self.rig.reset();
        const fp_arr = try self.rig.input(.float32, &.{3}, &fparams);
        const up_arr = try self.rig.input(.uint32, &.{2}, &uparams);
        for (0..rows) |r| {
            const rlog = self.logits[r * v .. (r + 1) * v];
            var bm: [64]f64 = undefined;
            hostBlockMax(rlog, &bm);
            var grm: f32 = -std.math.inf(f32);
            for (bm) |x| {
                const xf: f32 = @floatCast(x);
                if (!std.math.isNan(xf) and xf > grm) grm = xf;
            }
            const rm = hostDrawVal(grm, inv_t);
            self.row_m[r] = rm;
            hostHist(rlog, inv_t, rm, &self.row_hist[r]);
            var hist_f64: [64 * 32]f64 = undefined;
            for (self.row_hist[r], &hist_f64) |hv, *o| o.* = @floatFromInt(hv);
            const rm_v = [_]f64{rm};
            self.row_args[r] = .{
                try self.rig.input(self.dt, &.{@intCast(v)}, rlog),
                try self.rig.input(.float32, &.{1}, &rm_v),
                try self.rig.input(.uint32, &.{64 * 32}, &hist_f64),
                fp_arr,
                up_arr,
            };
            self.row_bytes[r] = &.{};
        }
        return true;
    }
    pub fn run(self: *OneRowGather) !void {
        const a = self.arena.allocator();
        const g = self.geometry(self.shape).?;
        for (0..self.shape.rows) |r| {
            try self.rig.launch(self.launch, g, &self.row_args[r]);
            self.row_bytes[r] = try a.dupe(u8, self.rig.outputBytes());
        }
    }
    pub fn count(self: *const OneRowGather) usize {
        return self.shape.rows * (3 + 3 * 1024 + 64);
    }
    pub fn reference(_: *const OneRowGather, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }
    pub fn check(self: *OneRowGather, _: spec.Gate) ?[]const u8 {
        const v = self.shape.k;
        const inv_t: f32 = @floatCast(host.rt(.float32, 1.0 / @max(self.sp.temperature, 1e-6)));
        const do_k = self.sp.top_k > 0 and self.sp.top_k < v;
        const do_p = self.sp.top_p < 1.0;
        const chunk = (v + 63) / 64;
        for (0..self.shape.rows) |r| {
            const bytes = self.row_bytes[r];
            const got_route = std.mem.readInt(u32, bytes[0..4], .little);
            const got_cut = std.mem.readInt(u32, bytes[4..8], .little);
            const got_total = std.mem.readInt(u32, bytes[8..12], .little);
            const want = hostGatherMeta(&self.row_hist[r], self.sp, v, self.row_m[r]);
            if (got_route != want.route or got_cut != want.cut or got_total != want.total) {
                return std.fmt.bufPrint(&self.msg, "row {d} meta: got ({d},{d},{d}) want ({d},{d},{d})", .{ r, got_route, got_cut, got_total, want.route, want.cut, want.total }) catch "meta mismatch";
            }
            if (want.route == 1) {
                const ck_off: usize = 12;
                const ce_off: usize = ck_off + 1024 * 4;
                const ci_off: usize = ce_off + 1024 * 4;
                const tr_off: usize = ci_off + 1024 * 4;
                const rlog = self.logits[r * v .. (r + 1) * v];
                const m = self.row_m[r];
                var off: usize = 0;
                for (0..64) |g| {
                    const g0 = g * chunk;
                    const g1 = if (g0 < v) @min(g0 + chunk, v) else g0;
                    var want_rest: f64 = 0;
                    for (g0..g1) |i| {
                        const val = hostDrawVal(@floatCast(rlog[i]), inv_t);
                        const hit = (val > -std.math.inf(f32)) and (@as(u32, @intFromFloat(@min(m - val, 31.0))) <= want.cut);
                        if (hit) {
                            const gk = std.mem.readInt(u32, bytes[ck_off + 4 * off ..][0..4], .little);
                            const ge: f32 = @bitCast(std.mem.readInt(u32, bytes[ce_off + 4 * off ..][0..4], .little));
                            const gi = std.mem.readInt(u32, bytes[ci_off + 4 * off ..][0..4], .little);
                            const wk = hostFloatKey(val);
                            const we: f32 = @exp(val - m);
                            if (gk != wk or gi != @as(u32, @intCast(i))) {
                                return std.fmt.bufPrint(&self.msg, "row {d} cand[{d}]: got ({x},{d}) want ({x},{d})", .{ r, off, gk, gi, wk, i }) catch "cand mismatch";
                            }
                            if (!std.math.isFinite(ge) or @abs(ge - we) > 1e-5 * @max(@abs(we), 1e-12)) {
                                return std.fmt.bufPrint(&self.msg, "row {d} cand_e[{d}]: got {d} want {d}", .{ r, off, ge, we }) catch "cand_e mismatch";
                            }
                            off += 1;
                        } else if (!do_k and do_p and val > -std.math.inf(f32)) {
                            want_rest += @exp(@as(f64, val - m));
                        }
                    }
                    const got_rest: f32 = @bitCast(std.mem.readInt(u32, bytes[tr_off + 4 * g ..][0..4], .little));
                    const wr_f32: f32 = @floatCast(want_rest);
                    if (!std.math.isFinite(got_rest) or (@abs(@as(f64, got_rest) - want_rest) > 1e-4 * @max(@abs(want_rest), 1e-12) and got_rest != wr_f32)) {
                        return std.fmt.bufPrint(&self.msg, "row {d} tg_rest[{d}]: got {d} want {d}", .{ r, g, got_rest, wr_f32 }) catch "tg_rest mismatch";
                    }
                }
                if (off != want.total) return std.fmt.bufPrint(&self.msg, "row {d} gathered {d} != total {d}", .{ r, off, want.total }) catch "gather count";
            }
        }
        return null;
    }
};

const OneRowFinal = struct {
    rig: metal.Rig,
    aux: metal.Rig,
    launch: *const metal.Launch,
    sp: SamplingParams,
    dt: mlx.mlx_dtype,
    arena: std.heap.ArenaAllocator,
    shape: Shape = undefined,
    logits: []f64 = &.{},
    k0: [max_contract_rows]u32 = undefined,
    k1: [max_contract_rows]u32 = undefined,
    v2d: mlx.mlx_array = undefined,
    row_args: [max_contract_rows][12]mlx.mlx_array = undefined,
    row_bytes: [max_contract_rows][]u8 = undefined,
    msg: [160]u8 = undefined,

    fn init(a: std.mem.Allocator, sp: SamplingParams, dt: mlx.mlx_dtype) OneRowFinal {
        return .{ .rig = metal.Rig.init(a), .aux = metal.Rig.init(a), .launch = &one_row_final_launch, .sp = sp, .dt = dt, .arena = .init(a) };
    }
    pub fn deinit(self: *OneRowFinal) void {
        self.rig.deinit();
        self.aux.deinit();
        self.arena.deinit();
    }
    pub fn geometry(self: *const OneRowFinal, shape: Shape) ?metal.Geometry {
        if (shape.rows < 1 or shape.rows > max_contract_rows or shape.k < 8192) return null;
        var g = metal.Geometry{ .grid = .{ 1024, 1, 1 }, .tg = .{ 1024, 1, 1 } };
        g.out(&.{1}, .uint32);
        g.dtype("T", self.dt);
        g.int("V", shape.k);
        g.int("TG", 1024);
        return g;
    }
    pub fn prepare(self: *OneRowFinal, shape: Shape, fill: spec.Fill, seed: u64) !bool {
        if (self.geometry(shape) == null) return false;
        self.shape = shape;
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const rows = shape.rows;
        const v = shape.k;
        self.logits = try a.alloc(f64, rows * v);
        for (self.logits) |*x| x.* = host.rt(self.dt, rng.floatNorm(f64) * 2 - 4 + @as(f64, if (rng.uintLessThan(u32, 1000) == 0) 8 else 0));
        if (fill == .nonfinite) host.plant(self.logits, rows, v);
        const min_p = self.sp.min_p orelse 0.0;
        const do_m: u32 = if (min_p > 0.0) 1 else 0;
        const lmp: f64 = if (do_m != 0) @log(@max(min_p, 1e-38)) else -std.math.inf(f64);
        const fparams_v = [_]f64{ host.rt(.float32, 1.0 / @max(self.sp.temperature, 1e-6)), host.rt(.float32, self.sp.top_p), host.rt(.float32, lmp) };
        const uparams_v = [_]f64{ @floatFromInt(self.sp.top_k), @floatFromInt(do_m) };
        self.rig.reset();
        self.aux.reset();
        const fparams = try self.rig.input(.float32, &.{3}, &fparams_v);
        const uparams = try self.rig.input(.uint32, &.{2}, &uparams_v);
        self.v2d = try self.rig.input(self.dt, &.{ 1, @intCast(v) }, self.logits[0..v]);

        var g1 = metal.Geometry{ .grid = .{ 64 * 256, 1, 1 }, .tg = .{ 256, 1, 1 } };
        g1.out(&.{64}, .float32);
        g1.dtype("T", self.dt);
        g1.int("V", v);

        var g2 = metal.Geometry{ .grid = .{ 64 * 256, 1, 1 }, .tg = .{ 256, 1, 1 } };
        g2.out(&.{1}, .float32);
        g2.out(&.{64 * 32}, .uint32);
        g2.out(&.{64}, .float32);
        g2.out(&.{64}, .uint32);
        g2.dtype("T", self.dt);
        g2.int("V", v);

        var g3 = metal.Geometry{ .grid = .{ 64 * 256, 1, 1 }, .tg = .{ 256, 1, 1 } };
        g3.out(&.{3}, .uint32);
        g3.out(&.{1024}, .uint32);
        g3.out(&.{1024}, .float32);
        g3.out(&.{1024}, .uint32);
        g3.out(&.{64}, .float32);
        g3.dtype("T", self.dt);
        g3.int("V", v);
        g3.int("CAP", 1024);

        for (0..rows) |r| {
            self.k0[r] = rng.int(u32);
            self.k1[r] = rng.int(u32);
            const keys_v = [_]f64{ @floatFromInt(self.k0[r]), @floatFromInt(self.k1[r]) };
            const v_in = try self.rig.input(self.dt, &.{@intCast(v)}, self.logits[r * v .. (r + 1) * v]);
            const keys = try self.rig.input(.uint32, &.{2}, &keys_v);

            try self.aux.launch(&one_row_max_launch, g1, &.{v_in});
            const bm_arr = try self.rig.inputRaw(.float32, &.{64}, self.aux.outputBytes());

            try self.aux.launch(&one_row_hist_launch, g2, &.{ v_in, bm_arr, fparams, uparams, keys });
            const b2 = self.aux.outputBytes();
            const row_m = try self.rig.inputRaw(.float32, &.{1}, b2[0..4]);
            const tg_hist = try self.rig.inputRaw(.uint32, &.{64 * 32}, b2[4 .. 4 + 64 * 32 * 4]);
            const tg_bv_off = 4 + 64 * 32 * 4;
            const tg_best_v = try self.rig.inputRaw(.float32, &.{64}, b2[tg_bv_off .. tg_bv_off + 64 * 4]);
            const tg_best_i = try self.rig.inputRaw(.uint32, &.{64}, b2[tg_bv_off + 64 * 4 .. tg_bv_off + 128 * 4]);

            try self.aux.launch(&one_row_gather_launch, g3, &.{ v_in, row_m, tg_hist, fparams, uparams });
            const b3 = self.aux.outputBytes();
            const meta = try self.rig.inputRaw(.uint32, &.{3}, b3[0..12]);
            const cand_k = try self.rig.inputRaw(.uint32, &.{1024}, b3[12 .. 12 + 1024 * 4]);
            const cand_e = try self.rig.inputRaw(.float32, &.{1024}, b3[12 + 1024 * 4 .. 12 + 2048 * 4]);
            const cand_i = try self.rig.inputRaw(.uint32, &.{1024}, b3[12 + 2048 * 4 .. 12 + 3072 * 4]);
            const tg_rest = try self.rig.inputRaw(.float32, &.{64}, b3[12 + 3072 * 4 .. 12 + 3072 * 4 + 64 * 4]);

            self.row_args[r] = .{ v_in, row_m, meta, cand_k, cand_e, cand_i, tg_rest, tg_best_v, tg_best_i, fparams, uparams, keys };
            self.row_bytes[r] = &.{};
        }
        return true;
    }
    pub fn run(self: *OneRowFinal) !void {
        const a = self.arena.allocator();
        const g = self.geometry(self.shape).?;
        for (0..self.shape.rows) |r| {
            try self.rig.launch(self.launch, g, &self.row_args[r]);
            self.row_bytes[r] = try a.dupe(u8, self.rig.outputBytes());
        }
    }
    pub fn wrapper(self: *OneRowFinal) ![]const u8 {
        const tok = try gr.sample1Row64(self.v2d, self.sp, self.k0[0], self.k1[0], self.rig.stream());
        defer _ = mlx.mlx_array_free(tok);
        return self.rig.bytesOf(&.{tok});
    }
    pub fn count(self: *const OneRowFinal) usize {
        return self.shape.rows;
    }
    pub fn reference(_: *const OneRowFinal, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }
    pub fn check(self: *OneRowFinal, gate: spec.Gate) ?[]const u8 {
        const v = self.shape.k;
        const a = self.arena.allocator();
        const row_f32 = a.alloc(f32, v) catch return "oom";
        for (0..self.shape.rows) |r| {
            const tok = std.mem.readInt(u32, self.row_bytes[r][0..4], .little);
            if (tok >= v) return std.fmt.bufPrint(&self.msg, "row {d}: tok {d} >= V {d}", .{ r, tok, v }) catch "bad tok";
            const row = self.logits[r * v .. (r + 1) * v];
            if (gate == .nonfinite) {
                const lv = row[tok];
                if (std.math.isNan(lv) or lv == -std.math.inf(f64)) {
                    for (row) |x| {
                        if (!std.math.isNan(x) and x != -std.math.inf(f64)) return std.fmt.bufPrint(&self.msg, "row {d}: drew nonfinite tok {d}", .{ r, tok }) catch "nonfinite";
                    }
                }
                const has_inf = for (row) |y| {
                    if (y == std.math.inf(f64)) break true;
                } else false;
                if (has_inf and lv != std.math.inf(f64)) return std.fmt.bufPrint(&self.msg, "row {d}: holds +Inf but drew {d}", .{ r, lv }) catch "missed +Inf";
            } else {
                for (row, row_f32) |x, *o| o.* = @floatCast(x);
                const ref = gr.cpuReferencePointMass(a, row_f32, 0, false, self.sp, self.k0[r], self.k1[r]) catch return "ref oom";
                if (tok != ref.tok) return std.fmt.bufPrint(&self.msg, "row {d}: got {d} want {d}", .{ r, tok, ref.tok }) catch "mismatch";
            }
        }
        return null;
    }
};

pub fn register(set: *kc.Set) !void {
    const a = set.a;
    try set.add(Sample, .init(a, .{ .seed = 1234, .temperature = 1.0, .top_p = 0.95, .top_k = 20 }, .bfloat16), sampleSpec("keyed_sample bf16 (T 1, top_k 20, top_p 0.95)", qwen35), null);
    try set.add(Sample, .init(a, .{ .seed = 99, .temperature = 0.7, .top_p = 0.9, .top_k = 0 }, .float32), sampleSpec("keyed_sample f32 (T 0.7, top_p 0.9)", qwen35), null);
    try set.add(Sample, .init(a, .{ .seed = 7, .temperature = 2.0, .top_p = 1.0, .top_k = 0 }, .float32), sampleSpec("keyed_sample f32 (T 2, no cut: the radix path)", qwen3), null);
    try set.add(Sample, .init(a, .{ .seed = 5, .temperature = 0.8, .top_p = 1.0, .top_k = 40, .min_p = 0.05 }, .bfloat16), sampleSpec("keyed_sample bf16 (top_k 40, min_p 0.05)", qwen3), null);
    try set.add(Reject, .init(a, .{ .temperature = 1.0, .top_p = 0.95, .top_k = 0 }, .float32), sampleSpec("gumbel_reject f32 (T 1, top_p 0.95, V=129280)", dsv41), null);
    try set.add(Reject, .init(a, .{ .temperature = 0.8, .top_p = 0.95, .top_k = 40, .min_p = 0.05 }, .bfloat16), sampleSpec("gumbel_reject bf16 (T 0.8, top_k 40, top_p 0.95, min_p 0.05)", dsv41), null);
    try set.add(OneRowMax, .init(a, .float32), sampleSpec("gumbel_1row_max f32 (64-TG block_max)", one_row_dsv41), null);
    try set.add(OneRowHist, .init(a, .{ .temperature = 1.0, .top_p = 0.95, .top_k = 0 }, .float32), sampleSpec("gumbel_1row_hist f32 (64-TG nat hist)", one_row_dsv41), null);
    try set.add(OneRowGather, .init(a, .{ .temperature = 1.0, .top_p = 0.95, .top_k = 0 }, .float32), sampleSpec("gumbel_1row_gather f32 (64-TG shortlist)", one_row_dsv41), null);
    try set.add(OneRowFinal, .init(a, .{ .temperature = 1.0, .top_p = 0.95, .top_k = 0 }, .float32), sampleSpec("gumbel_1row_final f32 (64-TG 1-row draw)", one_row_dsv41), null);
    try set.add(TypicalVerify, .init(a, .{ .temperature = 0.8, .top_p = 0.95, .top_k = 20 }, .bfloat16, false), sampleSpec("typical_verify bf16 (T 0.8, top_k 20, top_p 0.95, V=248320)", qwen35_verify), null);
    try set.add(TypicalVerify, .init(a, .{ .temperature = 1.0, .top_p = 0.95, .top_k = 0, .min_p = 0.05 }, .float32, false), sampleSpec("typical_verify f32 (T 1, top_p 0.95, min_p 0.05, V=129280)", dsv41_verify), null);
    try set.add(TypicalVerify, .init(a, .{ .temperature = 1.0, .top_p = 1.0, .top_k = 0 }, .bfloat16, true), sampleSpec("typical_verify bf16 (T 1, unfiltered + mask, V=248320)", qwen35_verify), null);
    try set.add(TypicalVerify, .init(a, .{ .temperature = 2.0, .top_p = 0.99, .top_k = 0 }, .bfloat16, false), sampleSpec("typical_verify bf16 (T 2, top_p 0.99 radix, V=129280)", dsv41_verify), null);
}

// ── tests ──

test "kernel contract sampling: each declared launch is the shipped wrapper's, byte for byte" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const a = std.testing.allocator;
    var set = kc.Set.init(a);
    defer set.deinit();
    try register(&set);
    for (set.kernels.items[0..4]) |k| {
        const t: *Sample = @ptrCast(@alignCast(k.ctx));
        try std.testing.expect(try t.prepare(k.spec.served[1], .random, 7));
        try t.run();
        const ours = try a.dupe(u8, t.rig.outputBytes());
        defer a.free(ours);
        try std.testing.expectEqualSlices(u8, try t.wrapper(), ours);
    }
    for (set.kernels.items[4..6]) |k| {
        const t: *Reject = @ptrCast(@alignCast(k.ctx));
        try std.testing.expect(try t.prepare(k.spec.served[1], .random, 7));
        try t.run();
        const ours = try a.dupe(u8, t.rig.outputBytes());
        defer a.free(ours);
        try std.testing.expectEqualSlices(u8, try t.wrapper(), ours);
    }
    {
        const k = set.kernels.items[9];
        const t: *OneRowFinal = @ptrCast(@alignCast(k.ctx));
        try std.testing.expect(try t.prepare(k.spec.served[0], .random, 7));
        try t.run();
        const ours = try a.dupe(u8, t.rig.outputBytes());
        defer a.free(ours);
        try std.testing.expectEqualSlices(u8, try t.wrapper(), ours);
    }
    for (set.kernels.items[10..14]) |k| {
        const t: *TypicalVerify = @ptrCast(@alignCast(k.ctx));
        try std.testing.expect(try t.prepare(k.spec.served[1], .random, 7));
        try t.run();
        const ours = try a.dupe(u8, t.rig.outputBytes());
        defer a.free(ours);
        try std.testing.expectEqualSlices(u8, try t.wrapper(), ours);
    }
}

test "kernel contract sampling gates 1-4: all sampling kernels pass gates 1-4" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const a = std.testing.allocator;
    var set = kc.Set.init(a);
    defer set.deinit();
    try register(&set);
    var t: kc.gates.Tally = .{};
    try kc.gates.runAll(a, set.kernels.items, 0xc0de, &t);
    std.debug.print("SUMMARY sampling gates 1-4: {d}/{d} passed\n", .{ t.passed, t.kernels });
    try std.testing.expectEqual(set.kernels.items.len, t.passed);
    try std.testing.expectEqual(@as(usize, 0), t.problems());
}
