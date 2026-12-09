//! YuE2's kernel contract: batched rotate-half QKV split + per-head RMSNorm + offset RoPE + transpose.
//! Listed in `kernel_contract/registry.zig`.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const kc = @import("../../sdk/testing/kernel_contract/root.zig");
const k = @import("kernels.zig");

const spec = kc.spec;
const metal = kc.metal;
const Shape = spec.Shape;

const EPS: f32 = 1e-6;

const qkv_rope_launch = metal.Launch{
    .name = "msv_yue2_qkv_rope",
    .inputs = &.{ "y", "qn", "kn", "inv_freq", "offsets", "eps" },
    .outputs = &.{ "q", "k", "vo" },
    .source = k.QKV_ROPE_SOURCE,
    .tg_bytes = 0,
    .m1 = 1024,
    .m2 = 1024,
};

fn depth128(_: Shape) usize {
    return 128;
}

const QkvRope = struct {
    rig: metal.Rig,
    launch: *const metal.Launch,
    b: c_int,
    h: c_int,
    kv: c_int,
    arena: std.heap.ArenaAllocator,
    shape: Shape = undefined,
    y: []f64 = &.{},
    qn: []f64 = &.{},
    kn: []f64 = &.{},
    freqs: [64]f64 = undefined,
    offsets: [2]i32 = .{ 311, 47 },
    args: [6]mlx.mlx_array = undefined,

    fn init(a: std.mem.Allocator, b: c_int, h: c_int, kv: c_int) QkvRope {
        return .{ .rig = metal.Rig.init(a), .launch = &qkv_rope_launch, .b = b, .h = h, .kv = kv, .arena = .init(a) };
    }

    pub fn deinit(self: *QkvRope) void {
        self.rig.deinit();
        self.arena.deinit();
    }

    pub fn geometry(self: *const QkvRope, shape: Shape) ?metal.Geometry {
        if (shape.rows == 0) return null;
        const l: c_int = @intCast(shape.rows);
        const slots = self.h + 2 * self.kv;
        var g = metal.Geometry{ .grid = .{ 256 * @divTrunc(slots + 7, 8), l, self.b }, .tg = .{ 256, 1, 1 } };
        g.out(&.{ self.b, self.h, l, 128 }, .bfloat16);
        g.out(&.{ self.b, self.kv, l, 128 }, .bfloat16);
        g.out(&.{ self.b, self.kv, l, 128 }, .bfloat16);
        g.dtype("T", .bfloat16);
        g.int("H", self.h);
        g.int("KV", self.kv);
        return g;
    }

    pub fn prepare(self: *QkvRope, shape: Shape, fill: spec.Fill, seed: u64) !bool {
        if (self.geometry(shape) == null) return false;
        self.shape = shape;
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const bu: usize = @intCast(self.b);
        const nt: usize = @intCast((self.h + 2 * self.kv) * 128);
        self.y = try a.alloc(f64, bu * shape.rows * nt);
        self.qn = try a.alloc(f64, 128);
        self.kn = try a.alloc(f64, 128);
        for (self.y) |*v| v.* = spec.roundTo(.bf16, rng.float(f64) * 4 - 2);
        for (self.qn) |*v| v.* = spec.roundTo(.bf16, rng.float(f64) + 0.5);
        for (self.kn) |*v| v.* = spec.roundTo(.bf16, rng.float(f64) + 0.5);
        for (0..64) |i| {
            const exp_v: f64 = -@as(f64, @floatFromInt(2 * i)) / 128.0;
            self.freqs[i] = spec.roundTo(.f32, std.math.pow(f64, 1_000_000.0, exp_v));
        }
        if (fill == .nonfinite) {
            self.y[0] = std.math.nan(f64);
            self.y[128] = std.math.inf(f64);
            self.y[@as(usize, @intCast(self.h)) * 128] = -std.math.inf(f64);
        } else if (fill == .stress) {
            for (self.y) |*v| v.* = @floatFromInt(@as(i32, @intCast(rng.uintLessThan(u32, 5))) - 2);
        }
        var offs_f: [2]f64 = .{ @floatFromInt(self.offsets[0]), @floatFromInt(self.offsets[1]) };
        const rig = &self.rig;
        rig.reset();
        self.args[0] = try rig.input(.bfloat16, &.{ self.b, @intCast(shape.rows), @intCast(nt) }, self.y);
        self.args[1] = try rig.input(.bfloat16, &.{128}, self.qn);
        self.args[2] = try rig.input(.bfloat16, &.{128}, self.kn);
        self.args[3] = try rig.input(.float32, &.{64}, &self.freqs);
        self.args[4] = try rig.input(.int32, &.{self.b}, offs_f[0..bu]);
        self.args[5] = try rig.scalar(EPS);
        return true;
    }

    pub fn run(self: *QkvRope) !void {
        try self.rig.launch(self.launch, self.geometry(self.shape).?, &self.args);
    }

    pub fn count(self: *const QkvRope) usize {
        return @as(usize, @intCast(self.b)) * self.shape.rows * @as(usize, @intCast(self.h + 2 * self.kv)) * 128;
    }

    fn eval(self: *const QkvRope, want: []f64, mag: ?[]f64, acc: ?spec.Accum, order: spec.Order) !void {
        const bu: usize = @intCast(self.b);
        const l = self.shape.rows;
        const hu: usize = @intCast(self.h);
        const kvu: usize = @intCast(self.kv);
        const nt = (hu + 2 * kvu) * 128;
        const q_off: usize = 0;
        const k_off: usize = bu * hu * l * 128;
        const v_off: usize = bu * (hu + kvu) * l * 128;
        var sq: [128]f64 = undefined;
        for (0..bu) |bi| {
            const off_i: i64 = self.offsets[bi];
            for (0..l) |t| {
                for (0..hu + 2 * kvu) |slot| {
                    const src = self.y[(bi * l + t) * nt + slot * 128 ..][0..128];
                    if (slot >= hu + kvu) {
                        const head = slot - hu - kvu;
                        const dst = v_off + ((bi * kvu + head) * l + t) * 128;
                        for (0..128) |d| {
                            want[dst + d] = src[d];
                            if (mag) |m| m[dst + d] = @abs(src[d]);
                        }
                        continue;
                    }
                    const is_q = slot < hu;
                    const head = if (is_q) slot else slot - hu;
                    const nw = if (is_q) self.qn else self.kn;
                    for (0..128) |d| sq[d] = src[d] * src[d];
                    const ss = if (acc) |ac| spec.sumIn(ac, order, &sq) else blk: {
                        var s: f64 = 0;
                        for (sq) |v| s += v;
                        break :blk s;
                    };
                    const inv = 1.0 / @sqrt(ss / 128.0 + @as(f64, EPS));
                    const dst = if (is_q)
                        q_off + ((bi * hu + head) * l + t) * 128
                    else
                        k_off + ((bi * kvu + head) * l + t) * 128;
                    const pos: f64 = @floatFromInt(@as(i64, @intCast(t)) + off_i);
                    for (0..64) |d| {
                        const lo = spec.roundTo(.bf16, src[d] * inv * nw[d]);
                        const hi = spec.roundTo(.bf16, src[64 + d] * inv * nw[64 + d]);
                        const ang = pos * self.freqs[d];
                        const cs = @cos(ang);
                        const sn = @sin(ang);
                        want[dst + d] = lo * cs - hi * sn;
                        want[dst + 64 + d] = hi * cs + lo * sn;
                        if (mag) |m| {
                            // The angle's one f32 rounding and the fast trig (2^-16, deepseek_v41's TRIG), in the
                            // depth-128 sums' units: at position 311+ they outgrow that allowance on M1-M4.
                            const rope = (@abs(ang) * kc.host.U + 0x1p-16) / spec.gamma(128, kc.host.U);
                            const bound = (@abs(lo) + @abs(hi)) * (1 + rope);
                            m[dst + d] = bound;
                            m[dst + 64 + d] = bound;
                        }
                    }
                }
            }
        }
    }

    pub fn reference(self: *const QkvRope, want: []f64, mag: []f64) !void {
        try self.eval(want, mag, null, .sequential);
    }

    pub fn simulate(self: *const QkvRope, acc: spec.Accum, order: spec.Order, out: []f64) !void {
        try self.eval(out, null, acc, order);
    }
};

const sample_chunks_launch = metal.Launch{
    .name = "msv_yue2_sample_chunks",
    .inputs = &.{ "logits", "hist", "fparams", "iparams" },
    .outputs = &.{ "cand_v", "cand_id" },
    .source = k.SAMPLE_CHUNKS_SOURCE,
    .tg_bytes = 1280,
    .m1 = 256,
    .m2 = 256,
};

const sample_pick_launch = metal.Launch{
    .name = "msv_yue2_sample_pick",
    .inputs = &.{ "cand_v", "cand_id", "hist", "fparams", "iparams" },
    .outputs = &.{ "global_tok", "next_hist" },
    .source = k.SAMPLE_PICK_SOURCE,
    .tg_bytes = 4096,
    .m1 = 256,
    .m2 = 256,
};

fn depth1(_: Shape) usize {
    return 1;
}

fn count512(_: Shape) usize {
    return 512;
}

const SampleChunks = struct {
    rig: metal.Rig,
    launch: *const metal.Launch,
    arena: std.heap.ArenaAllocator,
    shape: Shape = undefined,
    logits: []f64 = &.{},
    hist: [50]i32 = undefined,
    fparams: [4]f64 = .{ 1.0, 1.2, 0.95, 0.37 },
    iparams: [8]i32 = .{ 30, 1, 7, 0, 1, 0, 0, 151852 },
    args: [4]mlx.mlx_array = undefined,

    fn init(a: std.mem.Allocator) SampleChunks {
        return .{ .rig = metal.Rig.init(a), .launch = &sample_chunks_launch, .arena = .init(a) };
    }

    pub fn deinit(self: *SampleChunks) void {
        self.rig.deinit();
        self.arena.deinit();
    }

    pub fn geometry(self: *const SampleChunks, shape: Shape) ?metal.Geometry {
        _ = self;
        if (shape.k == 0) return null;
        var g = metal.Geometry{ .grid = .{ 256 * 32, 1, 1 }, .tg = .{ 256, 1, 1 } };
        g.out(&.{512}, .float32);
        g.out(&.{512}, .int32);
        g.dtype("T", .bfloat16);
        return g;
    }

    pub fn prepare(self: *SampleChunks, shape: Shape, fill: spec.Fill, seed: u64) !bool {
        if (self.geometry(shape) == null) return false;
        self.shape = shape;
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        self.logits = try a.alloc(f64, shape.k);
        for (self.logits) |*v| v.* = spec.roundTo(.bf16, rng.float(f64) * 6.0 - 3.0);
        for (&self.hist, 0..) |*h, i| h.* = if (i < 10 and shape.k > 10) @intCast(i) else @intCast(shape.k);
        if (fill == .nonfinite) {
            self.logits[0] = std.math.nan(f64);
            if (shape.k > 1) self.logits[1] = -std.math.inf(f64);
        } else if (fill == .stress) {
            for (self.logits) |*v| v.* = 1.0;
        }
        var hist_f: [50]f64 = undefined;
        for (self.hist, &hist_f) |h, *o| o.* = @floatFromInt(h);
        var ip_f: [8]f64 = undefined;
        self.iparams[0] = @intCast(@min(@as(usize, 30), shape.k));
        for (self.iparams, &ip_f) |iv, *o| o.* = @floatFromInt(iv);
        const rig = &self.rig;
        rig.reset();
        self.args[0] = try rig.input(.bfloat16, &.{@intCast(shape.k)}, self.logits);
        self.args[1] = try rig.input(.int32, &.{50}, &hist_f);
        self.args[2] = try rig.input(.float32, &.{4}, &self.fparams);
        self.args[3] = try rig.input(.int32, &.{8}, &ip_f);
        return true;
    }

    pub fn run(self: *SampleChunks) !void {
        try self.rig.launch(self.launch, self.geometry(self.shape).?, &self.args);
    }

    pub fn count(self: *const SampleChunks) usize {
        _ = self;
        return 1024;
    }

    pub fn reference(self: *const SampleChunks, want: []f64, mag: []f64) !void {
        const v_len = self.shape.k;
        const a = self.rig.a;
        const Cand = struct {
            id: usize,
            v: f64,
            fn less(_: void, lhs: @This(), rhs: @This()) bool {
                return if (lhs.v != rhs.v) lhs.v > rhs.v else lhs.id < rhs.id;
            }
        };
        const rep = self.fparams[1];
        const inv_t = self.fparams[0];
        const end_local: usize = @intCast(self.iparams[3]);
        const mask_end = self.iparams[4] != 0;
        var list: std.ArrayList(Cand) = .empty;
        defer list.deinit(a);
        for (0..32) |g| {
            list.clearRetainingCapacity();
            var i: usize = g;
            while (i < v_len) : (i += 32) {
                var v = self.logits[i];
                if (std.math.isNan(v) or (mask_end and i == end_local)) {
                    v = -std.math.inf(f64);
                } else {
                    var cnt: usize = 0;
                    for (self.hist) |h| if (h == @as(i32, @intCast(i))) {
                        cnt += 1;
                    };
                    if (cnt > 0) {
                        const alpha = std.math.pow(f64, rep, @floatFromInt(cnt));
                        v = if (v < 0) v * alpha else v / alpha;
                    }
                    if (inv_t > 0) v *= inv_t;
                }
                try list.append(a, .{ .id = i, .v = v });
            }
            std.mem.sort(Cand, list.items, {}, Cand.less);
            for (0..16) |r| {
                const idx = g * 16 + r;
                if (r < list.items.len) {
                    want[idx] = list.items[r].v;
                    mag[idx] = @abs(list.items[r].v);
                    want[512 + idx] = @floatFromInt(list.items[r].id);
                    mag[512 + idx] = want[512 + idx];
                } else {
                    want[idx] = -std.math.inf(f64);
                    mag[idx] = 0;
                    want[512 + idx] = @floatFromInt(@as(i32, 0x7fffffff));
                    mag[512 + idx] = want[512 + idx];
                }
            }
        }
    }

    pub fn simulate(self: *const SampleChunks, _: spec.Accum, _: spec.Order, out: []f64) !void {
        var dummy: [1024]f64 = undefined;
        try self.reference(out, &dummy);
    }

    pub fn check(self: *SampleChunks, _: spec.Gate) !?[]const u8 {
        var want: [1024]f64 = undefined;
        var mag: [1024]f64 = undefined;
        try self.reference(&want, &mag);
        const got = self.rig.outputBytes();
        for (0..512) |i| {
            const gv: f32 = @bitCast(std.mem.readInt(u32, got[4 * i ..][0..4], .little));
            const gid: i32 = std.mem.readInt(i32, got[4 * (512 + i) ..][0..4], .little);
            const wid: i32 = @intFromFloat(want[512 + i]);
            if (gid != wid) return "candidate id differs from float64 reference";
            if (std.math.isFinite(want[i])) {
                if (!std.math.isFinite(gv) or @abs(@as(f64, gv) - want[i]) > 1e-4 * @max(1.0, mag[i])) {
                    return "candidate value differs from float64 reference";
                }
            } else if (spec.classOf(gv) != spec.classOf(want[i])) {
                return "non-finite candidate class differs from float64 reference";
            }
        }
        return null;
    }
};

const SamplePick = struct {
    rig: metal.Rig,
    launch: *const metal.Launch,
    arena: std.heap.ArenaAllocator,
    shape: Shape = undefined,
    cand_v: [512]f64 = undefined,
    cand_id: [512]i32 = undefined,
    hist: [50]i32 = undefined,
    fparams: [4]f64 = .{ 1.0, 1.2, 0.95, 0.37 },
    iparams: [8]i32 = .{ 30, 1, 7, 0, 1, 0, 0, 151852 },
    args: [5]mlx.mlx_array = undefined,

    fn init(a: std.mem.Allocator) SamplePick {
        return .{ .rig = metal.Rig.init(a), .launch = &sample_pick_launch, .arena = .init(a) };
    }

    pub fn deinit(self: *SamplePick) void {
        self.rig.deinit();
        self.arena.deinit();
    }

    pub fn geometry(self: *const SamplePick, _: Shape) ?metal.Geometry {
        _ = self;
        var g = metal.Geometry{ .grid = .{ 256, 1, 1 }, .tg = .{ 256, 1, 1 } };
        g.out(&.{1}, .int32);
        g.out(&.{50}, .int32);
        return g;
    }

    pub fn prepare(self: *SamplePick, shape: Shape, fill: spec.Fill, seed: u64) !bool {
        self.shape = shape;
        _ = self.arena.reset(.retain_capacity);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        for (&self.cand_v, &self.cand_id, 0..) |*v, *id, i| {
            v.* = spec.roundTo(.f32, rng.float(f64) * 6.0 - 3.0);
            id.* = @intCast(i * 3 + 1);
        }
        self.cand_v[17] = 10.0;
        self.cand_v[99] = 8.0;
        self.cand_v[213] = 6.0;
        if (fill == .nonfinite) {
            self.cand_v[0] = -std.math.inf(f64);
        } else if (fill == .stress) {
            for (&self.cand_v) |*v| v.* = 1.0;
        }
        for (&self.hist, 0..) |*h, i| h.* = @intCast(i);
        var cid_f: [512]f64 = undefined;
        for (self.cand_id, &cid_f) |id, *o| o.* = @floatFromInt(id);
        var hist_f: [50]f64 = undefined;
        for (self.hist, &hist_f) |h, *o| o.* = @floatFromInt(h);
        var ip_f: [8]f64 = undefined;
        for (self.iparams, &ip_f) |iv, *o| o.* = @floatFromInt(iv);
        const rig = &self.rig;
        rig.reset();
        self.args[0] = try rig.input(.float32, &.{512}, &self.cand_v);
        self.args[1] = try rig.input(.int32, &.{512}, &cid_f);
        self.args[2] = try rig.input(.int32, &.{50}, &hist_f);
        self.args[3] = try rig.input(.float32, &.{4}, &self.fparams);
        self.args[4] = try rig.input(.int32, &.{8}, &ip_f);
        return true;
    }

    pub fn run(self: *SamplePick) !void {
        try self.rig.launch(self.launch, self.geometry(self.shape).?, &self.args);
    }

    pub fn count(self: *const SamplePick) usize {
        _ = self;
        return 51;
    }

    pub fn reference(self: *const SamplePick, want: []f64, mag: []f64) !void {
        const Cand = struct {
            id: i32,
            v: f64,
            fn less(_: void, lhs: @This(), rhs: @This()) bool {
                return if (lhs.v != rhs.v) lhs.v > rhs.v else lhs.id < rhs.id;
            }
        };
        var cands: [512]Cand = undefined;
        for (&cands, self.cand_v, self.cand_id) |*c, v, id| c.* = .{ .id = id, .v = v };
        std.mem.sort(Cand, &cands, {}, Cand.less);
        const top_k: usize = @intCast(self.iparams[0]);
        const floor: usize = @intCast(self.iparams[1]);
        const slot: usize = @intCast(self.iparams[2]);
        const base_id: i32 = self.iparams[7];
        const top_p = self.fparams[2];
        const u_draw = self.fparams[3];
        var eff_k = top_k;
        const kv = cands[eff_k - 1].v;
        while (eff_k < 512 and cands[eff_k].v == kv) eff_k += 1;
        var picked = cands[0].id;
        if (std.math.isFinite(cands[0].v)) {
            const best = cands[0].v;
            var ws: [512]f64 = undefined;
            var total: f64 = 0;
            for (0..eff_k) |j| {
                ws[j] = if (std.math.isFinite(cands[j].v)) @exp(cands[j].v - best) else 0;
                total += ws[j];
            }
            if (total > 0) {
                var cum: f64 = 0;
                var kept: f64 = 0;
                for (0..eff_k) |j| {
                    const p = ws[j] / total;
                    const rem = top_p < 1.0 and j >= floor and cum > top_p;
                    cum += p;
                    if (rem) ws[j] = 0 else kept += ws[j];
                }
                var r = u_draw * kept;
                for (0..eff_k) |j| {
                    if (ws[j] == 0) continue;
                    r -= ws[j];
                    if (r < 0) {
                        picked = cands[j].id;
                        break;
                    }
                }
            }
        }
        want[0] = @floatFromInt(picked + base_id);
        mag[0] = want[0];
        for (self.hist, 0..) |h, i| {
            want[1 + i] = @floatFromInt(if (i == slot) picked else h);
            mag[1 + i] = @abs(want[1 + i]);
        }
    }

    pub fn simulate(self: *const SamplePick, _: spec.Accum, _: spec.Order, out: []f64) !void {
        var dummy: [51]f64 = undefined;
        try self.reference(out, &dummy);
    }

    pub fn check(self: *SamplePick, _: spec.Gate) !?[]const u8 {
        var want: [51]f64 = undefined;
        var mag: [51]f64 = undefined;
        try self.reference(&want, &mag);
        const got = self.rig.outputBytes();
        for (0..51) |i| {
            const g: i32 = std.mem.readInt(i32, got[4 * i ..][0..4], .little);
            const w: i32 = @intFromFloat(want[i]);
            if (g != w) return "sampled token or history slot differs from float64 reference";
        }
        return null;
    }
};

pub fn register(set: *kc.Set) !void {
    const a = set.a;
    const norm_sums: spec.Sums = .{ .f16 = 0, .bf16 = 0, .exact = false, .why = "bf16 output rounding hides fp16/bf16 rsqrt variance; stress inputs verify fp32 sum within float64 bound" };
    try set.add(QkvRope, .init(a, 1, 16, 8), .{
        .name = "yue2 qkv_rope bf16 (B=1, NAR/AR)",
        .accum = .f32,
        .depth = depth128,
        .ops = 24,
        .mids = 1,
        .out = .bf16,
        .served = &.{ .{ .rows = 17, .n = 32, .k = 128 }, .{ .rows = 1, .n = 32, .k = 128 } },
        .sums = norm_sums,
    }, null);
    try set.add(QkvRope, .init(a, 2, 16, 8), .{
        .name = "yue2 qkv_rope bf16 (B=2, batched CFG)",
        .accum = .f32,
        .depth = depth128,
        .ops = 24,
        .mids = 1,
        .out = .bf16,
        .served = &.{.{ .rows = 1, .n = 32, .k = 128 }},
        .sums = norm_sums,
    }, null);
    try set.add(SampleChunks, .init(a), .{
        .name = "yue2 sample_chunks bf16 (32-TG strided top-16)",
        .accum = .none,
        .depth = depth1,
        .ops = 8,
        .out = .f32,
        .outs = &.{ .{ .elem = .f32, .count = count512 }, .{ .elem = .u32, .count = count512 } },
        .nan = .{ .stated = "NaN logits are treated as -inf and never selected" },
        .served = &.{ .{ .rows = 1, .n = 512, .k = 32769 }, .{ .rows = 1, .n = 512, .k = 513 } },
    }, null);
    try set.add(SamplePick, .init(a), .{
        .name = "yue2 sample_pick (bitonic 512 + exclusive nucleus)",
        .accum = .none,
        .depth = depth1,
        .out = .u32,
        .nan = .{ .stated = "-inf candidates receive zero probability" },
        .served = &.{.{ .rows = 1, .n = 1, .k = 512 }},
    }, null);
}

test "kernel contract yue2: declared launch matches qkvRope and sample wrappers byte for byte" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = std.testing.allocator;
    {
        var t = QkvRope.init(a, 2, 16, 8);
        defer t.deinit();
        try std.testing.expect(try t.prepare(.{ .rows = 3, .n = 32, .k = 128 }, .random, 7));
        try t.run();
        const ours = try a.dupe(u8, t.rig.outputBytes());
        defer a.free(ours);
        const w = (try k.qkvRope(t.args[0], t.args[1], t.args[2], t.args[3], t.args[4], 16, 8, EPS, t.rig.stream())).?;
        defer {
            _ = mlx.mlx_array_free(w.q);
            _ = mlx.mlx_array_free(w.k);
            _ = mlx.mlx_array_free(w.v);
        }
        try std.testing.expectEqualSlices(u8, try t.rig.bytesOf(&.{ w.q, w.k, w.v }), ours);
    }
    {
        var tc = SampleChunks.init(a);
        defer tc.deinit();
        try std.testing.expect(try tc.prepare(.{ .rows = 1, .n = 512, .k = 1024 }, .random, 11));
        try tc.run();
        const out_c = tc.rig.outs.items;
        var tp = SamplePick.init(a);
        defer tp.deinit();
        try std.testing.expect(try tp.prepare(.{ .rows = 1, .n = 1, .k = 512 }, .random, 11));
        const pick_args = [_]mlx.mlx_array{ out_c[0], out_c[1], tc.args[1], tc.args[2], tc.args[3] };
        try tp.rig.launch(tp.launch, tp.geometry(.{ .rows = 1, .n = 1, .k = 512 }).?, &pick_args);
        const ours = try a.dupe(u8, tp.rig.outputBytes());
        defer a.free(ours);
        const w = (try k.sample(tc.args[0], tc.args[1], .{
            .inv_temp = @floatCast(tc.fparams[0]),
            .rep_pen = @floatCast(tc.fparams[1]),
            .top_p = @floatCast(tc.fparams[2]),
            .u_draw = @floatCast(tc.fparams[3]),
            .top_k = tc.iparams[0],
            .top_p_floor = tc.iparams[1],
            .slot = tc.iparams[2],
            .end_local = tc.iparams[3],
            .mask_end = tc.iparams[4] != 0,
            .abc_lo = tc.iparams[5],
            .abc_hi = tc.iparams[6],
            .base_id = tc.iparams[7],
        }, tc.rig.stream())).?;
        defer {
            _ = mlx.mlx_array_free(w.global_tok);
            _ = mlx.mlx_array_free(w.next_hist);
        }
        try std.testing.expectEqualSlices(u8, try tp.rig.bytesOf(&.{ w.global_tok, w.next_hist }), ours);
    }
}
