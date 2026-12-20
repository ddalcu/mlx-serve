//! DeepSeek-V4.1's decode kernels, one file a kernel (`~/plans/dsv41-decode-kernels-spec.md`): a layer's rows (up to
//! `max_rows`) in about ten dependent launches, each at its weights' byte floor. What their tests and ubenches share lives here.

const std = @import("std");
const env = @import("../../../env.zig");
const mlx = @import("../../../mlx/ffi.zig");
const kc = @import("../../../sdk/testing/kernel_contract/root.zig");

pub const fixture = @import("fixture.zig");
pub const in_proj = @import("in_proj.zig");
pub const wq_b = @import("wq_b.zig");
pub const idx_score = @import("idx_score.zig");
pub const topk = @import("topk.zig");
pub const attn = @import("attn.zig");
pub const wo_a = @import("wo_a.zig");
pub const ffn_in = @import("ffn_in.zig");
pub const moe_up = @import("moe_up.zig");
pub const moe_fp4 = @import("moe_fp4.zig");
pub const moe_down = @import("moe_down.zig");

const dsv41 = @import("../deepseek_v41.zig");

const A = mlx.mlx_array;

/// The most rows a decode kernel serves in one launch: a plain step, or a DSpark verify block (the mxfp4 MoE takes a
/// tensor rank's whole batch, `moe_fp4.max_rows`).
pub const max_rows = 6;

/// What this machine streams from memory in practice (a plain reduction on the M5 Ultra), bytes a microsecond.
pub const stream_bytes_per_us: f64 = 1.065e6;

pub fn register(set: *kc.Set) !void {
    inline for (.{ in_proj, wq_b, idx_score, topk, attn, wo_a, ffn_in, moe_up, moe_fp4, moe_down }) |k| try k.register(set);
}

/// Root-mean-square of `got - want` over that of `want`.
pub fn relRms(got: []const f32, want: []const f32) f64 {
    var e: f64 = 0;
    var t: f64 = 0;
    for (got, want) |g, w| {
        const d = @as(f64, g) - @as(f64, w);
        e += d * d;
        t += @as(f64, w) * @as(f64, w);
    }
    return @sqrt(e / @max(t, 1e-300));
}

/// The fusion bar: `new` is no further from `truth` than today's `chain` (1.25x, plus 1e-4 of truth's scale).
pub fn expectNoWorse(label: []const u8, new: []const f32, chain: []const f32, truth: []const f32) !void {
    const en = relRms(new, truth);
    const ec = relRms(chain, truth);
    std.debug.print("[dec] {s}: new-truth {e:.2}, chain-truth {e:.2} (rel rms)\n", .{ label, en, ec });
    for (new) |v| if (!std.math.isFinite(v)) return error.NonFinite;
    if (en > 1.25 * ec + 1e-4) return error.FurtherFromTruth;
}

/// The ubenches run only with `DSV41_DEC_UBENCH` set (under `~/claude-tmp/dsdec/with.sh gpu`).
pub fn ubenchOn() bool {
    return env.get(.DSV41_DEC_UBENCH) != null;
}

/// Microseconds a step of a dependent chain: `ctx.step(i)` builds step i's graph (fed by step i - 1's output) and
/// returns the array the chain ends on; `n` steps evaluated at once, median of 7 chains after 2 warm-up chains.
pub fn chainUs(ctx: anytype, n: usize) !f64 {
    const io = std.Io.Threaded.global_single_threaded.io();
    const iou = @import("../../../sdk/util/io_util.zig");
    var times: [7]f64 = undefined;
    for (0..2 + times.len) |rep| {
        const t0 = iou.nowUsMonotonic(io);
        var last: A = .{ .ctx = null };
        for (0..n) |i| last = try ctx.step(i);
        try mlx.check(mlx.mlx_array_eval(last));
        const us = @as(f64, @floatFromInt(iou.nowUsMonotonic(io) - t0)) / @as(f64, @floatFromInt(n));
        if (rep >= 2) times[rep - 2] = us;
    }
    std.mem.sort(f64, &times, {}, std.sort.asc(f64));
    return times[times.len / 2];
}

/// The ubench line every kernel prints: its time, achieved bandwidth and floor, and the chain it replaces.
pub fn report(name: []const u8, rows: usize, us: f64, bytes: f64, chain_us: f64) void {
    const floor = bytes / stream_bytes_per_us;
    std.debug.print("[dec-ubench] {s} R={d}: {d:.1} us, {d:.0} GB/s ({d:.0}% of floor {d:.1} us), replaced chain {d:.1} us\n", .{ name, rows, us, bytes / us / 1e3, 100 * floor / us, floor, chain_us });
}

test "dsv41 dec layers: the fused kernels decode no further from an f32 model than today's chain over seeds, one row and a verify block" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    // Ratio 1 (KV source, owner, candidate source, an index non-owner), ratio 2 (KV source pooling pairs), ratio 0.
    for ([_][2]usize{ .{ 20, 25 }, .{ 2, 4 }, .{ 0, 1 } }) |range| try layersAgree(gpa, range[0], range[1], false);
}

test "dsv41 dec layers: the fused kernels over mxfp4 experts decode no further from an f32 model than today's chain" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    try layersAgree(std.testing.allocator, 20, 23, true);
}

fn layersAgree(gpa: std.mem.Allocator, lo: usize, hi: usize, fp4: bool) !void {
    // One seed lands up to 1.6x either side of the chain (five random layers amplify any rounding; under TF32 the f32
    // model itself moves 8% at the verify step), so the bar is each step's median over seeds.
    const seeds = [_]u64{ 9, 1, 2, 3, 4, 5, 6 };
    const steps = [_]usize{ 1, 3, 1, max_rows, 1 };
    var ratio: [steps.len][seeds.len]f64 = undefined;
    for (seeds, 0..) |seed, si| {
        // Same seed, so the same weights, prefill and step inputs: the fused kernels, today's chain, and the f32 model.
        var fxs: [3]*fixture.Fixture = undefined;
        var made: usize = 0;
        defer for (fxs[0..made]) |fx| fx.deinit();
        for (&fxs, [_]mlx.mlx_dtype{ .bfloat16, .bfloat16, .float32 }, [_]bool{ true, false, false }) |*fx, act, fused| {
            fx.* = try fixture.Fixture.init(gpa, .{ .lo = lo, .hi = hi, .ctx = 601, .seed = seed, .act = act, .fused = fused, .experts_fp4 = fp4 });
            made += 1;
        }
        var p0: usize = 601;
        for (steps, 0..) |rows, k| {
            var got: [3][]f32 = undefined;
            for (fxs, &got) |fx, *g| {
                const x = try fx.stream(rows);
                defer _ = mlx.mlx_array_free(x);
                const pre = try fx.cpre(rows);
                defer _ = mlx.mlx_array_free(pre);
                const out = try dsv41.workerStep(fx.m, gpa, x, pre, p0, false, false);
                defer for (out) |o| {
                    _ = mlx.mlx_array_free(o);
                };
                g.* = try dsv41.hostF32(out[0]);
            }
            defer for (got) |g| gpa.free(g);
            for (got[0]) |v| if (!std.math.isFinite(v)) return error.NonFinite;
            ratio[k][si] = relRms(got[0], got[2]) / @max(relRms(got[1], got[2]), 1e-4);
            p0 += rows;
        }
    }
    for (&ratio, steps) |*r, rows| {
        std.mem.sort(f64, r, {}, std.sort.asc(f64));
        std.debug.print("[dec] layers {d}..{d}, {d} rows: fused/chain distance to the f32 model, median {d:.3} (min {d:.2}, max {d:.2})\n", .{ lo, hi, rows, r[seeds.len / 2], r[0], r[seeds.len - 1] });
        if (r[seeds.len / 2] > 1.15) return error.FurtherFromTruth;
    }
}

test "dsv41 dec layers ubench: a decode step through layers 20..40, fused vs today's chain, 1, 3, 5 and 6 rows" {
    if (!ubenchOn() or !mlx.metalKernelsAvailable() or mlx.virtualGpu()) return error.SkipZigTest;
    try benchLayers(null, null);
    try benchLayers(3, null);
}

test "dsv41 dec trunk ubench: fused layers and individual projections across trunk formats" {
    if (!ubenchOn() or mlx.noGpuBackend() or mlx.virtualGpu() or !@import("../../../mlx/device.zig").naxAvailable()) return error.SkipZigTest;
    for ([_]u32{ 0, 6, 5, 4, 8 }) |width| {
        std.debug.print("[trunk] bits={d}\n", .{width});
        try benchLayers(3, width);
    }
}

fn benchLayers(bits: ?u32, trunk: ?u32) !void {
    const gpa = std.testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const iou = @import("../../../sdk/util/io_util.zig");
    std.debug.print("[dec-ubench] experts {s}\n", .{if (bits == null) "mixed g64" else "3-bit g128"});
    // A fixture an arm: the compiled `.ffn` region keeps the MoE kernels of its first trace.
    for ([_]bool{ true, false }) |fused| {
        if (trunk != null and !fused) break;
        // 64 experts a layer: 20 layers hold ~20 GB, so a step's weights come from DRAM, not the SLC.
        const fx = try fixture.Fixture.init(gpa, .{ .lo = 20, .hi = 40, .experts = 64, .ctx = 4096, .fused = fused, .experts_affine = bits, .trunk_affine = if (trunk == 0) null else trunk });
        defer fx.deinit();
        var p0: usize = 4096;
        const counts: []const usize = if (trunk != null) &.{ 1, 3, 5, max_rows, 2, 4 } else &.{ 1, 3, 5, max_rows };
        for (counts) |rows| {
            const x = try fx.stream(rows);
            defer _ = mlx.mlx_array_free(x);
            const pre = try fx.cpre(rows);
            defer _ = mlx.mlx_array_free(pre);
            var times: [9]f64 = undefined;
            for (0..3 + times.len) |rep| {
                const t0 = iou.nowUsMonotonic(io);
                const out = try dsv41.workerStep(fx.m, gpa, x, pre, p0, false, false);
                for (out) |o| _ = mlx.mlx_array_free(o);
                if (rep >= 3) times[rep - 3] = @floatFromInt(iou.nowUsMonotonic(io) - t0);
                p0 += rows;
            }
            std.mem.sort(f64, &times, {}, std.sort.asc(f64));
            std.debug.print("[dec-ubench] layers 20..40 R={d} {s}: {d:.1} us a layer (median step {d:.0} us)\n", .{ rows, if (fused) "fused" else "chain", times[times.len / 2] / 20, times[times.len / 2] });
            if (trunk) |width| try benchProjections(fx, rows, x, pre, width);
        }
    }
}

fn bankBytes(bank: anytype) usize {
    var bytes: usize = 0;
    for ([_]A{ bank.w, bank.s, bank.b }) |a| {
        if (a.ctx != null) bytes += mlx.mlx_array_size(a) * mlx.mlx_array_itemsize(a);
    }
    return bytes;
}

// Time one stage across distinct layer weights, excluding graph construction and amortizing the sync.
fn benchProjections(fx: *fixture.Fixture, rows: usize, x: A, pre: A, width: u32) !void {
    const io = std.Io.Threaded.global_single_threaded.io();
    const iou = @import("../../../sdk/util/io_util.zig");
    const m = fx.m;
    var inputs = dsv41.Scope.init(std.testing.allocator, m.s);
    defer inputs.deinit();
    const r: c_int = @intCast(rows);
    const first = fx.layer(20);
    const p = try in_proj.run(&inputs, &m.dec.in_proj.?, m, first, x, pre) orelse return error.InProjDeclined;
    const pos = try wq_b.rowsAt(&inputs, 4096, rows);
    const q = try wq_b.run(&inputs, m, m.dec.wq_b.?, first, 20, p.qa, p.kv, p.z, pos) orelse return error.WqBDeclined;
    const oa = try inputs.keep(try fx.normal(&.{ r, 8192 }, .bfloat16, 0, 1));
    const act = try inputs.keep(try fx.normal(&.{ r, 7, 2304 }, .bfloat16, 0, 1));
    const h = try inputs.keep(try fx.normal(&.{ r, 5120 }, .bfloat16, 0, 1));
    const eps = try dsv41.hcEps(&inputs, m);
    const scal = try inputs.keep(mlx.mlx_array_new_data(&[_]f32{m.cfg.router_scaling_factor}, &[_]c_int{1}, 1, .float32));
    var ids: [max_rows * 6]u32 = undefined;
    for (&ids, 0..) |*id, i| id.* = @intCast(i % 6 + if (i % 6 < 2) 0 else 4 * (i / 6));
    var picked = std.StaticBitSet(64).empty;
    for (ids[0 .. rows * 6]) |id| picked.set(id);
    const idx = try inputs.keep(mlx.mlx_array_new_data(&ids, &[_]c_int{ r, 6 }, 2, .uint32));
    const wts = try inputs.ones(&.{ r, 6 }, .float32);
    try dsv41.evalAll(&.{ q.q, oa, act, h, eps, wts });
    var outs: [20]A = undefined;
    for (0..outs.len) |i| {
        const ly = fx.layer(i + 20);
        for ([_]dsv41.Lin{ ly.q_kv.?, ly.wq_b, ly.wo_b, ly.shared_gu.?, ly.shared[2] }) |lin| {
            try std.testing.expect(if (width == 0) lin.qp.mode == .mxfp8 else lin.qp.mode == .affine and lin.qp.bits == width and lin.qp.group_size == 64);
        }
    }
    const Stage = enum { in_proj, wq_b, ffn_in, moe_up, moe_down };
    for (std.enums.values(Stage)) |stage| {
        var times: [7]f64 = undefined;
        for (0..2 + times.len) |rep| {
            var sc = dsv41.Scope.init(std.testing.allocator, m.s);
            defer sc.deinit();
            for (&outs, 20..) |*out, li| {
                const ly = fx.layer(li);
                out.* = switch (stage) {
                    .in_proj => (try in_proj.run(&sc, &m.dec.in_proj.?, m, ly, x, pre) orelse return error.InProjDeclined).qa,
                    .wq_b => (try wq_b.run(&sc, m, m.dec.wq_b.?, ly, li, p.qa, p.kv, p.z, pos) orelse return error.WqBDeclined).q,
                    .ffn_in => (try ffn_in.launch(&sc, m.dec.ffn_in.?, .{ .rows = rows, .e = 64 }, ffn_in.weightsOf(ly), oa, x, &q.sa, eps, scal) orelse return error.FfnInDeclined).h2,
                    .moe_up => try moe_up.moeUp(&sc, m, m.dec.moe_up.?, ly, h, idx, wts) orelse return error.MoeUpDeclined,
                    .moe_down => try moe_down.moeDown(&sc, m.dec.moe_down.?, &ly.experts.views.?[1], &ly.shared[2], act, idx, x, &q.sa) orelse return error.MoeDownDeclined,
                };
            }
            const start = iou.nowUsMonotonic(io);
            try dsv41.evalAll(&outs);
            if (rep >= 2) times[rep - 2] = @floatFromInt(iou.nowUsMonotonic(io) - start);
        }
        std.mem.sort(f64, &times, {}, std.sort.asc(f64));
        const us = times[times.len / 2] / outs.len;
        std.debug.print("[trunk] R={d} {s} {d:.2} us", .{ rows, @tagName(stage), us });
        if (stage == .moe_up or stage == .moe_down) {
            const routed = first.experts.views.?[@intFromBool(stage == .moe_down)];
            const shared = if (stage == .moe_up) first.shared_gu.? else first.shared[2];
            const bytes: f64 = @floatFromInt(picked.count() * bankBytes(routed) + bankBytes(shared));
            std.debug.print(" ({d:.0} GB/s of distinct weights)", .{bytes / us / 1e3});
        }
        std.debug.print("\n", .{});
    }
}

/// One link of `HandOff`'s chain, shaped like a tensor split's decode `tpSum` past two ranks: a GPU producer of the
/// bf16 part, its cast to f32, the collective's stand-in (an add) on the CPU stream, the cast back and a GPU consumer;
/// without `sum`, the producer and consumer alone.
const HandOff = struct {
    sc: *dsv41.Scope,
    cpu: mlx.mlx_stream,
    x0: A,
    zero: A,
    prev: A,
    sum: bool,

    fn on(c: *HandOff, x: A, dt: ?mlx.mlx_dtype, s: mlx.mlx_stream) !A {
        var o = mlx.mlx_array_new();
        if (dt) |t| return c.sc.res(mlx.mlx_astype(&o, x, t, s), &o);
        return c.sc.res(mlx.mlx_add(&o, x, c.zero, s), &o);
    }

    pub fn step(c: *HandOff, _: usize) !A {
        const gpu = c.sc.s;
        var a = try c.sc.astype(try c.sc.add(c.x0, try c.sc.mul(c.prev, c.zero)), .bfloat16);
        if (c.sum) a = try c.on(try c.on(try c.on(a, .float32, gpu), null, c.cpu), .bfloat16, gpu);
        c.prev = try c.sc.add(a, c.zero);
        return c.prev;
    }
};

test "dsv41 dec ubench: a tensor sum's GPU-CPU-GPU hand-off without the network (DSV41_DEC_UBENCH)" {
    if (!ubenchOn() or !mlx.metalKernelsAvailable() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    var sc = dsv41.Scope.init(gpa, mlx.gpuStream());
    defer sc.deinit();
    const cpu = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(cpu);
    var row: [4096]f32 = undefined;
    for (&row, 0..) |*v, i| v.* = @floatFromInt(i % 7);
    const x0 = try sc.keep(mlx.mlx_array_new_data(&row, &[_]c_int{ 1, row.len }, 2, .float32));
    const zero = try sc.keep(mlx.mlx_array_new_data(&[_]f32{0}, &[_]c_int{1}, 1, .float32));
    const n = 80; // a decode token's sums under a tensor split
    var us = [2]f64{ std.math.inf(f64), std.math.inf(f64) };
    for (0..3) |_| for (&us, [_]bool{ false, true }) |*u, sum| {
        var h: HandOff = .{ .sc = &sc, .cpu = cpu, .x0 = x0, .zero = zero, .prev = x0, .sum = sum };
        u.* = @min(u.*, try moe_up.deviceUs(&h, n));
    };
    std.debug.print("[dec-ubench] tensor-sum hand-off (MLX_METAL_FAST_SYNCH={s}): {d:.1} us a sum before any network ({d:.1} us a link for the GPU producer and consumer alone)\n", .{ env.get(.MLX_METAL_FAST_SYNCH) orelse "unset", us[1] - us[0], us[0] });
}

test {
    _ = fixture;
    _ = @import("exact_test.zig");
    inline for (.{ in_proj, wq_b, idx_score, topk, attn, wo_a, ffn_in, moe_up, moe_down }) |k| _ = k;
}
