//! One rank's dense prefill stages. The local gather substitutes resident peer words for RDMA.
const std = @import("std");
const dz = @import("../deepseek_v41.zig");
const Fixture = @import("../decode/fixture.zig").Fixture;
const mlx = @import("../../../mlx/ffi.zig");
const tiles = @import("hc_tiles.zig");
const dense = @import("dense_tiles.zig");
const ggemm = @import("gate_gemm.zig");
const seq = @import("seq_split.zig");
const A = mlx.mlx_array;
const none: A = .{ .ctx = null };
const Scope = dz.Scope;
const gpa = std.testing.allocator;
const Op = enum { mix_norm, split, q_kv, qr_copy, qr_rms, kv_copy, kv_row, wq_b, rope_tail, hc_qkv, wo_a, regroup, wo_b, wo_b_graph, output_piece, expand_norm, mix, hc_ffn, hc_expand, logits, top6, route, shared_gu, shared_down, shared };

const Cost = struct {
    flops: u64,
    bytes: u64,
    ms: f64,

    fn of(f: u64, b: u64) Cost {
        return .{ .flops = f, .bytes = b, .ms = @max(float(f) / 125e9, float(b) / 800e6) };
    }

    fn plus(a: Cost, b: Cost) Cost {
        return .{ .flops = a.flops + b.flops, .bytes = a.bytes + b.bytes, .ms = a.ms + b.ms };
    }

    fn gemm(m: u64, n: u64, k: u64, groups: u64, out_bytes: u64) Cost {
        return of(2 * m * n * k * groups, groups * (2 * (m * k + n * k) + out_bytes * m * n));
    }
};

fn float(v: anytype) f64 {
    return @floatFromInt(v);
}

// Compulsory bytes per dispatch. Elementwise FLOPs count useful scalar arithmetic approximately.
fn cost(op: Op, rows: u64) Cost {
    const m = rows / 2;
    const d = 5120;
    const h = 4;
    const width = h * d;
    const mixes = 24;
    const q = 1280;
    const kv = 512;
    const heads = 32;
    const tail = 64;
    const e = 384;
    const k = 6;
    const mix_f = 2 * width * (mixes + 1);
    const mix_b = 2 * m * width + 4 * (width * mixes + m * mixes + 2 * mixes);
    return switch (op) {
        .mix_norm => Cost.of(m * (mix_f + (2 * h + 4) * d), mix_b + 4 * m * h + 2 * (d + m * d)),
        .mix => Cost.of(m * mix_f, mix_b),
        .split => Cost.of(m * (16 * (39 * 6 + 9) + 24), 8 * m * mixes),
        .q_kv => Cost.gemm(m, q + kv, d, 1, 2),
        .qr_copy => Cost.of(0, 4 * m * q),
        .qr_rms => Cost.of(4 * m * q, 4 * m * q + 2 * q),
        .kv_copy => Cost.of(0, 4 * m * kv),
        .kv_row => Cost.of(m * (10 * kv + 9 * tail), 4 * m * kv + 2 * kv + 2 * tail),
        .wq_b => Cost.gemm(rows, heads * kv, q, 1, 2),
        .rope_tail => Cost.of(9 * rows * heads * tail, 4 * rows * heads * tail + 2 * tail),
        .wo_a => Cost.gemm(256, 1024, 4096, 4, 2),
        .regroup => Cost.of(0, 4 * 1024 * 4096),
        .wo_b => Cost.gemm(1024, d, 4096, 1, 2),
        .expand_norm => Cost.of(m * d * (2 * h * (h + 1) + 2 * h + 4), 2 * m * d * (2 * h + 2) + 4 * m * (2 * h + h * h) + 2 * d),
        .hc_expand => Cost.of(2 * m * d * h * (h + 1), 2 * m * d * (2 * h + 1) + 4 * m * (h + h * h)),
        .logits => Cost.gemm(m, e, d, 1, 4),
        .shared_gu => Cost.gemm(rows, 2304, d, 1, 2),
        .shared_down => Cost.gemm(rows, d, 1152, 1, 2),
        .shared => cost(.shared_gu, rows).plus(Cost.of(rows * 1152 * 8, rows * 1152 * 6 + rows * 4)).plus(cost(.shared_down, rows)),
        .top6 => Cost.of(m * (8 * e + 3 * k), 4 * (m * e + e + 2 * m * k)),
        .hc_qkv => blk: {
            var c = Cost.of(0, 0);
            for ([_]Op{ .mix_norm, .split, .q_kv, .qr_copy, .qr_rms, .kv_copy, .kv_row, .wq_b, .rope_tail }) |part|
                c = c.plus(cost(part, rows));
            break :blk c;
        },
        .wo_b_graph => cost(.regroup, rows).plus(cost(.wo_b, rows)),
        .output_piece => blk: {
            var c = cost(.wo_b_graph, rows);
            for (0..4) |_| c = c.plus(cost(.wo_a, rows));
            break :blk c;
        },
        .hc_ffn => cost(.expand_norm, rows).plus(cost(.mix, rows)).plus(cost(.split, rows)),
        .route => cost(.logits, rows).plus(cost(.top6, rows)),
    };
}

fn contiguous(sc: *Scope, x: A) !A {
    var a = mlx.mlx_array_new();
    return sc.res(mlx.mlx_contiguous(&a, x, false, sc.s), &a);
}

const Inputs = struct {
    fx: *Fixture,
    ly: dz.Layer,
    rows: usize,
    x: A,
    y: A,
    sp: dz.Split,
    eps: A,
    pos: A,
    z: A,
    qa: A,
    kv: A,
    qa_contig: A,
    kv_contig: A,
    qr: A,
    heads: A,
    router_logits: A,
    shared_input: A,
    shared_act: A,
    spans: [4]A,
    oa: [2][4]A,
    ob: A,

    fn init(sc: *Scope, fx: *Fixture, rows: usize) !Inputs {
        const m = fx.m;
        var ly = fx.layer(0).*;
        const r: c_int = @intCast(rows / 2);
        // Keep only eight unused experts in the fixture. The router has the release's 384 logits.
        ly.gate_w = try sc.keep(try fx.normal(&.{ 384, 5120 }, .float16, 0, 0.02));
        ly.gate_bias = try sc.keep(try fx.normal(&.{ 1, 384 }, .float32, 0, 0.05));
        const latent = try sc.keep(try fx.normal(&.{ r, 1792 }, .bfloat16, 0, 1));
        const qa = try sc.slice(latent, 1, 0, 1280);
        const kv = try sc.slice(latent, 1, 1280, 1792);
        const qr = try sc.keep(try fx.normal(&.{ @intCast(rows), 1280 }, .bfloat16, 0, 1));
        var b: Inputs = .{
            .fx = fx,
            .ly = ly,
            .rows = rows,
            .x = try sc.keep(try fx.stream(@intCast(r))),
            .y = try sc.keep(try fx.normal(&.{ r, 5120 }, .bfloat16, 0, 1)),
            .sp = .{ .pre = try sc.keep(try fx.cpre(@intCast(r))), .post = try sc.keep(try fx.cpre(@intCast(r))), .comb = try sc.keep(try fx.uniform(&.{ r, 4, 4 }, 0.1, 0.4)) },
            .eps = try dz.hcEps(sc, m),
            .pos = try sc.i(16384),
            .z = try sc.keep(try fx.normal(&.{ r, 24 }, .float32, 0, 1)),
            .qa = qa,
            .kv = kv,
            .qa_contig = try contiguous(sc, qa),
            .kv_contig = try contiguous(sc, kv),
            .qr = qr,
            .heads = try sc.reshape(try ly.wq_b.apply(sc, qr), &.{ @intCast(rows), 32, 512 }),
            .router_logits = try sc.keep(try fx.normal(&.{ r, 384 }, .float32, 0, 1)),
            .shared_input = try sc.keep(try fx.normal(&.{ @intCast(rows), 5120 }, .bfloat16, 0, 1)),
            .shared_act = try sc.keep(try fx.normal(&.{ @intCast(rows), 1152 }, .bfloat16, 0, 1)),
            .spans = undefined,
            .oa = undefined,
            .ob = undefined,
        };
        try std.testing.expect(ly.q_kv.?.kept.ctx != null and ly.wq_b.kept.ctx != null and ly.wo_a.kept.ctx != null and ly.wo_b.kept.ctx != null);
        try std.testing.expect(ly.shared_gu.?.kept.ctx != null and ly.shared[2].kept.ctx != null);
        for (&b.spans) |*s| s.* = try sc.keep(try fx.normal(&.{ 4, 256, 4096 }, .bfloat16, 0, 1));
        for (&b.oa, 0..) |*oa, arm| {
            m.dense_t = if (arm == 1) dense.parse("woa4") else dense.off;
            for (b.spans, oa) |span, *a| a.* = try dz.attnOutGrouped(sc, m, &ly, span, ly.wo_a.kept);
            try dz.evalAll(oa);
        }
        try std.testing.expect(ggemm.engaged.contains(.woa4));
        b.ob = try dz.regroupRows(sc, &b.oa[0], true);
        try dz.evalAll(&.{ b.eps, b.pos, b.qa, b.kv, b.qa_contig, b.kv_contig, b.heads, b.ob, b.shared_input, b.shared_act });
        return b;
    }

    fn piece(b: *const Inputs, sc: *Scope, parts: *const [4]A) !A {
        return sc.keep(try dz.seqSumInputJoined(b.fx.m, sc.a, &b.ly, seq.Pieces.init(1024, 256, 512, 2), 0, parts, b.ly.wo_b.kept));
    }

    fn build(b: *const Inputs, op: Op, sc: *Scope, out: *[8]A) ![]const A {
        const m = b.fx.m;
        const ly = &b.ly;
        const p = m.rope_plain.fwd;
        const parts = &b.oa[@intFromBool(m.dense_t.get(.wo_a) == .woa4)];
        switch (op) {
            .mix_norm, .hc_qkv => {
                const f = try dz.hcMixNormFused(sc, m, b.x, b.sp.pre, &ly.hc_attn, ly.attn_norm, null, b.eps);
                if (op == .mix_norm) {
                    out[0..2].* = .{ f.n.h, f.z };
                    return out[0..2];
                }
                const sp: dz.Spans = .{ .L = b.rows, .p0 = 16384, .span = 256, .half = .a, .xs = &.{}, .pres = &.{}, .topks = &.{}, .cands = &.{}, .mh = &.{}, .eng_ids = &.{}, .ncols = 0 };
                const q = (try dz.halfQkv(sc, m, 0, &sp, f.n.h, seq.Rows.init(b.rows, 256, 0), true)).pj;
                out.* = .{ f.n.h, f.n.sp.pre, f.n.sp.post, f.n.sp.comb, q.qr, q.kv, q.q, q.qt };
                return out;
            },
            .split => {
                const sp = try dz.hcSplitWide(sc, m, b.z, b.eps);
                out[0..3].* = .{ sp.pre, sp.post, sp.comb };
                return out[0..3];
            },
            .q_kv => out[0] = try ly.q_kv.?.applyPlanned(sc, b.y, m.dense_t.get(.q_kv)),
            .qr_copy => out[0] = try contiguous(sc, b.qa),
            .qr_rms => out[0] = try sc.rms(b.qa_contig, ly.q_norm, m.cfg.rms_norm_eps),
            .kv_copy => out[0] = try contiguous(sc, b.kv),
            .kv_row => out[0] = try dz.kvRow(sc, m, ly, p, b.kv_contig, b.pos),
            .wq_b => out[0] = try ly.wq_b.applyPlanned(sc, b.qr, m.dense_t.get(.wq_b)),
            .rope_tail => out[0] = try dz.ropeTailOnly(sc, m, b.heads, p, b.pos),
            .wo_a => out[0] = try dz.attnOutGrouped(sc, m, ly, b.spans[0], ly.wo_a.kept),
            .regroup => out[0] = try dz.regroupRows(sc, parts, true),
            .wo_b => out[0] = try ly.wo_b.applyPlanned(sc, b.ob, m.dense_t.get(.wo_b)),
            .wo_b_graph => out[0] = try b.piece(sc, parts),
            .output_piece => {
                var projections: [4]A = undefined;
                for (b.spans, &projections) |s, *a| a.* = try dz.attnOutGrouped(sc, m, ly, s, ly.wo_a.kept);
                out[0] = try b.piece(sc, &projections);
            },
            .expand_norm => {
                const f = try dz.hcExpandNormLaunch(sc, m, b.x, b.y, &b.sp, b.sp.pre, ly.ffn_norm, b.eps, null, none);
                out[0..2].* = .{ f.h, f.x1 };
                return out[0..2];
            },
            .mix => out[0] = try dz.hcMixWide(sc, m, b.x, &ly.hc_ffn, b.eps),
            .hc_ffn => {
                const f = try dz.hcExpandNormFused(sc, m, b.x, b.y, &b.sp, b.sp.pre, &ly.hc_ffn, ly.ffn_norm, null);
                out[0..5].* = .{ f.h, f.x1, f.sp.pre, f.sp.post, f.sp.comb };
                return out[0..5];
            },
            .hc_expand => out[0] = try dz.hcExpand(sc, b.x, b.y, &b.sp),
            .shared_gu => out[0] = try ly.shared_gu.?.applyPlanned(sc, b.shared_input, m.dense_t.get(.shared_gu)),
            .shared_down => out[0] = try ly.shared[2].applyPlanned(sc, b.shared_act, m.dense_t.get(.shared_down)),
            .shared => out[0] = try dz.shared(sc, m, ly, b.shared_input),
            .logits => out[0] = try dz.gateLogits(sc, m, ly, b.y),
            .top6, .route => {
                const logits = if (op == .top6) b.router_logits else try dz.gateLogits(sc, m, ly, b.y);
                const r = try dz.routeFrom(sc, m, ly, logits, none);
                out[0..2].* = .{ r.idx, r.wts };
                return out[0..2];
            },
        }
        return out[0..1];
    }
};

var peer: A = none;

fn gather(local: A) anyerror!A {
    std.debug.assert(mlx.mlx_array_dtype(local) == .uint64 and mlx.mlx_array_size(local) == mlx.mlx_array_size(peer));
    var sc = Scope.init(gpa, mlx.gpuStream());
    defer sc.deinit();
    return sc.out(try sc.concat(&.{ local, peer }, 0));
}

const Arm = enum {
    off, woa4, qkv2, qkv3, wqb2, wqb3, wob2, wob5, shg1, shg2, shd1, shd2, route32, route64, r4, r8,

    fn select(arm: Arm, m: *dz.Dsv41Model) void {
        m.dense_t = dense.parse(@tagName(arm));
        m.hc_t = switch (arm) {
            .r4 => .r4,
            .r8 => .r8,
            else => .off,
        };
    }
};

fn checkWords(b: *const Inputs, op: Op, plan: Arm) !void {
    var sc = Scope.init(gpa, b.fx.m.s);
    defer sc.deinit();
    var outputs: [2][8]A = undefined;
    var ys: [2][]const A = undefined;
    for (&outputs, &ys, [_]Arm{ .off, plan }) |*out, *vals, arm| {
        arm.select(b.fx.m);
        tiles.engaged.set(b.fx.m.hc_t, .{});
        ggemm.engaged = .empty;
        vals.* = try b.build(op, &sc, out);
        if (std.meta.stringToEnum(dense.Variant, @tagName(arm))) |v| {
            // These inputs already contain the selected wo_a output bands.
            if (v != .woa4 or (op != .regroup and op != .wo_b_graph)) try std.testing.expect(ggemm.engaged.contains(v));
        }
        if (arm == .r4 or arm == .r8) {
            const stages = tiles.engaged.get(b.fx.m.hc_t);
            try std.testing.expect(if (op == .mix_norm or op == .hc_qkv) stages.norm else stages.mix);
        }
        if (op == .wo_a) out[0] = try dz.regroupRows(&sc, &.{out[0]}, true);
    }
    var moved: usize = 0;
    var words: usize = 0;
    for (ys[0], ys[1]) |want, got| {
        try std.testing.expectEqualSlices(c_int, mlx.getShape(want), mlx.getShape(got));
        try std.testing.expectEqual(mlx.mlx_array_dtype(want), mlx.mlx_array_dtype(got));
        const bits: mlx.mlx_dtype = switch (mlx.mlx_array_itemsize(want)) {
            2 => .uint16,
            4 => .uint32,
            else => return error.UnexpectedWordSize,
        };
        const same = try sc.op2(mlx.mlx_equal, try sc.view(want, bits), try sc.view(got, bits));
        const diff = try sc.astype(try sc.op1(mlx.mlx_logical_not, same), .int32);
        var n = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(n);
        try mlx.check(mlx.mlx_sum(&n, diff, false, sc.s));
        var count: i32 = 0;
        try mlx.check(mlx.mlx_array_item_int32(&count, n));
        moved += @intCast(count);
        words += mlx.mlx_array_size(want);
    }
    std.debug.print("[dense] {s} {s} words_moved={d}/{d} owned={d}\n", .{ @tagName(op), @tagName(plan), moved, words, b.rows / 2 });
    try std.testing.expectEqual(0, moved);
}

fn median(s: []f64) f64 {
    std.mem.sort(f64, s, {}, std.sort.asc(f64));
    return (s[(s.len - 1) / 2] + s[s.len / 2]) / 2;
}

fn measure(b: *const Inputs, op: Op, reps: usize) !void {
    const plans: []const Arm = switch (op) {
        .mix_norm, .mix, .hc_ffn => &.{ .off, .r4, .r8 },
        .q_kv => &.{ .off, .qkv2, .qkv3 },
        .wq_b => &.{ .off, .wqb2, .wqb3 },
        .hc_qkv => &.{ .off, .r4, .r8, .qkv2, .qkv3, .wqb2, .wqb3 },
        .wo_a, .regroup => &.{ .off, .woa4 },
        .wo_b => &.{ .off, .wob2, .wob5 },
        .wo_b_graph, .output_piece => &.{ .off, .woa4, .wob2, .wob5 },
        .logits, .route => &.{ .off, .route32, .route64 },
        .shared_gu => &.{ .off, .shg1, .shg2 },
        .shared_down => &.{ .off, .shd1, .shd2 },
        .shared => &.{ .off, .shg1, .shg2, .shd1, .shd2 },
        else => &.{.off},
    };
    for (plans[1..]) |plan| try checkWords(b, op, plan);
    const arms = plans.len;
    const samples = try gpa.alloc(f64, try std.math.mul(usize, arms, reps));
    defer gpa.free(samples);
    const io = std.Io.Threaded.global_single_threaded.io();
    for (0..try std.math.add(usize, reps, 1)) |rep| for (0..arms) |i| {
        const arm = (rep + i) % arms;
        plans[arm].select(b.fx.m);
        var sc = Scope.init(gpa, b.fx.m.s);
        defer sc.deinit();
        var out: [8]A = undefined;
        const start = std.Io.Timestamp.now(io, .awake);
        try dz.evalAll(try b.build(op, &sc, &out));
        const elapsed = start.durationTo(std.Io.Timestamp.now(io, .awake));
        if (rep > 0) samples[arm * reps + rep - 1] = float(elapsed.toNanoseconds()) / 1e6;
    };
    if (b.rows == 8192 and (op == .output_piece or op == .route or op == .hc_qkv or op == .hc_ffn or op == .shared)) {
        const delta = try gpa.alloc(f64, reps);
        defer gpa.free(delta);
        const calls: f64 = if (op == .output_piece) 320 else 40;
        for (plans[1..], 1..) |plan, i| {
            for (samples[0..reps], samples[i * reps ..][0..reps], delta) |off, on, *d| d.* = off - on;
            std.debug.print("[dense] {s} {s} modeled_stage_ms_saved_per_16k={d:.2} (paired median x {d:.0} calls)\n", .{ @tagName(op), @tagName(plan), median(delta) * calls, calls });
        }
    }
    const c = cost(op, b.rows);
    for (0..arms) |i| {
        const s = samples[i * reps ..][0..reps];
        const ms = median(s);
        std.debug.print("[dense] half={d} owned={d} op={s} arm={s} ms={d:.4} range={d:.4}..{d:.4} GF={d:.4} MB={d:.2} TFLOPS={d:.2} roof_ms={d:.4} roof_pct={d:.1}\n", .{
            b.rows, b.rows / 2, @tagName(op), @tagName(plans[i]), ms, s[0], s[reps - 1], float(c.flops) / 1e9, float(c.bytes) / 1e6, float(c.flops) / (ms * 1e9), c.ms, 100 * c.ms / ms,
        });
    }
}

pub fn run(reps: usize) !void {
    const saved_dense = ggemm.engaged;
    defer ggemm.engaged = saved_dense;
    const fx = try Fixture.init(gpa, .{ .lo = 0, .hi = 1, .experts = 8, .ctx = 0, .tp = .{ .rank = 0, .size = 2 }, .dense_keep = true, .seq_split = true, .seq_halves = true, .seq_pack = true, .seq_sum_run = 2, .out_piece = true });
    defer fx.deinit();
    try std.testing.expect(fx.m.resident_hc_fuse and fx.m.hc_tg == 1024 and !fx.m.qat_off);
    try std.testing.expect(fx.m.seq_pack and fx.m.seq_halves and fx.m.seq_sum_run == 2);
    const saved = dz.clusterHooks().tp_gather;
    dz.clusterHooks().tp_gather = gather;
    defer dz.clusterHooks().tp_gather = saved;
    std.debug.print("[dense] rank 0, warm median of {d}, 125 TFLOPS and 800 GB/s; hc_qkv includes a local packed gather; wo_a is one span, wo_b one four-span piece\n", .{reps});
    for ([_]usize{ 4096, 8192, 16384 }) |rows| {
        var sc = Scope.init(gpa, fx.m.s);
        defer sc.deinit();
        const b = try Inputs.init(&sc, fx, rows);
        const rank1 = try sc.keep(try fx.normal(&.{@intCast(rows / 2 * 1792)}, .bfloat16, 0, 1));
        peer = try sc.view(rank1, .uint64);
        defer peer = none;
        try dz.evalAll(&.{peer});
        for (std.enums.values(Op)) |op| try measure(&b, op, reps);
    }
}
