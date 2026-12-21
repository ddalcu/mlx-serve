//! Certified LM-head screen (Workbook #192, warpgrid SPEC-16A): a bounded decode head call can skip exact dots for
//! rows provably outside the top-k its consumer reads. An int8 proxy GEMV over the dequantized head plus an
//! upward-rounded Cauchy-Schwarz radius per row give `ub[v] >= dot(w_v, x)`; seed rows' exact dots set a lower bound
//! `tau` on the true k-th largest; rows with `ub[v] < tau - delta` emit -inf while survivors get their exact dot
//! from the head's own kernel on gathered rows. Every consumer bound to rank `certified_k` (the argmax for greedy,
//! the top-k shortlist, a top-N logprobs ask) reads identical values. The per-row radius is built once (lazily, on
//! the first engaging forward) in f64 with directed-up rounding, covering the proxy residual and both kernels' f32
//! accumulation error à la Higham's gamma; a one-time calibration arms the screen only when the screened path
//! measures faster than the full head on this machine. Non-finite input or bounds decline to the plain head.

const std = @import("std");
const builtin = @import("builtin");
const env = @import("../../../env.zig");
const os_mutex = @import("../../util/os_mutex.zig");
const mlx = @import("../../../mlx/ffi.zig");
const ops = @import("../../../mlx/ops.zig");
const QuantMode = @import("../../quant/params.zig").QuantMode;
const row_exact = @import("row_exact.zig");
const qmatmulBits = @import("../../blocks/linear/qmatmul.zig").qmatmulBits;
const Linear = @import("linear.zig").Linear;

const log = std.log.scoped(.head_screen);

const Array = ops.Array;
const Graph = ops.Graph;

/// int8 proxy geometry (affine, so `mlx_dequantize` reproduces what the proxy kernel's dot reads).
const PROXY_BITS: c_int = 8;
const PROXY_GS: c_int = 64;
/// Seed rows get exact dots first: their k-th largest lowers the true τ. Cap on `certified_k`: past it the
/// survivor set stops paying.
const SEED_MIN: usize = 128;
const BOUND_MAX: u32 = 2048;
/// Gathered rows below this pad to it (repeats of earlier ids): the head kernel's row-count lane stays the one the
/// full call used, and tiny survivor sets still fill a dispatch.
const EXACT_ROWS_MIN: usize = 64;
/// Screen declines a head narrower than this: a few-hundred-row head costs less to run whole.
const VOCAB_MIN: usize = 4096;
/// Rows per chunk in the one-time bounds build (a chunk's dequantized rows are ~`rows*hidden*4` B).
const BUILD_ROWS: usize = 8192;

/// f32 unit roundoff (ulp of 1.0).
const U32F: f64 = 0x1p-24;
/// Slack multiplying GPU-produced f32 norms back up over the kernel's own summation error.
const GPU_SLACK: f64 = 1.0 + 4e-4;
/// Margin insurance on Higham's gamma (accumulation in the head/proxy kernels).
const GAMMA_PAD: f64 = 1.1;

fn nextUp(x: f64) f64 {
    return std.math.nextAfter(f64, x, std.math.inf(f64));
}
fn addUp(a: f64, b: f64) f64 {
    return nextUp(a + b);
}
fn mulUp(a: f64, b: f64) f64 {
    return nextUp(a * b);
}
/// Higham's bound on a length-n f32 sum's relative error.
fn gamma32(n: usize) f64 {
    const nu = @as(f64, @floatFromInt(n)) * U32F;
    return nu / (1.0 - nu);
}
fn upF32(x: f64) f32 {
    return std.math.nextAfter(f32, @floatCast(x), std.math.inf(f32));
}
/// Upward-rounded L2 of host f32 data.
fn l2Up(data: []const f32) f64 {
    var s: f64 = 0;
    for (data) |v| s += @as(f64, v) * @as(f64, v);
    return nextUp(@sqrt(s));
}

/// The build's proxy and certificate, owned for the model's lifetime.
const Built = struct {
    pq: mlx.mlx_array, // int8 proxy triple (affine, PROXY_GS)
    ps: mlx.mlx_array,
    pb: mlx.mlx_array,
    radius: mlx.mlx_array, // [vocab] f32, upward-rounded margin coefficient (multiplies ||x||)
    ub_slack: f64, // upper bound on |ub| per unit ||x||, for the τ-side f32 slack
    vocab: usize,
    hidden: usize,
    armed: bool, // calibration measured the screened path faster than the full head
    /// `w`'s sampled bytes at build: a registry hit only reuses the screen when the head is the same tensor (the
    /// allocator can hand a freed array's address to a different weight).
    fingerprint: u64,

    fn deinit(b: *Built) void {
        for ([_]mlx.mlx_array{ b.pq, b.ps, b.pb, b.radius }) |a| _ = mlx.mlx_array_free(a);
    }
};

const Key = struct { w: usize, s: usize, b: usize };
var screens: std.AutoHashMapUnmanaged(Key, *Built) = .{};
var mu: os_mutex.Mutex = .{};

/// Engagement telemetry: the first engagements log so a silent fallback is visible in tests.
pub var forwards_screened: std.atomic.Value(u64) = .init(0);
pub var rows_surviving: std.atomic.Value(u64) = .init(0);
var declines: std.atomic.Value(u64) = .init(0);
/// The most recent null-return reason — observable in tests where scoped logs don't reach the runner output.
pub var last_decline: []const u8 = "none";

/// A decline logs why for its first few occurrences: a screen that never engages is a silent regression.
fn decline(comptime why: []const u8) ?Array {
    last_decline = why;
    if (declines.fetchAdd(1, .monotonic) <= 3) log.info("[head-screen] declined: " ++ why ++ "\n", .{});
    return null;
}
fn declineBuilt(comptime why: []const u8) ?*Built {
    _ = decline(why);
    return null;
}

/// A head this screen can serve: affine-quantized or dense, unadapted, wide enough to pay for two passes.
fn serves(l: *const Linear) bool {
    if (!env.notOff(.MLX_SERVE_HEAD_SCREEN)) return false;
    if (l.w.ctx == null or l.bias.ctx != null or l.lora_count != 0 or l.rht != null or l.ext != null or l.ternary) return false;
    if (l.s.ctx != null and (l.mode != .affine or l.b.ctx == null)) return false;
    const sh = mlx.getShape(l.w);
    if (sh.len != 2 or sh[0] < VOCAB_MIN) return false;
    return hiddenOf(l) % PROXY_GS == 0;
}

fn hiddenOf(l: *const Linear) usize {
    const sh = mlx.getShape(l.w);
    if (l.s.ctx == null) return @intCast(sh[1]);
    // Packed quantized row: `cols` uint32 words * 32/bits values.
    return @intCast(@divTrunc(@as(i64, sh[1]) * 32, @as(i64, @intCast(l.bits))));
}
fn vocabOf(l: *const Linear) usize {
    return @intCast(mlx.getShape(l.w)[0]);
}

const ResidentBytes = struct { p: [*]const u8, n: usize };

/// `w`'s resident bytes, host-side (a loaded weight is already evaluated: no dispatch). null = the buffer isn't
/// host-readable this call — the caller declines, keeps the entry, and asks again next forward.
fn weightBytes(l: *const Linear) ?ResidentBytes {
    const raw: ?[*]const u8 = switch (mlx.mlx_array_dtype(l.w)) {
        .uint32 => @ptrCast(mlx.mlx_array_data_uint32(l.w)),
        .float32 => @ptrCast(mlx.mlx_array_data_float32(l.w)),
        .float16 => @ptrCast(mlx.mlx_array_data_float16(l.w)),
        .bfloat16 => @ptrCast(mlx.mlx_array_data_bfloat16(l.w)),
        .int32 => @ptrCast(mlx.mlx_array_data_int32(l.w)),
        else => null,
    };
    const p = raw orelse return null;
    return .{ .p = p, .n = mlx.mlx_array_size(l.w) * mlx.mlx_array_itemsize(l.w) };
}

fn fingerprintResident(w: ResidentBytes) u64 {
    var h = std.hash.Wyhash.init(0x9e3779b97f4a7c15);
    h.update(std.mem.asBytes(&w.n));
    const head_n = @min(w.n, 512);
    const tail_n = @min(w.n - head_n, 512);
    h.update(w.p[0..head_n]);
    if (tail_n > 0) h.update(w.p[w.n - tail_n .. w.n]);
    return h.final();
}

/// `w`'s fingerprint: size + head/tail bytes, for the registry-collision guard. CPU-only once the weight is
/// resident — an eval per decode forward stalls the stream every token, so a still-lazy weight is the only
/// call that pays one (`data_*` derefs a null state on it, so `arrayIsAvailable` gates both).
fn fingerprint(l: *const Linear) ?u64 {
    if (!mlx.arrayIsAvailable(l.w)) mlx.check(mlx.mlx_array_eval(l.w)) catch return null;
    const w = weightBytes(l) orelse return null;
    return fingerprintResident(w);
}

/// One chunk's dense f32 rows `[r1-r0, hidden]` (the head's own dequant path, or a cast for a dense head).
fn dequantChunk(l: *const Linear, r0: usize, r1: usize, s: mlx.mlx_stream) !mlx.mlx_array {
    const sh = mlx.getShape(l.w);
    var part = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(part);
    var lo: [8]c_int = @splat(0);
    var hi: [8]c_int = undefined;
    const ones: [8]c_int = @splat(1);
    @memcpy(hi[0..sh.len], sh);
    lo[0] = @intCast(r0);
    hi[0] = @intCast(r1);
    try mlx.check(mlx.mlx_slice(&part, l.w, &lo, sh.len, &hi, sh.len, &ones, sh.len, s));
    if (l.s.ctx == null) {
        var f = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(f);
        try mlx.check(mlx.mlx_astype(&f, part, .float32, s));
        return f;
    }
    var sp = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sp);
    var bp = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(bp);
    for ([_]struct { a: mlx.mlx_array, dst: *mlx.mlx_array }{ .{ .a = l.s, .dst = &sp }, .{ .a = l.b, .dst = &bp } }) |t| {
        const tsh = mlx.getShape(t.a);
        var tlo: [8]c_int = @splat(0);
        var thi: [8]c_int = undefined;
        @memcpy(thi[0..tsh.len], tsh);
        tlo[0] = @intCast(r0);
        thi[0] = @intCast(r1);
        try mlx.check(mlx.mlx_slice(t.dst, t.a, &tlo, tsh.len, &thi, tsh.len, &ones, tsh.len, s));
    }
    var dq = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(dq);
    try mlx.check(mlx.mlx_dequantize(&dq, part, sp, bp, mlx.mlx_optional_int.some(@intCast(l.group_size)), mlx.mlx_optional_int.some(@intCast(l.bits)), l.mode.cstr(), .{ .ctx = null }, .{ .value = .float32, .has_value = true }, s));
    return dq;
}

/// Row L2 norms of an `[r, hidden]` f32 array, host f64 upward-rounded (covers the kernel's f32 summation).
fn rowNormsUp(a: std.mem.Allocator, x: mlx.mlx_array, s: mlx.mlx_stream) ![]f64 {
    var sq = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sq);
    try mlx.check(mlx.mlx_multiply(&sq, x, x, s));
    var sums = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sums);
    try mlx.check(mlx.mlx_sum_axis(&sums, sq, -1, false, s));
    var rt = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(rt);
    try mlx.check(mlx.mlx_sqrt(&rt, sums, s));
    try mlx.check(mlx.mlx_array_eval(rt));
    const r: usize = @intCast(mlx.getShape(x)[0]);
    const d = mlx.mlx_array_data_float32(rt) orelse return error.NoData;
    const out = try a.alloc(f64, r);
    for (out, d[0..r]) |*o, v| o.* = mulUp(@floatCast(v), GPU_SLACK);
    return out;
}

/// The int8 proxy of a `[r, hidden]` f32 chunk, plus its dequantized values for the residual.
fn proxyChunk(chunk: mlx.mlx_array, s: mlx.mlx_stream) !struct { q: [3]mlx.mlx_array, dq: mlx.mlx_array } {
    var qv = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(qv);
    try mlx.check(mlx.mlx_quantize(&qv, chunk, mlx.mlx_optional_int.some(PROXY_GS), mlx.mlx_optional_int.some(PROXY_BITS), "affine", .{ .ctx = null }, s));
    var q: [3]mlx.mlx_array = undefined;
    for (&q, 0..) |*p, i| {
        var t = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(&t, qv, i));
        p.* = t;
    }
    var dq = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(dq);
    try mlx.check(mlx.mlx_dequantize(&dq, q[0], q[1], q[2], mlx.mlx_optional_int.some(PROXY_GS), mlx.mlx_optional_int.some(PROXY_BITS), "affine", .{ .ctx = null }, .{ .value = .float32, .has_value = true }, s));
    return .{ .q = q, .dq = dq };
}

/// Builds (and calibrates) the screen for `l`. Called under `mu`; errors propagate as "no screen".
fn build(a: std.mem.Allocator, l: *const Linear, s: mlx.mlx_stream) !*Built {
    const vocab = vocabOf(l);
    const hidden = hiddenOf(l);
    const b = try std.heap.c_allocator.create(Built);
    b.* = .{ .pq = mlx.mlx_array_new(), .ps = mlx.mlx_array_new(), .pb = mlx.mlx_array_new(), .radius = mlx.mlx_array_new(), .ub_slack = 0, .vocab = vocab, .hidden = hidden, .armed = false, .fingerprint = fingerprint(l) orelse 0 };
    errdefer {
        b.deinit();
        std.heap.c_allocator.destroy(b);
    }

    const q_parts = [_]mlx.mlx_vector_array{ mlx.mlx_vector_array_new(), mlx.mlx_vector_array_new(), mlx.mlx_vector_array_new() };
    defer {
        for (q_parts) |v| _ = mlx.mlx_vector_array_free(v);
    }
    const radii = try a.alloc(f32, vocab);
    defer a.free(radii);
    var max_wqn: f64 = 0;
    var max_radius: f64 = 0;
    const gamma = gamma32(hidden);
    var r0: usize = 0;
    while (r0 < vocab) : (r0 += BUILD_ROWS) {
        const r1 = @min(vocab, r0 + BUILD_ROWS);
        const wd = try dequantChunk(l, r0, r1, s);
        defer _ = mlx.mlx_array_free(wd);
        try mlx.check(mlx.mlx_array_eval(wd));
        const px = try proxyChunk(wd, s);
        defer {
            for (px.q) |arr| _ = mlx.mlx_array_free(arr);
        }
        defer _ = mlx.mlx_array_free(px.dq);
        try mlx.check(mlx.mlx_array_eval(px.dq));
        var resid = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(resid);
        try mlx.check(mlx.mlx_subtract(&resid, wd, px.dq, s));
        const wn = try rowNormsUp(a, wd, s);
        defer a.free(wn);
        const wqn = try rowNormsUp(a, px.dq, s);
        defer a.free(wqn);
        const errn = try rowNormsUp(a, resid, s);
        defer a.free(errn);
        for (r0..r1) |v| {
            const i = v - r0;
            // radius[v] = errn + gamma*(||w|| + ||wq||): the |proxy dot - exact dot| bound per unit ||x||.
            const rad = addUp(errn[i], mulUp(gamma * GAMMA_PAD, addUp(wn[i], wqn[i])));
            radii[v] = upF32(rad);
            max_radius = @max(max_radius, rad);
            max_wqn = @max(max_wqn, wqn[i]);
        }
        for (px.q, 0..) |arr, f| {
            var own = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(own);
            try mlx.check(mlx.mlx_array_set(&own, arr));
            _ = mlx.mlx_vector_array_append_value(q_parts[f], own);
        }
    }
    for ([_]*mlx.mlx_array{ &b.pq, &b.ps, &b.pb }, 0..) |dst, f| {
        try mlx.check(mlx.mlx_concatenate_axis(dst, q_parts[f], 0, s));
    }
    const rad_shape = [_]c_int{@intCast(vocab)};
    const rad_arr = mlx.mlx_array_new_data(radii.ptr, &rad_shape, 1, .float32);
    try mlx.check(mlx.mlx_array_set(&b.radius, rad_arr));
    _ = mlx.mlx_array_free(rad_arr);
    // |ub| <= ||x|| * (max_v ||wq_v||*(1+gamma) + max_v radius[v]); the τ-side f32 slack scales with it.
    b.ub_slack = 8.0 * U32F * addUp(mulUp(max_wqn, 1.0 + gamma), max_radius);
    calibrate(b, l, s) catch |e| {
        log.warn("[head-screen] calibration failed ({s}); screen off for this head\n", .{@errorName(e)});
        b.armed = false;
    };
    return b;
}

extern "kernel32" fn QueryPerformanceCounter(count: *i64) callconv(.winapi) c_int;
extern "kernel32" fn QueryPerformanceFrequency(freq: *i64) callconv(.winapi) c_int;

/// Nanosecond monotonic clock for the one-time calibration lap (no `Io` reaches this unit).
fn nowNs() i128 {
    if (comptime builtin.os.tag == .windows) {
        var count: i64 = 0;
        var freq: i64 = 0;
        _ = QueryPerformanceCounter(&count);
        _ = QueryPerformanceFrequency(&freq);
        return @divTrunc(@as(i128, @intCast(count)) * 1_000_000_000, @as(i128, @intCast(freq)));
    }
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(i128, @intCast(ts.sec)) * 1_000_000_000 + @as(i128, @intCast(ts.nsec));
}

/// One-shot timing: the screened path (proxy pass + gathers + survivor pass) vs the full head pass. Arms the
/// screen only when it wins by a margin — on a head whose proxy reads MORE bytes but no faster lane, it never
/// engages.
fn calibrate(b: *Built, l: *const Linear, s: mlx.mlx_stream) !void {
    const hidden = b.hidden;
    var prng = std.Random.DefaultPrng.init(7);
    const xbuf = try std.heap.c_allocator.alloc(f32, hidden);
    defer std.heap.c_allocator.free(xbuf);
    for (xbuf) |*v| v.* = prng.random().floatNorm(f32) * 0.05;
    const xsh = [_]c_int{ 1, 1, @intCast(hidden) };
    const x = mlx.mlx_array_new_data(xbuf.ptr, &xsh, 3, .float32);
    defer _ = mlx.mlx_array_free(x);
    try mlx.check(mlx.mlx_array_eval(x));

    // Two laps each: the first pays Metal JIT for the screen's kernels (the head's are usually already
    // warm from the caller's forwards), the second times steady state so the arm verdict isn't a compile race.
    var head_ns: i128 = 0;
    for (0..2) |_| {
        const t0 = nowNs();
        var full = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(full);
        if (l.s.ctx != null) {
            try mlx.check(mlx.mlx_quantized_matmul(&full, x, l.w, l.s, l.b, true, mlx.mlx_optional_int.some(@intCast(l.group_size)), mlx.mlx_optional_int.some(@intCast(l.bits)), l.mode.cstr(), s));
        } else {
            var wt = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(wt);
            try mlx.check(mlx.mlx_transpose_axes(&wt, l.w, &.{ 1, 0 }, 2, s));
            try mlx.check(mlx.mlx_matmul(&full, x, wt, s));
        }
        try mlx.check(mlx.mlx_array_eval(full));
        head_ns = nowNs() - t0;
    }

    var screen_ns: i128 = 0;
    var proxy_ns: i128 = 0;
    var part_ns: i128 = 0;
    var exact_ns: i128 = 0;
    for (0..2) |_| {
        const t0 = nowNs();
        const pdot = try qmmProxy(b, x, s);
        defer _ = mlx.mlx_array_free(pdot);
        try mlx.check(mlx.mlx_array_eval(pdot));
        const t1 = nowNs();
        var ev = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ev);
        try mlx.check(mlx.mlx_argpartition_axis(&ev, pdot, @intCast(@as(i64, @intCast(b.vocab)) - SEED_MIN), 2, s));
        var ids = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ids);
        {
            const lo = [_]c_int{ 0, 0, @intCast(b.vocab - SEED_MIN) };
            const hi = [_]c_int{ 1, 1, @intCast(b.vocab) };
            const ones = [_]c_int{ 1, 1, 1 };
            try mlx.check(mlx.mlx_slice(&ids, ev, &lo, 3, &hi, 3, &ones, 3, s));
        }
        try mlx.check(mlx.mlx_array_eval(ids));
        const t2 = nowNs();
        var flat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(flat);
        try mlx.check(mlx.mlx_reshape(&flat, ids, &.{@intCast(SEED_MIN)}, 1, s));
        var gw = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(gw);
        try mlx.check(mlx.mlx_take_axis(&gw, l.w, flat, 0, s));
        var dots = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(dots);
        if (l.s.ctx != null) {
            var gs = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(gs);
            var gb = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(gb);
            try mlx.check(mlx.mlx_take_axis(&gs, l.s, flat, 0, s));
            try mlx.check(mlx.mlx_take_axis(&gb, l.b, flat, 0, s));
            try mlx.check(mlx.mlx_quantized_matmul(&dots, x, gw, gs, gb, true, mlx.mlx_optional_int.some(@intCast(l.group_size)), mlx.mlx_optional_int.some(@intCast(l.bits)), l.mode.cstr(), s));
        } else {
            var wt = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(wt);
            try mlx.check(mlx.mlx_transpose_axes(&wt, gw, &.{ 1, 0 }, 2, s));
            try mlx.check(mlx.mlx_matmul(&dots, x, wt, s));
        }
        try mlx.check(mlx.mlx_array_eval(dots));
        screen_ns = nowNs() - t0;
        proxy_ns = t1 - t0;
        part_ns = t2 - t1;
        exact_ns = nowNs() - t0 - proxy_ns - part_ns;
    }

    b.armed = screen_ns * 6 < head_ns * 5;
    log.info("[head-screen] calibrated: head {d:.2}ms vs screened-est {d:.2}ms (proxy {d:.2} + partition {d:.2} + exact {d:.2}) — {s}\n", .{ @as(f64, @floatFromInt(head_ns)) / 1e6, @as(f64, @floatFromInt(screen_ns)) / 1e6, @as(f64, @floatFromInt(proxy_ns)) / 1e6, @as(f64, @floatFromInt(part_ns)) / 1e6, @as(f64, @floatFromInt(exact_ns)) / 1e6, if (b.armed) "armed" else "declined (full head wins)" });
}

fn qmmProxy(b: *const Built, x: mlx.mlx_array, s: mlx.mlx_stream) !mlx.mlx_array {
    return qmatmulBits(x, b.pq, b.ps, b.pb, PROXY_BITS, PROXY_GS, .affine, s);
}

/// The screen for `l`, building (and calibrating) on first ask; null when the head isn't served or the screen lost.
fn screenFor(l: *const Linear, s: mlx.mlx_stream) ?*Built {
    if (!serves(l)) return declineBuilt("not served");
    const key: Key = .{ .w = @intFromPtr(l.w.ctx), .s = @intFromPtr(l.s.ctx), .b = @intFromPtr(l.b.ctx) };
    mu.lock();
    defer mu.unlock();
    if (screens.get(key)) |b| {
        const fp = fingerprint(l) orelse return declineBuilt("fingerprint unreadable"); // buffer not host-readable yet: keep the entry, decline
        // An unreadable-at-build fingerprint (0) upgrades on its first read instead of forcing a rebuild.
        if (b.fingerprint == 0) {
            b.fingerprint = fp;
            return if (b.armed) b else declineBuilt("not armed");
        }
        if (fp == b.fingerprint) return if (b.armed) b else declineBuilt("not armed");
        _ = screens.remove(key);
        b.deinit();
        std.heap.c_allocator.destroy(b);
        _ = decline("fingerprint changed; rebuilt");
    }
    const b = build(std.heap.c_allocator, l, s) catch |e| {
        log.warn("[head-screen] proxy build failed ({s}); full head\n", .{@errorName(e)});
        return declineBuilt("build failed");
    };
    if (!b.armed) {
        // A declined screen never runs its proxy: keep only the identity so the ~hidden*vocab proxy
        // bytes aren't billed to the model for the rest of its residency.
        for ([_]*mlx.mlx_array{ &b.pq, &b.ps, &b.pb, &b.radius }) |a| {
            _ = mlx.mlx_array_free(a.*);
            a.* = mlx.mlx_array_new();
        }
    }
    screens.put(std.heap.c_allocator, key, b) catch {
        b.deinit();
        std.heap.c_allocator.destroy(b);
        return declineBuilt("registry full");
    };
    return if (b.armed) b else declineBuilt("not armed after build");
}

/// k-th largest of `vals` (descending); `vals.len >= k`.
fn kthLargest(vals: []const f32, k: usize) f32 {
    const buf = std.heap.c_allocator.dupe(f32, vals) catch return -std.math.inf(f32);
    defer std.heap.c_allocator.free(buf);
    std.sort.pdq(f32, buf, {}, std.sort.desc(f32));
    return buf[k - 1];
}

fn astypeRaw(a: mlx.mlx_array, dt: mlx.mlx_dtype, s: mlx.mlx_stream) !mlx.mlx_array {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_astype(&out, a, dt, s));
    return out;
}

/// Exact logits for the rows `ids` `[1,1,P]`: gather the head rows and run the arm `LmHead.forward` would
/// (`row_exact.linear` over the gathered Linear), so the bits are the full call's.
fn exactDots(g: *Graph, l: *const Linear, lane: row_exact.Lane, x: Array, ids: Array) !Array {
    const p: c_int = @intCast(mlx.getShape(ids)[2]);
    const flat = try g.reshape(ids, &.{p});
    var gl = l.*;
    gl.w = try g.take(l.w, flat, 0);
    if (l.s.ctx != null) {
        gl.s = try g.take(l.s, flat, 0);
        gl.b = try g.take(l.b, flat, 0);
    }
    gl.bias = .{};
    gl.lora_count = 0;
    gl.rht = null;
    gl.ext = null;
    gl.ternary = false;
    gl.signs = .{};
    if (l.s.ctx != null) return row_exact.linear(lane, g, &gl, x);
    // A dense head keeps the checkpoint's [out, in] layout: the full call's transposed-view arm, on the gathered rows.
    var t = g.scope();
    defer t.deinit();
    return g.keep(try t.matmul(x, try t.transpose(gl.w, &.{ 1, 0 })));
}

/// The screened head forward, or null to take the plain path. `x` is `[1, 1, hidden]` (decode, one slot).
pub fn forward(g: *Graph, l: *const Linear, lane: row_exact.Lane, x: Array, bound: u32) !?Array {
    if (bound == 0 or bound > BOUND_MAX) return decline("bound out of range");
    const scr = screenFor(l, g.s) orelse return null;
    const vocab = scr.vocab;
    const hidden = scr.hidden;
    const shx = mlx.getShape(x);
    if (shx.len != 3 or shx[0] != 1 or shx[1] != 1 or shx[2] != hidden) return decline("x shape");

    // x norms on host: exact f64 from one small pull, with the non-finite check free.
    const xf = try g.astype(x, .float32);
    try mlx.check(mlx.mlx_array_eval(xf));
    const xd = mlx.mlx_array_data_float32(xf) orelse return error.NoData;
    for (xd[0..hidden]) |v| if (!std.math.isFinite(v)) return decline("x not finite");
    const xn = l2Up(xd[0..hidden]);

    // Stage 1: proxy scores over every row, plus the certified margin.
    const pdot = try g.adopt(try qmmProxy(scr, x, g.s));
    const margin = try g.mulScalar(scr.radius, upF32(xn));
    const ub = try g.reshape(try g.add(pdot, margin), &.{ 1, 1, @intCast(vocab) });
    const M: usize = @min(@max(2 * @as(usize, bound), SEED_MIN), vocab);

    // Seeds: the M largest-ub rows' exact dots; their bound-th largest is a certified lower bound on τ.
    var part = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(part);
    try mlx.check(mlx.mlx_argpartition_axis(&part, ub, @intCast(@as(i64, @intCast(vocab)) - @as(i64, @intCast(M))), 2, g.s));
    const seeds = try g.slice(part, &.{ 0, 0, @intCast(vocab - M) }, &.{ 1, 1, @intCast(vocab) });
    // Widened before the host read: `data_float32` on a bf16 array reinterprets (and overruns) the buffer.
    const seed_dots = try g.astype(try exactDots(g, l, lane, x, seeds), .float32);
    try mlx.check(mlx.mlx_array_eval(seed_dots));
    const sd = mlx.mlx_array_data_float32(seed_dots) orelse return error.NoData;
    for (sd[0..M]) |v| if (!std.math.isFinite(v)) return decline("seed dots not finite");
    const tau = kthLargest(sd[0..M], @min(@as(usize, bound), M));
    // ub is computed in f32 on device; widen the prune edge by the bound's rounding slack so no
    // certified-keeper row falls below it.
    const delta: f32 = upF32(mulUp(scr.ub_slack, xn));
    const thr = mlx.mlx_array_new_float(tau - delta);
    defer _ = mlx.mlx_array_free(thr);

    var keep = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(keep);
    try mlx.check(mlx.mlx_greater_equal(&keep, ub, thr, g.s));
    var cnt = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cnt);
    try mlx.check(mlx.mlx_sum_axis(&cnt, try astypeRaw(keep, .int32, g.s), -1, false, g.s));
    var fin = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(fin);
    try mlx.check(mlx.mlx_isfinite(&fin, ub, g.s));
    var fsum = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(fsum);
    try mlx.check(mlx.mlx_sum_axis(&fsum, try astypeRaw(fin, .int32, g.s), -1, false, g.s));
    const ev = mlx.mlx_vector_array_new_value(cnt);
    defer _ = mlx.mlx_vector_array_free(ev);
    _ = mlx.mlx_vector_array_append_value(ev, fsum);
    try mlx.check(mlx.mlx_eval(ev));
    var n_surv: i32 = 0;
    try mlx.check(mlx.mlx_array_item_int32(&n_surv, cnt));
    var n_fin: i32 = 0;
    try mlx.check(mlx.mlx_array_item_int32(&n_fin, fsum));
    if (n_fin != @as(i32, @intCast(vocab))) return decline("ub not finite");
    if (n_surv <= 0) return decline("no survivors");
    if (n_surv > @as(i32, @intCast(vocab * 3 / 4))) return decline("bound too loose");
    const P: usize = @max(@as(usize, @intCast(n_surv)), EXACT_ROWS_MIN);

    // Survivors: the P largest-ub rows (P >= survivors covers the mask), exact dots, scattered into -inf.
    var part2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(part2);
    try mlx.check(mlx.mlx_argpartition_axis(&part2, ub, @intCast(@as(i64, @intCast(vocab)) - @as(i64, @intCast(P))), 2, g.s));
    const ids = try g.slice(part2, &.{ 0, 0, @intCast(vocab - P) }, &.{ 1, 1, @intCast(vocab) });
    const dots = try exactDots(g, l, lane, x, ids);

    const ninf = try g.adopt(mlx.mlx_array_new_float(-std.math.inf(f32)));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_full(&out, &.{ 1, 1, @intCast(vocab) }, 3, ninf, mlx.mlx_array_dtype(dots), g.s));
    var scat = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(scat);
    try mlx.check(mlx.mlx_put_along_axis(&scat, out, ids, dots, -1, g.s));
    _ = mlx.mlx_array_free(out);
    out = .{};
    _ = forwards_screened.fetchAdd(1, .monotonic);
    _ = rows_surviving.fetchAdd(@intCast(n_surv), .monotonic);
    if (forwards_screened.load(.monotonic) <= 3) {
        log.info("[head-screen] engaged: V={d} bound={d} survivors={d} ({d:.1}%) tau={d:.4}\n", .{ vocab, bound, n_surv, 100.0 * @as(f64, @floatFromInt(n_surv)) / @as(f64, @floatFromInt(vocab)), tau });
    }
    return try g.adopt(scat);
}

test "bound math: directed-up helpers never round down" {
    const testing = std.testing;
    try testing.expect(nextUp(1.0) > 1.0);
    try testing.expect(nextUp(-1.0) > -1.0);
    try testing.expect(nextUp(std.math.inf(f64)) == std.math.inf(f64));
    try testing.expect(addUp(1.0, 1.0) >= 2.0);
    try testing.expect(mulUp(1.5, 3.0) >= 4.5);
    // addUp is strictly above the exact sum unless the sum is already maximal.
    try testing.expect(addUp(1.0, 1e-300) > 1.0);
    // Higham's gamma for an f32 sum of n terms: positive, below 1 for sane n, ≈ n·u for n·u ≪ 1.
    const g64 = gamma32(64);
    try testing.expect(g64 > 0 and g64 < 1e-4);
    try testing.expectApproxEqAbs(g64, 64 * U32F, 1e-7);
    // upF32 rounds the f64 value up to an f32 ≥ it.
    const hi = upF32(1.0000001);
    try testing.expect(@as(f64, hi) >= 1.0000001);
    try testing.expect(upF32(0) > 0); // the smallest denormal, not 0
    // l2Up ≥ the exact norm and finite for finite data.
    const v = [_]f32{ 3, 4 };
    const n = l2Up(&v);
    try testing.expect(n >= 5.0 and n < 5.0 * 1.000001);
    // kthLargest returns the k-th largest.
    const s = [_]f32{ 5, 1, 9, 3, 7 };
    try testing.expectEqual(@as(f32, 9), kthLargest(&s, 1));
    try testing.expectEqual(@as(f32, 3), kthLargest(&s, 4));
}

test "head screen: engaged decode emits the full head's top-bound values and -inf below" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const testing = std.testing;
    const s = mlx.gpuStream();
    const V: usize = 8192;
    const H: usize = 512;
    const bound: u32 = 64;
    var prng = std.Random.DefaultPrng.init(31);
    const wbuf = try testing.allocator.alloc(f32, V * H);
    defer testing.allocator.free(wbuf);
    for (wbuf) |*v| v.* = prng.random().floatNorm(f32) * 0.05;
    const xbuf = try testing.allocator.alloc(f32, H);
    defer testing.allocator.free(xbuf);
    for (xbuf) |*v| v.* = prng.random().floatNorm(f32);

    var g = Graph.init(testing.allocator, s);
    defer g.deinit();
    // 4-bit affine head, checkpoint layout [V, H]-packed.
    const dense = try g.astype(try g.adopt(mlx.mlx_array_new_data(wbuf.ptr, &[_]c_int{ @intCast(V), @intCast(H) }, 2, .float32)), .bfloat16);
    var q = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(q);
    try mlx.check(mlx.mlx_quantize(&q, dense, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(4), "affine", .{ .ctx = null }, s));
    var parts: [3]Array = undefined;
    for (&parts, 0..) |*p, i| {
        var t = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(&t, q, i));
        p.* = try g.adopt(t);
    }
    const l: Linear = .{ .w = parts[0], .s = parts[1], .b = parts[2], .bits = 4, .group_size = 64 };
    const x = try g.astype(try g.adopt(mlx.mlx_array_new_data(xbuf.ptr, &[_]c_int{ 1, 1, @intCast(H) }, 3, .float32)), .bfloat16);

    // The screen must ENGAGE for the parity assertion to cover it: build directly and force the arm
    // (calibration's timing verdict is its own concern; the certificate holds either way).
    {
        mu.lock();
        defer mu.unlock();
        const b = try build(std.heap.c_allocator, &l, s);
        b.armed = true;
        const key: Key = .{ .w = @intFromPtr(l.w.ctx), .s = @intFromPtr(l.s.ctx), .b = @intFromPtr(l.b.ctx) };
        try screens.put(std.heap.c_allocator, key, b);
    }
    defer {
        mu.lock();
        defer mu.unlock();
        const key: Key = .{ .w = @intFromPtr(l.w.ctx), .s = @intFromPtr(l.s.ctx), .b = @intFromPtr(l.b.ctx) };
        if (screens.fetchRemove(key)) |kv| {
            kv.value.deinit();
            std.heap.c_allocator.destroy(kv.value);
        }
    }

    const before = forwards_screened.load(.monotonic);
    const y = (try forward(&g, &l, .off, x, bound)) orelse {
        std.debug.print("[head-screen] engaged decline: {s}\n", .{last_decline});
        return error.ScreenDeclined;
    };
    try testing.expect(forwards_screened.load(.monotonic) == before + 1);
    // The full head on the same lane, widened to f32 for the host read (bf16→f32 is injective, so
    // equality still certifies the emitted bits).
    const want = try g.astype(try row_exact.linear(.off, &g, &l, x), .float32);
    const yf = try g.astype(y, .float32);
    const both = mlx.mlx_vector_array_new_value(want);
    defer _ = mlx.mlx_vector_array_free(both);
    _ = mlx.mlx_vector_array_append_value(both, yf);
    try mlx.check(mlx.mlx_eval(both));
    const yd = mlx.mlx_array_data_float32(yf).?[0..V];
    const wd = mlx.mlx_array_data_float32(want).?[0..V];

    // Every survivor's value is bit-identical to the full head's; every pruned row is -inf;
    // and all of the full head's top-`bound` rows survive.
    const top = try testing.allocator.alloc(usize, V);
    defer testing.allocator.free(top);
    for (top, 0..) |*t, i| t.* = i;
    const wds: []const f32 = wd;
    std.mem.sort(usize, top, wds, struct {
        fn lt(w: []const f32, a: usize, b: usize) bool {
            return w[a] > w[b];
        }
    }.lt);
    var n_surv: usize = 0;
    for (yd, 0..) |v, i| {
        if (v == -std.math.inf(f32)) continue;
        n_surv += 1;
        try testing.expectEqual(wd[i], v);
    }
    try testing.expect(n_surv >= bound and n_surv < V);
    for (top[0..bound]) |i| try testing.expect(yd[i] != -std.math.inf(f32));
    try testing.expectEqual(wd[top[0]], yd[top[0]]); // the argmax row keeps its value
}

test "head screen: dense head arm" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const testing = std.testing;
    const s = mlx.gpuStream();
    const V: usize = 4096;
    const H: usize = 256;
    const bound: u32 = 64;
    var prng = std.Random.DefaultPrng.init(77);
    const wbuf = try testing.allocator.alloc(f32, V * H);
    defer testing.allocator.free(wbuf);
    for (wbuf) |*v| v.* = prng.random().floatNorm(f32) * 0.05;
    const xbuf = try testing.allocator.alloc(f32, H);
    defer testing.allocator.free(xbuf);
    for (xbuf) |*v| v.* = prng.random().floatNorm(f32);
    var g = Graph.init(testing.allocator, s);
    defer g.deinit();
    const l: Linear = .{ .w = try g.astype(try g.adopt(mlx.mlx_array_new_data(wbuf.ptr, &[_]c_int{ @intCast(V), @intCast(H) }, 2, .float32)), .bfloat16) };
    const x = try g.astype(try g.adopt(mlx.mlx_array_new_data(xbuf.ptr, &[_]c_int{ 1, 1, @intCast(H) }, 3, .float32)), .bfloat16);
    {
        mu.lock();
        defer mu.unlock();
        const b = try build(std.heap.c_allocator, &l, s);
        b.armed = true;
        const key: Key = .{ .w = @intFromPtr(l.w.ctx), .s = @intFromPtr(l.s.ctx), .b = @intFromPtr(l.b.ctx) };
        try screens.put(std.heap.c_allocator, key, b);
    }
    defer {
        mu.lock();
        defer mu.unlock();
        const key: Key = .{ .w = @intFromPtr(l.w.ctx), .s = @intFromPtr(l.s.ctx), .b = @intFromPtr(l.b.ctx) };
        if (screens.fetchRemove(key)) |kv| {
            kv.value.deinit();
            std.heap.c_allocator.destroy(kv.value);
        }
    }
    const y = (try forward(&g, &l, .off, x, bound)) orelse {
        std.debug.print("[head-screen] dense decline: {s}\n", .{last_decline});
        return error.ScreenDeclined;
    };
    const want = try g.astype(try @import("head.zig").project(&g, &l, x), .float32);
    const yf = try g.astype(y, .float32);
    const both = mlx.mlx_vector_array_new_value(want);
    defer _ = mlx.mlx_vector_array_free(both);
    _ = mlx.mlx_vector_array_append_value(both, yf);
    try mlx.check(mlx.mlx_eval(both));
    const yd = mlx.mlx_array_data_float32(yf).?[0..V];
    const wd = mlx.mlx_array_data_float32(want).?[0..V];
    var n_surv: usize = 0;
    for (yd, 0..) |v, i| {
        if (v == -std.math.inf(f32)) continue;
        n_surv += 1;
        try testing.expectEqual(wd[i], v);
    }
    try testing.expect(n_surv >= bound and n_surv < V);
}

test "head screen: a real qwen3 pack's head certifies decode parity (QWEN3_TEST_MODEL)" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const testing = std.testing;
    const a = testing.allocator;
    const io = testing.io;
    const dir_z = env.get(.QWEN3_TEST_MODEL) orelse return error.SkipZigTest;
    const s = mlx.gpuStream();

    // hidden_size and the quantization declaration come from config.json, parsed here rather than
    // through sdk/config (the kit boundary lint bars engine-reaching config imports from sdk/bases).
    const cfg_path = try std.fmt.allocPrint(a, "{s}/config.json", .{std.mem.span(dir_z)});
    defer a.free(cfg_path);
    const cfg_file = try std.Io.Dir.openFileAbsolute(io, cfg_path, .{});
    defer cfg_file.close(io);
    var read_buf: [8192]u8 = undefined;
    var reader_state = cfg_file.reader(io, &read_buf);
    const cfg_raw = try reader_state.interface.allocRemaining(a, .limited(8 * 1024 * 1024));
    defer a.free(cfg_raw);
    const cfg_parsed = try std.json.parseFromSlice(std.json.Value, a, cfg_raw, .{});
    defer cfg_parsed.deinit();
    const cfg_obj = cfg_parsed.value.object;
    const hidden_json = cfg_obj.get("hidden_size") orelse return error.SkipZigTest;
    const hidden: u32 = @intCast(hidden_json.integer);
    var declared_quant = false;
    if (cfg_obj.get("quantization")) |q| {
        if (q.object.get("bits")) |v| declared_quant = v.integer != 0;
    }

    var ws = try @import("../../weights/load.zig").loadWeights(io, a, std.mem.span(dir_z));
    defer ws.deinit();

    // The head as the loader names it: lm_head.*, else the tied embedding.
    const tied = ws.get("lm_head.weight") == null;
    const base: []const u8 = if (tied) "model.embed_tokens" else "lm_head";
    var nb: [96]u8 = undefined;
    var l: Linear = .{ .w = ws.get(try std.fmt.bufPrint(&nb, "{s}.weight", .{base})) orelse return error.SkipZigTest };
    l.s = ws.get(try std.fmt.bufPrint(&nb, "{s}.scales", .{base})) orelse .{};
    l.b = ws.get(try std.fmt.bufPrint(&nb, "{s}.biases", .{base})) orelse .{};
    if (l.s.ctx != null) {
        // Geometry is the truth (a pack can override quantization per tensor): solve (bits, gs) from
        // the packed shapes against the declared hidden width.
        const qp = @import("../../quant/params.zig").affineParamsFromGeometry(l.w, l.s, hidden) orelse return error.SkipZigTest;
        l.bits = qp.bits;
        l.group_size = qp.group_size;
        l.mode = qp.mode;
    } else if (declared_quant) return error.SkipZigTest; // declared quant but no scales alongside the head
    if (!serves(&l)) return error.SkipZigTest; // a geometry or mode this screen doesn't take
    const V = vocabOf(&l);
    const bound: u32 = 64;

    var g = Graph.init(a, s);
    defer g.deinit();
    // x: a real head row's direction scaled to hidden-state magnitude plus a small perturbation — a decode
    // hidden correlates with a few vocab rows, which is what makes the bound tight on real weights.
    const row: c_int = @intCast(V / 2);
    const wr = try g.slice(l.w, &.{ row, 0 }, &.{ row + 1, @intCast(mlx.getShape(l.w)[1]) });
    var xd: Array = undefined;
    if (l.s.ctx != null) {
        const s_cols: c_int = @intCast(mlx.getShape(l.s)[1]);
        const sr = try g.slice(l.s, &.{ row, 0 }, &.{ row + 1, s_cols });
        const br = try g.slice(l.b, &.{ row, 0 }, &.{ row + 1, s_cols });
        var dq = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_dequantize(&dq, wr, sr, br, mlx.mlx_optional_int.some(@intCast(l.group_size)), mlx.mlx_optional_int.some(@intCast(l.bits)), l.mode.cstr(), .{ .ctx = null }, .{ .value = .bfloat16, .has_value = true }, s));
        xd = try g.adopt(dq);
    } else xd = wr;
    var prng = std.Random.DefaultPrng.init(9);
    const nbuf = try a.alloc(f32, hidden);
    defer a.free(nbuf);
    for (nbuf) |*v| v.* = prng.random().floatNorm(f32) * 0.1;
    const noise = try g.astype(try g.adopt(mlx.mlx_array_new_data(nbuf.ptr, &[_]c_int{ 1, 1, @intCast(hidden) }, 3, .float32)), .bfloat16);
    const scaled = try g.mulScalar(try g.reshape(xd, &.{ 1, 1, @intCast(hidden) }), 4.0);
    const x = try g.add(scaled, noise);

    // Force the arm as the synthetic tests do: the certificate is what this asserts, on the pack's own weights.
    {
        mu.lock();
        defer mu.unlock();
        const b = try build(std.heap.c_allocator, &l, s);
        b.armed = true;
        const key: Key = .{ .w = @intFromPtr(l.w.ctx), .s = @intFromPtr(l.s.ctx), .b = @intFromPtr(l.b.ctx) };
        try screens.put(std.heap.c_allocator, key, b);
    }
    defer {
        mu.lock();
        defer mu.unlock();
        const key: Key = .{ .w = @intFromPtr(l.w.ctx), .s = @intFromPtr(l.s.ctx), .b = @intFromPtr(l.b.ctx) };
        if (screens.fetchRemove(key)) |kv| {
            kv.value.deinit();
            std.heap.c_allocator.destroy(kv.value);
        }
    }

    const before = forwards_screened.load(.monotonic);
    const y = (try forward(&g, &l, .off, x, bound)) orelse {
        std.debug.print("[head-screen] real-pack decline: {s}\n", .{last_decline});
        return error.ScreenDeclined;
    };
    try testing.expect(forwards_screened.load(.monotonic) == before + 1);
    const want = try g.astype(if (l.s.ctx != null) try row_exact.linear(.off, &g, &l, x) else try @import("head.zig").project(&g, &l, x), .float32);
    const yf = try g.astype(y, .float32);
    const both = mlx.mlx_vector_array_new_value(want);
    defer _ = mlx.mlx_vector_array_free(both);
    _ = mlx.mlx_vector_array_append_value(both, yf);
    try mlx.check(mlx.mlx_eval(both));
    const yd = mlx.mlx_array_data_float32(yf).?[0..V];
    const wd = mlx.mlx_array_data_float32(want).?[0..V];
    const top = try a.alloc(usize, V);
    defer a.free(top);
    for (top, 0..) |*t, i| t.* = i;
    const wds: []const f32 = wd;
    std.mem.sort(usize, top, wds, struct {
        fn lt(w: []const f32, pa: usize, pb: usize) bool {
            return w[pa] > w[pb];
        }
    }.lt);
    var n_surv: usize = 0;
    for (yd, 0..) |v, i| {
        if (v == -std.math.inf(f32)) continue;
        n_surv += 1;
        try testing.expectEqual(wd[i], v);
    }
    log.info("[head-screen] real pack: V={d} survivors={d} ({d:.2}%)\n", .{ V, n_surv, 100.0 * @as(f64, @floatFromInt(n_surv)) / @as(f64, @floatFromInt(V)) });
    try testing.expect(n_surv >= bound and n_surv < V);
    for (top[0..bound]) |i| try testing.expect(yd[i] != -std.math.inf(f32));
    try testing.expectEqual(wd[top[0]], yd[top[0]]);
}

test "head screen: gates decline" {
    const testing = std.testing;
    const l0: Linear = .{};
    try testing.expect(!serves(&l0)); // no weight
    var prng = std.Random.DefaultPrng.init(3);
    var wbuf: [4096 * 64]f32 = undefined;
    for (&wbuf) |*v| v.* = prng.random().floatNorm(f32);
    const w = mlx.mlx_array_new_data(&wbuf, &[_]c_int{ 4096, 64 }, 2, .float32);
    defer _ = mlx.mlx_array_free(w);
    const slim: Linear = .{ .w = w, .bias = w }; // a bias row the screen can't certify
    try testing.expect(!serves(&slim));
}
