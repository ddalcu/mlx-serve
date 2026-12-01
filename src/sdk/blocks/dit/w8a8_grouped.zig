//! W8A8's grouped variant, for routed experts (inexact): a prompt chunk's expert GEMM over its sorted (token, expert)
//! pairs on the M5's int8 matrix units, about twice their bf16 rate. Unlike `w8a8.zig` it neither rotates nor scales
//! a whole row: each bank's int8 copy keeps one f32 scale per output row and K-group, and the activation one per row
//! and K-group, so each group's int32 sum is exact and adds into f32 times its two scales:
//!   y[r, n] = sum over g of xs[a(r), g] * ws[e, n, g] * sum over k in g of xq[a(r), k] * wq[e, n, k].
//! A per-16 scale (NVFP4's own) would need a fold every 16 inputs, which the ALU cannot keep up with at the int8 rate.
//! The copy is made once at load (`convert`) beside the packed bank. `GEMM_BODY` takes an epilogue: `EPI_STORE` (rows
//! in `T`, `gemm`) or a caller's over the lane's f32 sums.

const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const ops = @import("../../../mlx/ops.zig");
const kernelSource = @import("../../../mlx/kernels.zig").source;
const MoeBank = @import("../../bases/blocks/moe.zig").Bank;
const QuantMode = @import("../../quant/params.zig").QuantMode;
const gnax = @import("../moe/gather_qmm_nax.zig");
const w8a8 = @import("w8a8.zig");

const Graph = ops.Graph;
const Array = ops.Array;
const Dtype = ops.Dtype;

/// An expert bank as int8: `q` `[E, N, K]` and `s` `[E, N, K / group]` f32, a group's amax over 127.
pub const Bank = struct { q: Array = .{}, s: Array = .{} };

/// A threadgroup's tile: rows of one expert (the tile scan's BM) by output columns; K steps of `step_k`.
pub const tile_m: c_int = 64;
pub const tile_n: c_int = 128;
pub const step_k: c_int = 64;
/// Experts a load converts at a time: the transient is their f32 values.
const slice_experts: c_int = 16;

pub const GEMM_BODY = kernelSource("kernels/qmm/w8a8_gqmm.metal");
pub const EPI_STORE = kernelSource("kernels/qmm/w8a8_gqmm_store.metal");
/// `GEMM_BODY`'s sums, the same bits, on one cooperative matrix op a tile (`w8a8_gqmm_coop.metal`; NAX only, as the
/// body). Its epilogues read the f32 sums by element (`EPI_COOP_STORE`, or a caller's).
pub const GEMM_COOP = kernelSource("kernels/qmm/w8a8_gqmm_coop.metal");
pub const EPI_COOP_STORE = kernelSource("kernels/qmm/w8a8_gqmm_coop_store.metal");
/// The tensor ops' header with the held-element rule (TurboNAX's src/mpp.metal byte for byte: tnx_held_mask,
/// TNX_FOR_HELD_IN): every read of a cooperative destination's elements goes through it.
pub const HEADER = kernelSource("kernels/common/tnx_mpp.metal");
pub const INPUTS = [_][*:0]const u8{ "XQ", "XS", "W", "WS", "TILES", "TCOUNT", "RMAP", "AUX" };
/// A launch's threadgroup, and its grid over `n` output columns and the scan's `max_tiles`.
pub const threads = [3]c_int{ 32, 8, 1 };

pub fn grid(n: c_int, max_tiles: c_int) [3]c_int {
    return .{ 32 * @divExact(n, tile_n), 8 * max_tiles, 1 };
}

/// Whether the tiles take a bank of `n` rows over `k` inputs with scales in groups of `group`.
pub fn takes(k: u32, n: u32, group: u32) bool {
    return group > 0 and group % @as(u32, @intCast(step_k)) == 0 and k % group == 0 and n % @as(u32, @intCast(tile_n)) == 0;
}

/// The copy's resident bytes: a byte a weight and an f32 scale a row and group.
pub fn bankBytes(experts: u64, n: u64, k: u64, group: u64) u64 {
    return experts * n * (k + 4 * (k / group));
}

/// Why `bank` gets no int8 copy, or null: MLX's dequantize reads a quantized bank (u32 words; NVFP4, MXFP4, MXFP8,
/// affine), and a dense float bank converts as it is. A GGUF bank's raw blocks are refused by name.
pub fn refusal(bank: *const MoeBank) ?[]const u8 {
    return refusalOf(bank.qp.mode, bank.s.ctx != null, ops.dtype(bank.w));
}

fn refusalOf(mode: QuantMode, scaled: bool, wt: Dtype) ?[]const u8 {
    if (mode == .gguf) return "a GGUF expert bank";
    if (!scaled) return if (wt == .bfloat16 or wt == .float16 or wt == .float32) null else "a dense bank of a non-float dtype";
    return if (wt == .uint32) null else "a quantized bank not in u32 words";
}

/// `bank` (`[E, N, .]` over `k` inputs) as int8 in groups of `group` along K: q = round(w * 127 / amax) and s = amax /
/// 127 (0 for a zero group), w the dequantized value, exact in f32 (NVFP4's and MXFP8's products have at most 6
/// significant bits) and without a per-expert global scale, which the caller's epilogue applies. Built
/// `slice_experts` at a time, each evaluated. The caller owns both arrays.
pub fn convert(st: mlx.mlx_stream, bank: *const MoeBank, k: c_int, group: c_int) !Bank {
    const e = ops.shape(bank.w)[0];
    const n = ops.shape(bank.w)[1];
    const kg = @divExact(k, group);
    var g = Graph.init(std.heap.c_allocator, st);
    defer g.deinit();
    var qs: [64]Array = undefined;
    var ss: [64]Array = undefined;
    var parts: usize = 0;
    var e0: c_int = 0;
    while (e0 < e) : (e0 += slice_experts) {
        if (parts == qs.len) return error.W8a8GroupedTooManyExperts;
        const e1 = @min(e, e0 + slice_experts);
        var sg = Graph.init(std.heap.c_allocator, st);
        defer sg.deinit();
        const w = try sg.sliceAxis(bank.w, 0, e0, e1);
        const v = if (bank.s.ctx == null) try sg.astype(w, .float32) else try sg.call(mlx.mlx_dequantize, .{
            w,
            try sg.sliceAxis(bank.s, 0, e0, e1),
            if (bank.b.ctx != null) try sg.sliceAxis(bank.b, 0, e0, e1) else Array{},
            mlx.mlx_optional_int.some(@intCast(bank.qp.group_size)),
            mlx.mlx_optional_int.some(@intCast(bank.qp.bits)),
            bank.qp.mode.cstr(),
            Array{},
            mlx.mlx_optional_dtype{ .value = .float32, .has_value = true },
        });
        const r = try sg.reshape(v, &.{ e1 - e0, n, kg, group });
        const amax = try sg.max(try sg.abs(r), 3, true);
        const zero = try sg.scalar(0, .float32);
        const inv = try sg.where(try sg.greater(amax, zero), try sg.div(try sg.scalar(127, .float32), amax), zero);
        const rounded = try sg.call(mlx.mlx_round, .{ try sg.mul(r, inv), 0 });
        const q = try sg.astype(try sg.call(mlx.mlx_clip, .{ rounded, try sg.scalar(-127, .float32), try sg.scalar(127, .float32) }), .int8);
        const qk = try sg.reshape(q, &.{ e1 - e0, n, k });
        const sk = try sg.reshape(try sg.div(amax, try sg.scalar(127, .float32)), &.{ e1 - e0, n, kg });
        try ops.evalMany(&.{ qk, sk });
        qs[parts] = try g.keep(qk);
        ss[parts] = try g.keep(sk);
        parts += 1;
    }
    const q_all = if (parts == 1) qs[0] else try g.concat(qs[0..parts], 0);
    const s_all = if (parts == 1) ss[0] else try g.concat(ss[0..parts], 0);
    try ops.evalMany(&.{ q_all, s_all });
    return .{ .q = g.escape(q_all), .s = g.escape(s_all) };
}

/// The kernel a call runs: the grouped GEMM, the cooperative one, or (tests only) the cooperative one with a planted
/// element MPP does not hold, skipped (`plant_unheld`) or read as an output (`plant_read`, the reader the rule forbids).
const Form = enum { grouped, coop, plant_unheld, plant_read };
var form_kernels: [4]?mlx.mlx_fast_metal_kernel = @splat(null);

/// `GEMM_BODY` with `EPI_STORE`: `xq` `[rows, K]` int8 (`xs` `[rows, K / group]` f32) against bank `w` over `tiles`
/// (`gather_qmm_nax.scanTiles` of the `pairs` sorted experts at `tile_m` rows), `[pairs, 1, N]` in `dt` in the pairs'
/// order. Pair r reads row `rmap[r]` (u32) of `xq`, or row r with no `rmap`. The caller owns the result.
pub fn gemm(xq: mlx.mlx_array, xs: mlx.mlx_array, w: Bank, tiles: gnax.Tiles, rmap: ?mlx.mlx_array, pairs: c_int, group: c_int, dt: mlx.mlx_dtype, s: mlx.mlx_stream) !mlx.mlx_array {
    return gemmOn(.grouped, xq, xs, w, tiles, rmap, pairs, group, dt, s);
}

/// `gemm` on `GEMM_COOP` with `EPI_COOP_STORE`: its bits. A gathered call (`rmap`) takes groups of 128 only.
pub fn gemmCoop(xq: mlx.mlx_array, xs: mlx.mlx_array, w: Bank, tiles: gnax.Tiles, rmap: ?mlx.mlx_array, pairs: c_int, group: c_int, dt: mlx.mlx_dtype, s: mlx.mlx_stream) !mlx.mlx_array {
    if (rmap != null and group != 128) return error.W8a8GroupedShape;
    return gemmOn(.coop, xq, xs, w, tiles, rmap, pairs, group, dt, s);
}

fn gemmOn(form: Form, xq: mlx.mlx_array, xs: mlx.mlx_array, w: Bank, tiles: gnax.Tiles, rmap: ?mlx.mlx_array, pairs: c_int, group: c_int, dt: mlx.mlx_dtype, s: mlx.mlx_stream) !mlx.mlx_array {
    const sh = mlx.getShape(w.q);
    const n = sh[1];
    const k = sh[2];
    if (!takes(@intCast(k), @intCast(n), @intCast(group))) return error.W8a8GroupedShape;
    const kp = &form_kernels[@intFromEnum(form)];
    if (kp.* == null) kp.* = switch (form) {
        .grouped => try w8a8.newKernel("msv_w8a8_gqmm_store", &INPUTS, &.{"Y"}, GEMM_BODY ++ EPI_STORE, HEADER),
        .coop => try w8a8.newKernel("msv_w8a8_gqmm_coop_store", &INPUTS, &.{"Y"}, GEMM_COOP ++ EPI_COOP_STORE, HEADER),
        .plant_unheld => try w8a8.newKernel("msv_w8a8_gqmm_coop_store_p1", &INPUTS, &.{"Y"}, "#define W8A8_COOP_PLANT 1\n" ++ GEMM_COOP ++ EPI_COOP_STORE, HEADER),
        .plant_read => try w8a8.newKernel("msv_w8a8_gqmm_coop_store_p2", &INPUTS, &.{"Y"}, "#define W8A8_COOP_PLANT 2\n" ++ GEMM_COOP ++ EPI_COOP_STORE, HEADER),
    };
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ pairs, 1, n }, 3, dt));
    const gr = grid(n, tiles.max_tiles);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, gr[0], gr[1], gr[2]));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, threads[0], threads[1], threads[2]));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
    const ints = [_]struct { [*:0]const u8, c_int }{ .{ "K", k }, .{ "N", n }, .{ "FG", group }, .{ "MAP", @intFromBool(rmap != null) } };
    for (ints) |t| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, t[0], t[1]));
    // RMAP without a map, and AUX, are unread: any small array binds them.
    const inputs = [_]mlx.mlx_array{ xq, xs, w.q, w.s, tiles.tiles, tiles.count, rmap orelse tiles.count, tiles.count };
    const iv = mlx.mlx_vector_array_new_data(&inputs, inputs.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outs, kp.*.?, iv, cfg, s));
    var y = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_vector_array_get(&y, outs, 0));
    return y;
}

/// Host references the GEMM's tests share (here and in a plugin's own epilogue tests).
pub const reference = struct {
    /// The f64 GEMM of int8 operands over groups of `group`: row `xr` (`k` codes, `k / group` scales) against expert
    /// rows `w` `[n, k]` with scales `ws` `[n, k / group]`, into `out` `[n]`; `mag` gets each output's sum of |terms|.
    pub fn row(xq: []const f32, xs: []const f32, wq: []const f32, ws: []const f32, k: usize, n: usize, group: usize, out: []f64, mag: []f64) void {
        const kg = k / group;
        for (0..n) |col| {
            var y: f64 = 0;
            var m: f64 = 0;
            for (0..kg) |j| {
                var c: i64 = 0;
                for (j * group..(j + 1) * group) |kk| c += @as(i64, @intFromFloat(xq[kk])) * @as(i64, @intFromFloat(wq[col * k + kk]));
                const t = @as(f64, xs[j]) * @as(f64, ws[col * kg + j]) * @as(f64, @floatFromInt(c));
                y += t;
                m += @abs(t);
            }
            out[col] = y;
            mag[col] = m;
        }
    }

    /// Sorted picks over `experts` with a heavy expert (0), an empty one (5) and the rest even: tiles full, partial
    /// and absent.
    pub fn routing(ids: []u32, experts: usize) void {
        const weight = struct {
            fn of(e: usize) usize {
                return if (e == 5) 0 else if (e == 0) 8 else 1;
            }
        };
        var total: usize = 0;
        for (0..experts) |e| total += weight.of(e);
        var pos: usize = 0;
        for (0..experts) |e| {
            for (0..@min(ids.len * weight.of(e) / total, ids.len - pos)) |_| {
                ids[pos] = @intCast(e);
                pos += 1;
            }
        }
        while (pos < ids.len) : (pos += 1) ids[pos] = @intCast(experts - 1);
    }

    /// Pairs a host reference checks: the first and last of each expert's run, and every 127th.
    pub fn samples(a: std.mem.Allocator, ids: []const u32) ![]usize {
        var out: std.ArrayList(usize) = .empty;
        for (ids, 0..) |e, i| {
            const first = i == 0 or ids[i - 1] != e;
            const last = i + 1 == ids.len or ids[i + 1] != e;
            if (first or last or i % 127 == 0) try out.append(a, i);
        }
        return out.toOwnedSlice(a);
    }
};

// ---- tests ----

const testing = std.testing;

fn skipUnlessNax() !void {
    mlx.installErrorHandler();
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !w8a8.nax()) return error.SkipZigTest;
}

fn hostArray(data: anytype, shape: []const c_int, dt: mlx.mlx_dtype) mlx.mlx_array {
    return mlx.mlx_array_new_data(data.ptr, shape.ptr, @intCast(shape.len), dt);
}

fn hostF32(g: *Graph, x: Array) ![]const f32 {
    const f = try g.astype(x, .float32);
    try ops.eval(f);
    return (mlx.mlx_array_data_float32(f) orelse return error.NoData)[0..mlx.mlx_array_size(f)];
}

fn codes(a: std.mem.Allocator, rng: std.Random, len: usize) ![]i8 {
    const v = try a.alloc(i8, len);
    for (v) |*x| x.* = @intCast(rng.intRangeAtMost(i32, -127, 127));
    return v;
}

fn scales(a: std.mem.Allocator, rng: std.Random, len: usize, base: f32) ![]f32 {
    const v = try a.alloc(f32, len);
    for (v) |*x| x.* = base * (0.5 + rng.float(f32));
    return v;
}

/// Pairs of `GEMM_BODY` with `EPI_STORE` past their bound (a bf16 rounding plus 2^-16 of their terms' magnitude) at
/// `k` inputs, `n` columns and scale group `group`, the rows read through a map (`mapped`) or in place; and the
/// worst error over its bound.
fn storeOff(k: c_int, n: c_int, group: c_int, mapped: bool, seed: u64) !struct { bad: usize, worst: f64, checked: usize } {
    var arena = std.heap.ArenaAllocator.init(std.heap.c_allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const st = mlx.gpuStream();
    var g = Graph.init(std.heap.c_allocator, st);
    defer g.deinit();
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    const experts: c_int = 16;
    const tokens: c_int = 1024;
    const pairs: c_int = tokens * 8;
    const ku: usize = @intCast(k);
    const nu: usize = @intCast(n);
    const gu: usize = @intCast(group);
    const rows: usize = @intCast(if (mapped) tokens else pairs);
    const ids = try a.alloc(u32, @intCast(pairs));
    reference.routing(ids, @intCast(experts));
    const map = try a.alloc(u32, @intCast(pairs));
    for (map, 0..) |*v, i| v.* = @intCast((i * 73 + 11) % @as(usize, @intCast(tokens)));
    const xq = try codes(a, rng, rows * ku);
    const xs = try scales(a, rng, rows * ku / gu, 1e-3);
    const wq = try codes(a, rng, @as(usize, @intCast(experts)) * nu * ku);
    const ws = try scales(a, rng, @as(usize, @intCast(experts)) * nu * ku / gu, 1e-2);
    const sel = try g.adopt(hostArray(ids, &.{pairs}, .uint32));
    const bank: Bank = .{
        .q = try g.adopt(hostArray(wq, &.{ experts, n, k }, .int8)),
        .s = try g.adopt(hostArray(ws, &.{ experts, n, @divExact(k, group) }, .float32)),
    };
    const tiles = try gnax.scanTiles(sel, pairs, experts, tile_m, st);
    defer tiles.deinit();
    const rmap: ?Array = if (mapped) try g.adopt(hostArray(map, &.{pairs}, .uint32)) else null;
    const y = try g.adopt(try gemm(
        try g.adopt(hostArray(xq, &.{ @intCast(rows), k }, .int8)),
        try g.adopt(hostArray(xs, &.{ @intCast(rows), @divExact(k, group) }, .float32)),
        bank,
        tiles,
        rmap,
        pairs,
        group,
        .bfloat16,
        st,
    ));
    const got = try hostF32(&g, y);
    const xqf = try a.alloc(f32, xq.len);
    for (xq, xqf) |v, *f| f.* = @floatFromInt(v);
    const wqf = try a.alloc(f32, wq.len);
    for (wq, wqf) |v, *f| f.* = @floatFromInt(v);
    const want = try a.alloc(f64, nu);
    const mag = try a.alloc(f64, nu);
    var bad: usize = 0;
    var worst: f64 = 0;
    const picked = try reference.samples(a, ids);
    for (picked) |r| {
        const e: usize = ids[r];
        const t: usize = if (mapped) map[r] else r;
        reference.row(xqf[t * ku ..][0..ku], xs[t * ku / gu ..][0 .. ku / gu], wqf[e * nu * ku ..][0 .. nu * ku], ws[e * nu * ku / gu ..][0 .. nu * ku / gu], ku, nu, gu, want, mag);
        for (0..nu) |col| {
            const err = @abs(@as(f64, got[r * nu + col]) - want[col]);
            const bound = 0x1p-8 * @abs(want[col]) + 0x1p-16 * mag[col] + 1e-30;
            worst = @max(worst, err / bound);
            if (err > bound) bad += 1;
        }
    }
    return .{ .bad = bad, .worst = worst, .checked = picked.len };
}

// Bar: the GEMM's stored rows are the f64 sums of their own int8 operands, within a bf16 rounding plus 2^-16 of their
// terms' magnitude, at Inkling 2 Mini's expert shapes (a row-mapped gate_up in 128-groups, a down in place in
// 64-groups); full, partial and empty expert tiles.
test "w8a8 grouped: the int8 expert GEMM serves the f64 sums of its int8 operands, row-mapped and in place" {
    try skipUnlessNax();
    const up = try storeOff(2304, 2304, 128, true, 0x18e7);
    const down = try storeOff(1152, 2304, 64, false, 0x18e8);
    std.debug.print("[w8a8 grouped] gate_up shape: {d} of {d} pairs' outputs past the bound (worst {d:.3}); down shape: {d} of {d} (worst {d:.3})\n", .{ up.bad, up.checked, up.worst, down.bad, down.checked, down.worst });
    try testing.expectEqual(@as(usize, 0), up.bad);
    try testing.expectEqual(@as(usize, 0), down.bad);
}

/// `gemm` against the cooperative forms on one random operand set at `k`, `n`, `group` (the rows through a map or in
/// place), the count of output bits that differ: [0] `gemmCoop`; [1] `gemmCoop` against `gemm` on a bank with one code
/// changed (the planted control); [2] the planted element MPP does not hold, skipped; [3] the same element read as an
/// output, as the sites before the held-element rule read every element (the rule's planted control).
fn coopDiffers(k: c_int, n: c_int, group: c_int, mapped: bool, seed: u64) ![4]usize {
    var arena = std.heap.ArenaAllocator.init(std.heap.c_allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const st = mlx.gpuStream();
    var g = Graph.init(std.heap.c_allocator, st);
    defer g.deinit();
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    const experts: c_int = 16;
    const tokens: c_int = 1024;
    const pairs: c_int = tokens * 8;
    const ku: usize = @intCast(k);
    const nu: usize = @intCast(n);
    const gu: usize = @intCast(group);
    const rows: c_int = if (mapped) tokens else pairs;
    const ids = try a.alloc(u32, @intCast(pairs));
    reference.routing(ids, @intCast(experts));
    const map = try a.alloc(u32, @intCast(pairs));
    for (map, 0..) |*v, i| v.* = @intCast((i * 73 + 11) % @as(usize, @intCast(tokens)));
    const ru: usize = @intCast(rows);
    const xq = try codes(a, rng, ru * ku);
    const xs = try scales(a, rng, ru * ku / gu, 1e-3);
    const wq = try codes(a, rng, @as(usize, @intCast(experts)) * nu * ku);
    const ws = try scales(a, rng, @as(usize, @intCast(experts)) * nu * ku / gu, 1e-2);
    const sel = try g.adopt(hostArray(ids, &.{pairs}, .uint32));
    const wsa = try g.adopt(hostArray(ws, &.{ experts, n, @divExact(k, group) }, .float32));
    const bank: Bank = .{ .q = try g.adopt(hostArray(wq, &.{ experts, n, k }, .int8)), .s = wsa };
    const tiles = try gnax.scanTiles(sel, pairs, experts, tile_m, st);
    defer tiles.deinit();
    const rmap: ?Array = if (mapped) try g.adopt(hostArray(map, &.{pairs}, .uint32)) else null;
    const xqa = try g.adopt(hostArray(xq, &.{ rows, k }, .int8));
    const xsa = try g.adopt(hostArray(xs, &.{ rows, @divExact(k, group) }, .float32));
    const base = try hostF32(&g, try g.adopt(try gemm(xqa, xsa, bank, tiles, rmap, pairs, group, .bfloat16, st)));
    const coop = try hostF32(&g, try g.adopt(try gemmCoop(xqa, xsa, bank, tiles, rmap, pairs, group, .bfloat16, st)));
    const unheld = try hostF32(&g, try g.adopt(try gemmOn(.plant_unheld, xqa, xsa, bank, tiles, rmap, pairs, group, .bfloat16, st)));
    const read = try hostF32(&g, try g.adopt(try gemmOn(.plant_read, xqa, xsa, bank, tiles, rmap, pairs, group, .bfloat16, st)));
    const wp = try a.dupe(i8, wq);
    wp[nu * ku + 5 * ku + 3] = if (wp[nu * ku + 5 * ku + 3] == 0) 1 else 0;
    const planted: Bank = .{ .q = try g.adopt(hostArray(wp, &.{ experts, n, k }, .int8)), .s = wsa };
    const other = try hostF32(&g, try g.adopt(try gemm(xqa, xsa, planted, tiles, rmap, pairs, group, .bfloat16, st)));
    var out: [4]usize = .{ 0, 0, 0, 0 };
    for (base, coop, other, unheld, read) |b, c, o, u, r| {
        out[0] += @intFromBool(@as(u32, @bitCast(b)) != @as(u32, @bitCast(c)));
        out[1] += @intFromBool(@as(u32, @bitCast(o)) != @as(u32, @bitCast(c)));
        out[2] += @intFromBool(@as(u32, @bitCast(b)) != @as(u32, @bitCast(u)));
        out[3] += @intFromBool(@as(u32, @bitCast(b)) != @as(u32, @bitCast(r)));
    }
    return out;
}

// Bar: on an M5, the cooperative GEMM writes `gemm`'s output bit for bit at Inkling 2 Mini's expert shapes (a
// row-mapped gate_up in 128-groups, a down in place in 64-groups; full, partial and empty expert tiles), and so does it
// with an element MPP does not hold planted in every thread; a bank with one code changed, and the planted element read
// as an output, both differ (the planted controls).
test "w8a8 grouped: the cooperative GEMM writes the grouped GEMM's bits, row-mapped and in place, skipping unheld elements" {
    try skipUnlessNax();
    const up = try coopDiffers(2304, 2304, 128, true, 0x18e9);
    const down = try coopDiffers(1152, 2304, 64, false, 0x18ea);
    std.debug.print("[w8a8 grouped] cooperative vs grouped GEMM: gate_up shape {d} values differ ({d} vs the planted bank; unheld element skipped {d}, read {d}), down shape {d} ({d}; {d}, {d})\n", .{ up[0], up[1], up[2], up[3], down[0], down[1], down[2], down[3] });
    try testing.expectEqual(@as(usize, 0), up[0]);
    try testing.expectEqual(@as(usize, 0), down[0]);
    try testing.expectEqual(@as(usize, 0), up[2]);
    try testing.expectEqual(@as(usize, 0), down[2]);
    try testing.expect(up[1] > 0 and down[1] > 0);
    try testing.expect(up[3] > 0 and down[3] > 0);
}

// Bar: a bank's copy holds `bankBytes`, and each code times its group's scale is the dequantized value within half a
// step.
test "w8a8 grouped: a bank's int8 copy holds its billed bytes and MLX's dequantized values within half a step" {
    try skipUnlessNax();
    const st = mlx.gpuStream();
    var g = Graph.init(std.heap.c_allocator, st);
    defer g.deinit();
    const shape = [_]c_int{ 20, 256, 512 };
    const key = try g.call(mlx.mlx_random_key, .{0x5a});
    const wf = try g.call(mlx.mlx_random_normal, .{ &shape, 3, .bfloat16, 0, 0.02, key });
    var qv = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(qv);
    try mlx.check(mlx.mlx_quantize(&qv, wf, mlx.mlx_optional_int.some(16), mlx.mlx_optional_int.some(4), "nvfp4", .{}, st));
    var w = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_vector_array_get(&w, qv, 0));
    var sc = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_vector_array_get(&sc, qv, 1));
    const bank: MoeBank = .{ .w = try g.adopt(w), .s = try g.adopt(sc), .qp = .{ .bits = 4, .group_size = 16, .mode = .nvfp4 } };
    const copy = try convert(st, &bank, 512, 128);
    const q = try g.adopt(copy.q);
    const s = try g.adopt(copy.s);
    try testing.expectEqual(bankBytes(20, 256, 512, 128), mlx.mlx_array_size(q) + 4 * mlx.mlx_array_size(s));
    const deq = try hostF32(&g, try g.call(mlx.mlx_dequantize, .{ bank.w, bank.s, Array{}, mlx.mlx_optional_int.some(16), mlx.mlx_optional_int.some(4), "nvfp4", Array{}, mlx.mlx_optional_dtype{ .value = .float32, .has_value = true } }));
    const qh = try hostF32(&g, q);
    const sh = try hostF32(&g, s);
    var bad: usize = 0;
    for (deq, qh, 0..) |v, c, i| {
        // Half a step, plus the f32 rounding of the scale and its reciprocal at |c| <= 127: NVFP4 values sit on ties.
        const step = sh[i / 128];
        if (@abs(@as(f64, c) * step - v) > step * (0.5 + 128.0 * 0x1p-22) + 1e-30) bad += 1;
    }
    try testing.expectEqual(@as(usize, 0), bad);
}

test "w8a8 grouped: the tiles take Inkling 2 Mini's expert shapes and refuse a GGUF bank" {
    try testing.expect(takes(2304, 2304, 128) and takes(1152, 2304, 64));
    try testing.expect(!takes(1000, 2304, 64));
    try testing.expect(!takes(1152, 2000, 64));
    try testing.expect(!takes(2304, 2304, 16));
    try testing.expect(refusalOf(.gguf, true, .uint8) != null);
    try testing.expect(refusalOf(.nvfp4, true, .uint32) == null);
    try testing.expect(refusalOf(.affine, false, .bfloat16) == null);
    // Inkling 2 Mini's layer: 128 experts, gate_up [2304, 2304] in 128-groups and down [2304, 1152] in 64-groups.
    try testing.expectEqual(@as(u64, 1_061_683_200), bankBytes(128, 2304, 2304, 128) + bankBytes(128, 2304, 1152, 64));
}
