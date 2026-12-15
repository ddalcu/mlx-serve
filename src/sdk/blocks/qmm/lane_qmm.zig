//! Row-exact 4-, 5-, 6- and 8-bit matmul on the M5 tensor units for
//! 1..MAX_ROWS rows, ported from TensorFold's `lane_qmm.py` and `lane_widen.py`
//! (MIT, see NOTICE). Every 64- (or 32-) input group runs one fixed 16-row
//! `matmul2d` (32 rows past 16, in 32-row blocks across threadgroups) over the
//! packed codes (8-bit as bytes, 5- and 6-bit widened to bytes per group), then
//! `C = s * P + b * XS` in group order in fp32, the K slices summed in slice
//! order; the slice count follows the weight's shape only. A row's bits never
//! depend on how many rows ride with it, so a drafted window verifies with the
//! one-row step's bits. 4-bit weights whose N is a multiple of 64 take the
//! 64-column tile two simdgroups run together (`COOP`), the rest 32 columns (`NARROW`),
//! both over MLX's packed layout or, once `tileInPlace` re-ordered a weight in
//! its own buffer, the tiled one (each column tile's group one contiguous block,
//! scales and biases group-major); all four give the same bits. A tiled weight
//! is read by nothing else: past MAX_ROWS rows (a prompt) it takes `PREFILL`,
//! MLX's NAX qmm with the tiled addressing.
const std = @import("std");
const kernelSource = @import("../../../mlx/kernels.zig").source;
const mlx = @import("../../../mlx/ffi.zig");
const steel = @import("mlx_steel_sources");
const log = @import("../../util/log.zig");

pub const MAX_ROWS = 128;

pub const HEADER = kernelSource("kernels/common/mpp_tensor_ops.metal");

// XS (a row's sum over a group) is summed in the kernel in a fixed order per
// row: lane 2r + h adds half h of row r, and the two halves join low + high.
const ROW_SUMS = kernelSource("kernels/qmm/lane_qmm_row_sums.metal");
const ROW_SUM_G = kernelSource("kernels/qmm/lane_qmm_row_sum_g.metal");

// 32 output columns a simdgroup; SBt holds (s, b) bf16 pairs group-major [K/GS][N][2].
// A threadgroup covers 16 x TMR rows from `rb` with one op per group; every row
// gets the 16-row op's bits.
pub const NARROW = kernelSource("kernels/qmm/lane_qmm_narrow_head.metal") ++ "\n" ++ ROW_SUMS ++ "  for (int g = g_begin; g < g_end; g++) {\n" ++ ROW_SUM_G ++ kernelSource("kernels/qmm/lane_qmm_narrow_body.metal");

// 64 output columns run by two simdgroups together (N % 64 == 0); a pair per K slice.
pub const COOP = kernelSource("kernels/qmm/lane_qmm_coop_head.metal") ++ "\n" ++ ROW_SUMS ++ "  for (int g = g_begin; g < g_end; g++) {\n" ++ ROW_SUM_G ++ kernelSource("kernels/qmm/lane_qmm_coop_body.metal");

// MLX's affine `qmm_t_nax` (lib/mlx-src/.../quantized_nax.h, MIT) for a tiled
// weight: the same BM x 64 x 64 blocks over 2 x 2 simdgroups, the same
// dequantization into threadgroup memory and the same NAX tile matmuls; only
// the weight and scale addresses differ (and rows past N load zeros).
pub const PREFILL = kernelSource("kernels/qmm/lane_qmm_prefill.metal");

// The LOSSY int8 prefill, armed per owner (`setInt8Prefill`): MLX's
// int8 affine qmm (`affine_qmm_t_int_nax`) over a tiled 4-, 6- or 8-bit
// weight, after `INT8_QUANT` quantizes each 64-group of the prompt rows to int8.
pub const INT8 = kernelSource("kernels/qmm/lane_qmm_int8.metal");
pub const INT8_HEAD = kernelSource("kernels/qmm/lane_qmm_int8_head.metal");
pub const INT8_QUANT = kernelSource("kernels/qmm/lane_qmm_int8_quant.metal");
/// The quantizer runs no tensor ops: the standard library alone.
pub const QUANT_HEADER = "#include <metal_stdlib>\nusing namespace metal;\n";

pub fn int8Header() ![:0]const u8 {
    if (int8_header) |h| return h;
    const h = try std.mem.concatWithSentinel(std.heap.c_allocator, u8, &.{ try prefillHeader(), INT8_HEAD }, 0);
    int8_header = h;
    return h;
}
var int8_header: ?[:0]const u8 = null;

/// The plugin and the engine must agree on a cache namespace across build units.
pub const PrefillMode = enum(u8) { off, lane, w8a8, w8a8_experts };
pub const int8_owners_shared = @import("../../util/shared.zig").Shared(std.AutoHashMapUnmanaged(usize, PrefillMode), "lane_qmm_int8_owners", .{}, @This());

/// Test seam: prompt-width calls the int8 prefill served.
pub var int8_prefill_engaged: u64 = 0;
var int8_logged = false;
var int8_declined_logged = false;

/// Turns the int8 prefill on or off for `owner`'s tiled weights.
pub fn setInt8Prefill(owner: usize, on: bool) void {
    setPrefillMode(owner, if (on) .lane else .off) catch {};
}

pub fn setPrefillMode(owner: usize, mode: PrefillMode) !void {
    const o = int8_owners_shared.get();
    if (mode == .off) {
        _ = o.remove(owner);
    } else try o.put(std.heap.c_allocator, owner, mode);
}

pub fn prefillMode(owner: usize) PrefillMode {
    return int8_owners_shared.get().get(owner) orelse .off;
}

/// Whether `owner`'s tiled weights read prompts through the int8 prefill.
pub fn int8Armed(owner: usize) bool {
    return prefillMode(owner) == .lane;
}

/// MLX's steel NAX headers in include order, their own includes and
/// include guards dropped: they sit inline in one `metal_kernel` header.
pub fn prefillHeader() ![:0]const u8 {
    if (prefill_header) |h| return h;
    const a = std.heap.c_allocator;
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    try out.appendSlice(a, "#include <metal_stdlib>\n#include <metal_simdgroup>\n#include <metal_simdgroup_matrix>\n");
    for ([_][]const u8{ steel.defines, steel.type_traits, steel.integral_constant, steel.nax }) |src| {
        var lines = std.mem.splitScalar(u8, src, '\n');
        while (lines.next()) |line| {
            if (std.mem.startsWith(u8, line, "#include \"mlx/") or std.mem.startsWith(u8, line, "#pragma once")) continue;
            try out.appendSlice(a, line);
            try out.append(a, '\n');
        }
    }
    try out.appendSlice(a, "using namespace metal;\nusing namespace mlx::steel;\n");
    const h = try out.toOwnedSliceSentinel(a, 0);
    prefill_header = h;
    return h;
}
var prefill_header: ?[:0]const u8 = null;

/// K slices for an (n, k) weight: fixed by the shape, never by the row count.
fn splitK(n: c_int, k: c_int) c_int {
    const tiles = @divTrunc(n + 31, 32);
    var sk: c_int = 1;
    while (sk < 8 and tiles * sk < 1024 and @divTrunc(@divTrunc(k, 64), sk * 2) >= 8) sk *= 2;
    return sk;
}

/// The pick follows the weight's shape only: 64-column tiles where N allows.
fn coopFor(n: c_int) bool {
    return @rem(n, 64) == 0;
}

const Kind = enum { narrow, coop, prefill, int8, quant };
/// `tmr` is the prefill block's BM there; `ntot`/`r0` place a tiled view in its buffer.
const KernelKey = struct { kind: Kind, tiled: bool, tmr: c_int, k: c_int, n: c_int, gs: c_int, sk: c_int, ntot: c_int = 0, r0: c_int = 0, nt: c_int = 0, bits: c_int = 4 };

/// 16-row blocks a threadgroup's op covers: one up to 16 rows, two past it.
fn tmrFor(rows: c_int) c_int {
    return if (rows <= 16) 1 else 2;
}
var kernels: std.AutoHashMapUnmanaged(KernelKey, mlx.mlx_fast_metal_kernel) = .{};
const PlanKey = struct { kind: Kind, rows: c_int, n: c_int, k: c_int };
/// Launch plans and row counts at lane widths (rows <= MAX_ROWS). A
/// prompt-width call builds its own and frees it: a long session's chunk
/// tails take every row count there is.
var plans: std.AutoHashMapUnmanaged(PlanKey, mlx.mlx_fast_metal_kernel_config) = .{};
var mdims_cache: std.AutoHashMapUnmanaged(c_int, mlx.mlx_array) = .{};

/// (s, b) pairs group-major per (scales, biases) of a weight read in MLX's
/// layout, built on first use (an eighth of the weight's bytes: the lm_head
/// and the ragged GDN gates on a tiled trunk). Keyed by the data the handles
/// point at (a handle's address is reused once its caller frees it) plus the
/// shape (a joined weight and its first part start at the same address); an
/// entry holds its sources alive, so no key is reused.
const DerivedKey = struct { a: usize, b: usize, n: c_int, w: c_int };
const Derived = struct { src_a: mlx.mlx_array, src_b: mlx.mlx_array, out: mlx.mlx_array };
var packed_scales: std.AutoHashMapUnmanaged(DerivedKey, Derived) = .{};

/// A weight (or a row view of one) whose buffer `tileInPlace` re-ordered: the
/// base handles it lives in, its first row there, and the column tile width.
/// The entry holds the base alive, so its addresses are never reused.
const Tiled = struct { owner: usize, w: mlx.mlx_array, st: mlx.mlx_array, bt: mlx.mlx_array, ntot: c_int, r0: c_int, nt: c_int, bits: c_int };
const TiledKey = struct { ptr: usize, n: c_int, kw: c_int };
var tiled: std.AutoHashMapUnmanaged(TiledKey, Tiled) = .{};
/// Registered weights per shape: a weight of any other shape is answered
/// without a data read (a lazy weight's eval mid-graph).
const TiledShape = struct { n: c_int, kw: c_int };
var tiled_shapes: std.AutoHashMapUnmanaged(TiledShape, u32) = .{};

fn shapeRegistered(key: TiledKey) !void {
    const gop = try tiled_shapes.getOrPut(std.heap.c_allocator, .{ .n = key.n, .kw = key.kw });
    if (!gop.found_existing) gop.value_ptr.* = 0;
    gop.value_ptr.* += 1;
}

fn shapeReleased(key: TiledKey) void {
    const count = tiled_shapes.getPtr(.{ .n = key.n, .kw = key.kw }) orelse return;
    count.* -= 1;
    if (count.* == 0) _ = tiled_shapes.remove(.{ .n = key.n, .kw = key.kw });
}

/// Frees `owner`'s tiled entries and EVERY model's derived (s, b) copies (a
/// model unload): a copy holds its sources alive and nothing says whose they
/// are, and another model rebuilds its own on the next read. That model's
/// tiled weights stay registered.
pub fn release(owner: usize) void {
    _ = int8_owners_shared.get().remove(owner);
    var it = packed_scales.valueIterator();
    while (it.next()) |e| {
        _ = mlx.mlx_array_free(e.src_a);
        if (e.src_b.ctx != null) _ = mlx.mlx_array_free(e.src_b);
        _ = mlx.mlx_array_free(e.out);
    }
    packed_scales.clearAndFree(std.heap.c_allocator);
    var keys: std.ArrayList(TiledKey) = .empty;
    defer keys.deinit(std.heap.c_allocator);
    var ti = tiled.iterator();
    while (ti.next()) |e| if (e.value_ptr.owner == owner) keys.append(std.heap.c_allocator, e.key_ptr.*) catch {};
    for (keys.items) |k| if (tiled.fetchRemove(k)) |kv| {
        for ([_]mlx.mlx_array{ kv.value.w, kv.value.st, kv.value.bt }) |h| _ = mlx.mlx_array_free(h);
        shapeReleased(k);
    };
}

fn dataKey(a: mlx.mlx_array, b: ?mlx.mlx_array) !DerivedKey {
    // Loaded weights are evaluated already (a no-op); a data read needs it.
    try mlx.check(mlx.mlx_array_eval(a));
    const shape = mlx.getShape(a);
    const ap: usize = switch (mlx.mlx_array_dtype(a)) {
        .uint32 => @intFromPtr(mlx.mlx_array_data_uint32(a) orelse return error.UnreadableWeight),
        else => @intFromPtr(mlx.mlx_array_data_bfloat16(a) orelse return error.UnreadableWeight),
    };
    var bp: usize = 0;
    if (b) |bb| {
        try mlx.check(mlx.mlx_array_eval(bb));
        bp = @intFromPtr(mlx.mlx_array_data_bfloat16(bb) orelse return error.UnreadableWeight);
    }
    return .{ .a = ap, .b = bp, .n = shape[0], .w = shape[1] };
}

fn hold(a: mlx.mlx_array) !mlx.mlx_array {
    var h = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(h);
    try mlx.check(mlx.mlx_array_set(&h, a));
    return h;
}

fn packedFor(sc: mlx.mlx_array, bi: mlx.mlx_array, s: mlx.mlx_stream) !mlx.mlx_array {
    const key = try dataKey(sc, bi);
    if (packed_scales.get(key)) |e| return e.out;
    var st = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(st);
    try mlx.check(mlx.mlx_transpose(&st, sc, s));
    var bt = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(bt);
    try mlx.check(mlx.mlx_transpose(&bt, bi, s));
    const pair = [_]mlx.mlx_array{ st, bt };
    const vec = mlx.mlx_vector_array_new_data(&pair, 2);
    defer _ = mlx.mlx_vector_array_free(vec);
    var stacked = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(stacked);
    try mlx.check(mlx.mlx_stack_axis(&stacked, vec, -1, s));
    var sbt = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(sbt);
    try mlx.check(mlx.mlx_contiguous(&sbt, stacked, false, s));
    const held_a = try hold(sc);
    errdefer _ = mlx.mlx_array_free(held_a);
    const held_b = try hold(bi);
    errdefer _ = mlx.mlx_array_free(held_b);
    try packed_scales.put(std.heap.c_allocator, key, .{ .src_a = held_a, .src_b = held_b, .out = sbt });
    return sbt;
}

fn dropPacked(sc: mlx.mlx_array, bi: mlx.mlx_array) void {
    const key = dataKey(sc, bi) catch return;
    if (packed_scales.fetchRemove(key)) |kv| {
        for ([_]mlx.mlx_array{ kv.value.src_a, kv.value.src_b, kv.value.out }) |h| _ = mlx.mlx_array_free(h);
    }
}

fn tiledEntry(w: mlx.mlx_array) !?Tiled {
    if (tiled.count() == 0 or mlx.mlx_array_dtype(w) != .uint32) return null;
    const sh = mlx.getShape(w);
    if (sh.len != 2 or !tiled_shapes.contains(.{ .n = sh[0], .kw = sh[1] })) return null;
    try mlx.check(mlx.mlx_array_eval(w));
    const p = @intFromPtr(mlx.mlx_array_data_uint32(w) orelse return null);
    return tiled.get(.{ .ptr = p, .n = sh[0], .kw = sh[1] });
}

/// Writes `bytes` of `a`'s evaluated contents from `offset` over `dst`'s buffer.
fn overwrite(dst: mlx.mlx_array, a: mlx.mlx_array, offset: usize, bytes: usize) !void {
    try mlx.check(mlx.mlx_array_eval(a));
    const d: [*]u8 = switch (mlx.mlx_array_dtype(dst)) {
        .uint32 => @ptrCast(@constCast(mlx.mlx_array_data_uint32(dst) orelse return error.UnreadableWeight)),
        else => @ptrCast(@constCast(mlx.mlx_array_data_bfloat16(dst) orelse return error.UnreadableWeight)),
    };
    const src: [*]const u8 = switch (mlx.mlx_array_dtype(a)) {
        .uint32 => @ptrCast(mlx.mlx_array_data_uint32(a) orelse return error.UnreadableWeight),
        else => @ptrCast(mlx.mlx_array_data_bfloat16(a) orelse return error.UnreadableWeight),
    };
    @memcpy(d[0..bytes], src[offset .. offset + bytes]);
}

fn rowContiguous(a: mlx.mlx_array) bool {
    const sh = mlx.getShape(a);
    const st = mlx.arrayStridesIfAvailable(a) orelse return false;
    return sh.len == 2 and st[1] == 1 and st[0] == @as(usize, @intCast(sh[1]));
}

/// Re-orders a 4-bit, group-64 weight in its own buffer into column tiles
/// (64 wide where N allows, else 32) and its (scale, bias) pairs group-major
/// over the two buffers (the first half of the groups in the scales'), then
/// registers it and the row views `widths` splits it into (a joined
/// weight's parts). From then on only this module reads it; the caller has
/// synchronized the GPU. Returns the bytes re-ordered, 0 when it does not fit.
pub fn tileInPlace(owner: usize, w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array, bits: u32, group_size: u32, widths: []const c_int, s: mlx.mlx_stream) !u64 {
    // Shapes alone cannot tell 4-bit g64 from 8-bit g32: the caller says which.
    if (group_size != 64 or !fits(w, sc, bi, bits, 64)) return 0;
    const ws = mlx.getShape(w);
    const n = ws[0];
    const kw = ws[1];
    const wpg: c_int = @intCast(2 * bits); // words per column per group
    const kg = mlx.getShape(sc)[1];
    if (@rem(n, 32) != 0 or kg * wpg != kw or @rem(kg, 2) != 0) return 0;
    try mlx.check(mlx.mlx_array_eval(w));
    try mlx.check(mlx.mlx_array_eval(sc));
    try mlx.check(mlx.mlx_array_eval(bi));
    if (!rowContiguous(w) or !rowContiguous(sc) or !rowContiguous(bi)) return 0;
    if (try tiledEntry(w) != null) return 0;
    const nt: c_int = if (bits == 4 and coopFor(n)) 64 else 32;
    // [N, KW] -> [N/nt][K/64][nt columns x a group's words]
    var r4 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(r4);
    try mlx.check(mlx.mlx_reshape(&r4, w, &[_]c_int{ @divExact(n, nt), nt, kg, wpg }, 4, s));
    var tr = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(tr);
    try mlx.check(mlx.mlx_transpose_axes(&tr, r4, &[_]c_int{ 0, 2, 1, 3 }, 4, s));
    var tw = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(tw);
    try mlx.check(mlx.mlx_contiguous(&tw, tr, false, s));
    const sbt = try packedFor(sc, bi, s);
    const w_bytes: usize = @intCast(@as(i64, n) * kw * 4);
    const s_bytes: usize = @intCast(@as(i64, n) * kg * 2);
    try overwrite(w, tw, 0, w_bytes);
    try overwrite(sc, sbt, 0, s_bytes);
    try overwrite(bi, sbt, s_bytes, s_bytes);
    dropPacked(sc, bi);
    const base = @intFromPtr(mlx.mlx_array_data_uint32(w).?);
    var r0: c_int = 0;
    const views = [_]c_int{n};
    for ([_][]const c_int{ &views, widths }, 0..) |list, li| for (list) |rows| {
        const key = TiledKey{ .ptr = base + @as(usize, @intCast(r0)) * @as(usize, @intCast(kw)) * 4, .n = rows, .kw = kw };
        const e = Tiled{ .owner = owner, .w = try hold(w), .st = try hold(sc), .bt = try hold(bi), .ntot = n, .r0 = r0, .nt = nt, .bits = @intCast(bits) };
        try tiled.put(std.heap.c_allocator, key, e);
        try shapeRegistered(key);
        if (li == 1) r0 += rows;
    };
    return w_bytes + 2 * s_bytes;
}

fn kernelFor(key: KernelKey) !mlx.mlx_fast_metal_kernel {
    if (kernels.get(key)) |k| return k;
    const a = std.heap.c_allocator;
    const consts = try std.fmt.allocPrint(a, "#define BITS {d}\n#define TILED {d}\n  constexpr int TMR = {d};\n  constexpr int BM = {d};\n  constexpr int K = {d};\n  constexpr int N = {d};\n  constexpr int GS = {d};\n  constexpr int SK = {d};\n  constexpr int NTOT = {d};\n  constexpr int R0 = {d};\n  constexpr int NT = {d};\n  constexpr bool ALIGNED_N = {};\n", .{ key.bits, @intFromBool(key.tiled), key.tmr, key.tmr, key.k, key.n, key.gs, key.sk, key.ntot, key.r0, key.nt, @rem(key.n, 64) == 0 });
    defer a.free(consts);
    const body = switch (key.kind) {
        .narrow => NARROW,
        .coop => COOP,
        .prefill => PREFILL,
        .int8 => INT8,
        .quant => INT8_QUANT,
    };
    const source = try std.mem.concatWithSentinel(a, u8, &.{ consts, body }, 0);
    defer a.free(source);
    const name = try std.fmt.allocPrintSentinel(a, "msv_lane_qmm_{t}{s}_b{d}_t{d}_k{d}_n{d}_g{d}_s{d}_o{d}_{d}", .{ key.kind, if (key.tiled) "_tiled" else "", key.bits, key.tmr, key.k, key.n, key.gs, key.sk, key.ntot, key.r0 }, 0);
    defer a.free(name);
    const in_plain = [_][*:0]const u8{ "X", "W", "SBt", "mdims" };
    const in_tiled = [_][*:0]const u8{ "X", "W", "ST", "BT", "mdims" };
    const in_int8 = [_][*:0]const u8{ "XQ", "XS", "W", "ST", "BT", "mdims" };
    const in_quant = [_][*:0]const u8{"X"};
    const in_names: []const [*:0]const u8 = switch (key.kind) {
        .int8 => &in_int8,
        .quant => &in_quant,
        else => if (key.tiled) &in_tiled else &in_plain,
    };
    const out_y = [_][*:0]const u8{"Y"};
    const out_quant = [_][*:0]const u8{ "XQ", "XS" };
    const out_names: []const [*:0]const u8 = if (key.kind == .quant) &out_quant else &out_y;
    const in_vec = mlx.mlx_vector_string_new_data(in_names.ptr, in_names.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(out_names.ptr, out_names.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const header: [*:0]const u8 = switch (key.kind) {
        .prefill => (try prefillHeader()).ptr,
        .quant => QUANT_HEADER,
        .int8 => (try int8Header()).ptr,
        else => HEADER,
    };
    const k = mlx.mlx_fast_metal_kernel_new(name.ptr, in_vec, out_vec, source.ptr, header, true, false);
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    try kernels.put(a, key, k);
    return k;
}

fn planFor(key: PlanKey) !mlx.mlx_fast_metal_kernel_config {
    if (plans.get(key)) |p| return p;
    const cfg = try buildPlan(key);
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try plans.put(std.heap.c_allocator, key, cfg);
    return cfg;
}

fn buildPlan(key: PlanKey) !mlx.mlx_fast_metal_kernel_config {
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ key.rows, key.n }, 2, .bfloat16));
    if (key.kind == .prefill) {
        const bm = prefillBm(key.rows);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, @divTrunc(key.n + 63, 64) * 128, @divTrunc(key.rows + bm - 1, bm), 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 128, 1, 1));
    } else {
        const sk = splitK(key.n, key.k);
        const width: c_int = if (key.kind == .coop) 64 else 32;
        const block = 16 * tmrFor(key.rows);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, @divTrunc(key.n + width - 1, width) * width * sk, @divTrunc(key.rows + block - 1, block), 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, width * sk, 1, 1));
    }
    return cfg;
}

/// MLX's block height: 32 rows when one block covers them all.
fn prefillBm(rows: c_int) c_int {
    return if (rows <= 32) 32 else 64;
}

/// A 4-, 5-, 6- or 8-bit affine bf16 matrix [N, K * bits / 32] in groups of
/// 64 or 32, K % 64 == 0, N % 4 == 0.
pub fn fits(w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array, bits: u32, group_size: u32) bool {
    if ((bits != 4 and bits != 5 and bits != 6 and bits != 8) or (group_size != 64 and group_size != 32) or bi.ctx == null) return false;
    if (mlx.mlx_array_dtype(w) != .uint32 or mlx.mlx_array_dtype(sc) != .bfloat16 or mlx.mlx_array_dtype(bi) != .bfloat16) return false;
    const ws = mlx.getShape(w);
    const b: c_int = @intCast(bits);
    return ws.len == 2 and @rem(ws[1] * 32, b * 64) == 0 and @rem(ws[0], 4) == 0;
}

fn mdimsFor(rows: c_int) !mlx.mlx_array {
    if (mdims_cache.get(rows)) |m| return m;
    const m = newMdims(rows);
    errdefer _ = mlx.mlx_array_free(m);
    try mdims_cache.put(std.heap.c_allocator, rows, m);
    return m;
}

fn newMdims(rows: c_int) mlx.mlx_array {
    const d = [_]i32{rows};
    return mlx.mlx_array_new_data(&d, &[_]c_int{1}, 1, .int32);
}

fn run(key: KernelKey, rows: c_int, x: mlx.mlx_array, xs: []const c_int, weights: []const mlx.mlx_array, s: mlx.mlx_stream) !mlx.mlx_array {
    var x2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x2);
    try mlx.check(mlx.mlx_reshape(&x2, x, &[_]c_int{ rows, key.k }, 2, s));
    var xc = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(xc);
    try mlx.check(mlx.mlx_contiguous(&xc, x2, false, s));
    const mk = try kernelFor(key);
    const cached = rows <= MAX_ROWS;
    const pkey: PlanKey = .{ .kind = key.kind, .rows = rows, .n = key.n, .k = key.k };
    const mcfg = if (cached) try planFor(pkey) else try buildPlan(pkey);
    defer if (!cached) {
        _ = mlx.mlx_fast_metal_kernel_config_free(mcfg);
    };
    const mdims = if (cached) try mdimsFor(rows) else newMdims(rows);
    defer if (!cached) {
        _ = mlx.mlx_array_free(mdims);
    };
    var ins: [5]mlx.mlx_array = undefined;
    ins[0] = xc;
    @memcpy(ins[1 .. 1 + weights.len], weights);
    ins[1 + weights.len] = mdims;
    const in_vec = mlx.mlx_vector_array_new_data(&ins, weights.len + 2);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outs, mk, in_vec, mcfg, s));
    var y2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(y2);
    try mlx.check(mlx.mlx_vector_array_get(&y2, outs, 0));
    var shape: [8]c_int = undefined;
    @memcpy(shape[0 .. xs.len - 1], xs[0 .. xs.len - 1]);
    shape[xs.len - 1] = key.n;
    var y = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_reshape(&y, y2, &shape, xs.len, s));
    return y;
}

fn applyKernel(mk: mlx.mlx_fast_metal_kernel, cfg: mlx.mlx_fast_metal_kernel_config, ins: []const mlx.mlx_array, outs: []mlx.mlx_array, s: mlx.mlx_stream) !void {
    const in_vec = mlx.mlx_vector_array_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, mk, in_vec, cfg, s));
    for (outs, 0..) |*o, i| try mlx.check(mlx.mlx_vector_array_get(o, out_vec, i));
}

/// The int8 prefill's quantizer over `x` ([rows, K] bf16, contiguous): each 64-group's int8 codes in MLX's K order
/// [rpad, K], and per row the f32 group scales then the f32 group sums [rpad, 2 * K / 64]; rows padded to 64 as zeros.
pub fn int8QuantizeRows(x: mlx.mlx_array, k: c_int, bits: c_int, s: mlx.mlx_stream) ![2]mlx.mlx_array {
    const rpad = @divTrunc(mlx.getShape(x)[0] + 63, 64) * 64;
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ rpad, k }, 2, .int8));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ rpad, 2 * @divExact(k, 64) }, 2, .float32));
    const tx = @divTrunc(@divExact(k, 8) + 31, 32) * 32;
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, tx, rpad, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, @min(tx, 256), 1, 1));
    const qk = try kernelFor(.{ .kind = .quant, .tiled = true, .tmr = 0, .k = k, .n = 0, .gs = 64, .sk = 1, .bits = bits });
    var q: [2]mlx.mlx_array = .{ mlx.mlx_array_new(), mlx.mlx_array_new() };
    errdefer for (q) |a| {
        _ = mlx.mlx_array_free(a);
    };
    try applyKernel(qk, cfg, &.{x}, &q, s);
    return q;
}

/// The int8 prefill of a prompt-width call on a tiled weight, or null where it declines: 5-bit codes (MLX's int8
/// loader reads 4, 6 and 8) or a width that is no multiple of 64 (its output tile); the fp prefill serves those.
fn int8Prefill(t: Tiled, rows: c_int, x: mlx.mlx_array, xs: []const c_int, n: c_int, k: c_int, s: mlx.mlx_stream) !?mlx.mlx_array {
    if (t.bits == 5) {
        if (!int8_declined_logged) {
            int8_declined_logged = true;
            log.info("[lane] int8 prefill declined: 5-bit weights (MLX's int8 loader reads 4, 6 and 8 bits); the fp prefill serves them\n", .{});
        }
        return null;
    }
    if (@rem(n, 64) != 0) return null;
    const rpad = @divTrunc(rows + 63, 64) * 64;
    var x2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x2);
    try mlx.check(mlx.mlx_reshape(&x2, x, &[_]c_int{ rows, k }, 2, s));
    var xc = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(xc);
    try mlx.check(mlx.mlx_contiguous(&xc, x2, false, s));
    const q = try int8QuantizeRows(xc, k, t.bits, s);
    defer for (q) |a| {
        _ = mlx.mlx_array_free(a);
    };
    const mdims = newMdims(rows);
    defer _ = mlx.mlx_array_free(mdims);
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ rows, n }, 2, .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, @divExact(n, 64) * 128, @divExact(rpad, 64), 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 128, 1, 1));
    const mk = try kernelFor(.{ .kind = .int8, .tiled = true, .tmr = 64, .k = k, .n = n, .gs = 64, .sk = 1, .ntot = t.ntot, .r0 = t.r0, .nt = t.nt, .bits = t.bits });
    var y2: [1]mlx.mlx_array = .{mlx.mlx_array_new()};
    defer _ = mlx.mlx_array_free(y2[0]);
    try applyKernel(mk, cfg, &.{ q[0], q[1], t.w, t.st, t.bt, mdims }, &y2, s);
    var shape: [8]c_int = undefined;
    @memcpy(shape[0 .. xs.len - 1], xs[0 .. xs.len - 1]);
    shape[xs.len - 1] = n;
    var y = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_reshape(&y, y2[0], &shape, xs.len, s));
    int8_prefill_engaged += 1;
    if (!int8_logged) {
        int8_logged = true;
        log.info("[lane] int8 prefill engaged: {d}-bit weights tiled for the bound DFlash drafter, prompt rows quantized to int8 per 64-group (LOSSY; `int8_prefill: false` turns it off)\n", .{t.bits});
    }
    return y;
}

/// `x [..., K] @ w.T` for a weight `tileInPlace` re-ordered, at any row count;
/// null for every other weight. Up to MAX_ROWS rows a tile-aligned view takes
/// the lane kernel's bits, past it (or unaligned) MLX's prompt-width qmm.
pub fn tiledQmm(x: mlx.mlx_array, w: mlx.mlx_array, s: mlx.mlx_stream) !?mlx.mlx_array {
    const t = (try tiledEntry(w)) orelse return null;
    if (!mlx.streamIsGpu(s)) return error.TiledWeightOffGpu;
    const xs = mlx.getShape(x);
    const n = mlx.getShape(w)[0];
    const k = @divExact(mlx.getShape(w)[1] * 32, t.bits);
    if (xs.len == 0 or xs.len > 8 or xs[xs.len - 1] != k or mlx.mlx_array_dtype(x) != .bfloat16) return error.TiledWeightShape;
    var rows: c_int = 1;
    for (xs[0 .. xs.len - 1]) |d| rows *= d;
    const coop = t.nt == 64;
    const lane = rows <= MAX_ROWS and @rem(t.r0, t.nt) == 0 and (!coop or coopFor(n));
    if (!lane and rows > MAX_ROWS and int8Armed(t.owner)) {
        if (try int8Prefill(t, rows, x, xs, n, k, s)) |y| return y;
    }
    const key: KernelKey = if (lane)
        .{ .kind = if (coop) .coop else .narrow, .tiled = true, .tmr = tmrFor(rows), .k = k, .n = n, .gs = 64, .sk = splitK(n, k), .ntot = t.ntot, .r0 = t.r0, .bits = t.bits }
    else
        .{ .kind = .prefill, .tiled = true, .tmr = prefillBm(rows), .k = k, .n = n, .gs = 64, .sk = 1, .ntot = t.ntot, .r0 = t.r0, .nt = t.nt, .bits = t.bits };
    return try run(key, rows, x, xs, &.{ t.w, t.st, t.bt }, s);
}

/// `x [..., K] @ w.T` for 1..MAX_ROWS rows on the tensor units (any row count
/// for a tiled weight), or null outside the kernel (the caller's other
/// row-exact kernels take it).
pub fn qmm(x: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array, bits: u32, group_size: u32, s: mlx.mlx_stream) !?mlx.mlx_array {
    if (try tiledQmm(x, w, s)) |y| return y;
    if (!mlx.streamIsGpu(s) or !fits(w, sc, bi, bits, group_size) or mlx.mlx_array_dtype(x) != .bfloat16) return null;
    const xs = mlx.getShape(x);
    if (xs.len == 0 or xs.len > 8) return null;
    const ws = mlx.getShape(w);
    const k = xs[xs.len - 1];
    if (k * @as(c_int, @intCast(bits)) != ws[1] * 32) return null;
    var rows: c_int = 1;
    for (xs[0 .. xs.len - 1]) |d| rows *= d;
    if (rows < 1 or rows > MAX_ROWS) return null;
    const n = ws[0];
    const gs: c_int = @intCast(group_size);
    // Wider codes are widened per group into bytes, 32 columns at a time.
    const coop = bits == 4 and coopFor(n);
    const sbt = try packedFor(sc, bi, s);
    return try run(.{ .kind = if (coop) .coop else .narrow, .tiled = false, .tmr = tmrFor(rows), .k = k, .n = n, .gs = gs, .sk = splitK(n, k), .bits = @intCast(bits) }, rows, x, xs, &.{ w, sbt }, s);
}

const testing = std.testing;

fn randBf16(shape: []const c_int, scale: f32, seed: u64, s: mlx.mlx_stream) !mlx.mlx_array {
    var key = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(key);
    try mlx.check(mlx.mlx_random_key(&key, seed));
    var f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(f);
    try mlx.check(mlx.mlx_random_normal(&f, shape.ptr, shape.len, .float32, 0.0, scale, key, s));
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_astype(&out, f, .bfloat16, s));
    return out;
}

test "lane_qmm: prompt-width calls on a tiled weight leave the plan caches at their lane-width size" {
    if (!@import("../../../mlx/device.zig").naxAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    defer release(0);
    const wf = try randBf16(&.{ 256, 1024 }, 0.02, 300, s);
    defer _ = mlx.mlx_array_free(wf);
    var triple = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(triple);
    try mlx.check(mlx.mlx_quantize(&triple, wf, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(4), "affine", .{}, s));
    var parts: [3]mlx.mlx_array = .{ mlx.mlx_array_new(), mlx.mlx_array_new(), mlx.mlx_array_new() };
    defer for (parts) |a| {
        _ = mlx.mlx_array_free(a);
    };
    for (&parts, 0..) |*a, i| try mlx.check(mlx.mlx_vector_array_get(a, triple, i));
    try mlx.check(mlx.mlx_array_eval(parts[0]));
    try testing.expect(try tileInPlace(0, parts[0], parts[1], parts[2], 4, 64, &.{}, s) > 0);
    const x = try randBf16(&.{ MAX_ROWS + 3, 1024 }, 1.0, 301, s);
    defer _ = mlx.mlx_array_free(x);
    var sizes: [2]usize = undefined;
    for ([_]c_int{ 8, MAX_ROWS + 1, MAX_ROWS + 2, MAX_ROWS + 3 }, 0..) |rows, i| {
        var xr = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(xr);
        try mlx.check(mlx.mlx_slice(&xr, x, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ rows, 1024 }, 2, &[_]c_int{ 1, 1 }, 2, s));
        const y = (try tiledQmm(xr, parts[0], s)).?;
        defer _ = mlx.mlx_array_free(y);
        try mlx.check(mlx.mlx_array_eval(y));
        // The lane-width call fills the caches; prompt-width ones add nothing.
        if (i == 0) sizes = .{ plans.count(), mdims_cache.count() };
    }
    try testing.expectEqual(sizes[0], plans.count());
    try testing.expectEqual(sizes[1], mdims_cache.count());
}

test "lane_qmm: every row of an R-row call equals its one-row call bit for bit up to 128 rows, at 4, 5, 6 and 8 bits, tiled in place or not, and the product is the fp32 one" {
    if (!@import("../../../mlx/device.zig").naxAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    errdefer {
        var buf: [512]u8 = undefined;
        if (mlx.takeError(&buf)) |msg| std.debug.print("[lane_qmm] mlx: {s}\n", .{msg});
    }
    defer release(0);
    // 64-column tiles (MLP, down projection), 32-column ones (a joined GDN
    // projection: N % 64 == 32), and a ragged untiled one (GDN a/b: 48 columns).
    for ([_]u32{ 4, 5, 6, 8 }) |bits| for ([_][2]c_int{ .{ 1024, 5120 }, .{ 5120, 1024 }, .{ 16480, 1024 }, .{ 48, 5120 } }, 0..) |sh, si| for ([_]u32{ 64, 32 }) |gs| {
        const wf = try randBf16(&.{ sh[0], sh[1] }, 0.02, 100 + si, s);
        defer _ = mlx.mlx_array_free(wf);
        var triple = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(triple);
        try mlx.check(mlx.mlx_quantize(&triple, wf, mlx.mlx_optional_int.some(@intCast(gs)), mlx.mlx_optional_int.some(@intCast(bits)), "affine", .{}, s));
        var w = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(w);
        var sc = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sc);
        var bi = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(bi);
        try mlx.check(mlx.mlx_vector_array_get(&w, triple, 0));
        try mlx.check(mlx.mlx_vector_array_get(&sc, triple, 1));
        try mlx.check(mlx.mlx_vector_array_get(&bi, triple, 2));
        const x = try randBf16(&.{ MAX_ROWS, sh[1] }, 1.0, 7 + si, s);
        defer _ = mlx.mlx_array_free(x);
        // fp32 truth: the dequantized weight times x in fp32.
        var wd = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(wd);
        try mlx.check(mlx.mlx_dequantize(&wd, w, sc, bi, mlx.mlx_optional_int.some(@intCast(gs)), mlx.mlx_optional_int.some(@intCast(bits)), "affine", .{ .ctx = null }, .{ .value = .float32, .has_value = true }, s));
        var xf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(xf);
        try mlx.check(mlx.mlx_astype(&xf, x, .float32, s));
        var wt = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(wt);
        try mlx.check(mlx.mlx_transpose(&wt, wd, s));
        var truth = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(truth);
        try mlx.check(mlx.mlx_matmul(&truth, xf, wt, s));
        const plain = (try qmm(x, w, sc, bi, bits, gs, s)).?;
        defer _ = mlx.mlx_array_free(plain);
        // Everything read in MLX's layout is evaluated before the buffers change.
        try mlx.check(mlx.mlx_array_eval(truth));
        try mlx.check(mlx.mlx_array_eval(plain));
        _ = try tileInPlace(0, w, sc, bi, bits, gs, &.{}, s);
        const all = (try qmm(x, w, sc, bi, bits, gs, s)).?;
        defer _ = mlx.mlx_array_free(all);
        try testing.expect(try bitEqual(all, plain, s));
        // Parity: relative RMS error vs fp32 truth at bf16 output rounding.
        {
            var af = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(af);
            try mlx.check(mlx.mlx_astype(&af, all, .float32, s));
            var d = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(d);
            try mlx.check(mlx.mlx_subtract(&d, af, truth, s));
            const err = try meanSquare(d, s);
            const ref = try meanSquare(truth, s);
            try testing.expect(@sqrt(err / ref) < 1e-2);
        }
        for ([_]c_int{ 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 18, 31, 32, 33, 47, 48, 49, 64, 65, 100, 127, 128 }) |r| {
            var xr = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(xr);
            try mlx.check(mlx.mlx_slice(&xr, x, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ r, sh[1] }, 2, &[_]c_int{ 1, 1 }, 2, s));
            const part = (try qmm(xr, w, sc, bi, bits, gs, s)).?;
            defer _ = mlx.mlx_array_free(part);
            // Row r-1 of the r-row call == row r-1 of the one-row call == row r-1 of the full call.
            var last = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(last);
            try mlx.check(mlx.mlx_slice(&last, xr, &[_]c_int{ r - 1, 0 }, 2, &[_]c_int{ r, sh[1] }, 2, &[_]c_int{ 1, 1 }, 2, s));
            const one = (try qmm(last, w, sc, bi, bits, gs, s)).?;
            defer _ = mlx.mlx_array_free(one);
            var pr = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(pr);
            try mlx.check(mlx.mlx_slice(&pr, part, &[_]c_int{ r - 1, 0 }, 2, &[_]c_int{ r, sh[0] }, 2, &[_]c_int{ 1, 1 }, 2, s));
            var fr = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(fr);
            try mlx.check(mlx.mlx_slice(&fr, all, &[_]c_int{ r - 1, 0 }, 2, &[_]c_int{ r, sh[0] }, 2, &[_]c_int{ 1, 1 }, 2, s));
            try testing.expect(try bitEqual(pr, one, s));
            try testing.expect(try bitEqual(fr, one, s));
        }
    };
}

fn quantized(n: c_int, k: c_int, seed: u64, s: mlx.mlx_stream) ![3]mlx.mlx_array {
    return quantizedBits(n, k, 4, seed, s);
}

fn quantizedBits(n: c_int, k: c_int, bits: u32, seed: u64, s: mlx.mlx_stream) ![3]mlx.mlx_array {
    const wf = try randBf16(&.{ n, k }, 0.02, seed, s);
    defer _ = mlx.mlx_array_free(wf);
    var triple = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(triple);
    try mlx.check(mlx.mlx_quantize(&triple, wf, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(@intCast(bits)), "affine", .{}, s));
    var out: [3]mlx.mlx_array = undefined;
    for (&out, 0..) |*a, j| {
        a.* = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(a, triple, j));
        try mlx.check(mlx.mlx_array_eval(a.*));
    }
    return out;
}

/// MLX's `use_qmm_nax_splitk` (quantized.cpp) for a transposed affine weight with biases and a non-f32 input: the NAX
/// split-K matmul `qmm_splitk` and a mid-size batch take since the pin moved to 4ca8d5d5.
pub fn qmmNaxSplitK(m: c_int, n: c_int, k: c_int, group_size: c_int) bool {
    if (@mod(n, 64) != 0 or @mod(k, 64) != 0 or @mod(k, group_size) != 0) return false;
    const bm: c_int = if (m <= 32) 32 else 64;
    const tiles = @divExact(n, 64) * @divTrunc(m + bm - 1, bm);
    return tiles * 2 <= 256 and @mod(k, 2 * @max(64, group_size)) == 0;
}

/// MLX's `qmm_nax_k_partitions`: how many K partitions its NAX split-K launch uses (1 runs the plain NAX qmm).
fn naxKPartitions(m: c_int, n: c_int, k: c_int, group_size: c_int) c_int {
    const tiles = @divExact(n, 64) * @divTrunc(m + 63, 64);
    const k_align = @max(64, group_size);
    var split: c_int = 1;
    while (split < 4 and tiles * split * 2 <= 256 and @mod(k, split * 2 * k_align) == 0 and @divTrunc(k, split * 2) >= 256) split *= 2;
    return split;
}

/// MLX's own pick in `QuantizedMatmul::eval_gpu` / `qmm_splitk` (transposed, group 64): its NAX split-K route first,
/// which runs the plain NAX qmm when one K partition is all it makes; else NAX qmm unless under 512 threadgroups of
/// 32 x 32 leave a K split.
fn mlxTakesNax(m: c_int, n: c_int, k: c_int) bool {
    if (qmmNaxSplitK(m, n, k, 64)) return naxKPartitions(m, n, k, 64) == 1;
    var split: c_int = @max(1, @divTrunc(512, @divTrunc(n + 31, 32) * @divTrunc(m + 31, 32)));
    split = @min(split, @divTrunc(k, 64));
    while (split > 1 and @rem(k, split * 64) != 0) split -= 1;
    return split <= 1;
}

/// x times the dequantized weight in fp32, evaluated.
fn fp32Truth(x: mlx.mlx_array, t: [3]mlx.mlx_array, bits: u32, s: mlx.mlx_stream) !mlx.mlx_array {
    var wd = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wd);
    try mlx.check(mlx.mlx_dequantize(&wd, t[0], t[1], t[2], mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(@intCast(bits)), "affine", .{ .ctx = null }, .{ .value = .float32, .has_value = true }, s));
    var xf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(xf);
    try mlx.check(mlx.mlx_astype(&xf, x, .float32, s));
    var wt = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wt);
    try mlx.check(mlx.mlx_transpose(&wt, wd, s));
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_matmul(&out, xf, wt, s));
    try mlx.check(mlx.mlx_array_eval(out));
    return out;
}

fn relErr(y: mlx.mlx_array, truth: mlx.mlx_array, s: mlx.mlx_stream) !f32 {
    var yf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(yf);
    try mlx.check(mlx.mlx_astype(&yf, y, .float32, s));
    var d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(d);
    try mlx.check(mlx.mlx_subtract(&d, yf, truth, s));
    return @sqrt((try meanSquare(d, s)) / (try meanSquare(truth, s)));
}

fn rowsOf(a: mlx.mlx_array, r0: c_int, rows: c_int, s: mlx.mlx_stream) !mlx.mlx_array {
    const cols = mlx.getShape(a)[1];
    var o = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_slice(&o, a, &[_]c_int{ r0, 0 }, 2, &[_]c_int{ r0 + rows, cols }, 2, &[_]c_int{ 1, 1 }, 2, s));
    try mlx.check(mlx.mlx_array_eval(o));
    return o;
}

test "lane_qmm: past 128 rows a weight tiled in place gives MLX's qmm bits at 4, 5, 6 and 8 bits, whole and for every row view" {
    if (!@import("../../../mlx/device.zig").naxAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    defer release(0);
    // A joined GDN in-projection in miniature (32-column tiles, views of 48 rows
    // off the tile grid) and a joined gate|up (64-column tiles).
    for ([_]u32{ 4, 5, 6, 8 }) |bits| for ([_][]const c_int{ &.{ 1024, 512, 48, 48 }, &.{ 512, 512 } }, 0..) |widths, ci| {
        var n: c_int = 0;
        for (widths) |wd| n += wd;
        const k: c_int = 1024;
        const t = try quantizedBits(n, k, bits, 400 + ci, s);
        defer for (t) |a| {
            _ = mlx.mlx_array_free(a);
        };
        var views: [5][3]mlx.mlx_array = undefined;
        var starts: [5]c_int = undefined;
        var rows_of: [5]c_int = undefined;
        rows_of[0] = n;
        starts[0] = 0;
        var r0: c_int = 0;
        for (widths, 1..) |wd, i| {
            starts[i] = r0;
            rows_of[i] = wd;
            r0 += wd;
        }
        const nv = widths.len + 1;
        for (0..nv) |i| for (0..3) |j| {
            views[i][j] = try rowsOf(t[j], starts[i], rows_of[i], s);
        };
        defer for (views[0..nv]) |v| for (v) |a| {
            _ = mlx.mlx_array_free(a);
        };
        const row_counts = [_]c_int{ 129, 300, 8200 };
        var refs: [3][5]mlx.mlx_array = undefined;
        var truths: [3][5]mlx.mlx_array = undefined;
        var xs: [3]mlx.mlx_array = undefined;
        for (row_counts, 0..) |rows, ri| {
            xs[ri] = try randBf16(&.{ rows, k }, 1.0, 30 + ri, s);
            for (0..nv) |i| {
                refs[ri][i] = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_quantized_matmul(&refs[ri][i], xs[ri], views[i][0], views[i][1], views[i][2], true, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(@intCast(bits)), "affine", s));
                try mlx.check(mlx.mlx_array_eval(refs[ri][i]));
                truths[ri][i] = try fp32Truth(xs[ri], views[i], bits, s);
            }
        }
        defer for (0..row_counts.len) |ri| {
            _ = mlx.mlx_array_free(xs[ri]);
            for (refs[ri][0..nv]) |a| _ = mlx.mlx_array_free(a);
            for (truths[ri][0..nv]) |a| _ = mlx.mlx_array_free(a);
        };
        try testing.expect(try tileInPlace(0, t[0], t[1], t[2], bits, 64, widths, s) > 0);
        for (0..row_counts.len) |ri| for (0..nv) |i| {
            const y = (try tiledQmm(xs[ri], views[i][0], s)).?;
            defer _ = mlx.mlx_array_free(y);
            if (mlxTakesNax(row_counts[ri], rows_of[i], k)) {
                try testing.expect(try bitEqual(y, refs[ri][i], s));
            } else {
                // MLX splits K there (fp32 partials on its NAX route): no worse than it against fp32 truth.
                try testing.expect(try relErr(y, truths[ri][i], s) <= try relErr(refs[ri][i], truths[ri][i], s));
            }
        };
    };
}

/// `x` with each 64-group quantized to int8 as the int8 prefill does (`rint(x * 127 / amax)` in f32), dequantized, in f32.
fn int8Activation(x: mlx.mlx_array, k: c_int, s: mlx.mlx_stream) !mlx.mlx_array {
    const rows = @divExact(@as(c_int, @intCast(mlx.mlx_array_size(x))), k);
    var t: [9]mlx.mlx_array = undefined;
    for (&t) |*a| a.* = mlx.mlx_array_new();
    defer for (t) |a| {
        _ = mlx.mlx_array_free(a);
    };
    const c127 = mlx.mlx_array_new_float(127.0);
    defer _ = mlx.mlx_array_free(c127);
    try mlx.check(mlx.mlx_astype(&t[0], x, .float32, s));
    try mlx.check(mlx.mlx_reshape(&t[1], t[0], &[_]c_int{ rows, @divExact(k, 64), 64 }, 3, s));
    try mlx.check(mlx.mlx_abs(&t[2], t[1], s));
    try mlx.check(mlx.mlx_max_axis(&t[3], t[2], 2, true, s));
    try mlx.check(mlx.mlx_divide(&t[4], c127, t[3], s));
    try mlx.check(mlx.mlx_multiply(&t[5], t[1], t[4], s));
    try mlx.check(mlx.mlx_round(&t[6], t[5], 0, s));
    try mlx.check(mlx.mlx_divide(&t[7], t[3], c127, s));
    try mlx.check(mlx.mlx_multiply(&t[8], t[6], t[7], s));
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_reshape(&out, t[8], &[_]c_int{ rows, k }, 2, s));
    try mlx.check(mlx.mlx_array_eval(out));
    return out;
}

test "lane_qmm: int8 prefill on a tiled weight is the int8 activation's fp32 product at 4, 6 and 8 bits and both column tiles, whole and for every row view; 5 bits keeps the fp prefill's bits" {
    if (!@import("../../../mlx/device.zig").naxAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const owner: usize = 7;
    defer release(owner);
    setInt8Prefill(owner, true);
    // 1056 columns tile a 4-bit weight at 32 (a GDN joined projection's shape; its view starts at row 544), 1024 at 64.
    for ([_][2]c_int{ .{ 4, 1024 }, .{ 4, 1056 }, .{ 5, 1024 }, .{ 6, 1024 }, .{ 8, 1024 } }) |c| {
        const bits: u32 = @intCast(c[0]);
        const n: c_int = c[1];
        const widths = [_]c_int{ n - 512, 512 };
        const k: c_int = 1024;
        const t = try quantizedBits(n, k, bits, 600 + bits + @as(u64, @intCast(n)), s);
        defer for (t) |a| {
            _ = mlx.mlx_array_free(a);
        };
        const view = [3]mlx.mlx_array{ try rowsOf(t[0], n - 512, 512, s), try rowsOf(t[1], n - 512, 512, s), try rowsOf(t[2], n - 512, 512, s) };
        defer for (view) |a| {
            _ = mlx.mlx_array_free(a);
        };
        const rows: c_int = 300;
        const x = try randBf16(&.{ rows, k }, 1.0, 50 + bits, s);
        defer _ = mlx.mlx_array_free(x);
        const xq = try int8Activation(x, k, s);
        defer _ = mlx.mlx_array_free(xq);
        var truths: [2]mlx.mlx_array = undefined;
        for ([_][3]mlx.mlx_array{ t, view }, 0..) |w, i| truths[i] = try fp32Truth(xq, w, bits, s);
        defer for (truths) |a| {
            _ = mlx.mlx_array_free(a);
        };
        try testing.expect(try tileInPlace(owner, t[0], t[1], t[2], bits, 64, &widths, s) > 0);
        for ([_]mlx.mlx_array{ t[0], view[0] }, 0..) |w, i| {
            const before = int8_prefill_engaged;
            const y = (try tiledQmm(x, w, s)).?;
            defer _ = mlx.mlx_array_free(y);
            if (bits == 5 or @rem(mlx.getShape(w)[0], 64) != 0) {
                try testing.expectEqual(before, int8_prefill_engaged);
                setInt8Prefill(owner, false);
                const fp = (try tiledQmm(x, w, s)).?;
                defer _ = mlx.mlx_array_free(fp);
                setInt8Prefill(owner, true);
                try testing.expect(try bitEqual(y, fp, s));
            } else {
                try testing.expect(int8_prefill_engaged > before);
                // Only the bf16 output and the f32 group sums' order separate it from the int8 activation's product.
                try testing.expect(try relErr(y, truths[i], s) < 3e-3);
            }
        }
    }
}

test "lane_qmm: releasing one model's tiled weights keeps another's" {
    if (!@import("../../../mlx/device.zig").naxAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const a = try quantized(256, 512, 500, s);
    defer for (a) |h| {
        _ = mlx.mlx_array_free(h);
    };
    const b = try quantized(256, 512, 501, s);
    defer for (b) |h| {
        _ = mlx.mlx_array_free(h);
    };
    const x = try randBf16(&.{ 3, 512 }, 1.0, 9, s);
    defer _ = mlx.mlx_array_free(x);
    const want = (try qmm(x, b[0], b[1], b[2], 4, 64, s)).?;
    defer _ = mlx.mlx_array_free(want);
    try mlx.check(mlx.mlx_array_eval(want));
    _ = try tileInPlace(1, a[0], a[1], a[2], 4, 64, &.{}, s);
    _ = try tileInPlace(2, b[0], b[1], b[2], 4, 64, &.{}, s);
    release(1);
    defer release(2);
    try testing.expect(try tiledEntry(a[0]) == null);
    const got = (try tiledQmm(x, b[0], s)).?;
    defer _ = mlx.mlx_array_free(got);
    try testing.expect(try bitEqual(got, want, s));
}

test "tileInPlace: declines an unevaluated strided slice view instead of overwriting its parent" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    defer release(0);
    // [256, 1024] quantized (w: [256, 128] u32, sc/bi: [256, 16] bf16); slice first half of K
    // along axis 1 without evaluating — mlx_array_strides reports contiguous until eval.
    const big = try quantized(256, 1024, 502, s);
    defer for (big) |h| {
        _ = mlx.mlx_array_free(h);
    };
    var w_view = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(w_view);
    var sc_view = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sc_view);
    var bi_view = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(bi_view);
    try mlx.check(mlx.mlx_slice(&w_view, big[0], &[_]c_int{ 0, 0 }, 2, &[_]c_int{ 256, 64 }, 2, &[_]c_int{ 1, 1 }, 2, s));
    try mlx.check(mlx.mlx_slice(&sc_view, big[1], &[_]c_int{ 0, 0 }, 2, &[_]c_int{ 256, 8 }, 2, &[_]c_int{ 1, 1 }, 2, s));
    try mlx.check(mlx.mlx_slice(&bi_view, big[2], &[_]c_int{ 0, 0 }, 2, &[_]c_int{ 256, 8 }, 2, &[_]c_int{ 1, 1 }, 2, s));
    try testing.expectEqual(@as(u64, 0), try tileInPlace(0, w_view, sc_view, bi_view, 4, 64, &.{}, s));
    try testing.expect(try tiledEntry(w_view) == null);
}

fn meanSquare(a: mlx.mlx_array, s: mlx.mlx_stream) !f32 {
    var sq = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sq);
    try mlx.check(mlx.mlx_square(&sq, a, s));
    var m = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(m);
    try mlx.check(mlx.mlx_mean(&m, sq, false, s));
    try mlx.check(mlx.mlx_array_eval(m));
    var v: f32 = 0;
    try mlx.check(mlx.mlx_array_item_float32(&v, m));
    return v;
}

fn bitEqual(a: mlx.mlx_array, b: mlx.mlx_array, s: mlx.mlx_stream) !bool {
    var e = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(e);
    try mlx.check(mlx.mlx_array_equal(&e, a, b, false, s));
    try mlx.check(mlx.mlx_array_eval(e));
    var v: bool = false;
    try mlx.check(mlx.mlx_array_item_bool(&v, e));
    return v;
}

test "qwen4 W8A8 cache identity follows the loaded model without arming tiled lanes" {
    const owner = 0xb6e32;
    defer release(owner);
    try setPrefillMode(owner, .w8a8);
    try std.testing.expectEqual(PrefillMode.w8a8, prefillMode(owner));
    try std.testing.expect(!int8Armed(owner));
    try setPrefillMode(owner, .w8a8_experts);
    try std.testing.expectEqual(PrefillMode.w8a8_experts, prefillMode(owner));
    try std.testing.expect(!int8Armed(owner));
    release(owner);
    try std.testing.expectEqual(PrefillMode.off, prefillMode(owner));
}
