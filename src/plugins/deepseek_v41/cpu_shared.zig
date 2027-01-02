//! CPU/Accelerate shared-expert prefill (M3 Ultra experiment).
//!
//! Computes DeepSeek-V4.1's dense shared expert in f32 on the CPU (Accelerate
//! cblas_sgemm via AMX) while the GPU runs the routed MoE for the same layer.
//! The stored mxfp8 weights are dequantized once to f32 (no requantization);
//! inputs come from the same bf16 normed rows widened to f32.
const std = @import("std");
const builtin = @import("builtin");
const mlx = @import("../../mlx/ffi.zig");

const CblasOrder = c_int;
const RowMajor: CblasOrder = 101;
const NoTrans: c_int = 111;
const Trans: c_int = 112;

const Sgemm = *const fn (
    c_int, c_int, c_int,
    c_int, c_int, c_int,
    f32,
    [*]const f32, c_int,
    [*]const f32, c_int,
    f32,
    [*]f32, c_int,
) callconv(.c) void;

var dynlib: ?std.DynLib = null;
var sgemm_fn: ?Sgemm = null;
var load_attempted: bool = false;

fn sgemm() ?Sgemm {
    if (load_attempted) return sgemm_fn;
    load_attempted = true;
    if (builtin.os.tag != .macos) return null;
    var lib = std.DynLib.open("/System/Library/Frameworks/Accelerate.framework/Accelerate") catch return null;
    const f = lib.lookup(Sgemm, "cblas_sgemm") orelse return null;
    dynlib = lib;
    sgemm_fn = f;
    return f;
}

var enabled_state: u8 = 0;
var enabled_val: bool = false;
fn parseEnabled() bool {
    if (builtin.os.tag != .macos) return false;
    const raw = std.c.getenv("MLX_SERVE_DSV41_CPU_SHARED") orelse return false;
    const s = std.mem.span(raw);
    return s.len > 0 and !std.mem.eql(u8, s, "0");
}
pub fn enabled() bool {
    if (enabled_state == 0) {
        enabled_val = parseEnabled();
        enabled_state = 1;
    }
    return enabled_val;
}

var min_rows_state: usize = 0;
pub fn minRows() usize {
    if (min_rows_state == 0) {
        min_rows_state = 1024;
        if (std.c.getenv("MLX_SERVE_DSV41_CPU_SHARED_MIN_ROWS")) |raw| {
            if (std.fmt.parseInt(usize, std.mem.span(raw), 10)) |v| {
                if (v > 0) min_rows_state = v;
            } else |_| {}
        }
    }
    return min_rows_state;
}

pub const max_rows: usize = 8192;

const LayerWeights = struct {
    gu: []f32 = &.{},
    w2: []f32 = &.{},
    ngu: usize = 0,
    w2_n: usize = 0,
    k: usize = 0,
    inter: usize = 0,
};

const MAX_LAYERS = 96;
var mu: std.atomic.Mutex = .unlocked;
fn lock() void {
    while (!mu.tryLock()) std.atomic.spinLoopHint();
}
fn unlock() void {
    mu.unlock();
}
var owner: usize = 0;
var layers: [MAX_LAYERS]LayerWeights = @splat(.{});
var scratch_gu: []f32 = &.{};
var scratch_act: []f32 = &.{};
var scratch_out: []f32 = &.{};

fn freeLocked() void {
    const a = std.heap.page_allocator;
    for (&layers) |*l| {
        if (l.gu.len > 0) a.free(l.gu);
        if (l.w2.len > 0) a.free(l.w2);
        l.* = .{};
    }
    if (scratch_gu.len > 0) a.free(scratch_gu);
    if (scratch_act.len > 0) a.free(scratch_act);
    if (scratch_out.len > 0) a.free(scratch_out);
    scratch_gu = &.{};
    scratch_act = &.{};
    scratch_out = &.{};
    owner = 0;
}

fn resetIfOther(key: usize) void {
    if (owner != 0 and owner != key) freeLocked();
    owner = key;
}

pub fn hasWeights(key: usize, li: usize) bool {
    if (li >= MAX_LAYERS) return false;
    lock();
    defer unlock();
    return owner == key and layers[li].gu.len > 0;
}

/// Copy the already-dequantized f32 shared weights (`gu` [2*inter, k] row-major,
/// `w2` [k, inter] row-major) into the host cache for `(key, li)`.
pub fn putWeights(key: usize, li: usize, gu_ptr: [*]const f32, ngu: usize, gu_k: usize, inter: usize, w2_ptr: [*]const f32, w2_n: usize, w2_k: usize) !void {
    if (li >= MAX_LAYERS) return error.CpuSharedLayer;
    if (ngu != 2 * inter or w2_n != gu_k or w2_k != inter) return error.CpuSharedShape;
    const alloc = std.heap.page_allocator;
    const gu = try alloc.alloc(f32, ngu * gu_k);
    errdefer alloc.free(gu);
    const w2 = try alloc.alloc(f32, w2_n * w2_k);
    errdefer alloc.free(w2);
    @memcpy(gu, gu_ptr[0 .. ngu * gu_k]);
    @memcpy(w2, w2_ptr[0 .. w2_n * w2_k]);
    lock();
    defer unlock();
    resetIfOther(key);
    if (layers[li].gu.len > 0) {
        alloc.free(layers[li].gu);
        alloc.free(layers[li].w2);
    }
    layers[li] = .{ .gu = gu, .w2 = w2, .ngu = ngu, .w2_n = w2_n, .k = gu_k, .inter = inter };
}

fn ensureScratch(rows: usize, ngu: usize, inter: usize, w2_n: usize) !void {
    const alloc = std.heap.page_allocator;
    if (scratch_gu.len < rows * ngu) {
        if (scratch_gu.len > 0) alloc.free(scratch_gu);
        scratch_gu = &.{};
        scratch_gu = try alloc.alloc(f32, rows * ngu);
    }
    if (scratch_act.len < rows * inter) {
        if (scratch_act.len > 0) alloc.free(scratch_act);
        scratch_act = &.{};
        scratch_act = try alloc.alloc(f32, rows * inter);
    }
    if (scratch_out.len < rows * w2_n) {
        if (scratch_out.len > 0) alloc.free(scratch_out);
        scratch_out = &.{};
        scratch_out = try alloc.alloc(f32, rows * w2_n);
    }
}

const ActCtx = struct {
    gu: [*]const f32,
    act: [*]f32,
    rows: usize,
    inter: usize,
    lim: f32,
    next_row: std.atomic.Value(usize) = .init(0),
};

fn actWorker(ctx: *ActCtx) void {
    const stride = ctx.inter * 2;
    const chunk: usize = 32;
    while (true) {
        const r0 = ctx.next_row.fetchAdd(chunk, .monotonic);
        if (r0 >= ctx.rows) break;
        const r1 = @min(ctx.rows, r0 + chunk);
        for (r0..r1) |r| {
            const src = ctx.gu + r * stride;
            const dst = ctx.act + r * ctx.inter;
            for (0..ctx.inter) |c| {
                var g = src[c];
                var u = src[ctx.inter + c];
                if (ctx.lim > 0) {
                    g = @min(g, ctx.lim);
                    u = std.math.clamp(u, -ctx.lim, ctx.lim);
                }
                const s: f32 = 1.0 / (1.0 + @exp(@abs(g)));
                const silu: f32 = g * (if (g < 0) s else 1.0 - s);
                dst[c] = silu * u;
            }
        }
    }
}

fn activate(gu: []const f32, act: []f32, rows: usize, inter: usize, lim: f32) void {
    var ctx: ActCtx = .{ .gu = gu.ptr, .act = act.ptr, .rows = rows, .inter = inter, .lim = lim };
    const total = rows * inter;
    if (total < 1 << 18) {
        actWorker(&ctx);
        return;
    }
    const cpus = std.Thread.getCpuCount() catch 4;
    const n = @min(@as(usize, 16), @max(@as(usize, 1), cpus));
    var threads: [16]?std.Thread = @splat(null);
    var spawned: usize = 0;
    for (0..n - 1) |i| {
        threads[i] = std.Thread.spawn(.{}, actWorker, .{&ctx}) catch null;
        if (threads[i] != null) spawned += 1;
    }
    actWorker(&ctx);
    for (threads[0..spawned]) |t| if (t) |th| th.join();
}

/// Run the shared expert on host f32 `x` [rows, k] and return an MLX f32 array
/// `[rows, k]` holding the result (copied out of our scratch buffer).
pub fn run(key: usize, li: usize, x: [*]const f32, rows: usize, lim: f32) !mlx.mlx_array {
    const sg = sgemm() orelse return error.CpuSharedNoAccelerate;
    if (rows == 0 or rows > max_rows or li >= MAX_LAYERS) return error.CpuSharedShape;
    lock();
    defer unlock();
    if (owner != key or layers[li].gu.len == 0) return error.CpuSharedNoWeights;
    const lw = &layers[li];
    try ensureScratch(rows, lw.ngu, lw.inter, lw.w2_n);
    // gu = x [rows, k] * wgu^T  (wgu stored [2*inter, k] row-major)
    sg(RowMajor, NoTrans, Trans, @intCast(rows), @intCast(lw.ngu), @intCast(lw.k), 1.0, x, @intCast(lw.k), lw.gu.ptr, @intCast(lw.k), 0.0, scratch_gu.ptr, @intCast(lw.ngu));
    activate(scratch_gu[0 .. rows * lw.ngu], scratch_act[0 .. rows * lw.inter], rows, lw.inter, lim);
    // out = act [rows, inter] * w2^T  (w2 stored [k, inter] row-major)
    sg(RowMajor, NoTrans, Trans, @intCast(rows), @intCast(lw.w2_n), @intCast(lw.inter), 1.0, scratch_act.ptr, @intCast(lw.inter), lw.w2.ptr, @intCast(lw.inter), 0.0, scratch_out.ptr, @intCast(lw.w2_n));
    const shape = [_]c_int{ @intCast(rows), @intCast(lw.w2_n) };
    const arr = mlx.mlx_array_new_data(@ptrCast(scratch_out.ptr), &shape, 2, .float32);
    if (arr.ctx == null) return error.CpuSharedAlloc;
    return arr;
}
