//! Opt-in Dual-ANE wide-prefill trunk offload (`--ane-prefill`) for DeepSeek-V4.1 on M3/M4 (`!nax`).
//!
//! Co-executes the CED encoder's grouped `wo_a + wo_b` output projection and `shared_expert` SwiGLU MLP
//! (`layers 0..ced_split`) across Dual-ANE (`die = 1, 2`) concurrently with Metal GPU attention,
//! `mxfp8_simd` query/key projections, Tri-Engine (`moe_simd` + LPT `moe_amx`) routed MoE, and Dual-TB5 RDMA.

const builtin = @import("builtin");
const std = @import("std");
const d = @import("../deepseek_v41.zig");
const mlx = @import("../../../mlx/ffi.zig");
const device = @import("../../../mlx/device.zig");
const abi = @import("../../../abi/host.zig");
const mil = @import("../../../sdk/ane/mil.zig");
const log = @import("../../../sdk/util/log.zig");

const A = mlx.mlx_array;

pub const HALF_DIE_ROWS: u32 = 2048;
const SHARED_ROWS: usize = 4 * HALF_DIE_ROWS + 2 * d.SPAN;
const COPY_WORKERS: usize = 3; // Plus caller: 4 NEON transpose threads alongside the AMX worker pool.
const MAX_SPANS_HALF: usize = 32;

fn pinUserInteractiveQos() void {
    if (comptime !builtin.os.tag.isDarwin()) return;
    const QosFn = *const fn (c_uint, c_int) callconv(.c) c_int;
    const rtld_default: *anyopaque = @ptrFromInt(@as(usize, @bitCast(@as(isize, -2))));
    if (std.c.dlsym(rtld_default, "pthread_set_qos_class_self_np")) |sym| {
        const f: QosFn = @ptrCast(@alignCast(sym));
        _ = f(0x21, 0);
    }
}

const QuantRows = struct {
    codes: []i8,
    scales: []f32,

    fn deinit(self: QuantRows, gpa: std.mem.Allocator) void {
        gpa.free(self.codes);
        gpa.free(self.scales);
    }
};

fn quantizeMatrix(gpa: std.mem.Allocator, src: []const f32, out_rows: usize, in_cols: usize) !QuantRows {
    const codes = try gpa.alloc(i8, out_rows * in_cols);
    errdefer gpa.free(codes);
    const scales = try gpa.alloc(f32, out_rows);
    errdefer gpa.free(scales);

    for (0..out_rows) |r| {
        const row = src[r * in_cols ..][0..in_cols];
        var vmax: @Vector(8, f32) = @splat(0.0);
        var c: usize = 0;
        while (c + 8 <= in_cols) : (c += 8) {
            const v: @Vector(8, f32) = row[c..][0..8].*;
            vmax = @max(vmax, @abs(v));
        }
        var max_abs: f32 = @reduce(.Max, vmax);
        while (c < in_cols) : (c += 1) max_abs = @max(max_abs, @abs(row[c]));
        const sc: f32 = if (max_abs > 0) max_abs / 127.0 else 1.0 / 127.0;
        const inv: f32 = if (max_abs > 0) 127.0 / max_abs else 0.0;
        scales[r] = sc;

        const out_row = codes[r * in_cols ..][0..in_cols];
        const vinv: @Vector(8, f32) = @splat(inv);
        const vlo: @Vector(8, f32) = @splat(-127.0);
        const vhi: @Vector(8, f32) = @splat(127.0);
        var j: usize = 0;
        while (j + 8 <= in_cols) : (j += 8) {
            const v: @Vector(8, f32) = row[j..][0..8].*;
            const qf = @min(vhi, @max(vlo, @round(v * vinv)));
            const qi: @Vector(8, i8) = @intFromFloat(qf);
            out_row[j..][0..8].* = qi;
        }
        while (j < in_cols) : (j += 1) {
            out_row[j] = @intFromFloat(std.math.clamp(@round(row[j] * inv), -127.0, 127.0));
        }
    }
    return .{ .codes = codes, .scales = scales };
}

fn denseHostF32(s: mlx.mlx_stream, lin: *const d.Lin) !struct { arr: A, ptr: [*]const f32, rows: usize, cols: usize } {
    var sc = d.Scope.init(std.heap.c_allocator, s);
    defer sc.deinit();
    const wd = if (lin.s.ctx != null) try lin.dense(&sc, .float32) else try sc.astype(lin.w, .float32);
    var out = mlx.mlx_array_new();
    _ = mlx.mlx_array_set(&out, wd);
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_array_eval(out));
    const sh = mlx.getShape(out);
    const total: usize = mlx.mlx_array_size(out);
    const cols: usize = @intCast(sh[sh.len - 1]);
    const rows: usize = @divExact(total, cols);
    const ptr = mlx.mlx_array_data_float32(out) orelse return error.AneNoWeightData;
    return .{ .arr = out, .ptr = ptr, .rows = rows, .cols = cols };
}

inline fn convRow8ToF16Bits(raw: @Vector(8, u16), is_bf16: bool) @Vector(8, u16) {
    if (!is_bf16) return raw;
    const u: @Vector(8, u32) = raw;
    const f: @Vector(8, f32) = @bitCast(u << @as(@Vector(8, u5), @splat(16)));
    const h: @Vector(8, f16) = @floatCast(f);
    return @bitCast(h);
}

inline fn transpose8x8U16(r: [8]@Vector(8, u16)) [8]@Vector(8, u16) {
    const a01: @Vector(4, u32) = @bitCast(@shuffle(u16, r[0], r[1], [8]i32{ 0, -1, 2, -3, 4, -5, 6, -7 }));
    const b01: @Vector(4, u32) = @bitCast(@shuffle(u16, r[0], r[1], [8]i32{ 1, -2, 3, -4, 5, -6, 7, -8 }));
    const a23: @Vector(4, u32) = @bitCast(@shuffle(u16, r[2], r[3], [8]i32{ 0, -1, 2, -3, 4, -5, 6, -7 }));
    const b23: @Vector(4, u32) = @bitCast(@shuffle(u16, r[2], r[3], [8]i32{ 1, -2, 3, -4, 5, -6, 7, -8 }));
    const a45: @Vector(4, u32) = @bitCast(@shuffle(u16, r[4], r[5], [8]i32{ 0, -1, 2, -3, 4, -5, 6, -7 }));
    const b45: @Vector(4, u32) = @bitCast(@shuffle(u16, r[4], r[5], [8]i32{ 1, -2, 3, -4, 5, -6, 7, -8 }));
    const a67: @Vector(4, u32) = @bitCast(@shuffle(u16, r[6], r[7], [8]i32{ 0, -1, 2, -3, 4, -5, 6, -7 }));
    const b67: @Vector(4, u32) = @bitCast(@shuffle(u16, r[6], r[7], [8]i32{ 1, -2, 3, -4, 5, -6, 7, -8 }));

    const q02_0: @Vector(2, u64) = @bitCast(@shuffle(u32, a01, a23, [4]i32{ 0, -1, 2, -3 }));
    const q02_2: @Vector(2, u64) = @bitCast(@shuffle(u32, a01, a23, [4]i32{ 1, -2, 3, -4 }));
    const q02_1: @Vector(2, u64) = @bitCast(@shuffle(u32, b01, b23, [4]i32{ 0, -1, 2, -3 }));
    const q02_3: @Vector(2, u64) = @bitCast(@shuffle(u32, b01, b23, [4]i32{ 1, -2, 3, -4 }));
    const q46_0: @Vector(2, u64) = @bitCast(@shuffle(u32, a45, a67, [4]i32{ 0, -1, 2, -3 }));
    const q46_2: @Vector(2, u64) = @bitCast(@shuffle(u32, a45, a67, [4]i32{ 1, -2, 3, -4 }));
    const q46_1: @Vector(2, u64) = @bitCast(@shuffle(u32, b45, b67, [4]i32{ 0, -1, 2, -3 }));
    const q46_3: @Vector(2, u64) = @bitCast(@shuffle(u32, b45, b67, [4]i32{ 1, -2, 3, -4 }));

    return .{
        @bitCast(@shuffle(u64, q02_0, q46_0, [2]i32{ 0, -1 })),
        @bitCast(@shuffle(u64, q02_1, q46_1, [2]i32{ 0, -1 })),
        @bitCast(@shuffle(u64, q02_2, q46_2, [2]i32{ 0, -1 })),
        @bitCast(@shuffle(u64, q02_3, q46_3, [2]i32{ 0, -1 })),
        @bitCast(@shuffle(u64, q02_0, q46_0, [2]i32{ 1, -2 })),
        @bitCast(@shuffle(u64, q02_1, q46_1, [2]i32{ 1, -2 })),
        @bitCast(@shuffle(u64, q02_2, q46_2, [2]i32{ 1, -2 })),
        @bitCast(@shuffle(u64, q02_3, q46_3, [2]i32{ 1, -2 })),
    };
}

fn transposeStridedToF16(
    src: [*]const u16,
    src_stride: usize,
    dst: [*]f16,
    dst_stride: usize,
    r_lo: usize,
    r_hi: usize,
    c_lo: usize,
    c_hi: usize,
    is_bf16: bool,
) void {
    // Limit the number of 4 KiB-strided plane writes in flight for the TP=2 projections.
    const block: usize = if (src_stride == 4096 or src_stride == 5120) 32 else c_hi - c_lo;
    const band: usize = if (src_stride == 5120) 64 else r_hi - r_lo;
    if (block == 0 or band == 0) return;
    var r = r_lo;
    while (r < r_hi) : (r += band) {
        var c = c_lo;
        while (c < c_hi) : (c += block)
            packTile(src, src_stride, dst, dst_stride, r, @min(r_hi, r + band), c, @min(c_hi, c + block), is_bf16);
    }
}

fn packTile(src: [*]const u16, src_stride: usize, dst: [*]f16, dst_stride: usize, r_lo: usize, r_hi: usize, c_lo: usize, c_hi: usize, is_bf16: bool) void {
    const dst_u16: [*]u16 = @ptrCast(dst);
    var r0 = r_lo;
    while (r0 + 8 <= r_hi) : (r0 += 8) {
        var c0 = c_lo;
        while (c0 + 8 <= c_hi) : (c0 += 8) {
            var r: [8]@Vector(8, u16) = undefined;
            inline for (0..8) |i| {
                r[i] = convRow8ToF16Bits(src[(r0 + i) * src_stride + c0 ..][0..8].*, is_bf16);
            }
            const c_vecs = transpose8x8U16(r);
            inline for (0..8) |j| {
                dst_u16[(c0 + j) * dst_stride + r0 ..][0..8].* = c_vecs[j];
            }
        }
        while (c0 < c_hi) : (c0 += 1) {
            for (r0..r0 + 8) |ri| {
                const bits = src[ri * src_stride + c0];
                dst[c0 * dst_stride + ri] = if (is_bf16) @floatCast(@as(f32, @bitCast(@as(u32, bits) << 16))) else @bitCast(bits);
            }
        }
    }
    while (r0 < r_hi) : (r0 += 1) {
        for (c_lo..c_hi) |ci_idx| {
            const bits = src[r0 * src_stride + ci_idx];
            dst[ci_idx * dst_stride + r0] = if (is_bf16) @floatCast(@as(f32, @bitCast(@as(u32, bits) << 16))) else @bitCast(bits);
        }
    }
}

fn unpackPlaneToBf16(
    src: [*]const f16,
    r_plane: usize,
    dst: [*]u16,
    cols: usize,
    r_lo: usize,
    r_hi: usize,
) void {
    // Keep a small set of strided ANE columns hot across successive 8-row tiles.
    const block = if (cols == 5120) @as(usize, 32) else cols;
    var c: usize = 0;
    while (c < cols) : (c += block) {
        unpackColumns(src + c * r_plane, r_plane, dst + c, cols, r_lo, r_hi, @min(block, cols - c));
    }
}

fn unpackColumns(src: [*]const f16, r_plane: usize, dst: [*]u16, cols: usize, r_lo: usize, r_hi: usize, width: usize) void {
    var r0 = r_lo;
    while (r0 + 8 <= r_hi) : (r0 += 8) {
        var c0: usize = 0;
        while (c0 + 8 <= width) : (c0 += 8) {
            var ch: [8]@Vector(8, u16) = undefined;
            inline for (0..8) |j| {
                const h: @Vector(8, f16) = src[(c0 + j) * r_plane + r0 ..][0..8].*;
                const f: @Vector(8, f32) = @floatCast(h);
                const u: @Vector(8, u32) = @bitCast(f);
                const rnd = u + @as(@Vector(8, u32), @splat(0x7FFF)) + ((u >> @as(@Vector(8, u5), @splat(16))) & @as(@Vector(8, u32), @splat(1)));
                ch[j] = @truncate(rnd >> @as(@Vector(8, u5), @splat(16)));
            }
            const rows_v = transpose8x8U16(ch);
            inline for (0..8) |i| {
                dst[(r0 + i) * cols + c0 ..][0..8].* = rows_v[i];
            }
        }
        while (c0 < width) : (c0 += 1) {
            for (r0..r0 + 8) |ri| {
                const f: f32 = @floatCast(src[c0 * r_plane + ri]);
                const u: u32 = @bitCast(f);
                dst[ri * cols + c0] = @truncate((u + 0x7FFF + ((u >> 16) & 1)) >> 16);
            }
        }
    }
    while (r0 < r_hi) : (r0 += 1) {
        for (0..width) |c0| {
            const f: f32 = @floatCast(src[c0 * r_plane + r0]);
            const u: u32 = @bitCast(f);
            dst[r0 * cols + c0] = @truncate((u + 0x7FFF + ((u >> 16) & 1)) >> 16);
        }
    }
}

const CopyTask = union(enum) {
    none,
    pack_2d: struct {
        src: [*]const u16,
        cols: usize,
        is_bf16: bool,
        dst0: [*]f16,
        rows0: usize,
        dst1: ?[*]f16,
        rows1: usize,
        r_plane: usize,
    },
    pack_wo: struct {
        ptrs: [MAX_SPANS_HALF][*]const u16,
        lens: [MAX_SPANS_HALF]usize,
        n_spans: usize,
        og: usize,
        g_dim: usize,
        is_bf16: bool,
        dst0: [*]f16,
        rows0: usize,
        dst1: ?[*]f16,
        rows1: usize,
        r_plane: usize,
    },
    unpack_2d: struct {
        src0: [*]const f16,
        rows0: usize,
        src1: ?[*]const f16,
        rows1: usize,
        r_plane: usize,
        cols: usize,
        dst: [*]u16,
    },
};

const CopyPool = struct {
    io: std.Io,
    n_workers: usize = COPY_WORKERS,
    mu: std.Io.Mutex = .init,
    cond: std.Io.Condition = .init,
    done_cond: std.Io.Condition = .init,
    gen: u64 = 0,
    done: u32 = 0,
    stop: bool = false,
    task: CopyTask = .none,
    threads: [COPY_WORKERS]?std.Thread = @splat(null),

    const WorkerArg = struct { pool: *CopyPool, tid: usize };

    fn start(self: *CopyPool, gpa: std.mem.Allocator) !void {
        const cpu_count = std.Thread.getCpuCount() catch 8;
        self.n_workers = @min(COPY_WORKERS, @max(1, (cpu_count * 3) / 14));
        for (0..self.n_workers) |i| {
            const arg = try gpa.create(WorkerArg);
            errdefer gpa.destroy(arg);
            arg.* = .{ .pool = self, .tid = i + 1 };
            self.threads[i] = try std.Thread.spawn(.{}, workerMain, .{ arg, gpa });
        }
    }

    fn deinit(self: *CopyPool) void {
        self.mu.lockUncancelable(self.io);
        self.stop = true;
        self.gen += 1;
        self.cond.broadcast(self.io);
        self.mu.unlock(self.io);
        for (&self.threads) |*th| if (th.*) |t| {
            t.join();
            th.* = null;
        };
    }

    fn workerMain(arg: *WorkerArg, gpa: std.mem.Allocator) void {
        pinUserInteractiveQos();
        const pool = arg.pool;
        const tid = arg.tid;
        gpa.destroy(arg);
        var seen: u64 = 0;
        while (true) {
            pool.mu.lockUncancelable(pool.io);
            while (pool.gen == seen and !pool.stop) pool.cond.waitUncancelable(pool.io, &pool.mu);
            if (pool.stop) {
                pool.mu.unlock(pool.io);
                return;
            }
            seen = pool.gen;
            const task = pool.task;
            const nw = pool.n_workers;
            pool.mu.unlock(pool.io);

            execSlice(task, tid, nw + 1);

            pool.mu.lockUncancelable(pool.io);
            pool.done += 1;
            if (pool.done == nw) pool.done_cond.broadcast(pool.io);
            pool.mu.unlock(pool.io);
        }
    }

    fn run(self: *CopyPool, task: CopyTask) void {
        const nw = self.n_workers;
        self.mu.lockUncancelable(self.io);
        self.task = task;
        self.done = 0;
        self.gen += 1;
        self.cond.broadcast(self.io);
        self.mu.unlock(self.io);

        execSlice(task, 0, nw + 1);

        self.mu.lockUncancelable(self.io);
        while (self.done < nw) self.done_cond.waitUncancelable(self.io, &self.mu);
        self.task = .none;
        self.mu.unlock(self.io);
    }

    fn execSlice(task: CopyTask, tid: usize, n_threads: usize) void {
        switch (task) {
            .none => {},
            .pack_2d => |p| {
                const c_blocks = (p.cols + 31) / 32;
                const b0 = (c_blocks * tid) / n_threads;
                const b1 = (c_blocks * (tid + 1)) / n_threads;
                const c_lo = @min(p.cols, b0 * 32);
                const c_hi = @min(p.cols, b1 * 32);
                if (c_lo >= c_hi) return;
                if (p.rows0 > 0) {
                    transposeStridedToF16(p.src, p.cols, p.dst0, p.r_plane, 0, p.rows0, c_lo, c_hi, p.is_bf16);
                    if (p.rows0 < p.r_plane) {
                        for (c_lo..c_hi) |c| @memset(p.dst0[c * p.r_plane + p.rows0 ..][0 .. p.r_plane - p.rows0], 0);
                    }
                }
                if (p.dst1) |d1| if (p.rows1 > 0) {
                    transposeStridedToF16(p.src + p.rows0 * p.cols, p.cols, d1, p.r_plane, 0, p.rows1, c_lo, c_hi, p.is_bf16);
                    if (p.rows1 < p.r_plane) {
                        for (c_lo..c_hi) |c| @memset(d1[c * p.r_plane + p.rows1 ..][0 .. p.r_plane - p.rows1], 0);
                    }
                };
            },
            .pack_wo => |p| {
                const total_c = p.og * p.g_dim;
                const c_blocks = (total_c + 31) / 32;
                const b0 = (c_blocks * tid) / n_threads;
                const b1 = (c_blocks * (tid + 1)) / n_threads;
                const c_lo = @min(total_c, b0 * 32);
                const c_hi = @min(total_c, b1 * 32);
                if (c_lo >= c_hi) return;

                for (0..p.og) |g| {
                    const g_c0 = g * p.g_dim;
                    const g_c1 = g_c0 + p.g_dim;
                    const ov_c0 = @max(c_lo, g_c0);
                    const ov_c1 = @min(c_hi, g_c1);
                    if (ov_c0 >= ov_c1) continue;
                    const lc0 = ov_c0 - g_c0;
                    const lc1 = ov_c1 - g_c0;

                    var h_row: usize = 0;
                    for (0..p.n_spans) |si| {
                        const s_len = p.lens[si];
                        const s_base = p.ptrs[si] + g * s_len * p.g_dim;
                        if (h_row < p.rows0 and p.rows0 > 0) {
                            const r_start = h_row;
                            const r_end = @min(h_row + s_len, p.rows0);
                            transposeStridedToF16(s_base, p.g_dim, p.dst0 + g_c0 * p.r_plane + r_start, p.r_plane, 0, r_end - r_start, lc0, lc1, p.is_bf16);
                        }
                        if (p.dst1) |d1| if (p.rows1 > 0 and h_row + s_len > p.rows0) {
                            const d1_lo = p.rows0;
                            const d1_hi = p.rows0 + p.rows1;
                            const ov_r0 = @max(h_row, d1_lo);
                            const ov_r1 = @min(h_row + s_len, d1_hi);
                            if (ov_r0 < ov_r1) {
                                transposeStridedToF16(s_base + (ov_r0 - h_row) * p.g_dim, p.g_dim, d1 + g_c0 * p.r_plane + (ov_r0 - d1_lo), p.r_plane, 0, ov_r1 - ov_r0, lc0, lc1, p.is_bf16);
                            }
                        };
                        h_row += s_len;
                    }
                }
                if (p.rows0 > 0 and p.rows0 < p.r_plane) {
                    for (c_lo..c_hi) |c| @memset(p.dst0[c * p.r_plane + p.rows0 ..][0 .. p.r_plane - p.rows0], 0);
                }
                if (p.dst1) |d1| if (p.rows1 > 0 and p.rows1 < p.r_plane) {
                    for (c_lo..c_hi) |c| @memset(d1[c * p.r_plane + p.rows1 ..][0 .. p.r_plane - p.rows1], 0);
                };
            },
            .unpack_2d => |u| {
                const total_rows = u.rows0 + u.rows1;
                const r_blocks = (total_rows + 7) / 8;
                const b0 = (r_blocks * tid) / n_threads;
                const b1 = (r_blocks * (tid + 1)) / n_threads;
                const r_lo = @min(total_rows, b0 * 8);
                const r_hi = @min(total_rows, b1 * 8);
                if (r_lo >= r_hi) return;

                if (r_lo < u.rows0) {
                    const sub_hi = @min(r_hi, u.rows0);
                    unpackPlaneToBf16(u.src0, u.r_plane, u.dst, u.cols, r_lo, sub_hi);
                }
                if (u.src1) |s1| if (r_hi > u.rows0 and u.rows1 > 0) {
                    const d1_lo = @max(r_lo, u.rows0) - u.rows0;
                    const d1_hi = r_hi - u.rows0;
                    unpackPlaneToBf16(s1, u.r_plane, u.dst + u.rows0 * u.cols, u.cols, d1_lo, d1_hi);
                };
            },
        }
    }
};

const JobKind = enum { sh, woab };
const Job = struct { kind: JobKind, proc: u32 };

const AneUnit = struct {
    ane: *const abi.HostAne,
    io: std.Io,
    die: u32,

    sh_in: ?*abi.AnePlane = null,
    sh_out: ?*abi.AnePlane = null,
    sh_prog: ?*abi.AneBankProgram = null,

    wo_in: abi.AneSurfaceView = .{ .surface = undefined, .base = undefined, .bytes = 0 },
    wo_in_ok: bool = false,
    wo_out: abi.AneSurfaceView = .{ .surface = undefined, .base = undefined, .bytes = 0 },
    wo_out_ok: bool = false,
    wo_reqs: []?*abi.AneRequest = &.{},

    thread: ?std.Thread = null,
    mu: std.Io.Mutex = .init,
    cond: std.Io.Condition = .init,
    done_cond: std.Io.Condition = .init,
    queue: [4]Job = undefined,
    q_head: u32 = 0,
    q_tail: u32 = 0,
    busy: bool = false,
    ok: bool = true,
    stop: bool = false,

    fn enqueue(self: *AneUnit, job: Job) void {
        self.mu.lockUncancelable(self.io);
        std.debug.assert(self.q_tail - self.q_head < self.queue.len);
        self.queue[self.q_tail % self.queue.len] = job;
        self.q_tail += 1;
        self.busy = true;
        self.cond.broadcast(self.io);
        self.mu.unlock(self.io);
    }

    fn waitIdle(self: *AneUnit) bool {
        self.mu.lockUncancelable(self.io);
        while (self.busy or self.q_head != self.q_tail) self.done_cond.waitUncancelable(self.io, &self.mu);
        const ok = self.ok;
        self.ok = true;
        self.mu.unlock(self.io);
        return ok;
    }

    fn evalLoop(self: *AneUnit) void {
        pinUserInteractiveQos();
        var err: [256]u8 = @splat(0);
        while (true) {
            self.mu.lockUncancelable(self.io);
            while (self.q_head == self.q_tail and !self.stop) self.cond.waitUncancelable(self.io, &self.mu);
            if (self.stop and self.q_head == self.q_tail) {
                self.mu.unlock(self.io);
                return;
            }
            const job = self.queue[self.q_head % self.queue.len];
            self.q_head += 1;
            self.mu.unlock(self.io);

            const step_ok = switch (job.kind) {
                .sh => if (self.sh_prog) |p| self.ane.bank_program_eval(self.ane.ctx, p, job.proc, &err, err.len) else false,
                .woab => if (job.proc < self.wo_reqs.len and self.wo_reqs[job.proc] != null)
                    self.ane.request_eval(self.ane.ctx, self.wo_reqs[job.proc].?, &err, err.len)
                else
                    false,
            };

            self.mu.lockUncancelable(self.io);
            if (!step_ok) self.ok = false;
            if (self.q_head == self.q_tail) {
                self.busy = false;
                self.done_cond.broadcast(self.io);
            }
            self.mu.unlock(self.io);
        }
    }

    fn deinit(self: *AneUnit, gpa: std.mem.Allocator) void {
        if (self.thread) |th| {
            self.mu.lockUncancelable(self.io);
            self.stop = true;
            self.cond.broadcast(self.io);
            self.mu.unlock(self.io);
            th.join();
            self.thread = null;
        }
        for (self.wo_reqs) |r| if (r) |req| self.ane.request_free(self.ane.ctx, req);
        if (self.wo_reqs.len > 0) gpa.free(self.wo_reqs);
        if (self.wo_in_ok) self.ane.surface_release(self.ane.ctx, self.wo_in.surface);
        if (self.wo_out_ok) self.ane.surface_release(self.ane.ctx, self.wo_out.surface);
        if (self.sh_prog) |p| self.ane.bank_program_free(self.ane.ctx, p);
        if (self.sh_in) |p| self.ane.plane_free(self.ane.ctx, p);
        if (self.sh_out) |p| self.ane.plane_free(self.ane.ctx, p);
    }
};

fn allocWiredBf16(s: mlx.mlx_stream, rows: usize, cols: usize) !A {
    var arr = mlx.mlx_array_new();
    const sh = [_]c_int{ @intCast(rows), @intCast(cols) };
    try mlx.check(mlx.mlx_zeros(&arr, &sh, 2, .bfloat16, s));
    errdefer _ = mlx.mlx_array_free(arr);
    try mlx.check(mlx.mlx_array_eval(arr));
    return arr;
}

/// Zero-copy CPU-stream slice of an already-evaluated wired buffer, keeping `gpu_stream` completely unfenced.
fn cpuSliceRows(sc: *d.Scope, arr: A, r0: usize, r1: usize, cols: usize) !A {
    const cs = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(cs);
    var out = mlx.mlx_array_new();
    const start = [_]c_int{ @intCast(r0), 0 };
    const stop = [_]c_int{ @intCast(r1), @intCast(cols) };
    const strides = [_]c_int{ 1, 1 };
    try mlx.check(mlx.mlx_slice(&out, arr, &start, 2, &stop, 2, &strides, 2, cs));
    const kept = try sc.keep(out);
    try mlx.check(mlx.mlx_array_eval(kept));
    return kept;
}

pub const AneTrunk = struct {
    gpa: std.mem.Allocator,
    ane: *const abi.HostAne,
    io: std.Io,
    n_dies: usize,
    hidden: usize,
    inter: usize,
    og: usize,
    wo_in_g: usize,
    wo_out_g: usize,
    proc_map: []i32,
    n_procs: u32,
    wo_prog: ?*abi.AneProgram = null,
    wo_out_arr: A = .{ .ctx = null },
    sh_out_arr: [2]A = @splat(.{ .ctx = null }),
    sh_ping: u1 = 0,
    units: [2]AneUnit,
    pool: CopyPool,

    pub fn init(gpa: std.mem.Allocator, ane: *const abi.HostAne, m: *const d.Dsv41Model) !?*AneTrunk {
        if (device.naxAvailable() or m.exact.on or m.streamed != null or m.act != .bfloat16 or !mlx.streamIsGpu(m.s)) {
            return null;
        }
        const n_dies: usize = if (device.device().dies >= 2) 2 else 1;

        const cap_layers = m.ced_split orelse m.n_layers;
        var sample_li: ?usize = null;
        var count_layers: u32 = 0;
        for (0..@min(cap_layers, m.n_layers)) |li| {
            if (m.layers[li].wo_b.w.ctx != null) {
                if (sample_li == null) sample_li = li;
                count_layers += 1;
            }
        }
        const first_li = sample_li orelse return null;
        const ly0 = &m.layers[first_li];
        if (ly0.wo_a.ext != null or ly0.wo_b.ext != null or ly0.shared[2].ext != null) return null;

        const woa0 = try denseHostF32(m.s, &ly0.wo_a);
        const woa_sh = mlx.getShape(woa0.arr);
        if (woa_sh.len != 3) {
            _ = mlx.mlx_array_free(woa0.arr);
            return null;
        }
        const og: usize = @intCast(woa_sh[0]);
        const wo_out_g: usize = @intCast(woa_sh[1]);
        const wo_in_g: usize = @intCast(woa_sh[2]);
        _ = mlx.mlx_array_free(woa0.arr);

        const wob0 = try denseHostF32(m.s, &ly0.wo_b);
        _ = mlx.mlx_array_free(wob0.arr);
        const hidden = wob0.rows;
        if (wob0.cols != og * wo_out_g or hidden != m.cfg.hidden_size) return null;

        const sdn0 = try denseHostF32(m.s, &ly0.shared[2]);
        _ = mlx.mlx_array_free(sdn0.arr);
        const inter = sdn0.cols;
        if (sdn0.rows != hidden or inter == 0) return null;

        var ok_init = false;
        const io = std.Io.Threaded.global_single_threaded.io();
        const self = try gpa.create(AneTrunk);
        const proc_map = gpa.alloc(i32, cap_layers) catch |e| {
            gpa.destroy(self);
            return e;
        };
        @memset(proc_map, -1);

        self.* = .{
            .gpa = gpa,
            .ane = ane,
            .io = io,
            .n_dies = n_dies,
            .hidden = hidden,
            .inter = inter,
            .og = og,
            .wo_in_g = wo_in_g,
            .wo_out_g = wo_out_g,
            .proc_map = proc_map,
            .n_procs = count_layers,
            .units = .{
                .{ .ane = ane, .io = io, .die = 1 },
                .{ .ane = ane, .io = io, .die = 2 },
            },
            .pool = .{ .io = io },
        };
        defer if (!ok_init) self.deinit();

        self.wo_out_arr = try allocWiredBf16(m.s, 2 * @as(usize, HALF_DIE_ROWS), hidden);
        self.sh_out_arr[0] = try allocWiredBf16(m.s, SHARED_ROWS, hidden);
        self.sh_out_arr[1] = try allocWiredBf16(m.s, SHARED_ROWS, hidden);

        const sh_bank0 = ane.bank_create(ane.ctx) orelse return null;
        var sh_bank0_live = true;
        defer if (sh_bank0_live) ane.bank_free(ane.ctx, sh_bank0);
        const sh_bank1 = if (n_dies > 1) (ane.bank_create(ane.ctx) orelse return null) else null;
        var sh_bank1_live = (sh_bank1 != null);
        defer if (sh_bank1_live) ane.bank_free(ane.ctx, sh_bank1.?);

        const wo_in_total = og * wo_in_g;
        const wo_mid_total = og * wo_out_g;
        var wo_blob = try mil.Blob.init(gpa, count_layers * (wo_mid_total * wo_in_g + hidden * wo_mid_total + 16384));
        defer wo_blob.deinit();
        var wo_builder = try mil.Builder.init(gpa, &wo_blob);
        defer wo_builder.deinit();

        var err: [512]u8 = @splat(0);
        var proc_idx: u32 = 0;
        const t_start = std.Io.Timestamp.now(io, .awake);

        for (0..@min(cap_layers, m.n_layers)) |li| {
            if (m.layers[li].wo_b.w.ctx == null) continue;
            const ly = &m.layers[li];

            {
                var gate_q: QuantRows = undefined;
                var up_q: QuantRows = undefined;
                if (ly.shared_gu) |*gu| {
                    const sgu = try denseHostF32(m.s, gu);
                    defer _ = mlx.mlx_array_free(sgu.arr);
                    gate_q = try quantizeMatrix(gpa, sgu.ptr[0 .. inter * hidden], inter, hidden);
                    errdefer gate_q.deinit(gpa);
                    up_q = try quantizeMatrix(gpa, sgu.ptr[inter * hidden .. 2 * inter * hidden], inter, hidden);
                } else {
                    const sg = try denseHostF32(m.s, &ly.shared[0]);
                    defer _ = mlx.mlx_array_free(sg.arr);
                    gate_q = try quantizeMatrix(gpa, sg.ptr[0 .. inter * hidden], inter, hidden);
                    errdefer gate_q.deinit(gpa);
                    const su = try denseHostF32(m.s, &ly.shared[1]);
                    defer _ = mlx.mlx_array_free(su.arr);
                    up_q = try quantizeMatrix(gpa, su.ptr[0 .. inter * hidden], inter, hidden);
                }
                defer gate_q.deinit(gpa);
                defer up_q.deinit(gpa);

                const sdn = try denseHostF32(m.s, &ly.shared[2]);
                defer _ = mlx.mlx_array_free(sdn.arr);
                const down_q = try quantizeMatrix(gpa, sdn.ptr[0 .. hidden * inter], hidden, inter);
                defer down_q.deinit(gpa);

                const p0 = ane.bank_add_swiglu(ane.ctx, sh_bank0, @intCast(hidden), @intCast(inter), HALF_DIE_ROWS, gate_q.codes.ptr, gate_q.scales.ptr, up_q.codes.ptr, up_q.scales.ptr, down_q.codes.ptr, down_q.scales.ptr, m.cfg.dsv4_swiglu_limit, &err, err.len);
                const p1 = if (sh_bank1) |sb1| ane.bank_add_swiglu(ane.ctx, sb1, @intCast(hidden), @intCast(inter), HALF_DIE_ROWS, gate_q.codes.ptr, gate_q.scales.ptr, up_q.codes.ptr, up_q.scales.ptr, down_q.codes.ptr, down_q.scales.ptr, m.cfg.dsv4_swiglu_limit, &err, err.len) else p0;
                if (p0 < 0 or p1 < 0 or @as(u32, @intCast(p0)) != proc_idx) {
                    log.warn("[ane] deepseek_v41 shared bank_add_swiglu failed on layer {d}: {s}\n", .{ li, std.mem.sliceTo(&err, 0) });
                    return null;
                }
            }

            {
                const woa = try denseHostF32(m.s, &ly.wo_a);
                defer _ = mlx.mlx_array_free(woa.arr);
                const q_woa = try quantizeMatrix(gpa, woa.ptr[0 .. wo_mid_total * wo_in_g], wo_mid_total, wo_in_g);
                defer q_woa.deinit(gpa);

                const wob = try denseHostF32(m.s, &ly.wo_b);
                defer _ = mlx.mlx_array_free(wob.arr);
                const q_wob = try quantizeMatrix(gpa, wob.ptr[0 .. hidden * wo_mid_total], hidden, wo_mid_total);
                defer q_wob.deinit(gpa);

                const wa_codes = try wo_blob.add(.int8, q_woa.codes.len);
                @memcpy(wo_blob.data(wa_codes), std.mem.sliceAsBytes(q_woa.codes));
                const wa_scales = try wo_blob.addF16(q_woa.scales);

                const wb_codes = try wo_blob.add(.int8, q_wob.codes.len);
                @memcpy(wo_blob.data(wb_codes), std.mem.sliceAsBytes(q_wob.codes));
                const wb_scales = try wo_blob.addF16(q_wob.scales);

                var fn_buf: [32]u8 = undefined;
                const fn_name = try std.fmt.bufPrint(&fn_buf, "procedure{d:0>3}", .{proc_idx});
                var in_vars: [1]mil.Var = undefined;
                try wo_builder.begin(fn_name, &.{.{
                    .name = "x0",
                    .shape = mil.Shape.of(&.{ 1, @intCast(wo_in_total), 1, HALF_DIE_ROWS }),
                }}, &in_vars);
                const wa_var = try wo_builder.weight(.{
                    .out = @intCast(wo_mid_total),
                    .in = @intCast(wo_in_g),
                    .codes = wa_codes,
                    .scales = wa_scales,
                    .groups = @intCast(og),
                });
                const wb_var = try wo_builder.weight(.{
                    .out = @intCast(hidden),
                    .in = @intCast(wo_mid_total),
                    .codes = wb_codes,
                    .scales = wb_scales,
                    .groups = 1,
                });
                const h_mid = try wo_builder.conv(in_vars[0], wa_var, @intCast(og));
                const y_out = try wo_builder.named(try wo_builder.conv(h_mid, wb_var, 1), "y");
                try wo_builder.end(&.{y_out});
            }

            self.proc_map[li] = @intCast(proc_idx);
            proc_idx += 1;
        }

        for (0..n_dies) |ui| {
            const u = &self.units[ui];
            u.sh_in = ane.plane_create(ane.ctx, hidden * HALF_DIE_ROWS * 2) orelse return null;
            u.sh_out = ane.plane_create(ane.ctx, hidden * HALF_DIE_ROWS * 2) orelse return null;
            u.wo_in_ok = ane.surface_create(ane.ctx, wo_in_total * HALF_DIE_ROWS * 2, &u.wo_in);
            u.wo_out_ok = ane.surface_create(ane.ctx, hidden * HALF_DIE_ROWS * 2, &u.wo_out);
            if (!u.wo_in_ok or !u.wo_out_ok) return null;

            const sh_name: [*:0]const u8 = if (ui == 0) "dsv41_sh3_d1" else "dsv41_sh3_d2";
            const sb = if (ui == 0) blk: {
                sh_bank0_live = false;
                break :blk sh_bank0;
            } else blk: {
                sh_bank1_live = false;
                break :blk sh_bank1.?;
            };
            u.sh_prog = ane.bank_finish(ane.ctx, sb, sh_name, @intCast(u.die), u.sh_in, u.sh_out, &err, err.len) orelse {
                log.warn("[ane] deepseek_v41 shared bank_finish failed: {s}\n", .{std.mem.sliceTo(&err, 0)});
                return null;
            };
        }

        const wo_mil = try wo_builder.finish();
        const blob_bytes = wo_blob.bytes.items;
        const w_malloc = std.c.malloc(@max(blob_bytes.len, 1)) orelse return error.OutOfMemory;
        @memcpy(@as([*]u8, @ptrCast(w_malloc))[0..blob_bytes.len], blob_bytes);
        const dies = [_]u32{ 1, 2 };
        self.wo_prog = ane.program_create(ane.ctx, "dsv41_woab3", wo_mil.ptr, w_malloc, blob_bytes.len, @intCast(n_dies), &dies, &err, err.len) orelse {
            log.warn("[ane] deepseek_v41 wo_ab program_create failed: {s}\n", .{std.mem.sliceTo(&err, 0)});
            return null;
        };

        for (0..n_dies) |ui| {
            const u = &self.units[ui];
            u.wo_reqs = try gpa.alloc(?*abi.AneRequest, proc_idx);
            @memset(u.wo_reqs, null);
            const in_surfs = [_]?*abi.AneSurface{u.wo_in.surface};
            const out_surfs = [_]?*abi.AneSurface{u.wo_out.surface};
            for (0..proc_idx) |pi| {
                var fn_buf: [32]u8 = undefined;
                const fn_name = try std.fmt.bufPrintSentinel(&fn_buf, "procedure{d:0>3}", .{pi}, 0);
                const real_proc = ane.program_procedure(ane.ctx, self.wo_prog.?, fn_name.ptr);
                if (real_proc < 0) return null;
                u.wo_reqs[pi] = ane.request_create(ane.ctx, self.wo_prog.?, @intCast(ui), @intCast(real_proc), &in_surfs, 1, &out_surfs, 1, &err, err.len) orelse {
                    log.warn("[ane] deepseek_v41 wo_ab request_create failed: {s}\n", .{std.mem.sliceTo(&err, 0)});
                    return null;
                };
            }
            u.thread = try std.Thread.spawn(.{}, AneUnit.evalLoop, .{u});
        }

        try self.pool.start(gpa);

        const secs = @as(f64, @floatFromInt(@as(u64, @intCast(t_start.untilNow(io, .awake).nanoseconds)))) / 1e9;
        log.info("[ane] deepseek_v41 ANE trunk offload ready ({d} encoder layers, {d}x{d} rows, {d:.2}s)\n", .{
            proc_idx, n_dies, HALF_DIE_ROWS, secs,
        });
        ok_init = true;
        return self;
    }

    pub fn deinit(self: *AneTrunk) void {
        const gpa = self.gpa;
        self.pool.deinit();
        for (&self.units) |*u| u.deinit(gpa);
        if (self.wo_prog) |p| self.ane.program_free(self.ane.ctx, p);
        if (self.wo_out_arr.ctx != null) _ = mlx.mlx_array_free(self.wo_out_arr);
        for (&self.sh_out_arr) |*a| if (a.ctx != null) {
            _ = mlx.mlx_array_free(a.*);
        };
        gpa.free(self.proc_map);
        gpa.destroy(self);
    }

    pub fn procOf(self: *const AneTrunk, li: usize) ?u32 {
        if (li >= self.proc_map.len) return null;
        const p = self.proc_map[li];
        return if (p >= 0) @intCast(p) else null;
    }

    pub fn coversTpPipe(self: *const AneTrunk, li: usize, total_L: usize, half0_spans: usize, n_spans: usize, span: usize) bool {
        if (self.procOf(li) == null) return false;
        const half0_L = @min(total_L, half0_spans * span);
        const half1_L = total_L - half0_L;
        const max_half = @as(usize, HALF_DIE_ROWS) * self.n_dies;
        if (half0_L == 0 or half1_L == 0 or half0_spans > MAX_SPANS_HALF or n_spans < half0_spans or n_spans - half0_spans > MAX_SPANS_HALF) return false;
        if (half0_L <= max_half and half1_L <= max_half) return true;
        // A merged prompt tail can put one additional span on each half. The GPU
        // projects the excess first-half span; the shared expert runs in bounded batches.
        return self.n_dies == 2 and span == d.SPAN and half0_L == max_half + span and
            half1_L <= max_half + span and total_L <= SHARED_ROWS;
    }

    pub fn kickWoAb(self: *AneTrunk, proc: u32, spans: []const A, half_rows: usize) !bool {
        if (half_rows > self.n_dies * HALF_DIE_ROWS) return false;
        if (spans.len == 0 or spans.len > MAX_SPANS_HALF) return false;
        const dt = mlx.mlx_array_dtype(spans[0]);
        if (dt != .bfloat16 and dt != .float16) return false;

        var ptrs: [MAX_SPANS_HALF][*]const u16 = undefined;
        var lens: [MAX_SPANS_HALF]usize = @splat(0);
        var sum_rows: usize = 0;
        for (spans, 0..) |sp_arr, i| {
            const sh = mlx.getShape(sp_arr);
            if (sh.len != 3 or sh[0] != @as(c_int, @intCast(self.og)) or sh[2] != @as(c_int, @intCast(self.wo_in_g))) return false;
            if (mlx.mlx_array_dtype(sp_arr) != dt) return false;
            const sl: usize = @intCast(sh[1]);
            lens[i] = sl;
            sum_rows += sl;
            ptrs[i] = if (dt == .bfloat16)
                @ptrCast(mlx.mlx_array_data_bfloat16(sp_arr) orelse return false)
            else
                @ptrCast(mlx.mlx_array_data_float16(sp_arr) orelse return false);
        }
        if (sum_rows != half_rows) return false;

        const die_r: usize = HALF_DIE_ROWS;
        const rows0 = @min(half_rows, die_r);
        const rows1 = half_rows - rows0;
        const dst0: [*]f16 = @ptrCast(@alignCast(self.units[0].wo_in.base));
        const dst1: ?[*]f16 = if (rows1 > 0) @ptrCast(@alignCast(self.units[1].wo_in.base)) else null;

        self.pool.run(.{ .pack_wo = .{
            .ptrs = ptrs,
            .lens = lens,
            .n_spans = spans.len,
            .og = self.og,
            .g_dim = self.wo_in_g,
            .is_bf16 = (dt == .bfloat16),
            .dst0 = dst0,
            .rows0 = rows0,
            .dst1 = dst1,
            .rows1 = rows1,
            .r_plane = die_r,
        } });

        self.units[0].enqueue(.{ .kind = .woab, .proc = proc });
        if (rows1 > 0) self.units[1].enqueue(.{ .kind = .woab, .proc = proc });
        return true;
    }

    pub fn readWoAb(self: *AneTrunk, sc: *d.Scope, half_rows: usize) !A {
        if (half_rows > self.n_dies * HALF_DIE_ROWS) return error.AneEvalFailed;
        const die_r: usize = HALF_DIE_ROWS;
        const rows0 = @min(half_rows, die_r);
        const rows1 = half_rows - rows0;
        const out0: [*]const f16 = @ptrCast(@alignCast(self.units[0].wo_out.base));
        const out1: ?[*]const f16 = if (rows1 > 0) @ptrCast(@alignCast(self.units[1].wo_out.base)) else null;
        const arr = self.wo_out_arr;
        const dst_bf: [*]u16 = @ptrCast(@constCast(mlx.mlx_array_data_bfloat16(arr).?));

        self.pool.run(.{ .unpack_2d = .{
            .src0 = out0,
            .rows0 = rows0,
            .src1 = out1,
            .rows1 = rows1,
            .r_plane = die_r,
            .cols = self.hidden,
            .dst = dst_bf,
        } });

        return if (half_rows < 2 * die_r) try cpuSliceRows(sc, arr, 0, half_rows, self.hidden) else arr;
    }

    pub fn nextSharedSlot(self: *AneTrunk) usize {
        const s = self.sh_ping;
        self.sh_ping ^= 1;
        return s;
    }

    pub fn kickSharedPtr(self: *AneTrunk, proc: u32, base_ptr: [*]const u16, row_offset: usize, half_rows: usize) bool {
        if (half_rows > self.n_dies * HALF_DIE_ROWS) return false;
        const ptr = base_ptr + row_offset * self.hidden;
        const die_r: usize = HALF_DIE_ROWS;
        const rows0 = @min(half_rows, die_r);
        const rows1 = half_rows - rows0;
        const dst0 = self.ane.plane_base(self.ane.ctx, self.units[0].sh_in.?) orelse return false;
        const dst1: ?[*]f16 = if (rows1 > 0) (self.ane.plane_base(self.ane.ctx, self.units[1].sh_in.?) orelse return false) else null;

        self.pool.run(.{ .pack_2d = .{
            .src = ptr,
            .cols = self.hidden,
            .is_bf16 = true,
            .dst0 = dst0,
            .rows0 = rows0,
            .dst1 = dst1,
            .rows1 = rows1,
            .r_plane = die_r,
        } });

        self.units[0].enqueue(.{ .kind = .sh, .proc = proc });
        if (rows1 > 0) self.units[1].enqueue(.{ .kind = .sh, .proc = proc });
        return true;
    }

    pub fn unpackSharedPart(self: *AneTrunk, slot: usize, row_offset: usize, half_rows: usize) bool {
        if (half_rows > self.n_dies * HALF_DIE_ROWS or row_offset > SHARED_ROWS - half_rows) return false;
        const die_r: usize = HALF_DIE_ROWS;
        const rows0 = @min(half_rows, die_r);
        const rows1 = half_rows - rows0;
        const out0 = self.ane.plane_base(self.ane.ctx, self.units[0].sh_out.?) orelse return false;
        const out1: ?[*]const f16 = if (rows1 > 0) (self.ane.plane_base(self.ane.ctx, self.units[1].sh_out.?) orelse return false) else null;
        const dst_bf: [*]u16 = @ptrCast(@constCast(mlx.mlx_array_data_bfloat16(self.sh_out_arr[slot]) orelse return false));

        self.pool.run(.{ .unpack_2d = .{
            .src0 = out0,
            .rows0 = rows0,
            .src1 = out1,
            .rows1 = rows1,
            .r_plane = die_r,
            .cols = self.hidden,
            .dst = dst_bf + row_offset * self.hidden,
        } });
        return true;
    }

    pub fn sharedHalf(self: *AneTrunk, sc: *d.Scope, slot: usize, row_offset: usize, half_rows: usize) !A {
        return try cpuSliceRows(sc, self.sh_out_arr[slot], row_offset, row_offset + half_rows, self.hidden);
    }

    pub fn waitUnits(self: *AneTrunk, half_rows: usize) bool {
        const ok0 = self.units[0].waitIdle();
        const ok1 = if (half_rows > HALF_DIE_ROWS) self.units[1].waitIdle() else true;
        return ok0 and ok1;
    }
};

test "dsv41 ANE shared planes preserve row order, rounding and padding across dies" {
    const a = std.testing.allocator;
    const width = 5120;
    const height = 128;
    const rows = height + 13;
    const x = try a.alloc(u16, rows * width);
    defer a.free(x);
    const y = try a.alloc(u16, x.len);
    defer a.free(y);
    const planes = try a.alloc(f16, 2 * height * width);
    defer a.free(planes);
    for (x, 0..) |*v, i| v.* = @intCast(0x3a00 + (i * 17 + i / width) % 1500);
    @memset(planes, -1);
    const second = planes.ptr + height * width;
    for (0..4) |tid| CopyPool.execSlice(.{ .pack_2d = .{
        .src = x.ptr,
        .cols = width,
        .is_bf16 = true,
        .dst0 = planes.ptr,
        .rows0 = height,
        .dst1 = second,
        .rows1 = rows - height,
        .r_plane = height,
    } }, tid, 4);
    for (0..2 * height) |r| for (0..width) |c| {
        const i = (r / height * width + c) * height + r % height;
        const want: f16 = if (r < rows) @floatCast(@as(f32, @bitCast(@as(u32, x[r * width + c]) << 16))) else 0;
        try std.testing.expectEqual(want, planes[i]);
        planes[i] = @bitCast(@as(u16, @intCast(0x3800 + (r * 7 + c) % 1024)));
    };
    for (0..4) |tid| CopyPool.execSlice(.{ .unpack_2d = .{
        .src0 = planes.ptr,
        .rows0 = height,
        .src1 = second,
        .rows1 = rows - height,
        .r_plane = height,
        .cols = width,
        .dst = y.ptr,
    } }, tid, 4);
    for (y, 0..) |v, i| {
        const r = i / width;
        const c = i % width;
        const f: f32 = planes[(r / height * width + c) * height + r % height];
        const bits: u32 = @bitCast(f);
        const expected: u16 = @truncate((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
        try std.testing.expectEqual(expected, v);
    }
}

test "dsv41 ANE grouped projection packs partial spans across the die boundary" {
    const a = std.testing.allocator;
    const width = 4096;
    const groups = 2;
    const height = 24;
    const lens = [_]usize{ 16, 21 };
    const x = try a.alloc(u16, groups * width * (lens[0] + lens[1]));
    defer a.free(x);
    for (x, 0..) |*v, i| v.* = @intCast(0x3000 + (i * 17 + i / width) % 1500);
    const planes = try a.alloc(f16, 2 * groups * width * height);
    defer a.free(planes);
    @memset(planes, -1);
    var ptrs: [MAX_SPANS_HALF][*]const u16 = undefined;
    ptrs[0] = x.ptr;
    ptrs[1] = x.ptr + groups * width * lens[0];
    var lengths: [MAX_SPANS_HALF]usize = @splat(0);
    @memcpy(lengths[0..2], &lens);
    for (0..4) |tid| CopyPool.execSlice(.{ .pack_wo = .{
        .ptrs = ptrs,
        .lens = lengths,
        .n_spans = 2,
        .og = groups,
        .g_dim = width,
        .is_bf16 = false,
        .dst0 = planes.ptr,
        .rows0 = height,
        .dst1 = planes.ptr + groups * width * height,
        .rows1 = lens[0] + lens[1] - height,
        .r_plane = height,
    } }, tid, 4);
    for (0..2 * height) |r| for (0..groups * width) |c| {
        const span: usize = @intFromBool(r >= lens[0]);
        const local = r - span * lens[0];
        const want: u16 = if (local < lens[span]) ptrs[span][((c / width) * lens[span] + local) * width + c % width] else 0;
        const got = planes[(r / height * groups * width + c) * height + r % height];
        try std.testing.expectEqual(want, @as(u16, @bitCast(got)));
    };
}

test "dsv41 ANE merged tail fits two dies without widening an ANE invocation" {
    var map = [_]i32{0};
    var trunk: AneTrunk = undefined;
    trunk.proc_map = &map;
    trunk.n_dies = 2;
    for ([_]usize{ 8192, 8193, 8253, 8448, 8449, 8703 }) |rows| {
        const n = (rows + 255) / 256;
        try std.testing.expect(trunk.coversTpPipe(0, rows, (n + 1) / 2, n, 256));
    }
    // Refuse oversized requests before touching a plane or an MLX buffer.
    const unused = [_]u16{0};
    try std.testing.expect(!trunk.kickSharedPtr(0, &unused, 0, 4097));
    try std.testing.expect(!trunk.unpackSharedPart(0, 8192, 513));
    try std.testing.expect(!trunk.coversTpPipe(0, 8705, 18, 35, 256));
    try std.testing.expect(!trunk.coversTpPipe(0, 8253, 9, 17, 512));
    try std.testing.expect(!trunk.coversTpPipe(1, 8253, 17, 33, 256));
    trunk.n_dies = 1;
    try std.testing.expect(!trunk.coversTpPipe(0, 8253, 17, 33, 256));
}
