//! Apple AMX (`Accelerate` `BNNSMatMul` BF16 -> F32 -> BF16) asynchronous work-stealing co-executor
//! for wide MXFP4 MoE and MXFP8 `wq_b`/Engram prefill, using L2-tiled `NB_TILE = 256` blocks and
//! ARM64 NEON `tbl` dequantization scaled to the host CPU count.

const std = @import("std");
const builtin = @import("builtin");
const mlx = @import("../../../mlx/ffi.zig");

const A = mlx.mlx_array;

pub const N_WORKERS: usize = 16;
pub const CHUNK_M: usize = 256;
pub const NB_TILE: usize = 256;
pub const WQB_MAX_ROWS: usize = 4096;
pub const WQB0_MAX_ROWS: usize = 1536;
pub const WQB_MB_TILE: usize = 256;
pub const MAX_K: usize = 5120;
pub const MAX_WQB_K: usize = 6144;
pub const MAX_INTER: usize = 2304;
pub const GPU_CAP_PAIRS: usize = 49152;
pub const TAIL_CAP_PAIRS: usize = 20480;
pub const MAX_WORK_ITEMS: usize = 512;
pub const MAX_EXPERTS: usize = 512;
pub const MAX_TILES: usize = 4096;
pub const MAX_TOTAL_PAIRS: usize = 65536;

const BNNSNDArrayDescriptor = extern struct {
    flags: u32 = 0,
    layout: u32 = 0x20000, // BNNSDataLayoutRowMajorMatrix
    size: [8]usize = @splat(0),
    stride: [8]usize = @splat(0),
    data: ?*anyopaque = null,
    data_type: u32 = 0,
    table_data: ?*anyopaque = null,
    table_data_type: u32 = 0,
    data_scale: f32 = 1.0,
    data_bias: f32 = 0.0,
};

const BNNSFilterParameters = extern struct {
    flags: u32 = 0x1, // BNNSFlagsUseClientPtr
    n_threads: usize = 1,
    alloc_memory: ?*const anyopaque = null,
    free_memory: ?*const anyopaque = null,
};

const BNNS_BF16: u32 = 0x18010;
const BNNS_F32: u32 = 0x10020;

comptime {
    if (builtin.os.tag.isDarwin()) {
        std.debug.assert(@sizeOf(BNNSNDArrayDescriptor) == 176);
        std.debug.assert(@sizeOf(BNNSFilterParameters) == 32);
    }
}

const BnnsMatMulFn = *const fn (
    transA: bool,
    transB: bool,
    alpha: f32,
    inputA: *const BNNSNDArrayDescriptor,
    inputB: *const BNNSNDArrayDescriptor,
    output: *BNNSNDArrayDescriptor,
    workspace: ?*anyopaque,
    filter_params: ?*const BNNSFilterParameters,
) callconv(.c) c_int;

fn pinUserInteractiveQos() void {
    if (comptime !builtin.os.tag.isDarwin()) return;
    const QosFn = *const fn (c_uint, c_int) callconv(.c) c_int;
    const rtld_default: *anyopaque = @ptrFromInt(@as(usize, @bitCast(@as(isize, -2))));
    if (std.c.dlsym(rtld_default, "pthread_set_qos_class_self_np")) |sym| {
        const f: QosFn = @ptrCast(@alignCast(sym));
        _ = f(0x21, 0);
    }
}

fn resolveBnnsMatMul() ?BnnsMatMulFn {
    if (comptime !builtin.os.tag.isDarwin()) return null;
    const rtld_default: *anyopaque = @ptrFromInt(@as(usize, @bitCast(@as(isize, -2))));
    if (std.c.dlsym(rtld_default, "BNNSMatMul")) |sym| return @ptrCast(@alignCast(sym));
    for ([_][*:0]const u8{
        "/System/Library/Frameworks/Accelerate.framework/Frameworks/vecLib.framework/libBNNS.dylib",
        "/System/Library/Frameworks/Accelerate.framework/Frameworks/vecLib.framework/vecLib",
        "/System/Library/Frameworks/Accelerate.framework/Accelerate",
    }) |path| {
        if (std.c.dlopen(path, .{ .LAZY = true })) |h| {
            if (std.c.dlsym(h, "BNNSMatMul")) |sym| return @ptrCast(@alignCast(sym));
        }
    }
    return null;
}

inline fn f32ToBf16(f: f32) u16 {
    const u: u32 = @bitCast(f);
    if ((u & 0x7FFFFFFF) > 0x7F800000) return @truncate((u >> 16) | 0x0040);
    return @truncate((u + 0x7FFF + ((u >> 16) & 1)) >> 16);
}

inline fn bf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

inline fn f32ToBf16Vec8(f: @Vector(8, f32)) @Vector(8, u16) {
    const u: @Vector(8, u32) = @bitCast(f);
    const sh16: @Vector(8, u5) = @splat(16);
    const is_nan = (u & @as(@Vector(8, u32), @splat(0x7FFFFFFF))) > @as(@Vector(8, u32), @splat(0x7F800000));
    const nan_bf: @Vector(8, u16) = @truncate((u >> sh16) | @as(@Vector(8, u32), @splat(0x0040)));
    const rnd = u + @as(@Vector(8, u32), @splat(0x7FFF)) + ((u >> sh16) & @as(@Vector(8, u32), @splat(1)));
    const norm_bf: @Vector(8, u16) = @truncate(rnd >> sh16);
    return @select(u16, is_nan, nan_bf, norm_bf);
}

inline fn bf16ToF32Vec8(b: @Vector(8, u16)) @Vector(8, f32) {
    const u: @Vector(8, u32) = b;
    return @bitCast(u << @as(@Vector(8, u5), @splat(16)));
}

fn e8m0Scale(code: u8) f32 {
    const bits: u32 = if (code == 0) 0x400000 else if (code == 0xFF) 0x7FC00000 else (@as(u32, code) << 23);
    return @bitCast(bits);
}

const E2M1_VALS = [16]f32{
    0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
};

inline fn tbl16(tbl: @Vector(16, u8), idx: @Vector(16, u8)) @Vector(16, u8) {
    if (comptime builtin.cpu.arch == .aarch64) {
        return asm ("tbl %[out].16b, { %[tab].16b }, %[idx].16b"
            : [out] "=w" (-> @Vector(16, u8)),
            : [tab] "w" (tbl),
              [idx] "w" (idx),
        );
    } else {
        const t: [16]u8 = tbl;
        const ix: [16]u8 = idx;
        var r: [16]u8 = undefined;
        inline for (0..16) |k| r[k] = if (ix[k] < 16) t[ix[k]] else 0;
        return r;
    }
}

fn dequantMxfp4RowsNeon(
    lut_lo: *const [256][16]u8,
    lut_hi: *const [256][16]u8,
    wp: [*]const u8,
    sp: [*]const u8,
    dst: [*]u16,
    n_rows: usize,
    k_cols: usize,
) void {
    const n_groups = k_cols / 32;
    const row_bytes = k_cols / 2;
    const mask0f: @Vector(16, u8) = @splat(0x0F);
    const sh4: @Vector(16, u3) = @splat(4);
    for (0..n_rows) |r| {
        const w_row = wp + r * row_bytes;
        const s_row = sp + r * n_groups;
        const d_bytes: [*]u8 = @ptrCast(dst + r * k_cols);
        for (0..n_groups) |g| {
            const sc = s_row[g];
            const t_lo: @Vector(16, u8) = lut_lo[sc];
            const t_hi: @Vector(16, u8) = lut_hi[sc];
            const raw: @Vector(16, u8) = (w_row + g * 16)[0..16].*;
            const evn = raw & mask0f;
            const odd = raw >> sh4;
            const nib0 = @shuffle(u8, evn, odd, [16]i32{ 0, -1, 1, -2, 2, -3, 3, -4, 4, -5, 5, -6, 6, -7, 7, -8 });
            const nib1 = @shuffle(u8, evn, odd, [16]i32{ 8, -9, 9, -10, 10, -11, 11, -12, 12, -13, 13, -14, 14, -15, 15, -16 });
            const lo0 = tbl16(t_lo, nib0);
            const hi0 = tbl16(t_hi, nib0);
            const lo1 = tbl16(t_lo, nib1);
            const hi1 = tbl16(t_hi, nib1);
            const out_g = d_bytes + g * 64;
            out_g[0..16].* = @shuffle(u8, lo0, hi0, [16]i32{ 0, -1, 1, -2, 2, -3, 3, -4, 4, -5, 5, -6, 6, -7, 7, -8 });
            out_g[16..32].* = @shuffle(u8, lo0, hi0, [16]i32{ 8, -9, 9, -10, 10, -11, 11, -12, 12, -13, 13, -14, 14, -15, 15, -16 });
            out_g[32..48].* = @shuffle(u8, lo1, hi1, [16]i32{ 0, -1, 1, -2, 2, -3, 3, -4, 4, -5, 5, -6, 6, -7, 7, -8 });
            out_g[48..64].* = @shuffle(u8, lo1, hi1, [16]i32{ 8, -9, 9, -10, 10, -11, 11, -12, 12, -13, 13, -14, 14, -15, 15, -16 });
        }
    }
}

fn dequantMxfp8RowsNeon(wp: [*]const u8, sp: [*]const u8, dst: [*]u16, n_rows: usize, k_cols: usize) void {
    const n_groups = k_cols / 32;
    const m7f: @Vector(8, u16) = @splat(0x007F);
    const m80: @Vector(8, u16) = @splat(0x0080);
    const sh7: @Vector(8, u4) = @splat(7);
    const sh8: @Vector(8, u4) = @splat(8);
    const c256: @Vector(8, f16) = @splat(@as(f16, 256.0));
    const c7fff: @Vector(8, u32) = @splat(0x7FFF);
    const c1: @Vector(8, u32) = @splat(1);
    const sh16: @Vector(8, u5) = @splat(16);
    for (0..n_rows) |r| {
        const wr = wp + r * k_cols;
        const sr = sp + r * n_groups;
        const dr = dst + r * k_cols;
        for (0..n_groups) |g| {
            const sc_v: @Vector(8, f32) = @splat(e8m0Scale(sr[g]));
            inline for (0..4) |sub| {
                const raw8: @Vector(8, u8) = (wr + g * 32 + sub * 8)[0..8].*;
                const u16v: @Vector(8, u16) = raw8;
                const h_bits = ((u16v & m7f) << sh7) | ((u16v & m80) << sh8);
                const h_unscaled: @Vector(8, f16) = @bitCast(h_bits);
                const f_val: @Vector(8, f32) = @as(@Vector(8, f32), @floatCast(h_unscaled * c256)) * sc_v;
                const u_val: @Vector(8, u32) = @bitCast(f_val);
                const rnd = u_val + c7fff + ((u_val >> sh16) & c1);
                const bf_v: @Vector(8, u16) = @truncate(rnd >> sh16);
                (dr + g * 32 + sub * 8)[0..8].* = bf_v;
            }
        }
    }
}

const WorkerScratch = struct {
    w_buf: []u16,
    x_buf: []u16,
    guf_buf: []f32,
    act_buf: []u16,

    fn init(gpa: std.mem.Allocator) !WorkerScratch {
        const w_buf = try gpa.alloc(u16, NB_TILE * MAX_WQB_K);
        errdefer gpa.free(w_buf);
        const x_buf = try gpa.alloc(u16, CHUNK_M * MAX_K);
        errdefer gpa.free(x_buf);
        const guf_buf = try gpa.alloc(f32, CHUNK_M * 2 * MAX_INTER);
        errdefer gpa.free(guf_buf);
        const act_buf = try gpa.alloc(u16, CHUNK_M * MAX_INTER);
        return .{ .w_buf = w_buf, .x_buf = x_buf, .guf_buf = guf_buf, .act_buf = act_buf };
    }

    fn deinit(self: *WorkerScratch, gpa: std.mem.Allocator) void {
        gpa.free(self.w_buf);
        gpa.free(self.x_buf);
        gpa.free(self.guf_buf);
        gpa.free(self.act_buf);
    }
};

const WorkItem = struct {
    exp: u32,
    p_off: u32,
    out_off: u32,
    m_len: u32,

    fn descByLen(_: void, a: WorkItem, b: WorkItem) bool {
        return a.m_len > b.m_len;
    }
};

pub const HotPlan = struct {
    amx_pairs: usize = 0,
    gpu_pairs: usize = 0,
    amx_exps: u32 = 0,
    n_items: u32 = 0,
    bm_gpu: c_int = 32,
    n_tiles: c_int = 0,
    ok_tiles: bool = false,
};

pub const Task = struct {
    x_ptr: [*]const u16,
    rows_ptr: [*]const u32,
    wt_ptr: [*]const f32,
    gu_w: [*]const u8,
    gu_s: [*]const u8,
    dn_w: [*]const u8,
    dn_s: [*]const u8,
    out_ptr: [*]u16,
    k_in: usize,
    inter: usize,
    n_out: usize,
    limit: f32,
};

pub const WqbTask = struct {
    x_ptr: [*]const u16,
    w_ptr: [*]const u8,
    s_ptr: [*]const u8,
    w_bf16_ptr: ?[*]const u16 = null,
    out_ptr: [*]u16,
    m_rows: usize,
    k_in: usize,
    n_out: usize,
};

const AmxJob = union(enum) {
    moe: Task,
    wqb: WqbTask,
};

pub const MoeAmx = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    n_workers: usize,
    bnns_matmul: BnnsMatMulFn,
    lut_lo: *[256][16]u8,
    lut_hi: *[256][16]u8,
    sigtab: *[65536]f32,
    scratch: []WorkerScratch,
    dn_tail_arr: [2]A,
    redirect_arr: [2]A,
    tiles_arr: [2]A,
    tcnt_arr: [2]A,
    wqb_out_arr: A = .{ .ctx = null },
    wqb_cols_alloc: usize = 0,
    eng_out_arr: A = .{ .ctx = null },
    eng_cols_alloc: usize = 0,
    ping: u1 = 0,
    n_out_alloc: usize,

    items: [MAX_WORK_ITEMS]WorkItem = undefined,
    n_items: u32 = 0,
    next_item: std.atomic.Value(u32) = .init(0),

    mu: std.Io.Mutex = .init,
    cond: std.Io.Condition = .init,
    done_cond: std.Io.Condition = .init,
    gen: u64 = 0,
    done: u32 = 0,
    failed: bool = false,
    busy_tail: bool = false,
    stop: bool = false,
    job: ?AmxJob = null,
    threads: [N_WORKERS]?std.Thread = @splat(null),

    const ThreadArg = struct { amx: *MoeAmx, wid: usize };

    pub fn init(gpa: std.mem.Allocator, s: mlx.mlx_stream, n_out: usize, max_wqb_cols: usize, max_eng_cols: usize) !?*MoeAmx {
        const bnns_fn = resolveBnnsMatMul() orelse return null;
        if (n_out == 0 or n_out > MAX_K) return null;

        const cpu_count = std.Thread.getCpuCount() catch 8;
        const n_workers: usize = @min(N_WORKERS, @max(2, cpu_count / 2));

        const io = std.Io.Threaded.global_single_threaded.io();
        const self = try gpa.create(MoeAmx);
        errdefer gpa.destroy(self);

        const lut_lo = try gpa.create([256][16]u8);
        errdefer gpa.destroy(lut_lo);
        const lut_hi = try gpa.create([256][16]u8);
        errdefer gpa.destroy(lut_hi);
        for (0..256) |sc_code| {
            const sc = e8m0Scale(@intCast(sc_code));
            for (0..16) |n| {
                const bf = f32ToBf16(E2M1_VALS[n] * sc);
                lut_lo[sc_code][n] = @truncate(bf);
                lut_hi[sc_code][n] = @truncate(bf >> 8);
            }
        }

        const sigtab = try gpa.create([65536]f32);
        errdefer gpa.destroy(sigtab);
        for (0..65536) |i| {
            const x = bf16ToF32(@intCast(i));
            sigtab[i] = 1.0 / (1.0 + @exp(-x));
        }

        const scratch = try gpa.alloc(WorkerScratch, n_workers);
        var built_s: usize = 0;
        errdefer {
            for (0..built_s) |i| scratch[i].deinit(gpa);
            gpa.free(scratch);
        }
        for (0..n_workers) |i| {
            scratch[i] = try WorkerScratch.init(gpa);
            built_s += 1;
        }

        var dn_tail_arr: [2]A = .{ mlx.mlx_array_new(), mlx.mlx_array_new() };
        const sh = [_]c_int{ @intCast(TAIL_CAP_PAIRS), 1, @intCast(n_out) };
        try mlx.check(mlx.mlx_zeros(&dn_tail_arr[0], &sh, 3, .bfloat16, s));
        errdefer _ = mlx.mlx_array_free(dn_tail_arr[0]);
        try mlx.check(mlx.mlx_zeros(&dn_tail_arr[1], &sh, 3, .bfloat16, s));
        errdefer _ = mlx.mlx_array_free(dn_tail_arr[1]);
        try mlx.check(mlx.mlx_array_eval(dn_tail_arr[0]));
        try mlx.check(mlx.mlx_array_eval(dn_tail_arr[1]));

        var redirect_arr: [2]A = .{ mlx.mlx_array_new(), mlx.mlx_array_new() };
        const rsh = [_]c_int{@intCast(MAX_TOTAL_PAIRS)};
        try mlx.check(mlx.mlx_zeros(&redirect_arr[0], &rsh, 1, .uint32, s));
        errdefer _ = mlx.mlx_array_free(redirect_arr[0]);
        try mlx.check(mlx.mlx_zeros(&redirect_arr[1], &rsh, 1, .uint32, s));
        errdefer _ = mlx.mlx_array_free(redirect_arr[1]);
        try mlx.check(mlx.mlx_array_eval(redirect_arr[0]));
        try mlx.check(mlx.mlx_array_eval(redirect_arr[1]));

        var tiles_arr: [2]A = .{ mlx.mlx_array_new(), mlx.mlx_array_new() };
        const tsh = [_]c_int{@intCast(MAX_TILES * 4)};
        try mlx.check(mlx.mlx_zeros(&tiles_arr[0], &tsh, 1, .uint32, s));
        errdefer _ = mlx.mlx_array_free(tiles_arr[0]);
        try mlx.check(mlx.mlx_zeros(&tiles_arr[1], &tsh, 1, .uint32, s));
        errdefer _ = mlx.mlx_array_free(tiles_arr[1]);
        try mlx.check(mlx.mlx_array_eval(tiles_arr[0]));
        try mlx.check(mlx.mlx_array_eval(tiles_arr[1]));

        var tcnt_arr: [2]A = .{ mlx.mlx_array_new(), mlx.mlx_array_new() };
        const csh = [_]c_int{1};
        try mlx.check(mlx.mlx_zeros(&tcnt_arr[0], &csh, 1, .uint32, s));
        errdefer _ = mlx.mlx_array_free(tcnt_arr[0]);
        try mlx.check(mlx.mlx_zeros(&tcnt_arr[1], &csh, 1, .uint32, s));
        errdefer _ = mlx.mlx_array_free(tcnt_arr[1]);
        try mlx.check(mlx.mlx_array_eval(tcnt_arr[0]));
        try mlx.check(mlx.mlx_array_eval(tcnt_arr[1]));

        var wqb_out_arr: A = .{ .ctx = null };
        var wqb_cols_alloc: usize = 0;
        if (max_wqb_cols > 0 and max_wqb_cols <= 32768) {
            wqb_out_arr = mlx.mlx_array_new();
            const wsh = [_]c_int{@intCast(WQB_MAX_ROWS * max_wqb_cols)};
            try mlx.check(mlx.mlx_zeros(&wqb_out_arr, &wsh, 1, .bfloat16, s));
            errdefer _ = mlx.mlx_array_free(wqb_out_arr);
            try mlx.check(mlx.mlx_array_eval(wqb_out_arr));
            wqb_cols_alloc = max_wqb_cols;
        }
        errdefer if (wqb_out_arr.ctx != null) {
            _ = mlx.mlx_array_free(wqb_out_arr);
        };

        var eng_out_arr: A = .{ .ctx = null };
        var eng_cols_alloc: usize = 0;
        if (n_out >= 2048 and max_eng_cols >= 8192 and max_eng_cols <= 32768) {
            eng_out_arr = mlx.mlx_array_new();
            const esh = [_]c_int{@intCast(WQB_MAX_ROWS * max_eng_cols)};
            try mlx.check(mlx.mlx_zeros(&eng_out_arr, &esh, 1, .bfloat16, s));
            errdefer _ = mlx.mlx_array_free(eng_out_arr);
            try mlx.check(mlx.mlx_array_eval(eng_out_arr));
            eng_cols_alloc = max_eng_cols;
        }
        errdefer if (eng_out_arr.ctx != null) {
            _ = mlx.mlx_array_free(eng_out_arr);
        };

        self.* = .{
            .gpa = gpa,
            .io = io,
            .n_workers = n_workers,
            .bnns_matmul = bnns_fn,
            .lut_lo = lut_lo,
            .lut_hi = lut_hi,
            .sigtab = sigtab,
            .scratch = scratch,
            .dn_tail_arr = dn_tail_arr,
            .redirect_arr = redirect_arr,
            .tiles_arr = tiles_arr,
            .tcnt_arr = tcnt_arr,
            .wqb_out_arr = wqb_out_arr,
            .wqb_cols_alloc = wqb_cols_alloc,
            .eng_out_arr = eng_out_arr,
            .eng_cols_alloc = eng_cols_alloc,
            .n_out_alloc = n_out,
        };

        var spawned: usize = 0;
        errdefer {
            self.mu.lockUncancelable(io);
            self.stop = true;
            self.gen += 1;
            self.cond.broadcast(io);
            self.mu.unlock(io);
            for (0..spawned) |i| if (self.threads[i]) |th| th.join();
        }
        for (0..n_workers) |i| {
            const arg = try gpa.create(ThreadArg);
            errdefer gpa.destroy(arg);
            arg.* = .{ .amx = self, .wid = i };
            self.threads[i] = try std.Thread.spawn(.{}, workerMain, .{ arg, gpa });
            spawned += 1;
        }
        return self;
    }

    pub fn deinit(self: *MoeAmx) void {
        self.waitTail() catch {};
        const gpa = self.gpa;
        self.mu.lockUncancelable(self.io);
        self.stop = true;
        self.gen += 1;
        self.cond.broadcast(self.io);
        self.mu.unlock(self.io);
        for (&self.threads) |*th| if (th.*) |t| {
            t.join();
            th.* = null;
        };
        if (self.eng_out_arr.ctx != null) _ = mlx.mlx_array_free(self.eng_out_arr);
        if (self.wqb_out_arr.ctx != null) _ = mlx.mlx_array_free(self.wqb_out_arr);
        _ = mlx.mlx_array_free(self.tcnt_arr[0]);
        _ = mlx.mlx_array_free(self.tcnt_arr[1]);
        _ = mlx.mlx_array_free(self.tiles_arr[0]);
        _ = mlx.mlx_array_free(self.tiles_arr[1]);
        _ = mlx.mlx_array_free(self.redirect_arr[0]);
        _ = mlx.mlx_array_free(self.redirect_arr[1]);
        _ = mlx.mlx_array_free(self.dn_tail_arr[0]);
        _ = mlx.mlx_array_free(self.dn_tail_arr[1]);
        for (self.scratch) |*ws| ws.deinit(gpa);
        gpa.free(self.scratch);
        gpa.destroy(self.sigtab);
        gpa.destroy(self.lut_hi);
        gpa.destroy(self.lut_lo);
        gpa.destroy(self);
    }

    fn workerMain(arg: *ThreadArg, gpa: std.mem.Allocator) void {
        pinUserInteractiveQos();
        const self = arg.amx;
        const wid = arg.wid;
        gpa.destroy(arg);
        var seen: u64 = 0;
        while (true) {
            self.mu.lockUncancelable(self.io);
            while (self.gen == seen and !self.stop) self.cond.waitUncancelable(self.io, &self.mu);
            if (self.stop) {
                self.mu.unlock(self.io);
                return;
            }
            seen = self.gen;
            const job = self.job.?;
            self.mu.unlock(self.io);

            const ok = switch (job) {
                .moe => |t| self.execStealLoop(t, wid),
                .wqb => |wt| self.execWqbLoop(wt, wid),
            };

            self.mu.lockUncancelable(self.io);
            if (!ok) self.failed = true;
            self.done += 1;
            if (self.done == self.n_workers) self.done_cond.broadcast(self.io);
            self.mu.unlock(self.io);
        }
    }

    pub fn lowerBoundU32(arr: [*]const u32, lo_init: usize, hi_init: usize, target: u32) usize {
        var lo = lo_init;
        var hi = hi_init;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            if (arr[mid] < target) lo = mid + 1 else hi = mid;
        }
        return lo;
    }

    pub fn chooseBmGpu(n_pairs: c_int, n_exp: c_int) c_int {
        if (n_pairs >= n_exp * 160) return 64;
        if (n_pairs >= n_exp * 56) return 48;
        return 32;
    }

    /// Partitions the hottest routed experts (splitting the boundary expert on a 64-pair alignment) onto
    /// the AMX worker pool up to the hardware-scaled pair budget and emits compact GPU tile descriptors.
    pub fn planHotSplitAndTiles(
        self: *MoeAmx,
        slot: usize,
        sidx_ptr: [*]const u32,
        total_p: usize,
        total_e: u32,
        want_amx: bool,
        bm_override: ?c_int,
    ) HotPlan {
        if (total_p == 0 or total_p > MAX_TOTAL_PAIRS or total_e == 0 or total_e > MAX_EXPERTS) {
            return .{};
        }
        const redirect_ptr: [*]u32 = @constCast(mlx.mlx_array_data_uint32(self.redirect_arr[slot]) orelse return .{});
        const tiles_ptr: [*]u32 = @constCast(mlx.mlx_array_data_uint32(self.tiles_arr[slot]) orelse return .{});
        const tcnt_ptr: [*]u32 = @constCast(mlx.mlx_array_data_uint32(self.tcnt_arr[slot]) orelse return .{});

        var exp_lo: [MAX_EXPERTS]u32 = @splat(0);
        var exp_len: [MAX_EXPERTS]u32 = @splat(0);
        var order: [MAX_EXPERTS]u16 = undefined;
        var n_active: usize = 0;
        var p_scan: usize = 0;
        const e_lim: usize = @intCast(total_e);
        for (0..e_lim) |e| {
            const p_end = lowerBoundU32(sidx_ptr, p_scan, total_p, @as(u32, @intCast(e)) + 1);
            const m_e = p_end - p_scan;
            exp_lo[e] = @intCast(p_scan);
            exp_len[e] = @intCast(m_e);
            if (m_e > 0) {
                order[n_active] = @intCast(e);
                n_active += 1;
            }
            p_scan = p_end;
        }
        if (n_active == 0) return .{};

        // Insertion sort active experts descending by token count (n_active <= 384).
        var ii: usize = 1;
        while (ii < n_active) : (ii += 1) {
            const cur_e = order[ii];
            const cur_l = exp_len[cur_e];
            var jj = ii;
            while (jj > 0 and exp_len[order[jj - 1]] < cur_l) : (jj -= 1) {
                order[jj] = order[jj - 1];
            }
            order[jj] = cur_e;
        }

        var amx_cnt: [MAX_EXPERTS]u32 = @splat(0);
        var amx_off: [MAX_EXPERTS]u32 = @splat(0);
        var amx_pairs: usize = 0;
        var amx_exps: u32 = 0;
        var amx_cost: usize = 0;
        var full_amx_exps: usize = 0;
        var item_cnt: usize = 0;

        if (want_amx and total_p >= 2048 and n_active >= 4) {
            const scale_num = @min(total_p, 49152);
            const full_budget = (self.n_workers * 19800) / 16;
            const budget = @max(@as(usize, 1024), (full_budget * scale_num) / 49152);
            const max_pairs = @min(TAIL_CAP_PAIRS, (total_p * 265) / 1000);

            for (order[0..n_active]) |e_u16| {
                if (amx_pairs >= max_pairs) break;
                const e: usize = e_u16;
                const m_e: usize = exp_len[e];
                if (m_e == 0) break;

                const rem_p = max_pairs - amx_pairs;
                var tk_m = @min(m_e, rem_p);
                if (full_amx_exps + 1 >= n_active and tk_m == m_e) {
                    if (m_e > 64) tk_m = m_e - 64 else break;
                }

                var n_chunks = (tk_m + CHUNK_M - 1) / CHUNK_M;
                var add_cost = n_chunks * 80 + tk_m;
                if (amx_cost + add_cost > budget) {
                    const rem_b = if (budget > amx_cost) budget - amx_cost else 0;
                    if (rem_b < 208) break;
                    const full_c = rem_b / (CHUNK_M + 80);
                    const rem_after = rem_b - full_c * (CHUNK_M + 80);
                    const extra_m = if (rem_after > 80) ((rem_after - 80) & ~@as(usize, 63)) else 0;
                    const fit_m = full_c * CHUNK_M + extra_m;
                    tk_m = @min(tk_m, fit_m);
                    if (tk_m < 128) break;
                }

                if (tk_m < m_e) {
                    if (m_e - tk_m < 48 and full_amx_exps + 1 < n_active and amx_pairs + m_e <= TAIL_CAP_PAIRS) {
                        tk_m = m_e;
                    } else {
                        tk_m &= ~@as(usize, 63);
                        if (tk_m < 128) break;
                    }
                }

                n_chunks = (tk_m + CHUNK_M - 1) / CHUNK_M;
                add_cost = n_chunks * 80 + tk_m;
                if (item_cnt + n_chunks > MAX_WORK_ITEMS) break;

                amx_cnt[e] = @intCast(tk_m);
                amx_off[e] = @intCast(amx_pairs);
                const p_base: usize = exp_lo[e];
                var m_off: usize = 0;
                while (m_off < tk_m) : (m_off += CHUNK_M) {
                    const mc = @min(CHUNK_M, tk_m - m_off);
                    self.items[item_cnt] = .{
                        .exp = @intCast(e),
                        .p_off = @intCast(p_base + m_off),
                        .out_off = @intCast(amx_pairs + m_off),
                        .m_len = @intCast(mc),
                    };
                    item_cnt += 1;
                }
                amx_pairs += tk_m;
                amx_cost += add_cost;
                amx_exps += 1;
                if (tk_m == m_e) full_amx_exps += 1 else break;
            }
            if (amx_pairs < 64) {
                amx_cnt = @splat(0);
                amx_pairs = 0;
                amx_exps = 0;
                full_amx_exps = 0;
                item_cnt = 0;
            }
        }

        const gpu_pairs = total_p - amx_pairs;
        const gpu_exps: c_int = @intCast(@max(@as(usize, 1), n_active - full_amx_exps));
        const bm_c: c_int = bm_override orelse chooseBmGpu(@intCast(gpu_pairs), gpu_exps);
        const bm_u: usize = @intCast(bm_c);

        var n_tiles: usize = 0;
        var gpu_emit: usize = 0;
        for (0..e_lim) |e| {
            const p_lo: usize = exp_lo[e];
            const m_e: usize = exp_len[e];
            if (m_e == 0) continue;
            const tk: usize = amx_cnt[e];
            if (tk > 0) {
                const base_out = amx_off[e];
                for (0..tk) |i| {
                    redirect_ptr[p_lo + i] = 0x80000000 | (base_out + @as(u32, @intCast(i)));
                }
            }
            if (tk < m_e) {
                const gpu_m = m_e - tk;
                for (0..gpu_m) |gi| {
                    redirect_ptr[p_lo + tk + gi] = @intCast(gpu_emit + gi);
                }
                var m_off: usize = 0;
                while (m_off < gpu_m) : (m_off += bm_u) {
                    if (n_tiles >= MAX_TILES) return .{};
                    const tr = @min(bm_u, gpu_m - m_off);
                    tiles_ptr[n_tiles * 4 + 0] = @intCast(p_lo + tk + m_off);
                    tiles_ptr[n_tiles * 4 + 1] = @intCast(e);
                    tiles_ptr[n_tiles * 4 + 2] = @intCast(tr);
                    tiles_ptr[n_tiles * 4 + 3] = 0x80000000 | @as(u32, @intCast(gpu_emit + m_off));
                    n_tiles += 1;
                }
                gpu_emit += gpu_m;
            }
        }
        if (n_tiles == 0) return .{};
        tcnt_ptr[0] = @intCast(n_tiles);

        return .{
            .amx_pairs = amx_pairs,
            .gpu_pairs = gpu_pairs,
            .amx_exps = amx_exps,
            .n_items = @intCast(item_cnt),
            .bm_gpu = bm_c,
            .n_tiles = @intCast(n_tiles),
            .ok_tiles = true,
        };
    }

    fn execWqbLoop(self: *MoeAmx, wt: WqbTask, wid: usize) bool {
        if (comptime !builtin.os.tag.isDarwin()) return false;
        const ws = &self.scratch[wid];
        const fp = BNNSFilterParameters{ .flags = 0x1, .n_threads = 1 };
        const total_tiles = self.n_items;
        const s_stride = wt.k_in / 32;

        while (true) {
            const tidx = self.next_item.fetchAdd(1, .monotonic);
            if (tidx >= total_tiles) break;
            const n0: usize = @as(usize, tidx) * NB_TILE;
            const nb = @min(NB_TILE, wt.n_out - n0);
            const b_ptr: [*]const u16 = if (wt.w_bf16_ptr) |wbf|
                wbf + n0 * wt.k_in
            else blk: {
                dequantMxfp8RowsNeon(
                    wt.w_ptr + n0 * wt.k_in,
                    wt.s_ptr + n0 * s_stride,
                    ws.w_buf.ptr,
                    nb,
                    wt.k_in,
                );
                break :blk ws.w_buf.ptr;
            };
            var m0: usize = 0;
            while (m0 < wt.m_rows) : (m0 += WQB_MB_TILE) {
                const mb = @min(WQB_MB_TILE, wt.m_rows - m0);
                const da = BNNSNDArrayDescriptor{
                    .size = .{ wt.k_in, mb, 0, 0, 0, 0, 0, 0 },
                    .stride = .{ 1, wt.k_in, 0, 0, 0, 0, 0, 0 },
                    .data = @ptrCast(@constCast(wt.x_ptr + m0 * wt.k_in)),
                    .data_type = BNNS_BF16,
                };
                const db = BNNSNDArrayDescriptor{
                    .size = .{ wt.k_in, nb, 0, 0, 0, 0, 0, 0 },
                    .stride = .{ 1, wt.k_in, 0, 0, 0, 0, 0, 0 },
                    .data = @ptrCast(@constCast(b_ptr)),
                    .data_type = BNNS_BF16,
                };
                var dc = BNNSNDArrayDescriptor{
                    .size = .{ nb, mb, 0, 0, 0, 0, 0, 0 },
                    .stride = .{ 1, wt.n_out, 0, 0, 0, 0, 0, 0 },
                    .data = @ptrCast(wt.out_ptr + m0 * wt.n_out + n0),
                    .data_type = BNNS_BF16,
                };
                if (self.bnns_matmul(false, true, 1.0, &da, &db, &dc, null, &fp) != 0) return false;
            }
        }
        return true;
    }

    fn execStealLoop(self: *MoeAmx, t: Task, wid: usize) bool {
        if (comptime !builtin.os.tag.isDarwin()) return false;
        const ws = &self.scratch[wid];
        const two_inter = 2 * t.inter;
        const gu_row_w = t.k_in / 2;
        const gu_row_s = t.k_in / 32;
        const dn_row_w = t.inter / 2;
        const dn_row_s = t.inter / 32;
        const fp = BNNSFilterParameters{ .flags = 0x1, .n_threads = 1 };
        const has_limit = t.limit > 0;
        const lim_bf = if (has_limit) bf16ToF32(f32ToBf16(t.limit)) else 0.0;
        const total_items = self.n_items;

        while (true) {
            const idx = self.next_item.fetchAdd(1, .monotonic);
            if (idx >= total_items) break;
            const it = self.items[idx];
            const exp: usize = it.exp;
            const pair_base: usize = it.p_off;
            const m_chunk: usize = it.m_len;

            for (0..m_chunk) |r| {
                const tok: usize = t.rows_ptr[pair_base + r];
                @memcpy(ws.x_buf[r * t.k_in ..][0..t.k_in], (t.x_ptr + tok * t.k_in)[0..t.k_in]);
            }

            var n0: usize = 0;
            while (n0 < two_inter) : (n0 += NB_TILE) {
                const nb = @min(NB_TILE, two_inter - n0);
                dequantMxfp4RowsNeon(
                    self.lut_lo,
                    self.lut_hi,
                    t.gu_w + (exp * two_inter + n0) * gu_row_w,
                    t.gu_s + (exp * two_inter + n0) * gu_row_s,
                    ws.w_buf.ptr,
                    nb,
                    t.k_in,
                );
                const desc_a = BNNSNDArrayDescriptor{
                    .size = .{ t.k_in, m_chunk, 0, 0, 0, 0, 0, 0 },
                    .stride = .{ 1, t.k_in, 0, 0, 0, 0, 0, 0 },
                    .data = @ptrCast(ws.x_buf.ptr),
                    .data_type = BNNS_BF16,
                };
                const desc_b = BNNSNDArrayDescriptor{
                    .size = .{ t.k_in, nb, 0, 0, 0, 0, 0, 0 },
                    .stride = .{ 1, t.k_in, 0, 0, 0, 0, 0, 0 },
                    .data = @ptrCast(ws.w_buf.ptr),
                    .data_type = BNNS_BF16,
                };
                var desc_c = BNNSNDArrayDescriptor{
                    .size = .{ nb, m_chunk, 0, 0, 0, 0, 0, 0 },
                    .stride = .{ 1, two_inter, 0, 0, 0, 0, 0, 0 },
                    .data = @ptrCast(ws.guf_buf.ptr + n0),
                    .data_type = BNNS_F32,
                };
                if (self.bnns_matmul(false, true, 1.0, &desc_a, &desc_b, &desc_c, null, &fp) != 0) return false;
            }

            const lim_bf_u16 = if (has_limit) f32ToBf16(t.limit) else 0;
            const v_lim: @Vector(8, f32) = @splat(lim_bf);
            const v_neg_lim: @Vector(8, f32) = @splat(-lim_bf);
            const v_lim_bf: @Vector(8, u16) = @splat(lim_bf_u16);
            for (0..m_chunk) |r| {
                const wt = t.wt_ptr[pair_base + r];
                const v_wt: @Vector(8, f32) = @splat(wt);
                const gr = ws.guf_buf.ptr + r * two_inter;
                const ur = gr + t.inter;
                const ar = ws.act_buf.ptr + r * t.inter;
                var c: usize = 0;
                while (c + 8 <= t.inter) : (c += 8) {
                    var g_bf = f32ToBf16Vec8((gr + c)[0..8].*);
                    const u_bf = f32ToBf16Vec8((ur + c)[0..8].*);
                    var gf = bf16ToF32Vec8(g_bf);
                    var uf = bf16ToF32Vec8(u_bf);
                    if (has_limit) {
                        const over = gf > v_lim;
                        gf = @select(f32, over, v_lim, gf);
                        g_bf = @select(u16, over, v_lim_bf, g_bf);
                        uf = @min(v_lim, @max(v_neg_lim, uf));
                    }
                    const g_arr: [8]u16 = g_bf;
                    const sig_v: @Vector(8, f32) = .{
                        self.sigtab[g_arr[0]], self.sigtab[g_arr[1]], self.sigtab[g_arr[2]], self.sigtab[g_arr[3]],
                        self.sigtab[g_arr[4]], self.sigtab[g_arr[5]], self.sigtab[g_arr[6]], self.sigtab[g_arr[7]],
                    };
                    const a_val = bf16ToF32Vec8(f32ToBf16Vec8(gf * sig_v));
                    const prod = bf16ToF32Vec8(f32ToBf16Vec8(a_val * uf));
                    (ar + c)[0..8].* = f32ToBf16Vec8(prod * v_wt);
                }
                while (c < t.inter) : (c += 1) {
                    var g_bf = f32ToBf16(gr[c]);
                    const u_bf = f32ToBf16(ur[c]);
                    var gf = bf16ToF32(g_bf);
                    var uf = bf16ToF32(u_bf);
                    if (has_limit) {
                        if (gf > lim_bf) {
                            gf = lim_bf;
                            g_bf = lim_bf_u16;
                        }
                        if (uf < -lim_bf) uf = -lim_bf else if (uf > lim_bf) uf = lim_bf;
                    }
                    const a_val = bf16ToF32(f32ToBf16(gf * self.sigtab[g_bf]));
                    const prod = bf16ToF32(f32ToBf16(a_val * uf));
                    ar[c] = f32ToBf16(prod * wt);
                }
            }

            const y_dst = t.out_ptr + @as(usize, it.out_off) * t.n_out;
            var dn0: usize = 0;
            while (dn0 < t.n_out) : (dn0 += NB_TILE) {
                const nb = @min(NB_TILE, t.n_out - dn0);
                dequantMxfp4RowsNeon(
                    self.lut_lo,
                    self.lut_hi,
                    t.dn_w + (exp * t.n_out + dn0) * dn_row_w,
                    t.dn_s + (exp * t.n_out + dn0) * dn_row_s,
                    ws.w_buf.ptr,
                    nb,
                    t.inter,
                );
                const da = BNNSNDArrayDescriptor{
                    .size = .{ t.inter, m_chunk, 0, 0, 0, 0, 0, 0 },
                    .stride = .{ 1, t.inter, 0, 0, 0, 0, 0, 0 },
                    .data = @ptrCast(ws.act_buf.ptr),
                    .data_type = BNNS_BF16,
                };
                const db = BNNSNDArrayDescriptor{
                    .size = .{ t.inter, nb, 0, 0, 0, 0, 0, 0 },
                    .stride = .{ 1, t.inter, 0, 0, 0, 0, 0, 0 },
                    .data = @ptrCast(ws.w_buf.ptr),
                    .data_type = BNNS_BF16,
                };
                var dc = BNNSNDArrayDescriptor{
                    .size = .{ nb, m_chunk, 0, 0, 0, 0, 0, 0 },
                    .stride = .{ 1, t.n_out, 0, 0, 0, 0, 0, 0 },
                    .data = @ptrCast(y_dst + dn0),
                    .data_type = BNNS_BF16,
                };
                if (self.bnns_matmul(false, true, 1.0, &da, &db, &dc, null, &fp) != 0) return false;
            }
        }
        return true;
    }

    pub fn nextSlot(self: *MoeAmx) usize {
        const s = self.ping;
        self.ping ^= 1;
        return s;
    }

    pub fn startPreparedTail(self: *MoeAmx, count: u32, task: Task) bool {
        if (count == 0) return false;
        std.mem.sort(WorkItem, self.items[0..count], {}, WorkItem.descByLen);

        self.mu.lockUncancelable(self.io);
        std.debug.assert(!self.busy_tail);
        self.n_items = count;
        self.next_item.store(0, .release);
        self.job = .{ .moe = task };
        self.done = 0;
        self.failed = false;
        self.busy_tail = true;
        self.gen += 1;
        self.cond.broadcast(self.io);
        self.mu.unlock(self.io);
        return true;
    }

    fn startDenseMxfp8(
        self: *MoeAmx,
        dst_arr: A,
        max_rows: usize,
        cols_alloc: usize,
        m_rows: usize,
        k_in: usize,
        n_out: usize,
        x_ptr: [*]const u16,
        w_ptr: [*]const u8,
        s_ptr: [*]const u8,
        w_bf16_ptr: ?[*]const u16,
    ) bool {
        if (dst_arr.ctx == null or m_rows == 0 or m_rows > max_rows) return false;
        if (k_in == 0 or k_in > MAX_WQB_K or (k_in % 32) != 0) return false;
        if (n_out == 0 or n_out > cols_alloc or (n_out % 32) != 0) return false;
        const out_ptr: [*]u16 = @ptrCast(@constCast(mlx.mlx_array_data_bfloat16(dst_arr) orelse return false));
        const n_tiles = (n_out + NB_TILE - 1) / NB_TILE;
        if (n_tiles == 0) return false;

        self.mu.lockUncancelable(self.io);
        std.debug.assert(!self.busy_tail);
        self.n_items = @intCast(n_tiles);
        self.next_item.store(0, .release);
        self.job = .{ .wqb = .{
            .x_ptr = x_ptr,
            .w_ptr = w_ptr,
            .s_ptr = s_ptr,
            .w_bf16_ptr = w_bf16_ptr,
            .out_ptr = out_ptr,
            .m_rows = m_rows,
            .k_in = k_in,
            .n_out = n_out,
        } };
        self.done = 0;
        self.failed = false;
        self.busy_tail = true;
        self.gen += 1;
        self.cond.broadcast(self.io);
        self.mu.unlock(self.io);
        return true;
    }

    fn sliceDenseOut(arr: A, cols_alloc: usize, m_rows: usize, n_out: usize) !A {
        _ = cols_alloc;
        const cs = mlx.mlx_default_cpu_stream_new();
        defer _ = mlx.mlx_stream_free(cs);
        var sl = mlx.mlx_array_new();
        const start = [_]c_int{0};
        const stop = [_]c_int{@intCast(m_rows * n_out)};
        const strides = [_]c_int{1};
        try mlx.check(mlx.mlx_slice(&sl, arr, &start, 1, &stop, 1, &strides, 1, cs));
        defer _ = mlx.mlx_array_free(sl);
        var out = mlx.mlx_array_new();
        const sh2 = [_]c_int{ @intCast(m_rows), @intCast(n_out) };
        try mlx.check(mlx.mlx_reshape(&out, sl, &sh2, 2, cs));
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_array_eval(out));
        return out;
    }

    pub fn startWqb(
        self: *MoeAmx,
        m_rows: usize,
        k_in: usize,
        n_out: usize,
        x_ptr: [*]const u16,
        w_ptr: [*]const u8,
        s_ptr: [*]const u8,
    ) bool {
        return self.startDenseMxfp8(self.wqb_out_arr, WQB_MAX_ROWS, self.wqb_cols_alloc, m_rows, k_in, n_out, x_ptr, w_ptr, s_ptr, null);
    }

    pub fn wqbSlice(self: *MoeAmx, m_rows: usize, n_out: usize) !A {
        // MLX has no dependency edge for the workers' writes to this buffer.
        try self.waitTail();
        return sliceDenseOut(self.wqb_out_arr, self.wqb_cols_alloc, m_rows, n_out);
    }

    pub fn startEngWkv(
        self: *MoeAmx,
        m_rows: usize,
        k_in: usize,
        n_out: usize,
        x_ptr: [*]const u16,
        w_ptr: [*]const u8,
        s_ptr: [*]const u8,
    ) bool {
        return self.startDenseMxfp8(self.eng_out_arr, WQB_MAX_ROWS, self.eng_cols_alloc, m_rows, k_in, n_out, x_ptr, w_ptr, s_ptr, null);
    }

    pub fn startEngWkvBf16(
        self: *MoeAmx,
        m_rows: usize,
        k_in: usize,
        n_out: usize,
        x_ptr: [*]const u16,
        w_bf16_ptr: [*]const u16,
    ) bool {
        const dummy: [*]const u8 = @ptrCast(w_bf16_ptr);
        return self.startDenseMxfp8(self.eng_out_arr, WQB_MAX_ROWS, self.eng_cols_alloc, m_rows, k_in, n_out, x_ptr, dummy, dummy, w_bf16_ptr);
    }

    pub fn engSlice(self: *const MoeAmx, m_rows: usize, n_out: usize) !A {
        return sliceDenseOut(self.eng_out_arr, self.eng_cols_alloc, m_rows, n_out);
    }

    pub fn waitTail(self: *MoeAmx) !void {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        if (self.busy_tail) {
            while (self.done < self.n_workers) self.done_cond.waitUncancelable(self.io, &self.mu);
            self.job = null;
            self.busy_tail = false;
        }
        if (self.failed) return error.AmxMatMulFailed;
    }
};

// ── tests ──

const testing = std.testing;
const kc_host = @import("../../../sdk/testing/kernel_contract/host.zig");

test "dsv41 moe_amx: a failed BNNS tile fails only its own job" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const amx = (try MoeAmx.init(testing.allocator, mlx.gpuStream(), 32, 32, 0)) orelse return error.SkipZigTest;
    defer amx.deinit();
    const real = amx.bnns_matmul;
    amx.bnns_matmul = struct {
        fn fail(_: bool, _: bool, _: f32, _: *const BNNSNDArrayDescriptor, _: *const BNNSNDArrayDescriptor, _: *BNNSNDArrayDescriptor, _: ?*anyopaque, _: ?*const BNNSFilterParameters) callconv(.c) c_int {
            return -1;
        }
    }.fail;
    const data: [32 * 32]u16 = @splat(0x3f80);
    const weights: [32 * 32]u8 = @splat(0x38);
    const scales: [32]u8 = @splat(127);
    try testing.expect(amx.startWqb(32, 32, 32, &data, &weights, &scales));
    if (amx.wqbSlice(32, 32)) |unexpected| {
        _ = mlx.mlx_array_free(unexpected);
        return error.FailedProjectionExposed;
    } else |err| try testing.expectEqual(error.AmxMatMulFailed, err);
    amx.bnns_matmul = real;
    try testing.expect(amx.startWqb(32, 32, 32, &data, &weights, &scales));
    const out = try amx.wqbSlice(32, 32);
    defer _ = mlx.mlx_array_free(out);
    try testing.expectEqual(@as(u16, 0x4200), mlx.mlx_array_data_bfloat16(out).?[0]);
}

test "dsv41 moe_amx: NEON MXFP4 and MXFP8 row dequantization match scalar IEEE-754 reference" {
    var lut_lo: [256][16]u8 = undefined;
    var lut_hi: [256][16]u8 = undefined;
    for (0..256) |sc| {
        const scale = e8m0Scale(@intCast(sc));
        for (0..16) |nib| {
            const bf = f32ToBf16(E2M1_VALS[nib] * scale);
            lut_lo[sc][nib] = @truncate(bf);
            lut_hi[sc][nib] = @truncate(bf >> 8);
        }
    }

    const n_rows: usize = 4;
    const k_cols: usize = 64;
    var fp4_w: [n_rows * (k_cols / 2)]u8 = undefined;
    var fp4_s: [n_rows * (k_cols / 32)]u8 = undefined;
    for (&fp4_w, 0..) |*b, i| {
        const lo: u8 = @intCast((i * 3 + 1) & 15);
        const hi: u8 = @intCast((i * 7 + 5) & 15);
        b.* = lo | (hi << 4);
    }
    for (&fp4_s, 0..) |*s, i| s.* = @intCast(118 + (i % 13));

    var got4: [n_rows * k_cols]u16 = undefined;
    dequantMxfp4RowsNeon(&lut_lo, &lut_hi, &fp4_w, &fp4_s, &got4, n_rows, k_cols);
    for (0..n_rows) |r| for (0..k_cols) |c| {
        const byte = fp4_w[r * (k_cols / 2) + c / 2];
        const nib: usize = if (c % 2 == 0) (byte & 0x0f) else (byte >> 4);
        const sc = fp4_s[r * (k_cols / 32) + c / 32];
        const want = f32ToBf16(E2M1_VALS[nib] * e8m0Scale(sc));
        try testing.expectEqual(want, got4[r * k_cols + c]);
    };

    var fp8_w: [n_rows * k_cols]u8 = undefined;
    var fp8_s: [n_rows * (k_cols / 32)]u8 = undefined;
    for (&fp8_w, 0..) |*b, i| {
        var code: u8 = @intCast((i * 29 + 11) & 0xff);
        if ((code & 0x7f) == 0x7f) code -= 1;
        b.* = code;
    }
    for (&fp8_s, 0..) |*s, i| s.* = @intCast(118 + ((i * 3) % 13));

    var got8: [n_rows * k_cols]u16 = undefined;
    dequantMxfp8RowsNeon(&fp8_w, &fp8_s, &got8, n_rows, k_cols);
    for (0..n_rows) |r| for (0..k_cols) |c| {
        const byte = fp8_w[r * k_cols + c];
        const sc = fp8_s[r * (k_cols / 32) + c / 32];
        const val: f32 = @as(f32, @floatCast(kc_host.e4m3(byte))) * e8m0Scale(sc);
        const want = f32ToBf16(val);
        try testing.expectEqual(want, got8[r * k_cols + c]);
    };
}

test "dsv41 moe_amx: hot-expert split planner covers all pairs with disjoint compact GPU tiles and AMX redirects" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const amx = (try MoeAmx.init(testing.allocator, mlx.gpuStream(), 128, 128, 128)) orelse return error.SkipZigTest;
    defer amx.deinit();

    const counts = [16]usize{ 600, 450, 320, 260, 220, 190, 160, 140, 120, 110, 100, 96, 90, 82, 74, 60 };
    var total_p: usize = 0;
    for (counts) |c| total_p += c;
    const sidx = try testing.allocator.alloc(u32, total_p);
    defer testing.allocator.free(sidx);
    var pos: usize = 0;
    for (counts, 0..) |c, e| {
        @memset(sidx[pos .. pos + c], @intCast(e));
        pos += c;
    }

    const plan = amx.planHotSplitAndTiles(0, sidx.ptr, total_p, 16, true, null);
    try testing.expect(plan.ok_tiles);
    try testing.expect(plan.amx_pairs > 0);
    try testing.expectEqual(total_p, plan.gpu_pairs + plan.amx_pairs);

    const tiles = mlx.mlx_array_data_uint32(amx.tiles_arr[0]).?;
    var gpu_cursor: u32 = 0;
    for (0..@intCast(plan.n_tiles)) |ti| {
        const rs = tiles[ti * 4 + 0];
        const exp = tiles[ti * 4 + 1];
        const tr = tiles[ti * 4 + 2];
        const ow = tiles[ti * 4 + 3];
        try testing.expect(tr >= 1 and tr <= @as(u32, @intCast(plan.bm_gpu)));
        const out_start: u32 = if (ow != 0) (ow & 0x7fffffff) else rs;
        try testing.expectEqual(gpu_cursor, out_start);
        for (rs..rs + tr) |p| try testing.expectEqual(exp, sidx[p]);
        gpu_cursor += tr;
    }
    try testing.expectEqual(@as(u32, @intCast(plan.gpu_pairs)), gpu_cursor);

    const seen_gpu = try testing.allocator.alloc(bool, plan.gpu_pairs);
    defer testing.allocator.free(seen_gpu);
    @memset(seen_gpu, false);
    const seen_amx = try testing.allocator.alloc(bool, plan.amx_pairs);
    defer testing.allocator.free(seen_amx);
    @memset(seen_amx, false);

    const redir = mlx.mlx_array_data_uint32(amx.redirect_arr[0]).?;
    for (0..total_p) |p| {
        const r = redir[p];
        if ((r & 0x8000_0000) != 0) {
            const idx = r & 0x7fff_ffff;
            try testing.expect(idx < plan.amx_pairs);
            try testing.expect(!seen_amx[idx]);
            seen_amx[idx] = true;
        } else {
            try testing.expect(r < plan.gpu_pairs);
            try testing.expect(!seen_gpu[r]);
            seen_gpu[r] = true;
        }
    }
    for (seen_gpu) |v| try testing.expect(v);
    for (seen_amx) |v| try testing.expect(v);
}
