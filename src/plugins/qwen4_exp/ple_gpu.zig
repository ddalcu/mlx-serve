//! qwen4_exp n-gram PLE on the GPU: the whole `ngram_table.bin` mapping wrapped as ONE no-copy
//! Metal buffer, and one kernel that hashes the token ids, gathers the rows and rounds them to
//! bf16 exactly like `NgramHash.rowIds` + `NgramTable.gather` + `bf16Rne`. The kernel reads the
//! ids on the GPU, so a forward built on lazy ids needs no host read before it runs.

const std = @import("std");
const kernelSource = @import("../../mlx/kernels.zig").source;
const mlx = @import("../../mlx/ffi.zig");
const log = @import("../../sdk/util/log.zig");
const qwen4 = @import("qwen4_exp.zig");
const qwen4_ple = @import("ple_table.zig");
const MAX_BATCH_ROWS = @import("../../engines/mlx/batched/layered.zig").MAX_BATCH_ROWS;
const system = @import("../../sdk/util/system.zig");
const crt = @import("../../sdk/util/crt.zig");
const ModelConfig = @import("../../sdk/config/model.zig").ModelConfig;
const kvBytesPerTokenAtBits = @import("../../sdk/bill/prefill.zig").kvBytesPerTokenAtBits;

/// Why the loader picked its arm. Everything but `.gpu` serves the host gather.
pub const Arm = enum { gpu, off, bits, misaligned, too_large, low_memory, auto_tight };

/// The launch's choice for the n-gram table read: `--ple-gpu`, `--no-ple-gpu`, or the auto default.
pub const Mode = enum { auto, on, off };

/// The context length the auto arm insists on leaving room for, on top of the table.
pub const AUTO_CTX_TOKENS: u64 = 256 * 1024;

/// Process-wide under `-Dunits` (sdk/util/shared.zig): one copy in the host.
const PleGpuState = struct {
    /// Set once by `configure.apply`. Auto enables the GPU gather only when RAM covers the
    /// weights, the table, headroom and the auto context; the first GPU forward makes it resident.
    mode: Mode = .auto,
};
pub const pleGpu_shared = @import("../../sdk/util/shared.zig").Shared(PleGpuState, "ple_gpu", .{}, @This());
pub inline fn pleGpu() *PleGpuState {
    return pleGpu_shared.get();
}

pub const Budget = struct {
    page: usize,
    max_buffer: u64,
    working_set: u64,
    model_bytes: u64,
    /// Physical RAM; the auto arm's room test reads it.
    ram_total: u64,
    /// KV bytes the auto arm must leave free for its context (`autoCtxRoom`).
    ctx_room: u64,
};

/// Room the working set keeps past weights + table for KV, transients and the buffer pool.
pub const HEADROOM: u64 = 16 << 30;

/// Kernel dispatches since start; the engagement counter the tests read.
pub var dispatches: u64 = 0;
/// Mappings unmapped by MLX dropping their buffer (MLX may drop it off the inference thread).
pub var unmaps = std.atomic.Value(u64).init(0);

pub fn chooseArm(mode: Mode, bits: u32, base: usize, len: usize, b: Budget) Arm {
    if (mode == .off) return .off;
    if (!kernelBits(bits)) return .bits;
    // MLX falls back to a malloc + copy of the WHOLE table when Metal refuses the no-copy buffer.
    if (b.page == 0 or base % b.page != 0) return .misaligned;
    const bytes = std.mem.alignForward(u64, len, b.page);
    if (bytes > b.max_buffer) return .too_large;
    if (b.model_bytes +| bytes +| HEADROOM > b.working_set) return .low_memory;
    if (mode == .auto and !autoFits(b.ram_total, b.model_bytes, bytes, b.ctx_room)) return .auto_tight;
    return .gpu;
}

/// The auto arm's host-RAM test: weights + the table + headroom + one full context fit in RAM.
fn autoFits(ram: u64, model_bytes: u64, table_bytes: u64, ctx_room: u64) bool {
    return model_bytes +| table_bytes +| HEADROOM +| ctx_room <= ram;
}

/// The KV bytes the auto arm must leave free: the model's own context, at most `AUTO_CTX_TOKENS`,
/// billed at the active KV precision (`kv_bits`, 16 for dense bf16).
pub fn autoCtxRoom(config: *const ModelConfig, kv_bits: u64) u64 {
    const ctx: u64 = @min(config.contextCap(), AUTO_CTX_TOKENS);
    return kvBytesPerTokenAtBits(config.kvBytesPerToken(), kv_bits) *| ctx;
}

/// The auto arm's host-RAM room test alone (no GPU gates), so the load-time bill can predict
/// what `load` will choose before the Metal numbers are in hand.
pub fn autoWouldEnable(model_bytes: u64, table_bytes: u64, ctx_room: u64) bool {
    return autoFits(system.getTotalMemBytes(), model_bytes, table_bytes, ctx_room);
}

fn kernelBits(bits: u32) bool {
    return switch (bits) {
        2, 3, 4, 5, 6, 8, 16 => true,
        else => false,
    };
}

pub const Table = struct {
    arr: mlx.mlx_array,
    /// Byte offsets of the three regions inside `arr`, and the embedded pack's global
    /// weight scale (1.0 for `ngram_table.bin`).
    w_off: u64,
    s_off: u64,
    b_off: u64,
    scale: f32 = 1.0,
    /// The CUDA arm: the whole table copied into pinned host memory the kernel reads zero-copy
    /// (`arr` is empty), with the rows' byte width.
    pinned: ?[*]u8 = null,
    row_bytes: u32 = 0,

    pub fn release(self: Table) void {
        if (self.pinned) |p| freePinned(p) else _ = mlx.mlx_array_free(self.arr);
    }
};

fn driver(comptime T: type, name: [*:0]const u8) ?T {
    if (comptime @import("builtin").os.tag != .linux) return null;
    const lib = std.c.dlopen("libcuda.so.1", .{ .LAZY = true }) orelse return null;
    return @ptrCast(@alignCast(std.c.dlsym(lib, name) orelse return null));
}

/// `bytes` of page-locked host memory mapped into the device address space (CU_MEMHOSTALLOC_DEVICEMAP);
/// under UVA the host address is the kernel's pointer.
fn pinnedAlloc(bytes: usize) ?[*]u8 {
    const f = driver(*const fn (*?*anyopaque, usize, c_uint) callconv(.c) c_int, "cuMemHostAlloc") orelse return null;
    var p: ?*anyopaque = null;
    if (f(&p, bytes, 2) != 0) return null;
    return @ptrCast(p);
}

fn freePinned(p: [*]u8) void {
    if (driver(*const fn (?*anyopaque) callconv(.c) c_int, "cuMemFreeHost")) |f| _ = f(p);
}

/// The CUDA arm's choice for a `table_bytes` table (`iq4nl`: the only layout its kernel reads). The pinned copy is RAM
/// no gate gets back, and native Linux bills weights and prompts against that same RAM, so auto asks the Metal arm's test.
pub fn chooseCudaArm(mode: Mode, iq4nl: bool, ram: u64, model_bytes: u64, table_bytes: u64, ctx_room: u64) Arm {
    if (mode == .off) return .off;
    if (!iq4nl) return .bits;
    if (mode == .auto and !autoFits(ram, model_bytes, table_bytes, ctx_room)) return .auto_tight;
    return .gpu;
}

/// The CUDA arm: an iq4_nl table (far larger than VRAM) copied once into pinned host memory, so the gather
/// kernel hashes and reads rows on the GPU and a forward needs no host read of its token.
fn loadCuda(table: *qwen4.NgramTable, mode: Mode, model_bytes: u64, ctx_room: u64) ?Table {
    if (comptime @import("builtin").os.tag != .linux) {
        log.info("[qwen4] ple gather: cpu (the CUDA gather pins its table through libcuda, Linux only)\n", .{});
        return null;
    }
    const iq4nl = table.fmt == .ggml and table.ggml == .iq4_nl;
    const bytes: usize = if (iq4nl) @intCast(table.rows * table.row_bytes) else 0;
    switch (chooseCudaArm(mode, iq4nl, system.getTotalMemBytes(), model_bytes, bytes, ctx_room)) {
        .gpu => {},
        .off => {
            log.info("[qwen4] ple gather: cpu (--no-ple-gpu)\n", .{});
            return null;
        },
        .auto_tight => {
            log.info("[qwen4] ple gather: cpu (auto: weights {d:.1} GB + pinned table {d:.1} GB + headroom {d:.0} GB + {d}k-token context {d:.1} GB vs RAM {d:.1} GB; --ple-gpu forces it)\n", .{ gb(model_bytes), gb(bytes), gb(HEADROOM), AUTO_CTX_TOKENS / 1024, gb(ctx_room), gb(system.getTotalMemBytes()) });
            return null;
        },
        else => {
            log.info("[qwen4] ple gather: cpu (the CUDA gather reads an iq4_nl GGUF table)\n", .{});
            return null;
        },
    }
    const io = std.Io.Threaded.global_single_threaded.io();
    const t0 = std.Io.Timestamp.now(io, .boot);
    const p = pinnedAlloc(bytes) orelse {
        log.warn("[qwen4] ple gather: cpu (pinning {d:.1} GB failed)\n", .{gb(bytes)});
        return null;
    };
    var done: usize = 0;
    while (done < bytes) {
        const n = crt.pread(table.fd, p + done, @min(bytes - done, 64 << 20), @intCast(table.w_off + done));
        if (n <= 0) {
            freePinned(p);
            log.warn("[qwen4] ple gather: cpu (reading the table failed)\n", .{});
            return null;
        }
        done += @intCast(n);
    }
    log.info("[qwen4] ple gather: gpu (pinned {d:.1} GB iq4_nl table, copied in {d:.1} s)\n", .{ gb(bytes), @as(f64, @floatFromInt(t0.untilNow(io, .boot).nanoseconds)) / 1e9 });
    return .{ .arr = .{ .ctx = null }, .w_off = 0, .s_off = 0, .b_off = 0, .pinned = p, .row_bytes = table.row_bytes };
}

/// What MLX's deleter unmaps. `armed` stays false until `wrap` proved the buffer is the
/// mapping: MLX's copy fallback calls the deleter at once, while the host gather still reads it.
const Mapping = struct {
    map: []align(std.heap.page_size_min) const u8,
    armed: bool = false,
    fired: bool = false,
};

fn onRelease(payload: ?*anyopaque) callconv(.c) void {
    const m: *Mapping = @ptrCast(@alignCast(payload.?));
    if (!m.armed) {
        m.fired = true;
        return;
    }
    std.posix.munmap(m.map);
    _ = unmaps.fetchAdd(1, .monotonic);
    std.heap.page_allocator.destroy(m);
}

const ROW: usize = 4096;

/// `table`'s mapping as one no-copy GPU buffer. On success MLX owns the munmap, and the
/// table stops unmapping it on close.
pub fn wrap(table: *qwen4.NgramTable) !Table {
    const arr = try wrapMap(table.map);
    table.gpu_owns_map = true;
    return .{ .arr = arr, .w_off = table.w_off, .s_off = table.s_off, .b_off = table.b_off };
}

/// An embedded pack's shards copied into one anonymous page-aligned mapping in the
/// `ngram_table.bin` layout, wrapped no-copy; MLX owns the munmap on success.
pub fn wrapEmbedded(src: *const qwen4_ple.EmbeddedTable) !Table {
    if (comptime @import("builtin").os.tag == .windows) return error.PleGpuUnsupportedOnWindows;
    const len: usize = @intCast(std.mem.alignForward(u64, src.repackedLen(), std.heap.pageSize()));
    const map = try std.posix.mmap(null, len, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0);
    var owned = true;
    defer if (owned) std.posix.munmap(map);
    try src.repackInto(map);
    const arr = try wrapMap(map);
    owned = false;
    const wbytes = src.rows * @as(u64, src.wcols) * 4;
    const sbytes = src.rows * @as(u64, src.scols) * qwen4_ple.scaleBytes(src.fmt);
    return .{ .arr = arr, .w_off = 0, .s_off = wbytes, .b_off = wbytes + sbytes, .scale = src.scale };
}

/// `map` as one no-copy uint8 `[pages, 4096]` array (no dim past int32). The caller has
/// checked the base and length (`chooseArm`); on success MLX owns the munmap.
fn wrapMap(map: []const u8) !mlx.mlx_array {
    if (comptime @import("builtin").os.tag == .windows) return error.PleGpuUnsupportedOnWindows;
    const page = std.heap.pageSize();
    if (@intFromPtr(map.ptr) % page != 0) return error.PleMapMisaligned;
    const len = std.mem.alignForward(usize, map.len, page);
    if (len / ROW > std.math.maxInt(c_int)) return error.PleMapTooLarge;
    const m = try std.heap.page_allocator.create(Mapping);
    errdefer std.heap.page_allocator.destroy(m);
    m.* = .{ .map = @alignCast(map) };
    const shape = [_]c_int{ @intCast(len / ROW), @intCast(ROW) };
    const arr = mlx.mlx_array_new_data_managed_payload(@constCast(map.ptr), &shape, 2, .uint8, m, onRelease);
    if (arr.ctx == null) return error.PleWrapFailed;
    if (m.fired) {
        _ = mlx.mlx_array_free(arr);
        return error.PleWrapCopied;
    }
    m.armed = true;
    return arr;
}

fn gb(bytes: u64) f64 {
    return @as(f64, @floatFromInt(bytes)) / 1073741824.0;
}

/// Load-time arm choice for `table`; logs one line naming the arm. `mode` is the launch's
/// `--ple-gpu` choice; auto adds the host-RAM room test (`ctx_room` = KV to keep free).
/// `model_bytes` the weights already resident. Null = the host gather. An embedded pack's
/// shards are copied into one buffer, so the gate runs before anything is allocated.
pub fn load(table: *qwen4.NgramTable, mode: Mode, model_bytes: u64, ctx_room: u64) ?Table {
    if (mlx.cudaAvailable()) return loadCuda(table, mode, model_bytes, ctx_room);
    if (mlx.noGpuBackend() or !mlx.metalKernelsAvailable()) {
        log.info("[qwen4] ple gather: cpu (no Metal kernels: the GPU gather is one)\n", .{});
        return null;
    }
    const b: Budget = .{
        .page = std.heap.pageSize(),
        .max_buffer = mlx.maxBufferLength(),
        .working_set = mlx.maxRecommendedWorkingSet(),
        .model_bytes = model_bytes,
        .ram_total = system.getTotalMemBytes(),
        .ctx_room = ctx_room,
    };
    // The GPU gather's kernel reads affine and bf16 rows, not trellis rings.
    if (table.fmt == .trellis) {
        log.info("[qwen4] ple gather: cpu (a trellis table decodes on the host)\n", .{});
        return null;
    }
    const src = table.embedded;
    // A fresh anonymous mapping is page-aligned by construction.
    const base: usize = if (src != null) 0 else @intFromPtr(table.map.ptr);
    const len: usize = if (src) |e| @intCast(e.repackedLen()) else if (table.fmt == .ggml) table.rows * table.row_bytes else table.map.len;
    const arm = chooseArm(mode, table.bits, base, len, b);
    if (arm == .off) {
        log.info("[qwen4] ple gather: cpu (--no-ple-gpu; the GPU gather keeps the {d:.1} GB table resident)\n", .{gb(len)});
        return null;
    }
    if (arm == .auto_tight) {
        log.info("[qwen4] ple gather: cpu (auto: weights {d:.1} GB + table {d:.1} GB + headroom {d:.0} GB + {d}k-token context {d:.1} GB vs RAM {d:.1} GB; --ple-gpu forces it)\n", .{ gb(model_bytes), gb(len), gb(HEADROOM), AUTO_CTX_TOKENS / 1024, gb(b.ctx_room), gb(b.ram_total) });
        return null;
    }
    if (arm != .gpu) {
        log.info("[qwen4] ple gather: cpu ({s}: weights {d:.1} GB + table {d:.1} GB + headroom {d:.0} GB vs working set {d:.1} GB, max buffer {d:.1} GB)\n", .{ @tagName(arm), gb(model_bytes), gb(len), gb(HEADROOM), gb(b.working_set), gb(b.max_buffer) });
        return null;
    }
    const io = std.Io.Threaded.global_single_threaded.io();
    const t0 = std.Io.Timestamp.now(io, .boot);
    const tbl = (if (src) |e| wrapEmbedded(e) else wrap(table)) catch |e| {
        log.warn("[qwen4] ple gather: cpu (no-copy wrap failed: {s})\n", .{@errorName(e)});
        return null;
    };
    if (src != null) log.info("[qwen4] ple gather: embedded shards repacked into one buffer in {d:.1} s\n", .{@as(f64, @floatFromInt(t0.untilNow(io, .boot).nanoseconds)) / 1e9});
    log.info("[qwen4] ple gather: gpu ({s}no-copy {d:.1} GB table buffer, weights {d:.1} GB, working set {d:.1} GB)\n", .{ if (mode == .auto) "auto, " else "", gb(len), gb(model_bytes), gb(b.working_set) });
    return tbl;
}

var kernel: ?mlx.mlx_fast_metal_kernel = null;
var cuda_kernel: ?mlx.mlx_fast_cuda_kernel = null;

pub const SOURCE = kernelSource("plugins/qwen4_exp/kernels/ple_gather.metal");
pub const HEADER = @import("../../sdk/quant/fp4.zig").SCALE_HEADER ++ kernelSource("plugins/qwen4_exp/kernels/ple_gather_header.metal");

fn getKernel() !mlx.mlx_fast_metal_kernel {
    if (kernel) |k| return k;
    const in_names = [_][*:0]const u8{ "table", "ids", "prev", "params" };
    const out_names = [_][*:0]const u8{"out"};
    const ins = mlx.mlx_vector_string_new_data(&in_names, in_names.len);
    defer _ = mlx.mlx_vector_string_free(ins);
    const outs = mlx.mlx_vector_string_new_data(&out_names, out_names.len);
    defer _ = mlx.mlx_vector_string_free(outs);
    const k = mlx.mlx_fast_metal_kernel_new("msv_ple_gather", ins, outs, SOURCE, HEADER, true, false);
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    kernel = k;
    return k;
}

fn getCudaKernel() !mlx.mlx_fast_cuda_kernel {
    if (cuda_kernel) |k| return k;
    const in_names = [_][*:0]const u8{ "ids", "prev", "params" };
    const out_names = [_][*:0]const u8{"out"};
    const ins = mlx.mlx_vector_string_new_data(&in_names, in_names.len);
    defer _ = mlx.mlx_vector_string_free(ins);
    const outs = mlx.mlx_vector_string_new_data(&out_names, out_names.len);
    defer _ = mlx.mlx_vector_string_free(outs);
    const k = mlx.mlx_fast_cuda_kernel_new("msv_ple_gather", ins, outs, kernelSource("plugins/qwen4_exp/kernels/ple_gather.cu"), "", true, 0);
    if (k.ctx == null) return error.CudaKernelCompileFailed;
    cuda_kernel = k;
    return k;
}

/// `params` slots the kernel reads; the three tables sit at their `P_*` offsets.
const P_MULT = 13;
const P_VOCAB = P_MULT + qwen4.MAX_NGRAM_SIZE;
const P_OFFSETS = P_VOCAB + qwen4.MAX_HEADS;
const P_SCALE = P_OFFSETS + qwen4.MAX_HEADS;
const P_NVFP4 = P_SCALE + 1;
const P_BATCH = P_NVFP4 + 1;
const P_FP8 = P_BATCH + 1;
const P_ROWB = P_FP8 + 1;
const P_PTR = P_ROWB + 1;
pub const P_LEN = P_PTR + 1;
comptime {
    // ple_gather.metal and ple_gather.cu read these slots by literal.
    std.debug.assert(P_VOCAB == 21 and P_OFFSETS == 53 and P_SCALE == 85 and P_NVFP4 == 86 and P_BATCH == 87 and P_FP8 == 88 and P_ROWB == 89 and P_PTR == 90);
}

/// The kernel's `params` for `batch` slots x `seq_len` ids per slot.
pub fn paramsBatched(tbl: Table, h: *const qwen4.NgramHash, t: *const qwen4.NgramTable, batch: usize, seq_len: usize) [P_LEN]i64 {
    var p: [P_LEN]i64 = @splat(0);
    const head = [_]i64{ @intCast(seq_len), h.n_heads, h.heads_per_ngram, h.ngram_size, h.eos, t.dim, t.bits, t.group_size, t.wcols, t.scols, @intCast(tbl.w_off), @intCast(tbl.s_off), @intCast(tbl.b_off) };
    @memcpy(p[0..P_MULT], &head);
    @memcpy(p[P_MULT..P_VOCAB], &h.multipliers);
    @memcpy(p[P_VOCAB..P_OFFSETS], &h.vocab);
    @memcpy(p[P_OFFSETS..P_SCALE], &h.offsets);
    p[P_SCALE] = @as(u32, @bitCast(tbl.scale));
    // Scale mode: 0 = affine bf16 (or raw bf16), 1 = nvfp4, 2 = affine f16.
    p[P_NVFP4] = if (t.fmt == .nvfp4) 1 else if (t.scale_f16) 2 else 0;
    p[P_BATCH] = @intCast(batch);
    p[P_FP8] = @intFromBool(t.fmt == .fp8);
    p[P_ROWB] = tbl.row_bytes;
    p[P_PTR] = if (tbl.pinned) |ptr| @intCast(@intFromPtr(ptr)) else 0;
    return p;
}

/// The kernel's `params` for `n` serial ids (`batch = 1`).
pub fn params(tbl: Table, h: *const qwen4.NgramHash, t: *const qwen4.NgramTable, n: usize) [P_LEN]i64 {
    return paramsBatched(tbl, h, t, 1, n);
}

/// bf16 `[B * S, n_heads * dim]` for `batch` slots x `seq_len` ids of `ids` (any integer dtype,
/// may be lazy), hashed against each slot's `ngram_size - 1` prefix tokens in `prev`. GPU stream only.
pub fn embedBatched(s: mlx.mlx_stream, tbl: Table, h: *const qwen4.NgramHash, t: *const qwen4.NgramTable, ids: mlx.mlx_array, prev: []const u32, batch: usize, seq_len: usize) !mlx.mlx_array {
    const ctx_len: usize = h.ngram_size - 1;
    std.debug.assert(batch >= 1 and prev.len == batch * ctx_len);
    const n: usize = mlx.mlx_array_size(ids);
    std.debug.assert(n == batch * seq_len);
    const width: usize = @as(usize, h.n_heads) * t.dim;
    if (n * width > std.math.maxInt(c_int)) return error.PleChunkTooWide;
    const p = paramsBatched(tbl, h, t, batch, seq_len);
    const params_arr = mlx.mlx_array_new_data(&p, &[_]c_int{P_LEN}, 1, .int64);
    defer _ = mlx.mlx_array_free(params_arr);
    var prev_buf: [MAX_BATCH_ROWS * qwen4.MAX_NGRAM_SIZE]i32 = undefined;
    if (prev.len > prev_buf.len) return error.PleGroupTooWide;
    for (prev, 0..) |v, k| prev_buf[k] = @intCast(v);
    const prev_arr = mlx.mlx_array_new_data(&prev_buf, &[_]c_int{@intCast(prev.len)}, 1, .int32);
    defer _ = mlx.mlx_array_free(prev_arr);
    var ids_i = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ids_i);
    try mlx.check(mlx.mlx_astype(&ids_i, ids, .int32, s));
    var ids_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ids_c);
    try mlx.check(mlx.mlx_contiguous(&ids_c, ids_i, false, s));

    const shape = [_]c_int{ @intCast(n), @intCast(width) };
    var outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    if (tbl.pinned != null) {
        const cfg = mlx.mlx_fast_cuda_kernel_config_new();
        defer _ = mlx.mlx_fast_cuda_kernel_config_free(cfg);
        try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_output_arg(cfg, &shape, 2, .bfloat16));
        try mlx.check(mlx.mlx_fast_cuda_kernel_config_set_grid(cfg, @intCast(n * width), 1, 1));
        try mlx.check(mlx.mlx_fast_cuda_kernel_config_set_thread_group(cfg, 256, 1, 1));
        const ins = mlx.mlx_vector_array_new_data(&.{ ids_c, prev_arr, params_arr }, 3);
        defer _ = mlx.mlx_vector_array_free(ins);
        try mlx.check(mlx.mlx_fast_cuda_kernel_apply(&outs, try getCudaKernel(), ins, cfg, s));
    } else {
        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &shape, 2, .bfloat16));
        const dim: c_int = @intCast(t.dim);
        const n_heads: c_int = @intCast(h.n_heads);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, dim, n_heads, @intCast(n)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, @min(dim, 256), 1, 1));
        const ins = mlx.mlx_vector_array_new_data(&.{ tbl.arr, ids_c, prev_arr, params_arr }, 4);
        defer _ = mlx.mlx_vector_array_free(ins);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outs, try getKernel(), ins, cfg, s));
    }
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, outs, 0));
    dispatches += 1;
    return out;
}

/// bf16 `[S, n_heads * dim]` for the `S` ids of `ids` (any integer dtype, may be lazy),
/// hashed against `prev` (the `ngram_size - 1` tokens before them). GPU stream only.
pub fn embed(s: mlx.mlx_stream, tbl: Table, h: *const qwen4.NgramHash, t: *const qwen4.NgramTable, ids: mlx.mlx_array, prev: []const u32) !mlx.mlx_array {
    return embedBatched(s, tbl, h, t, ids, prev, 1, mlx.mlx_array_size(ids));
}

// ── tests ──

const testing = std.testing;

/// A synthetic table file for tests; `deinit` closes the table and removes the file.
pub const Fixture = struct {
    td: std.testing.TmpDir,
    table: qwen4.NgramTable,

    pub fn deinit(self: *Fixture) void {
        self.table.close();
        self.td.cleanup();
    }
};

fn randBf16(r: std.Random) u16 {
    // Normal values only (exponent 2^-17 .. 2^13): real tables carry no NaN, Inf or subnormal.
    const sign: u16 = @as(u16, r.int(u1)) << 15;
    const exp: u16 = r.intRangeAtMost(u16, 110, 140);
    return sign | (exp << 7) | r.int(u7);
}

fn randF16(r: std.Random) u16 {
    // Normal F16 values (exponent 2^-10 .. 2^8) with low mantissa bit set: outside BF16's 7-bit
    // mantissa and distinct from BF16 exponent layout so reading as BF16 visibly corrupts output.
    const sign: u16 = @as(u16, r.int(u1)) << 15;
    const exp: u16 = r.intRangeAtMost(u16, 5, 23);
    return sign | (exp << 10) | (r.int(u10) | 1);
}

pub fn writeFixtureWithDtype(bits: u32, rows: u64, dim: u32, gs: u32, seed: u64, scale_f16: bool) !Fixture {
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    const a = testing.allocator;
    const hlen: usize = 509;
    const raw = bits == 16;
    const wbytes: u64 = if (raw) rows * dim * 2 else rows * (dim * bits / 32) * 4;
    const sbytes: u64 = if (raw) 0 else rows * (dim / gs) * 2;
    const sdt = if (scale_f16) "F16" else "BF16";
    var hbuf: [hlen]u8 = @splat(' ');
    if (raw)
        _ = try std.fmt.bufPrint(&hbuf, "{{\"__metadata__\":{{\"format\":\"mlx-serve-ngram\",\"bits\":\"16\",\"group_size\":\"{d}\"}},\"weight\":{{\"dtype\":\"BF16\",\"shape\":[{d},{d}],\"data_offsets\":[0,{d}]}}}}", .{ gs, rows, dim, wbytes })
    else
        _ = try std.fmt.bufPrint(&hbuf, "{{\"__metadata__\":{{\"format\":\"mlx-serve-ngram\",\"bits\":\"{d}\",\"group_size\":\"{d}\"}},\"weight\":{{\"dtype\":\"U32\",\"shape\":[{d},{d}],\"data_offsets\":[0,{d}]}},\"scales\":{{\"dtype\":\"{s}\",\"shape\":[{d},{d}],\"data_offsets\":[{d},{d}]}},\"biases\":{{\"dtype\":\"{s}\",\"shape\":[{d},{d}],\"data_offsets\":[{d},{d}]}}}}", .{ bits, gs, rows, dim * bits / 32, wbytes, sdt, rows, dim / gs, wbytes, wbytes + sbytes, sdt, rows, dim / gs, wbytes + sbytes, wbytes + 2 * sbytes });
    const total: usize = @intCast(8 + hlen + wbytes + 2 * sbytes);
    const buf = try a.alloc(u8, total);
    defer a.free(buf);
    std.mem.writeInt(u64, buf[0..8], hlen, .little);
    @memcpy(buf[8 .. 8 + hlen], &hbuf);
    const data = buf[8 + hlen ..];
    if (raw) {
        var i: usize = 0;
        while (i < wbytes) : (i += 2) std.mem.writeInt(u16, data[i..][0..2], randBf16(r), .little);
    } else {
        r.bytes(data[0..@intCast(wbytes)]);
        var i: usize = @intCast(wbytes);
        while (i < data.len) : (i += 2) std.mem.writeInt(u16, data[i..][0..2], if (scale_f16) randF16(r) else randBf16(r), .little);
    }
    var td = std.testing.tmpDir(.{});
    errdefer td.cleanup();
    const io = std.Io.Threaded.global_single_threaded.io();
    try td.dir.writeFile(io, .{ .sub_path = "ngram_table.bin", .data = buf });
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const root_len = try td.dir.realPath(io, &pbuf);
    var full: [std.fs.max_path_bytes]u8 = undefined;
    const path = try std.fmt.bufPrint(&full, "{s}/ngram_table.bin", .{pbuf[0..root_len]});
    qwen4.warm_override = false;
    defer qwen4.warm_override = null;
    return .{ .td = td, .table = try qwen4.NgramTable.open(path) };
}

/// A `ngram_table.bin` with random packed words, scales and biases. The header length is odd so
/// every region starts off a 4-byte boundary, as nothing in the format promises alignment.
pub fn writeFixture(bits: u32, rows: u64, dim: u32, gs: u32, seed: u64) !Fixture {
    return writeFixtureWithDtype(bits, rows, dim, gs, seed, false);
}

pub fn cpuRows(h: *const qwen4.NgramHash, t: *const qwen4.NgramTable, prev: []const u32, ids: []const u32) ![]u16 {
    const a = testing.allocator;
    const rows = try a.alloc(i64, ids.len * h.n_heads);
    defer a.free(rows);
    h.rowIds(prev, ids, rows);
    const host = try a.alloc(f32, rows.len * t.dim);
    defer a.free(host);
    t.gather(rows, host, 0);
    const out = try a.alloc(u16, host.len);
    for (host, out) |v, *o| o.* = qwen4.bf16Rne(v);
    return out;
}

fn gpuRows(tbl: Table, h: *const qwen4.NgramHash, t: *const qwen4.NgramTable, prev: []const u32, ids: []const u32) ![]u16 {
    const a = testing.allocator;
    const ids_i = try a.alloc(i32, ids.len);
    defer a.free(ids_i);
    for (ids, ids_i) |v, *o| o.* = @intCast(v);
    const shape = [_]c_int{@intCast(ids.len)};
    const arr = mlx.mlx_array_new_data(ids_i.ptr, &shape, 1, .int32);
    defer _ = mlx.mlx_array_free(arr);
    const out = try embed(mlx.gpuStream(), tbl, h, t, arr, prev);
    defer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_array_eval(out));
    const want = ids.len * h.n_heads * t.dim;
    try testing.expectEqual(want, mlx.mlx_array_size(out));
    const d = mlx.mlx_array_data_bfloat16(out) orelse return error.MlxArrayDataNull;
    return a.dupe(u16, d[0..want]);
}

/// Both arms over one table; the GPU bits must equal the CPU bits.
fn expectArmsEqual(tbl: Table, h: *const qwen4.NgramHash, t: *const qwen4.NgramTable, prev: []const u32, ids: []const u32) !void {
    const want = try cpuRows(h, t, prev, ids);
    defer testing.allocator.free(want);
    const got = try gpuRows(tbl, h, t, prev, ids);
    defer testing.allocator.free(got);
    try testing.expectEqualSlices(u16, want, got);
}

const TEST_VOCAB: u32 = 1000;
const TEST_EOS: u32 = 999;

fn testHash(ngram: u32, heads: u32) !qwen4.NgramHash {
    return qwen4.NgramHash.init(TEST_VOCAB, ngram, heads, 500, 1, 1234, 0, TEST_EOS);
}

fn randIds(r: std.Random, out: []u32) void {
    for (out) |*v| v.* = r.uintLessThan(u32, TEST_VOCAB);
}

test "ple gpu: 10k random ids embed bit-identical to the CPU gather on every head" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const h = try testHash(3, 8);
    var fx = try writeFixture(4, h.total_rows, 64, 32, 1);
    defer fx.deinit();
    const tbl = try wrap(&fx.table);
    defer tbl.release();
    var prng = std.Random.DefaultPrng.init(7);
    const ids = try testing.allocator.alloc(u32, 10_000);
    defer testing.allocator.free(ids);
    randIds(prng.random(), ids);
    const prev = [_]u32{ 17, 404 };
    try expectArmsEqual(tbl, &h, &fx.table, &prev, ids);
}

test "ple gpu: an eos at every chunk position and inside prev hashes like rowIds" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const h = try testHash(4, 4);
    var fx = try writeFixture(4, h.total_rows, 64, 32, 2);
    defer fx.deinit();
    const tbl = try wrap(&fx.table);
    defer tbl.release();
    var prng = std.Random.DefaultPrng.init(8);
    const r = prng.random();
    var ids: [8]u32 = undefined;
    var prev: [3]u32 = undefined;
    for (0..prev.len + 1) |pe| {
        randIds(r, &prev);
        if (pe < prev.len) prev[pe] = TEST_EOS;
        for (0..ids.len) |p| {
            randIds(r, &ids);
            ids[p] = TEST_EOS;
            try expectArmsEqual(tbl, &h, &fx.table, &prev, &ids);
        }
    }
    // Back-to-back eos and a fresh (all-eos) history.
    const fresh = [_]u32{ TEST_EOS, TEST_EOS, TEST_EOS };
    const run = [_]u32{ 5, TEST_EOS, TEST_EOS, 7, 8, TEST_EOS, 9, 10 };
    try expectArmsEqual(tbl, &h, &fx.table, &fresh, &run);
}

test "ple gpu: every shipped width dequantizes like the CPU gather" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const h = try testHash(3, 8);
    var prng = std.Random.DefaultPrng.init(9);
    var ids: [512]u32 = undefined;
    randIds(prng.random(), &ids);
    const prev = [_]u32{ 3, 4 };
    for ([_]u32{ 2, 3, 4, 5, 6, 8, 16 }) |bits| {
        var fx = try writeFixture(bits, h.total_rows, 64, 32, 100 + bits);
        defer fx.deinit();
        try testing.expectEqual(bits, fx.table.bits);
        const tbl = try wrap(&fx.table);
        defer tbl.release();
        try expectArmsEqual(tbl, &h, &fx.table, &prev, &ids);
    }
}

test "ple gpu: the CUDA arm's pinned IQ4_NL table embeds bit-identical to the CPU gather" {
    if (!mlx.cudaAvailable()) return error.SkipZigTest;
    const h = try testHash(3, 8);
    var fx = try qwen4.writeGgufTable(h.total_rows, 64, 11);
    defer fx.deinit();
    const tbl = loadCuda(&fx.table, .on, 0, 0) orelse return error.PinFailed;
    defer tbl.release();
    var prng = std.Random.DefaultPrng.init(12);
    var ids: [2048]u32 = undefined;
    randIds(prng.random(), &ids);
    ids[5] = TEST_EOS;
    const prev = [_]u32{ 17, TEST_EOS };
    try expectArmsEqual(tbl, &h, &fx.table, &prev, &ids);
}

test "ple gpu: an 8192-token chunk that reaches the last table row matches the CPU gather" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const h = try testHash(3, 8);
    var fx = try writeFixture(4, h.total_rows, 64, 32, 3);
    defer fx.deinit();
    const tbl = try wrap(&fx.table);
    defer tbl.release();
    var prng = std.Random.DefaultPrng.init(10);
    const ids = try testing.allocator.alloc(u32, 8192);
    defer testing.allocator.free(ids);
    randIds(prng.random(), ids);
    // Pick the last token so its widest head lands on the table's final row.
    const last_row: i64 = @intCast(h.total_rows - 1);
    var row: [16]i64 = undefined;
    var x: u32 = 0;
    while (true) : (x += 1) {
        h.rowIds(ids[8189..8191], &[_]u32{x}, &row);
        if (row[15] == last_row) break;
    }
    ids[8191] = x;
    try expectArmsEqual(tbl, &h, &fx.table, &[_]u32{ 1, 2 }, ids);
}

fn openEmbeddedFixture(td: *std.testing.TmpDir, variant: qwen4_ple.FixtureVariant) !qwen4.NgramTable {
    try qwen4_ple.writeFixture(td, variant);
    const io = std.Io.Threaded.global_single_threaded.io();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path_len = try td.dir.realPath(io, &path_buf);
    return qwen4.NgramTable.openEmbedded(path_buf[0..path_len], .{ .rows = 6, .dim = 32, .shards = 3 });
}

test "ple gpu: an embedded sharded table, weight scale included, embeds like the host gather" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    // Two heads of primes 2 and 3 over a 6-row table: every shard is read.
    const h = try qwen4.NgramHash.init(TEST_VOCAB, 3, 1, 2, 6, 1234, 0, TEST_EOS);
    try testing.expectEqual(@as(u64, 6), h.total_rows);
    var prng = std.Random.DefaultPrng.init(12);
    var ids: [256]u32 = undefined;
    randIds(prng.random(), &ids);
    for ([_]qwen4_ple.FixtureVariant{ .valid, .scale_nonunit }) |variant| {
        var td = std.testing.tmpDir(.{});
        defer td.cleanup();
        var table = try openEmbeddedFixture(&td, variant);
        defer table.close();
        const tbl = try wrapEmbedded(table.embedded.?);
        defer tbl.release();
        try testing.expectEqual(table.embedded.?.scale, tbl.scale);
        try expectArmsEqual(tbl, &h, &table, &[_]u32{ 3, 4 }, &ids);
    }
}

test "ple gpu: a ModelOpt NVFP4 table embeds like the host gather" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const h = try qwen4.NgramHash.init(TEST_VOCAB, 2, 1, 2, 3, 1234, 0, TEST_EOS);
    try testing.expectEqual(@as(u64, 3), h.total_rows);
    var prng = std.Random.DefaultPrng.init(13);
    var ids: [256]u32 = undefined;
    randIds(prng.random(), &ids);
    var td = std.testing.tmpDir(.{});
    defer td.cleanup();
    try qwen4_ple.writeNvfp4Fixture(&td);
    const io = std.Io.Threaded.global_single_threaded.io();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path_len = try td.dir.realPath(io, &path_buf);
    var table = try qwen4.NgramTable.openEmbedded(path_buf[0..path_len], .{ .rows = 3, .dim = 32, .shards = 2 });
    defer table.close();
    const tbl = try wrapEmbedded(table.embedded.?);
    defer tbl.release();
    try expectArmsEqual(tbl, &h, &table, &[_]u32{3}, &ids);
}

test "ple gpu: an embedded F8_E4M3 table embeds like the host gather" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const h = try qwen4.NgramHash.init(TEST_VOCAB, 2, 1, 2, 3, 1234, 0, TEST_EOS);
    try testing.expectEqual(@as(u64, 3), h.total_rows);
    var prng = std.Random.DefaultPrng.init(15);
    var ids: [256]u32 = undefined;
    randIds(prng.random(), &ids);
    var td = std.testing.tmpDir(.{});
    defer td.cleanup();
    try qwen4_ple.writeFp8Fixture(&td, false);
    const io = std.Io.Threaded.global_single_threaded.io();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path_len = try td.dir.realPath(io, &path_buf);
    var table = try qwen4.NgramTable.openEmbedded(path_buf[0..path_len], .{ .rows = 3, .dim = 4, .shards = 2 });
    defer table.close();
    const tbl = try wrapEmbedded(table.embedded.?);
    defer tbl.release();
    try expectArmsEqual(tbl, &h, &table, &[_]u32{3}, &ids);
}

test "ple gpu: an embedded affine table embeds like the host gather at every width" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const h = try qwen4.NgramHash.init(TEST_VOCAB, 2, 1, 2, 2, 1234, 0, TEST_EOS);
    try testing.expectEqual(@as(u64, 2), h.total_rows);
    var prng = std.Random.DefaultPrng.init(14);
    var ids: [256]u32 = undefined;
    randIds(prng.random(), &ids);
    const io = std.Io.Threaded.global_single_threaded.io();
    for ([_]u32{ 2, 3, 4, 5, 6, 8 }) |bits| {
        var td = std.testing.tmpDir(.{});
        defer td.cleanup();
        try qwen4_ple.writeAffineFixture(&td, bits);
        var path_buf: [std.fs.max_path_bytes]u8 = undefined;
        const path_len = try td.dir.realPath(io, &path_buf);
        var table = try qwen4.NgramTable.openEmbedded(path_buf[0..path_len], .{ .rows = 2, .dim = 32, .shards = 1 });
        defer table.close();
        const tbl = try wrapEmbedded(table.embedded.?);
        defer tbl.release();
        try expectArmsEqual(tbl, &h, &table, &[_]u32{3}, &ids);
    }
}

test "ple gpu: a declined embedded table keeps the host gather" {
    var td = std.testing.tmpDir(.{});
    defer td.cleanup();
    var table = try openEmbeddedFixture(&td, .valid);
    defer table.close();
    try testing.expect(load(&table, .off, 0, 0) == null);
    try testing.expect(load(&table, .on, std.math.maxInt(u64), 0) == null);
}

test "ple gpu arm gate: --no-ple-gpu, a width the kernel lacks, a misaligned base, an over-long buffer, a tight working set" {
    const GB: u64 = 1 << 30;
    const b: Budget = .{ .page = 16384, .max_buffer = 64 * GB, .working_set = 200 * GB, .model_bytes = 70 * GB, .ram_total = 512 * GB, .ctx_room = 28 * GB };
    const len: usize = 32 * GB;
    try testing.expectEqual(Arm.gpu, chooseArm(.on, 4, 16384 * 7, len, b));
    try testing.expectEqual(Arm.gpu, chooseArm(.on, 16, 16384 * 7, len, b));
    try testing.expectEqual(Arm.off, chooseArm(.off, 4, 16384 * 7, len, b));
    try testing.expectEqual(Arm.bits, chooseArm(.on, 7, 16384 * 7, len, b));
    try testing.expectEqual(Arm.misaligned, chooseArm(.on, 4, 16384 * 7 + 4096, len, b));
    try testing.expectEqual(Arm.too_large, chooseArm(.on, 4, 16384 * 7, 65 * GB, b));
    // The length rounds up to the page before the maxBufferLength check.
    try testing.expectEqual(Arm.too_large, chooseArm(.on, 4, 16384 * 7, 64 * GB - 1, .{ .page = 16384, .max_buffer = 64 * GB - 1, .working_set = 200 * GB, .model_bytes = 0, .ram_total = 512 * GB, .ctx_room = 0 }));
    var tight = b;
    tight.working_set = 70 * GB + 32 * GB + HEADROOM - 1;
    try testing.expectEqual(Arm.low_memory, chooseArm(.on, 4, 16384 * 7, len, tight));
    tight.working_set += 1;
    try testing.expectEqual(Arm.gpu, chooseArm(.on, 4, 16384 * 7, len, tight));
    tight.working_set = 0; // an unknown working set never pins 32 GB
    try testing.expectEqual(Arm.low_memory, chooseArm(.on, 4, 16384 * 7, len, tight));
    // Auto takes the table only when RAM also leaves the context room; on forces it.
    try testing.expectEqual(Arm.gpu, chooseArm(.auto, 4, 16384 * 7, len, b));
    var ram_tight = b;
    ram_tight.ram_total = 70 * GB + 32 * GB + HEADROOM + 28 * GB - 1;
    try testing.expectEqual(Arm.auto_tight, chooseArm(.auto, 4, 16384 * 7, len, ram_tight));
    try testing.expectEqual(Arm.gpu, chooseArm(.on, 4, 16384 * 7, len, ram_tight));
    ram_tight.ram_total += 1;
    try testing.expectEqual(Arm.gpu, chooseArm(.auto, 4, 16384 * 7, len, ram_tight));
}

test "ple gpu CUDA arm gate: auto leaves the weights and a full context their RAM, --ple-gpu forces it" {
    // Qwen4-35B-A3B UD-IQ2_XXS on a 30 GB box: 11 GB of weights, its 10.7 GB table, 5 GB of 256k-token KV.
    const GB: u64 = 1 << 30;
    const weights = 11 * GB;
    const table = 11 * GB;
    const ctx = 5 * GB;
    try testing.expectEqual(Arm.auto_tight, chooseCudaArm(.auto, true, 30 * GB, weights, table, ctx));
    try testing.expectEqual(Arm.gpu, chooseCudaArm(.on, true, 30 * GB, weights, table, ctx));
    try testing.expectEqual(Arm.auto_tight, chooseCudaArm(.auto, true, weights + table + HEADROOM + ctx - 1, weights, table, ctx));
    try testing.expectEqual(Arm.gpu, chooseCudaArm(.auto, true, weights + table + HEADROOM + ctx, weights, table, ctx));
    try testing.expectEqual(Arm.off, chooseCudaArm(.off, true, 512 * GB, weights, table, ctx));
    try testing.expectEqual(Arm.bits, chooseCudaArm(.on, false, 512 * GB, weights, table, ctx));
}

test "ple gpu autoCtxRoom: scales KV reserve with active --kv-quant bit width" {
    var cfg: ModelConfig = .{
        .model_type = "qwen4_exp",
        .num_hidden_layers = 40,
        .num_key_value_heads = 2,
        .head_dim = 256,
        .max_position_embeddings = 262_144,
    };
    const dense = autoCtxRoom(&cfg, 16);
    const q8 = autoCtxRoom(&cfg, 8);
    const q4 = autoCtxRoom(&cfg, 4);
    try testing.expect(dense > 0);
    try testing.expectEqual(kvBytesPerTokenAtBits(cfg.kvBytesPerToken(), 8) * AUTO_CTX_TOKENS, q8);
    try testing.expectEqual(kvBytesPerTokenAtBits(cfg.kvBytesPerToken(), 4) * AUTO_CTX_TOKENS, q4);
    try testing.expect(q8 < dense);
    try testing.expect(q4 < q8);
}

test "ple gpu wrap: the buffer IS the mapping, and a misaligned base never reaches MLX" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend()) return error.SkipZigTest;
    const h = try testHash(3, 8);
    var fx = try writeFixture(4, h.total_rows, 64, 32, 4);
    defer fx.deinit();
    const tbl = try wrap(&fx.table);
    defer tbl.release();
    const d = mlx.mlx_array_data_uint8(tbl.arr) orelse return error.MlxArrayDataNull;
    try testing.expectEqual(@intFromPtr(fx.table.map.ptr), @intFromPtr(d));
    try testing.expect(mlx.mlx_array_size(tbl.arr) >= fx.table.map.len);
    try testing.expectError(error.PleMapMisaligned, wrapMap(fx.table.map[16..]));
}

test "ple gpu wrap: the mapping outlives the table until MLX drops its last reference" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend()) return error.SkipZigTest;
    const h = try testHash(3, 8);
    var fx = try writeFixture(4, h.total_rows, 64, 32, 5);
    const tbl = try wrap(&fx.table);
    var extra = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_array_set(&extra, tbl.arr));
    const before = unmaps.load(.monotonic);
    fx.deinit(); // closes the table: fd and pool go, the mapping stays
    tbl.release();
    try testing.expectEqual(before, unmaps.load(.monotonic));
    _ = mlx.mlx_array_free(extra);
    try testing.expectEqual(before + 1, unmaps.load(.monotonic));
}

test "ple gpu: the real ngram table embeds bit-identical to the CPU gather past 4 GB offsets (QWEN4_TEST_MODEL)" {
    const model_dir = std.c.getenv("QWEN4_TEST_MODEL") orelse return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const model_mod = @import("../../sdk/config/model.zig");
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var config = try model_mod.parseConfig(io, a, std.mem.span(model_dir));
    defer config.deinit(a);
    const h = try qwen4.NgramHash.init(config.vocab_size, config.ngram_size, config.heads_per_ngram, config.ngram_vocab_base, config.ngram_vocab_divisor, config.ngram_seed, 0, config.ngram_eos);
    qwen4.warm_override = false;
    defer qwen4.warm_override = null;
    var table = if (config.embedded_ple_payload_bytes != null)
        try qwen4.NgramTable.openEmbedded(std.mem.span(model_dir), try model_mod.qwen4EmbeddedSpec(&config))
    else
        try qwen4.NgramTable.open(config.ngram_table_path orelse return error.MissingNgramTable);
    // Straight to `wrap`/`wrapEmbedded`: this bar is the bits, not whether this Mac's working set fits the table.
    const tbl = if (table.embedded) |e| try wrapEmbedded(e) else try wrap(&table);
    defer {
        table.close();
        tbl.release();
    }
    var prng = std.Random.DefaultPrng.init(11);
    const r = prng.random();
    const ids = try a.alloc(u32, 10_000);
    defer a.free(ids);
    for (ids) |*v| v.* = r.uintLessThan(u32, config.vocab_size);
    for (ids[0..64]) |*v| v.* = config.ngram_eos;
    const prev = [_]u32{ r.uintLessThan(u32, config.vocab_size), config.ngram_eos, 7, 7, 7, 7, 7 };
    const rows = try a.alloc(i64, ids.len * h.n_heads);
    defer a.free(rows);
    h.rowIds(prev[0 .. h.ngram_size - 1], ids, rows);
    const row_bytes: u64 = if (table.bits == 16) table.dim * 2 else table.wcols * 4;
    try testing.expect(std.mem.max(i64, rows) * @as(i64, @intCast(row_bytes)) > 1 << 32);
    try expectArmsEqual(tbl, &h, &table, prev[0 .. h.ngram_size - 1], ids);
    try expectArmsEqual(tbl, &h, &table, prev[0 .. h.ngram_size - 1], ids[0..8192]);
}

test "ple gpu: batched embed matches per-slot CPU gather across heterogeneous histories" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const h = try testHash(4, 6);
    var fx = try writeFixture(8, h.total_rows, 64, 32, 3);
    defer fx.deinit();
    const tbl = try wrap(&fx.table);
    defer tbl.release();
    const prev_slots = [_][3]u32{
        .{ 11, 22, 33 },
        .{ 44, TEST_EOS, 55 },
        .{ TEST_EOS, TEST_EOS, 77 },
    };
    const ids_slots = [_][2]u32{
        .{ 101, 102 },
        .{ 201, TEST_EOS },
        .{ 301, 302 },
    };
    var prev_flat: [9]u32 = undefined;
    var ids_flat_i32: [6]i32 = undefined;
    var want = try testing.allocator.alloc(u16, 6 * h.n_heads * fx.table.dim);
    defer testing.allocator.free(want);
    const stride = 2 * h.n_heads * fx.table.dim;
    for (0..3) |b| {
        @memcpy(prev_flat[b * 3 ..][0..3], &prev_slots[b]);
        ids_flat_i32[b * 2] = @intCast(ids_slots[b][0]);
        ids_flat_i32[b * 2 + 1] = @intCast(ids_slots[b][1]);
        const slot_want = try cpuRows(&h, &fx.table, &prev_slots[b], &ids_slots[b]);
        defer testing.allocator.free(slot_want);
        @memcpy(want[b * stride ..][0..stride], slot_want);
    }
    const ishape = [_]c_int{ 3, 2 };
    const ids_arr = mlx.mlx_array_new_data(&ids_flat_i32, &ishape, 2, .int32);
    defer _ = mlx.mlx_array_free(ids_arr);
    const out = try embedBatched(mlx.gpuStream(), tbl, &h, &fx.table, ids_arr, &prev_flat, 3, 2);
    defer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_array_eval(out));
    const got_d = mlx.mlx_array_data_bfloat16(out) orelse return error.MlxArrayDataNull;
    try testing.expectEqualSlices(u16, want, got_d[0..want.len]);
}

test "ple gpu: F16 affine scales and biases match CPU gather bit-identically at 4-bit and 6-bit" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const h = try testHash(3, 8);
    inline for (.{ 4, 6 }) |bits| {
        var fx = try writeFixtureWithDtype(bits, h.total_rows, 128, 64, 17 + bits, true);
        defer fx.deinit();
        try testing.expect(fx.table.scale_f16);
        const tbl = try wrap(&fx.table);
        defer tbl.release();
        var prng = std.Random.DefaultPrng.init(23 + bits);
        var ids: [256]u32 = undefined;
        randIds(prng.random(), &ids);
        const prev = [_]u32{ 17, 404 };
        try expectArmsEqual(tbl, &h, &fx.table, &prev, &ids);
    }
}

test "ple gpu: non-multiple-of-32 head dims broadcast row across partial simdgroups bit-identically" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const h = try testHash(3, 4);
    const ids = [_]u32{ 5, 17, TEST_EOS, 42, 91, 3, 12, 88 };
    const prev = [_]u32{ 7, 19 };
    for ([_]u32{ 8, 40 }) |dim| {
        var fx = try writeFixture(4, h.total_rows, dim, 8, 1234 + @as(u64, dim));
        defer fx.deinit();
        const tbl = try wrap(&fx.table);
        defer tbl.release();
        try expectArmsEqual(tbl, &h, &fx.table, &prev, &ids);
    }
}
