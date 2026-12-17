//! Ultra-minimal Qwen4 QSA synchronous SSD KV offload (`--kv-offload-ssd`).
//!
//! Keeps only the recent KV tail window (default 4096 tokens) resident in RAM per QSA layer.
//! Completed historical blocks (`ratio` tokens each: K+V `[Hkv, ratio, D]` bf16 = 8 KiB on
//! Qwen4-35B-A3B) spill sequentially to one unlinked per-sequence temp file opened with
//! `F_NOCACHE` (Darwin) / `posix_fadvise(DONTNEED)` (Linux). During prefill/verify/decode,
//! selected historical blocks are read synchronously via coalesced parallel `pread` into a
//! compact `[1, Hkv, U*ratio, D]` bf16 buffer and fed straight into the existing two-segment
//! QSA attention kernels alongside the RAM tail.

const std = @import("std");
const builtin = @import("builtin");
const env = @import("../../env.zig");
const mlx = @import("../../mlx/ffi.zig");
const shared = @import("../util/shared.zig");
const crt = @import("../util/crt.zig");
const log = @import("../util/log.zig");
const materializedOwnedCopy = @import("../../mlx/array.zig").materializedOwnedCopy;
const DenseKVView = @import("../blocks/attention/kv_view.zig").DenseKVView;
const kv_cache = @import("cache.zig");
const KVCache = kv_cache.KVCache;
const KVCacheEntry = kv_cache.KVCacheEntry;

pub const DEFAULT_TAIL_WINDOW: usize = 4096;
pub const DEFAULT_SPILL_MIN: usize = 2048;
const IO_THREADS: usize = 8;
const MAX_RUN_BLOCKS: usize = 64;
const CHUNK_BLOCKS: usize = 16;
const MAX_RETAINED_SCRATCH: usize = 16 * 1024 * 1024; // Free large prefill host buffers right away; keep decode scratch warm.

pub const CliConfig = struct {
    enabled: bool = false,
    dir_buf: [std.fs.max_path_bytes]u8 = @splat(0),
    dir_len: usize = 0,
    tail_window: usize = DEFAULT_TAIL_WINDOW,
    spill_min: usize = DEFAULT_SPILL_MIN,
    temp_seq: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),

    pub fn dir(self: *const CliConfig) []const u8 {
        if (self.dir_len > 0) return self.dir_buf[0..self.dir_len];
        if (comptime builtin.os.tag == .windows) return if (env.get(.TEMP)) |t| std.mem.trimEnd(u8, std.mem.span(t), "/\\") else ".";
        if (env.get(.TMPDIR)) |t| {
            const s = std.mem.trimEnd(u8, std.mem.span(t), "/");
            if (s.len > 0) return s;
        }
        return "/tmp";
    }

    pub fn setDir(self: *CliConfig, path: ?[]const u8) void {
        if (path) |p| {
            const n = @min(p.len, self.dir_buf.len - 1);
            @memcpy(self.dir_buf[0..n], p[0..n]);
            self.dir_buf[n] = 0;
            self.dir_len = n;
        } else self.dir_len = 0;
    }
};

pub const cli_shared = shared.Shared(CliConfig, "qsa_ssd_offload_cli", .{}, @This());
pub fn cli() *CliConfig {
    return cli_shared.get();
}

const Extent = struct { start_block: u32, count: u32, file_off: u64 };
const ReadRun = struct { out_idx: usize, count: usize, file_off: u64 };

const LayerState = struct {
    extents: std.ArrayListUnmanaged(Extent) = .empty,
    spilled_blocks: u32 = 0,
    ratio: u32 = 0,
    h_kv: u32 = 0,
    head_dim: u32 = 0,
};

/// Temporary compact two-segment view (`ssd_k/v` + resident `tail_k/v`) and remapped block indices.
pub const CompactView = struct {
    view: DenseKVView,
    blocks: mlx.mlx_array,
    ssd_k: mlx.mlx_array,
    ssd_v: mlx.mlx_array,
    shift: c_int,

    pub fn deinit(self: *CompactView) void {
        self.view.deinit();
        if (self.blocks.ctx != null) _ = mlx.mlx_array_free(self.blocks);
        if (self.ssd_k.ctx != null) _ = mlx.mlx_array_free(self.ssd_k);
        if (self.ssd_v.ctx != null) _ = mlx.mlx_array_free(self.ssd_v);
    }
};

/// Small persistent POSIX worker pool for parallel `pread` across NVMe queue depth.
const ReadPool = struct {
    const Job = struct {
        fd: c_int = -1,
        runs: []const ReadRun = &.{},
        k_buf: []u8 = &.{},
        v_buf: []u8 = &.{},
        u_count: usize = 0,
        h_kv: usize = 0,
        blk_head_bytes: usize = 0,
        blk_half_bytes: usize = 0,
        block_bytes: usize = 0,
        next_run: std.atomic.Value(usize) = std.atomic.Value(usize).init(0),
        failed: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    };

    mutex: if (builtin.os.tag == .windows) void else std.c.pthread_mutex_t = if (builtin.os.tag == .windows) {} else .{},
    cond: if (builtin.os.tag == .windows) void else std.c.pthread_cond_t = if (builtin.os.tag == .windows) {} else .{},
    done_cond: if (builtin.os.tag == .windows) void else std.c.pthread_cond_t = if (builtin.os.tag == .windows) {} else .{},
    threads: [IO_THREADS - 1]?std.Thread = @splat(null),
    started: bool = false,
    stop: bool = false,
    gen: u64 = 0,
    active_workers: usize = 0,
    job: Job = .{},

    fn deinit(self: *ReadPool) void {
        if (comptime builtin.os.tag == .windows) return;
        if (!self.started) return;
        _ = std.c.pthread_mutex_lock(&self.mutex);
        self.stop = true;
        _ = std.c.pthread_cond_broadcast(&self.cond);
        _ = std.c.pthread_mutex_unlock(&self.mutex);
        for (&self.threads) |*slot| if (slot.*) |t| {
            t.join();
            slot.* = null;
        };
        self.started = false;
    }

    fn execute(self: *ReadPool, job: Job) !void {
        if (comptime builtin.os.tag == .windows) {
            var local = job;
            runJob(&local);
            return if (local.failed.load(.acquire)) error.SsdOffloadReadFailed else {};
        }
        if (job.runs.len <= 1) {
            var local = job;
            runJob(&local);
            return if (local.failed.load(.acquire)) error.SsdOffloadReadFailed else {};
        }
        if (!self.started) {
            self.started = true;
            for (&self.threads) |*slot| slot.* = std.Thread.spawn(.{}, workerMain, .{self}) catch null;
        }
        var n_workers: usize = 0;
        for (self.threads) |t| if (t != null) {
            n_workers += 1;
        };
        if (n_workers == 0) {
            var local = job;
            runJob(&local);
            return if (local.failed.load(.acquire)) error.SsdOffloadReadFailed else {};
        }
        _ = std.c.pthread_mutex_lock(&self.mutex);
        self.job = job;
        self.active_workers = n_workers;
        self.gen += 1;
        _ = std.c.pthread_cond_broadcast(&self.cond);
        _ = std.c.pthread_mutex_unlock(&self.mutex);

        runJob(&self.job);

        _ = std.c.pthread_mutex_lock(&self.mutex);
        while (self.active_workers > 0) _ = std.c.pthread_cond_wait(&self.done_cond, &self.mutex);
        const bad = self.job.failed.load(.acquire);
        _ = std.c.pthread_mutex_unlock(&self.mutex);
        if (bad) return error.SsdOffloadReadFailed;
    }

    fn workerMain(self: *ReadPool) void {
        if (comptime builtin.os.tag == .windows) return;
        var seen_gen: u64 = 0;
        while (true) {
            _ = std.c.pthread_mutex_lock(&self.mutex);
            while (!self.stop and self.gen == seen_gen) _ = std.c.pthread_cond_wait(&self.cond, &self.mutex);
            if (self.stop) {
                _ = std.c.pthread_mutex_unlock(&self.mutex);
                return;
            }
            seen_gen = self.gen;
            _ = std.c.pthread_mutex_unlock(&self.mutex);
            runJob(&self.job);
            _ = std.c.pthread_mutex_lock(&self.mutex);
            self.active_workers -= 1;
            if (self.active_workers == 0) _ = std.c.pthread_cond_signal(&self.done_cond);
            _ = std.c.pthread_mutex_unlock(&self.mutex);
        }
    }

    fn runJob(job: *Job) void {
        var chunk_buf: [CHUNK_BLOCKS * 8192]u8 align(16) = undefined;
        var heap_buf: []u8 = &.{};
        defer if (heap_buf.len > 0) std.heap.c_allocator.free(heap_buf);

        while (true) {
            const idx = job.next_run.fetchAdd(1, .monotonic);
            if (idx >= job.runs.len or job.failed.load(.monotonic)) break;
            const run = job.runs[idx];
            const max_per_io = @max(@as(usize, 1), @min(run.count, if (job.block_bytes <= chunk_buf.len) chunk_buf.len / job.block_bytes else 1));
            const need_bytes = max_per_io * job.block_bytes;
            const io_buf: []u8 = if (need_bytes <= chunk_buf.len) chunk_buf[0..need_bytes] else blk: {
                if (heap_buf.len < need_bytes) {
                    if (heap_buf.len > 0) std.heap.c_allocator.free(heap_buf);
                    heap_buf = std.heap.c_allocator.alloc(u8, need_bytes) catch {
                        job.failed.store(true, .release);
                        return;
                    };
                }
                break :blk heap_buf[0..need_bytes];
            };
            var done: usize = 0;
            while (done < run.count) {
                const take = @min(max_per_io, run.count - done);
                const off = run.file_off + @as(u64, done) * job.block_bytes;
                if (!preadAll(job.fd, io_buf[0 .. take * job.block_bytes], off)) {
                    job.failed.store(true, .release);
                    return;
                }
                for (0..take) |j| {
                    const src = io_buf[j * job.block_bytes ..][0..job.block_bytes];
                    const dst_blk = run.out_idx + done + j;
                    for (0..job.h_kv) |h| {
                        const dst_off = (h * job.u_count + dst_blk) * job.blk_head_bytes;
                        @memcpy(job.k_buf[dst_off..][0..job.blk_head_bytes], src[h * job.blk_head_bytes ..][0..job.blk_head_bytes]);
                        @memcpy(job.v_buf[dst_off..][0..job.blk_head_bytes], src[job.blk_half_bytes + h * job.blk_head_bytes ..][0..job.blk_head_bytes]);
                    }
                }
                done += take;
            }
        }
    }
};

pub const QsaSsdOffload = struct {
    allocator: std.mem.Allocator,
    fd: c_int = -1,
    file_end: u64 = 0,
    layers: []LayerState,
    pool: ReadPool = .{},
    logged_engaged: bool = false,
    stage_buf: []u8 = &.{},
    read_k_buf: []u8 = &.{},
    read_v_buf: []u8 = &.{},
    bitset: []u8 = &.{},
    unique_blocks: []u32 = &.{},
    remap_pos: []u32 = &.{},
    remap_out: []i32 = &.{},
    runs: std.ArrayListUnmanaged(ReadRun) = .empty,

    pub fn init(allocator: std.mem.Allocator, num_layers: usize) !*QsaSsdOffload {
        const self = try allocator.create(QsaSsdOffload);
        errdefer allocator.destroy(self);
        const layers = try allocator.alloc(LayerState, num_layers);
        errdefer allocator.free(layers);
        for (layers) |*l| l.* = .{};
        self.* = .{ .allocator = allocator, .fd = try openSpillFile(cli().dir()), .layers = layers };
        return self;
    }

    pub fn deinit(self: *QsaSsdOffload) void {
        self.pool.deinit();
        if (self.fd >= 0) crt.close(self.fd);
        for (self.layers) |*l| l.extents.deinit(self.allocator);
        self.allocator.free(self.layers);
        inline for (.{ self.stage_buf, self.read_k_buf, self.read_v_buf, self.bitset }) |b| if (b.len > 0) self.allocator.free(b);
        inline for (.{ self.unique_blocks, self.remap_pos }) |b| if (b.len > 0) self.allocator.free(b);
        if (self.remap_out.len > 0) self.allocator.free(self.remap_out);
        self.runs.deinit(self.allocator);
        self.allocator.destroy(self);
    }

    pub fn reset(self: *QsaSsdOffload) void {
        for (self.layers) |*l| {
            l.extents.clearRetainingCapacity();
            l.spilled_blocks = 0;
        }
        self.file_end = 0;
        if (self.fd >= 0 and comptime builtin.os.tag != .windows) {
            if (std.c.ftruncate(self.fd, 0) != 0) {
                // Close and lazily reopen a fresh unlinked file on next spill so disk blocks are released.
                _ = std.c.close(self.fd);
                self.fd = -1;
            }
        }
    }

    pub fn hasAnySpill(self: *const QsaSsdOffload) bool {
        for (self.layers) |l| if (l.spilled_blocks > 0) return true;
        return false;
    }

    pub fn hasLayerSpill(self: *const QsaSsdOffload, layer: u32) bool {
        return layer < self.layers.len and self.layers[layer].spilled_blocks > 0;
    }

    pub fn spilledBytes(self: *const QsaSsdOffload) u64 {
        return self.file_end;
    }

    fn ensureSlice(comptime T: type, allocator: std.mem.Allocator, buf: *[]T, need: usize) ![]T {
        if (buf.len < need) {
            const grown = try allocator.alloc(T, need);
            if (buf.len > 0) allocator.free(buf.*);
            buf.* = grown;
        }
        return buf.*[0..need];
    }

    /// Gather selected historical blocks from SSD into a compact two-segment view alongside `entry`'s RAM tail.
    pub fn gatherCompact(
        self: *QsaSsdOffload,
        entry: *const KVCacheEntry,
        layer: u32,
        blocks: mlx.mlx_array,
        ratio: u32,
        s: mlx.mlx_stream,
    ) !CompactView {
        const ls = &self.layers[layer];
        const base_blk: u32 = ls.spilled_blocks;
        if (base_blk == 0 or @as(usize, base_blk) * ratio != entry.base) return error.SsdOffloadInvalidGeometry;

        var blk_c = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(blk_c);
        try mlx.check(mlx.mlx_contiguous(&blk_c, blocks, false, s));
        try mlx.check(mlx.mlx_array_eval(blk_c));
        const bs = mlx.getShape(blk_c);
        const seq_len: usize = @intCast(bs[1]);
        const kb: usize = @intCast(bs[2]);
        const total_elems = seq_len * kb;
        const blk_ptr = mlx.mlx_array_data_int32(blk_c) orelse return error.SsdOffloadInvalidBlocks;
        const nb_i32: i32 = @intCast(entry.offset / ratio);
        const base_blk_i32: i32 = @intCast(base_blk);

        // 1. Collect sorted unique spilled block ids (< base_blk) via an L1 bitset.
        const bits = try ensureSlice(u8, self.allocator, &self.bitset, (@as(usize, base_blk) + 7) / 8);
        @memset(bits, 0);
        for (blk_ptr[0..total_elems]) |b| {
            if (b >= 0 and b < base_blk_i32) {
                const bu: usize = @intCast(b);
                bits[bu >> 3] |= @as(u8, 1) << @intCast(bu & 7);
            }
        }
        const unique = try ensureSlice(u32, self.allocator, &self.unique_blocks, base_blk);
        const remap_pos = try ensureSlice(u32, self.allocator, &self.remap_pos, base_blk);
        var u_count: usize = 0;
        for (bits, 0..) |byte_val, byte_i| {
            var v = byte_val;
            while (v != 0) : (v &= v - 1) {
                const blk_id: u32 = @intCast(byte_i * 8 + @as(usize, @ctz(v)));
                if (blk_id < base_blk) {
                    remap_pos[blk_id] = @intCast(u_count);
                    unique[u_count] = blk_id;
                    u_count += 1;
                }
            }
        }

        // 2. Remap block ids: [0..U) = SSD prefix, [U..U+tail_blocks) = RAM tail, sentinels preserved.
        const remap_out = try ensureSlice(i32, self.allocator, &self.remap_out, total_elems);
        const u_i32: i32 = @intCast(u_count);
        for (blk_ptr[0..total_elems], 0..) |b, i| {
            remap_out[i] = if (b < 0 or b >= nb_i32) b else if (b < base_blk_i32) @intCast(remap_pos[@intCast(b)]) else u_i32 + (b - base_blk_i32);
        }
        const remapped_blocks = mlx.mlx_array_new_data(remap_out.ptr, &[_]c_int{ 1, @intCast(seq_len), @intCast(kb) }, 3, .int32);
        errdefer _ = mlx.mlx_array_free(remapped_blocks);

        const shift: c_int = @intCast(entry.base - u_count * ratio);
        const kv_cap: c_int = @intCast(KVCache.bufferCapacity(entry.keys));
        if (u_count == 0) {
            return .{
                .view = .{ .k = entry.key_view, .v = entry.value_view, .owned = false, .kv_cap = kv_cap },
                .blocks = remapped_blocks,
                .ssd_k = .{ .ctx = null },
                .ssd_v = .{ .ctx = null },
                .shift = shift,
            };
        }

        // 3. Coalesce adjacent spilled blocks within the same extent into contiguous `pread` runs.
        const h_kv: usize = ls.h_kv;
        const head_dim: usize = ls.head_dim;
        const blk_head_bytes = @as(usize, ratio) * head_dim * 2;
        const blk_half_bytes = h_kv * blk_head_bytes;
        const block_bytes = 2 * blk_half_bytes;

        self.runs.clearRetainingCapacity();
        var ext_idx: usize = 0;
        const exts = ls.extents.items;
        var ui: usize = 0;
        while (ui < u_count) {
            const blk_id = unique[ui];
            while (ext_idx < exts.len and blk_id >= exts[ext_idx].start_block + exts[ext_idx].count) ext_idx += 1;
            if (ext_idx >= exts.len or blk_id < exts[ext_idx].start_block) return error.SsdOffloadExtentMissing;
            const ext = exts[ext_idx];
            var run_len: usize = 1;
            while (ui + run_len < u_count and run_len < MAX_RUN_BLOCKS and
                unique[ui + run_len] == blk_id + @as(u32, @intCast(run_len)) and
                blk_id + @as(u32, @intCast(run_len)) < ext.start_block + ext.count)
            {
                run_len += 1;
            }
            try self.runs.append(self.allocator, .{
                .out_idx = ui,
                .count = run_len,
                .file_off = ext.file_off + @as(u64, blk_id - ext.start_block) * block_bytes,
            });
            ui += run_len;
        }

        // 4. Parallel pread + scatter into [1, h_kv, U * ratio, head_dim] bf16 buffers.
        const k_buf = try ensureSlice(u8, self.allocator, &self.read_k_buf, u_count * blk_half_bytes);
        const v_buf = try ensureSlice(u8, self.allocator, &self.read_v_buf, u_count * blk_half_bytes);
        try self.pool.execute(.{
            .fd = self.fd,
            .runs = self.runs.items,
            .k_buf = k_buf,
            .v_buf = v_buf,
            .u_count = u_count,
            .h_kv = h_kv,
            .blk_head_bytes = blk_head_bytes,
            .blk_half_bytes = blk_half_bytes,
            .block_bytes = block_bytes,
        });

        const ssd_shape = [_]c_int{ 1, @intCast(h_kv), @intCast(u_count * ratio), @intCast(head_dim) };
        const ssd_k = mlx.mlx_array_new_data(k_buf.ptr, &ssd_shape, 4, .bfloat16);
        errdefer _ = mlx.mlx_array_free(ssd_k);
        const ssd_v = mlx.mlx_array_new_data(v_buf.ptr, &ssd_shape, 4, .bfloat16);
        errdefer _ = mlx.mlx_array_free(ssd_v);
        // Release large prefill host buffers immediately so RSS does not hold peak prefill reads across decode.
        if (self.read_k_buf.len > MAX_RETAINED_SCRATCH) {
            self.allocator.free(self.read_k_buf);
            self.read_k_buf = &.{};
        }
        if (self.read_v_buf.len > MAX_RETAINED_SCRATCH) {
            self.allocator.free(self.read_v_buf);
            self.read_v_buf = &.{};
        }

        // Lazy concat fallback (never evaluated when two-segment QSA kernels run).
        const concat_k = try concatAxis2(ssd_k, entry.key_view, s);
        errdefer _ = mlx.mlx_array_free(concat_k);
        const concat_v = try concatAxis2(ssd_v, entry.value_view, s);
        return .{
            .view = .{
                .k = concat_k,
                .v = concat_v,
                .owned = true,
                .prefix_k = ssd_k,
                .prefix_v = ssd_v,
                .tail_k = entry.key_view,
                .tail_v = entry.value_view,
                .has_split_prefix = true,
                .kv_cap = kv_cap,
            },
            .blocks = remapped_blocks,
            .ssd_k = ssd_k,
            .ssd_v = ssd_v,
            .shift = shift,
        };
    }
};

fn concatAxis2(a: mlx.mlx_array, b: mlx.mlx_array, s: mlx.mlx_stream) !mlx.mlx_array {
    const parts = [_]mlx.mlx_array{ a, b };
    const vec = mlx.mlx_vector_array_new_data(&parts, 2);
    defer _ = mlx.mlx_vector_array_free(vec);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_concatenate_axis(&out, vec, 2, s));
    return out;
}

/// Spill completed historical blocks beyond the RAM tail window to SSD and shed resident MLX KV arrays.
/// Returns `true` when a spill ran (in which case `sync_out`, if provided, has already been evaluated).
pub fn maybeSpillLayer(cache: *KVCache, layer: u32, ratio: u32, s: mlx.mlx_stream, sync_out: ?mlx.mlx_array) !bool {
    if (!cache.ssd_offload_enabled or cache.config.scheme != .off or ratio == 0) return false;
    const entry = &cache.entries[layer];
    if (!entry.initialized or entry.keep > 0 or entry.prefix_len > 0 or entry.shared_view) return false;
    if (entry.keys.ctx == null or entry.values.ctx == null) return false;
    if (mlx.mlx_array_dtype(entry.keys) != .bfloat16 or mlx.mlx_array_dtype(entry.values) != .bfloat16) return false;

    const k_sh = mlx.getShape(entry.keys);
    const v_sh = mlx.getShape(entry.values);
    if (k_sh.len != 4 or v_sh.len != 4 or k_sh[0] != 1 or v_sh[0] != 1 or k_sh[1] != v_sh[1] or k_sh[3] != v_sh[3]) return false;

    const cfg = cli();
    const tail_keep = @max(@as(usize, ratio), (cfg.tail_window / ratio) * ratio);
    const spill_min = @max(@as(usize, ratio), (cfg.spill_min / ratio) * ratio);
    const resident = entry.offset - entry.base;
    if (resident < tail_keep + spill_min) return false;

    const spill_tokens = ((resident - tail_keep) / ratio) * ratio;
    if (spill_tokens == 0) return false;
    const spill_blocks: u32 = @intCast(spill_tokens / ratio);

    if (cache.ssd_offload == null) cache.ssd_offload = try QsaSsdOffload.init(cache.allocator, cache.entries.len);
    const off = cache.ssd_offload.?;
    const ls = &off.layers[layer];
    const h_kv: u32 = @intCast(k_sh[1]);
    const head_dim: u32 = @intCast(k_sh[3]);
    if (ls.spilled_blocks == 0) {
        ls.ratio = ratio;
        ls.h_kv = h_kv;
        ls.head_dim = head_dim;
    } else if (ls.ratio != ratio or ls.h_kv != h_kv or ls.head_dim != head_dim) return error.SsdOffloadGeometryMismatch;

    // Slice spilled prefix + kept tail, then eval together with `sync_out` so pre-spill buffers free now.
    const st = [_]c_int{ 1, 1, 1, 1 };
    const sp_c: c_int = @intCast(spill_tokens);
    const res_c: c_int = @intCast(resident);
    var k_sp_v = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(k_sp_v);
    var v_sp_v = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(v_sp_v);
    try mlx.check(mlx.mlx_slice(&k_sp_v, entry.keys, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 1, k_sh[1], sp_c, k_sh[3] }, 4, &st, 4, s));
    try mlx.check(mlx.mlx_slice(&v_sp_v, entry.values, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 1, k_sh[1], sp_c, k_sh[3] }, 4, &st, 4, s));
    var k_sp = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(k_sp);
    var v_sp = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(v_sp);
    try mlx.check(mlx.mlx_contiguous(&k_sp, k_sp_v, false, s));
    try mlx.check(mlx.mlx_contiguous(&v_sp, v_sp_v, false, s));

    var k_tail_v = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(k_tail_v);
    var v_tail_v = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(v_tail_v);
    try mlx.check(mlx.mlx_slice(&k_tail_v, entry.keys, &[_]c_int{ 0, 0, sp_c, 0 }, 4, &[_]c_int{ 1, k_sh[1], res_c, k_sh[3] }, 4, &st, 4, s));
    try mlx.check(mlx.mlx_slice(&v_tail_v, entry.values, &[_]c_int{ 0, 0, sp_c, 0 }, 4, &[_]c_int{ 1, k_sh[1], res_c, k_sh[3] }, 4, &st, 4, s));
    const k_keep = try materializedOwnedCopy(s, k_tail_v);
    errdefer _ = mlx.mlx_array_free(k_keep);
    const v_keep = try materializedOwnedCopy(s, v_tail_v);
    errdefer _ = mlx.mlx_array_free(v_keep);

    const eval_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(eval_vec);
    if (sync_out) |out| if (out.ctx != null) {
        _ = mlx.mlx_vector_array_append_value(eval_vec, out);
    };
    inline for (.{ k_sp, v_sp, k_keep, v_keep }) |a| _ = mlx.mlx_vector_array_append_value(eval_vec, a);
    try mlx.check(mlx.mlx_eval(eval_vec));

    // Pack `[1, h_kv, spill_tokens, head_dim]` bf16 into block-interleaved `[block][K|V][h][ratio][D]`.
    const k_raw: [*]const u8 = @ptrCast(mlx.mlx_array_data_bfloat16(k_sp) orelse return error.SsdOffloadNullData);
    const v_raw: [*]const u8 = @ptrCast(mlx.mlx_array_data_bfloat16(v_sp) orelse return error.SsdOffloadNullData);
    const blk_head_bytes: usize = @as(usize, ratio) * head_dim * 2;
    const blk_half_bytes: usize = @as(usize, h_kv) * blk_head_bytes;
    const block_bytes: usize = 2 * blk_half_bytes;
    const head_stride_bytes: usize = spill_tokens * head_dim * 2;
    const stage = try QsaSsdOffload.ensureSlice(u8, off.allocator, &off.stage_buf, @as(usize, spill_blocks) * block_bytes);

    for (0..spill_blocks) |b| {
        const dst = stage[b * block_bytes ..][0..block_bytes];
        for (0..h_kv) |h| {
            const src_off = h * head_stride_bytes + b * blk_head_bytes;
            @memcpy(dst[h * blk_head_bytes ..][0..blk_head_bytes], k_raw[src_off..][0..blk_head_bytes]);
            @memcpy(dst[blk_half_bytes + h * blk_head_bytes ..][0..blk_head_bytes], v_raw[src_off..][0..blk_head_bytes]);
        }
    }

    var new_k_view = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(new_k_view);
    var new_v_view = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(new_v_view);
    try mlx.check(mlx.mlx_array_set(&new_k_view, k_keep));
    try mlx.check(mlx.mlx_array_set(&new_v_view, v_keep));

    const write_off = off.file_end;
    if (!pwriteAll(off.fd, stage, write_off)) return error.SsdOffloadWriteFailed;
    if (comptime builtin.os.tag == .linux) _ = posix_fadvise(off.fd, @intCast(write_off), @intCast(stage.len), 4);
    try ls.extents.append(off.allocator, .{ .start_block = ls.spilled_blocks, .count = spill_blocks, .file_off = write_off });

    // All fallible operations completed; commit ownership swap & metadata atomically (no error path past here).
    off.file_end += stage.len;
    ls.spilled_blocks += spill_blocks;
    if (off.stage_buf.len > MAX_RETAINED_SCRATCH) {
        off.allocator.free(off.stage_buf);
        off.stage_buf = &.{};
    }
    inline for (.{ entry.keys, entry.values, entry.key_view, entry.value_view }) |a| _ = mlx.mlx_array_free(a);
    entry.keys = k_keep;
    entry.values = v_keep;
    entry.key_view = new_k_view;
    entry.value_view = new_v_view;
    entry.base += spill_tokens;
    _ = mlx.mlx_clear_cache();

    if (!off.logged_engaged) {
        off.logged_engaged = true;
        log.info("[kv-offload-ssd] engaged: layer={d} tail={d} block_bytes={d} dir={s}\n", .{ layer, tail_keep, block_bytes, cfg.dir() });
    }
    return true;
}

// ── POSIX / OS file helpers ──

fn openSpillFile(dir_path: []const u8) !c_int {
    if (comptime builtin.os.tag == .windows) return error.SsdOffloadUnsupportedOs;
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const pid: u64 = @intCast(std.c.getpid());
    const trimmed = std.mem.trimEnd(u8, dir_path, "/");
    const root = if (trimmed.len > 0) trimmed else "/tmp";
    for (0..16) |_| {
        const seq = cli().temp_seq.fetchAdd(1, .monotonic);
        const s = std.fmt.bufPrint(path_buf[0 .. path_buf.len - 1], "{s}/mlx-serve-qsa-kv-{d}-{d}.tmp", .{ root, pid, seq }) catch return error.NameTooLong;
        path_buf[s.len] = 0;
        const path_z: [*:0]const u8 = @ptrCast(path_buf[0..s.len :0].ptr);
        const fd = std.c.open(path_z, .{ .ACCMODE = .RDWR, .CREAT = true, .EXCL = true, .CLOEXEC = true }, @as(std.c.mode_t, 0o600));
        if (fd >= 0) {
            // Unlink immediately so disk space is reclaimed even on crash / SIGKILL; refuse to write if unlink fails.
            if (std.c.unlink(path_z) != 0) {
                _ = std.c.close(fd);
                return error.SsdOffloadUnlinkFailed;
            }
            if (comptime builtin.os.tag.isDarwin()) {
                if (std.c.fcntl(fd, std.c.F.NOCACHE, @as(c_int, 1)) != 0) {
                    log.warn("[kv-offload-ssd] F_NOCACHE failed on spill file; OS page cache may buffer reads/writes\n", .{});
                }
            }
            return fd;
        }
    }
    return error.SsdOffloadOpenFailed;
}

fn preadAll(fd: c_int, buf: []u8, offset: u64) bool {
    var done: usize = 0;
    while (done < buf.len) {
        const got = crt.pread(fd, buf[done..].ptr, buf.len - done, @intCast(offset + done));
        if (got < 0) {
            if (std.c._errno().* == @intFromEnum(std.c.E.INTR)) continue;
            return false;
        }
        if (got == 0) return false;
        done += @intCast(got);
    }
    return true;
}

fn pwriteAll(fd: c_int, data: []const u8, offset: u64) bool {
    if (comptime builtin.os.tag == .windows) return false;
    var done: usize = 0;
    while (done < data.len) {
        const put = std.c.pwrite(fd, data[done..].ptr, data.len - done, @intCast(offset + done));
        if (put < 0) {
            if (std.c._errno().* == @intFromEnum(std.c.E.INTR)) continue;
            return false;
        }
        if (put == 0) return false;
        done += @intCast(put);
    }
    return true;
}

extern "c" fn posix_fadvise(fd: c_int, offset: i64, len: i64, advice: c_int) c_int;

// ── Unit tests ──

const testing = std.testing;
const parity = @import("../testing/parity.zig");
const qsa_decode = @import("../blocks/attention/sparse_block/decode.zig");
const qsa_mask = @import("../blocks/attention/sparse_block/mask.zig");

test "qsa_ssd_offload: spill/shed bounds resident RAM and selective reads are bit-exact against in-RAM KVCache" {
    if (comptime builtin.os.tag == .windows) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const ta = testing.allocator;
    const ratio: u32 = 4;
    const h_q: c_int = 24;
    const h_kv: c_int = 2;
    const hd: c_int = 256;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));

    const saved_enabled = cli().enabled;
    const saved_tail = cli().tail_window;
    const saved_spill = cli().spill_min;
    defer {
        cli().enabled = saved_enabled;
        cli().tail_window = saved_tail;
        cli().spill_min = saved_spill;
    }
    cli().enabled = true;
    cli().tail_window = 128; // 32 blocks kept in RAM
    cli().spill_min = 64; // spill in >= 16-block increments

    var ram_cache = try KVCache.init(ta, 1);
    defer ram_cache.deinit();
    var ssd_cache = try KVCache.init(ta, 1);
    defer ssd_cache.deinit();
    ssd_cache.ssd_offload_enabled = true;

    var prng = std.Random.DefaultPrng.init(0x55D0_F10A);
    const rnd = prng.random();

    // 4 prefill chunks (256 tok each) + 3 ragged decode tokens (1027 tokens = 256 complete blocks + 3 tail).
    for ([_]c_int{ 256, 256, 256, 256, 1, 1, 1 }) |clen| {
        const k = try parity.testRandWeightBf16(rnd, &[_]c_int{ 1, h_kv, clen, hd }, s);
        defer _ = mlx.mlx_array_free(k);
        const v = try parity.testRandWeightBf16(rnd, &[_]c_int{ 1, h_kv, clen, hd }, s);
        defer _ = mlx.mlx_array_free(v);
        var rv = try ram_cache.update(0, k, v, s, 0);
        rv.deinit();
        var sv = try ssd_cache.update(0, k, v, s, 0);
        sv.deinit();
        _ = try maybeSpillLayer(&ssd_cache, 0, ratio, s, null);
    }

    // Verify resident RAM was shed well below full RAM while logical length and disk bytes match.
    try testing.expectEqual(@as(usize, 1027), ram_cache.seqLen(0));
    try testing.expectEqual(@as(usize, 1027), ssd_cache.seqLen(0));
    try testing.expect(ssd_cache.hasSsdLayerSpill(0));
    try testing.expectEqual(@as(usize, 896), ssd_cache.entries[0].base); // 224 blocks spilled across 4 extents
    try testing.expect(ssd_cache.residentBytes() < ram_cache.residentBytes() / 2);
    try testing.expectEqual(@as(u64, 224 * 2 * h_kv * ratio * hd * 2), ssd_cache.ssd_offload.?.spilledBytes());

    const q = try parity.testRandWeightBf16(rnd, &[_]c_int{ 1, h_q, 1, hd }, s);
    defer _ = mlx.mlx_array_free(q);
    var ram_view = try ram_cache.denseView(0, s);
    defer ram_view.deinit();

    // Mixed (extents 0..3 + RAM tail 224..255), all-SSD non-contiguous, and all-RAM (U == 0).
    const selections = [_][16]i32{
        .{ 0, 1, 2, 15, 31, 32, 63, 95, 96, 159, 160, 223, 224, 230, 245, 255 },
        .{ 0, 5, 17, 31, 44, 63, 88, 95, 111, 130, 159, 175, 190, 205, 220, 223 },
        .{ 224, 225, 226, 227, 228, 229, 230, 231, 235, 238, 240, 244, 248, 250, 253, 255 },
    };
    for (selections) |sel| {
        const blk_arr = mlx.mlx_array_new_data(&sel, &[_]c_int{ 1, 1, 16 }, 3, .int32);
        defer _ = mlx.mlx_array_free(blk_arr);
        var compact = try ssd_cache.ssd_offload.?.gatherCompact(&ssd_cache.entries[0], 0, blk_arr, ratio, s);
        defer compact.deinit();

        const ram_out = if (try qsa_decode.attend(s, q, ram_view.k, ram_view.v, blk_arr, @intCast(ratio), scale)) |o| o else blk: {
            const m = try qsa_mask.qsaMaskFromBlocks(s, blk_arr, 1027, @intCast(ratio));
            defer _ = mlx.mlx_array_free(m);
            break :blk try qsa_mask.qsaMaskArm(s, q, ram_view.k, ram_view.v, scale, m);
        };
        defer _ = mlx.mlx_array_free(ram_out);

        const ssd_out = if (compact.view.has_split_prefix) blk: {
            if (try qsa_decode.attendTwoSeg(s, q, compact.view.prefix_k, compact.view.prefix_v, compact.view.tail_k, compact.view.tail_v, compact.blocks, @intCast(ratio), scale)) |o| break :blk o;
            const m = try qsa_mask.qsaMaskFromBlocks(s, compact.blocks, mlx.getShape(compact.view.k)[2], @intCast(ratio));
            defer _ = mlx.mlx_array_free(m);
            break :blk try qsa_mask.qsaMaskArm(s, q, compact.view.k, compact.view.v, scale, m);
        } else blk: {
            if (try qsa_decode.attend(s, q, compact.view.k, compact.view.v, compact.blocks, @intCast(ratio), scale)) |o| break :blk o;
            const m = try qsa_mask.qsaMaskFromBlocks(s, compact.blocks, mlx.getShape(compact.view.k)[2], @intCast(ratio));
            defer _ = mlx.mlx_array_free(m);
            break :blk try qsa_mask.qsaMaskArm(s, q, compact.view.k, compact.view.v, scale, m);
        };
        defer _ = mlx.mlx_array_free(ssd_out);

        try testing.expect(try parity.bf16BitsEqual(ram_out, ssd_out));
    }

    // Multi-row verify selection (S = 4) across all 4 extents + RAM tail + INT_MAX sentinel.
    const q4 = try parity.testRandWeightBf16(rnd, &[_]c_int{ 1, h_q, 4, hd }, s);
    defer _ = mlx.mlx_array_free(q4);
    const imax = std.math.maxInt(i32);
    const verify_sel = [_]i32{
        0, 3,  31, 32, 96,  223, 224, 240,
        1, 4,  30, 64, 128, 225, 241, imax,
        2, 10, 48, 95, 160, 226, 242, 250,
        5, 11, 63, 97, 200, 227, 243, 255,
    };
    const vblk = mlx.mlx_array_new_data(&verify_sel, &[_]c_int{ 1, 4, 8 }, 3, .int32);
    defer _ = mlx.mlx_array_free(vblk);
    var vcompact = try ssd_cache.ssd_offload.?.gatherCompact(&ssd_cache.entries[0], 0, vblk, ratio, s);
    defer vcompact.deinit();

    const ram_vmask = try qsa_mask.qsaMaskFromBlocks(s, vblk, 1027, @intCast(ratio));
    defer _ = mlx.mlx_array_free(ram_vmask);
    const ram_vout = try qsa_mask.qsaMaskArm(s, q4, ram_view.k, ram_view.v, scale, ram_vmask);
    defer _ = mlx.mlx_array_free(ram_vout);

    const ssd_vmask = try qsa_mask.qsaMaskFromBlocks(s, vcompact.blocks, mlx.getShape(vcompact.view.k)[2], @intCast(ratio));
    defer _ = mlx.mlx_array_free(ssd_vmask);
    const ssd_vout = try qsa_mask.qsaMaskArm(s, q4, vcompact.view.k, vcompact.view.v, scale, ssd_vmask);
    defer _ = mlx.mlx_array_free(ssd_vout);
    try testing.expect(try parity.maxAbsDiffF32(ram_vout, ssd_vout, s) < 1e-2);

    // Snapshot refuses spilled cache; tail rollback preserves spill; truncate(0) cleans up.
    try testing.expectError(error.SsdOffloadNotSnapshottable, ssd_cache.snapshot());
    try ssd_cache.truncate(1024, s);
    try testing.expectEqual(@as(usize, 1024), ssd_cache.seqLen(0));
    try testing.expect(ssd_cache.hasSsdLayerSpill(0));
    try ssd_cache.truncate(0, s);
    try testing.expectEqual(@as(usize, 0), ssd_cache.seqLen(0));
    try testing.expect(!ssd_cache.hasSsdSpill());
    try testing.expectEqual(@as(u64, 0), ssd_cache.ssd_offload.?.spilledBytes());
}
