//! Live NVMe-paged active KV block pager (`MFlashKvPager`).
//!
//! Unites `IoPool` (4 KiB direct `F_NOCACHE` multi-queue NVMe I/O), global cross-layer
//! exact-LRU `CachePlanner`, and a persistent unified-memory GPU block slab (`GpuBlockSlab`)
//! with zero-copy `sparse_block/decode.attendSplitTail` for BOTH:
//!   1. Native block-sparse Qwen 4 QSA (`ctx.qsa_blocks`, `ratio = 4`, exact 8 KiB = 2 pages/block)
//!      with optional non-blocking speculative async prefetch across intervening GDN layers.
//!   2. Universal training-free MSA2 (`--msa2-budget`, `block = 16`) keeping `msa2_k_bar` + hot LRU
//!      slab in unified RAM while cold historical KV blocks reside on NVMe SSD.
//!
//! Two fast paths eliminate the CPU staging copy and GPU->CPU pipeline drains:
//!   - Zero-sync GPU-LUT path: when all spilled blocks of `(history_id, layer)` fit in `GpuBlockSlab`
//!     (`evictions == 0` / resident), remaps `blocks` -> `slot_ids` asynchronously on GPU via a
//!     cached `int32` LUT and calls `attendSplitTail` directly — zero `mlx_array_eval(blocks)` and
//!     zero KV bytes copied.
//!   - Zero-copy miss-delta path: once capacity fills and LRU evictions begin, fetches ONLY the
//!     cold NVMe miss delta into `GpuBlockSlab` and passes the tiny `[1, 1, kb]` `int32` `slot_ids`
//!     table straight into `attendSplitTail` — zero bytes copied on RAM slab hits.
//!
//! Arbitrary dense `(h_kv, block_tokens, head_dim, v_head_dim, bf16/f16/f32)` geometries are
//! supported by striping each logical KV block across `ceil((k_bytes + v_bytes) / 4096)` contiguous
//! 4 KiB NVMe pages, falling back cleanly to compact gather + SDPA outside the fused kernel set.
//! When disabled (`--mflash-kv-ram 0` / off), zero allocations and zero SSD files occur.

const std = @import("std");
const builtin = @import("builtin");
const env = @import("../../env.zig");
const mlx = @import("../../mlx/ffi.zig");
const crt = @import("../util/crt.zig");
const log = @import("../util/log.zig");
const mflash_io = @import("mflash_io.zig");
const mflash_planner = @import("mflash_planner.zig");

pub const BLOCK_BYTES: u32 = mflash_io.BLOCK_BYTES;
pub const BlockKey = mflash_planner.BlockKey;
pub const BlockAsk = mflash_planner.BlockAsk;
/// Default number of newly decoded tokens held in the zero-copy GPU `recent_k`/`recent_v`
/// Eliminates 15/16 of decode-time `mlx_eval` spill syncs and GPU-LUT reallocations.
pub const DEFAULT_DECODE_SPILL_BATCH_TOKENS: u32 = 64;
/// Contiguous gap & extent limits (in KV blocks) for sorted `F_NOCACHE` NVMe read coalescing.
/// Bridging <= 2-block (16 KiB) gaps keeps read amplification ~1.1x while coalescing sequential
/// and LBA-relocated runs into up to 256 KiB (32-block) extents.
pub const MAX_COALESCE_GAP_BLOCKS: usize = 2;
pub const MAX_COALESCE_EXTENT_BLOCKS: usize = 32;
/// Parse a byte-size string (`0`, `off`, bare integer bytes, or `<n>{B,KB,MB,GB}`).
pub fn parseSizeBytes(s: []const u8) !u64 {
    if (s.len == 0 or std.mem.eql(u8, s, "off") or std.mem.eql(u8, s, "0")) return 0;
    var end: usize = s.len;
    var mult: u64 = 1;
    if (std.mem.endsWith(u8, s, "GB") or std.mem.endsWith(u8, s, "gb")) {
        end -= 2;
        mult = 1024 * 1024 * 1024;
    } else if (std.mem.endsWith(u8, s, "MB") or std.mem.endsWith(u8, s, "mb")) {
        end -= 2;
        mult = 1024 * 1024;
    } else if (std.mem.endsWith(u8, s, "KB") or std.mem.endsWith(u8, s, "kb")) {
        end -= 2;
        mult = 1024;
    } else if (std.mem.endsWith(u8, s, "B") or std.mem.endsWith(u8, s, "b")) {
        end -= 1;
    }
    if (end == 0) return error.InvalidSize;
    const n = std.fmt.parseInt(u64, s[0..end], 10) catch return error.InvalidSize;
    return std.math.mul(u64, n, mult) catch return error.InvalidSize;
}

/// Resolve and ensure the private owner-only backing directory for active-KV NVMe swap files.
/// Never falls back to `/tmp`; requires `--mflash-kv-dir` / `MLX_SERVE_MFLASH_KV_DIR` or a
/// per-user home directory (`$HOME/.mlx-serve/mflash-kv`).
pub fn configuredBackingDir(allocator: std.mem.Allocator) ![]u8 {
    if (env.span(.MLX_SERVE_MFLASH_KV_DIR)) |dir| {
        if (dir.len > 0) {
            // Support comma-separated multi-SSD RAID-0 directories (e.g. "/path/a,/path/b").
            var it = std.mem.splitScalar(u8, dir, ',');
            var count: usize = 0;
            while (it.next()) |part| {
                const trimmed = std.mem.trim(u8, part, " \t");
                if (trimmed.len > 0) {
                    try ensureDirExists(allocator, trimmed);
                    count += 1;
                }
            }
            if (count > 0) return allocator.dupe(u8, dir);
        }
    }
    if (env.span(.HOME)) |home| {
        if (home.len > 0) {
            const parent = try std.fmt.allocPrint(allocator, "{s}/.mlx-serve", .{home});
            defer allocator.free(parent);
            try ensureDirExists(allocator, parent);
            const sub = try std.fmt.allocPrint(allocator, "{s}/.mlx-serve/mflash-kv", .{home});
            errdefer allocator.free(sub);
            try ensureDirExists(allocator, sub);
            return sub;
        }
    }
    return error.NoPrivateBackingDir;
}

pub fn ensureDirExists(allocator: std.mem.Allocator, path: []const u8) !void {
    const z = try allocator.allocSentinel(u8, path.len, 0);
    defer allocator.free(z);
    @memcpy(z, path);
    crt.mkdirPrivate(z.ptr);
}

pub fn currentPid() u32 {
    return switch (builtin.os.tag) {
        .windows => 0,
        else => @intCast(std.c.getpid()),
    };
}

/// Dense KV block geometry for multi-page striping onto 4 KiB `MFlashStore` pages.
pub const BlockGeometry = struct {
    h_kv: u32,
    block_tokens: u32,
    head_dim: u32,
    v_head_dim: u32,
    dtype: mlx.mlx_dtype,

    pub fn elemBytes(self: BlockGeometry) !usize {
        return switch (self.dtype) {
            .bfloat16, .float16 => 2,
            .float32 => 4,
            else => error.UnsupportedDtype,
        };
    }

    pub fn kHeadBytes(self: BlockGeometry) !usize {
        const eb = try self.elemBytes();
        return @as(usize, self.block_tokens) * @as(usize, self.head_dim) * eb;
    }

    pub fn vHeadBytes(self: BlockGeometry) !usize {
        const eb = try self.elemBytes();
        return @as(usize, self.block_tokens) * @as(usize, self.v_head_dim) * eb;
    }

    pub fn kBytes(self: BlockGeometry) !usize {
        return @as(usize, self.h_kv) * try self.kHeadBytes();
    }

    pub fn vBytes(self: BlockGeometry) !usize {
        return @as(usize, self.h_kv) * try self.vHeadBytes();
    }

    pub fn totalBytes(self: BlockGeometry) !usize {
        if (self.h_kv == 0 or self.block_tokens == 0 or self.head_dim == 0 or self.v_head_dim == 0) {
            return error.InvalidGeometry;
        }
        return (try self.kBytes()) + (try self.vBytes());
    }

    pub fn pagesPerBlock(self: BlockGeometry) !u32 {
        const total = try self.totalBytes();
        const pages = (total + BLOCK_BYTES - 1) / BLOCK_BYTES;
        if (pages == 0 or pages > std.math.maxInt(u32)) return error.InvalidGeometry;
        return @intCast(pages);
    }
};

pub const PagerStats = struct {
    hits: u64 = 0,
    misses: u64 = 0,
    protected_hits: u64 = 0,
    ssd_reads: u64 = 0,
    ssd_writes: u64 = 0,
    bytes_read: u64 = 0,
    bytes_written: u64 = 0,
    slab_fetch_bytes: u64 = 0,
    coalesced_runs: u64 = 0,
    batch_count: u64 = 0,
    io_submit_ns: u64 = 0,
    io_wait_ns: u64 = 0,
    gpu_eval_wait_ns: u64 = 0,
    gpu_sync_ns: u64 = 0,
    unpack_ns: u64 = 0,
    plan_ns: u64 = 0,
    syncs_count: u64 = 0,
    host_evals_count: u64 = 0,
    async_issues: u64 = 0,
    prefetch_ready: u64 = 0,
    prefetch_stall: u64 = 0,
    lba_relocations: u64 = 0,
    lazy_writebacks: u64 = 0,
    evictions: u64 = 0,
    spec_prefetch_hits: u64 = 0,
    spec_prefetch_submitted: u64 = 0,
    blocks_spilled: u64 = 0,
    pages_spilled: u64 = 0,
    gpu_lut_steps: u64 = 0,
    direct_slab_steps: u64 = 0,
    fallback_gather_steps: u64 = 0,
    lut_rebuilds: u64 = 0,
    resident_layers: u64 = 0,
    paged_layers: u64 = 0,

    pub fn add(self: *PagerStats, o: PagerStats) void {
        self.hits += o.hits;
        self.misses += o.misses;
        self.protected_hits += o.protected_hits;
        self.ssd_reads += o.ssd_reads;
        self.ssd_writes += o.ssd_writes;
        self.bytes_read += o.bytes_read;
        self.bytes_written += o.bytes_written;
        self.slab_fetch_bytes += o.slab_fetch_bytes;
        self.coalesced_runs += o.coalesced_runs;
        self.batch_count += o.batch_count;
        self.io_submit_ns += o.io_submit_ns;
        self.io_wait_ns += o.io_wait_ns;
        self.gpu_eval_wait_ns += o.gpu_eval_wait_ns;
        self.gpu_sync_ns += o.gpu_sync_ns;
        self.unpack_ns += o.unpack_ns;
        self.plan_ns += o.plan_ns;
        self.syncs_count += o.syncs_count;
        self.host_evals_count += o.host_evals_count;
        self.async_issues += o.async_issues;
        self.prefetch_ready += o.prefetch_ready;
        self.prefetch_stall += o.prefetch_stall;
        self.lba_relocations += o.lba_relocations;
        self.lazy_writebacks += o.lazy_writebacks;
        self.evictions += o.evictions;
        self.spec_prefetch_hits += o.spec_prefetch_hits;
        self.spec_prefetch_submitted += o.spec_prefetch_submitted;
        self.blocks_spilled += o.blocks_spilled;
        self.pages_spilled += o.pages_spilled;
        self.gpu_lut_steps += o.gpu_lut_steps;
        self.direct_slab_steps += o.direct_slab_steps;
        self.fallback_gather_steps += o.fallback_gather_steps;
        self.lut_rebuilds += o.lut_rebuilds;
        self.resident_layers += o.resident_layers;
        self.paged_layers += o.paged_layers;
    }

    pub fn hitRate(self: PagerStats) f64 {
        const denom = self.hits + self.misses;
        if (denom == 0) return 0.0;
        return @as(f64, @floatFromInt(self.hits)) / @as(f64, @floatFromInt(denom));
    }
};

pub const GatheredKV = struct {
    k: mlx.mlx_array,
    v: mlx.mlx_array,
    selected_blocks: usize,
    tail_len: usize,

    pub fn deinit(self: *GatheredKV) void {
        if (self.k.ctx != null) _ = mlx.mlx_array_free(self.k);
        if (self.v.ctx != null) _ = mlx.mlx_array_free(self.v);
        self.k = .{ .ctx = null };
        self.v = .{ .ctx = null };
    }
};

pub const LayerKey = struct {
    history_id: u32,
    layer: u16,
};

pub const LayerMeta = struct {
    spilled_blocks: u32 = 0,
    pages_per_block: u32 = 0,
    block_tokens: u32 = 0,
    h_kv: u32 = 0,
    head_dim: u32 = 0,
    v_head_dim: u32 = 0,
    dtype: mlx.mlx_dtype = .bfloat16,
    last_selected: std.ArrayList(i32) = .empty,
    /// Active selection width (`kb`) last requested on this layer (drives resident-vs-paged slab fairness).
    last_kb: u32 = 0,
    /// Number of paged direct-slab steps executed on this layer (drives one-time LBA co-location).
    paged_steps: u32 = 0,
    /// Number of spatial LBA co-location passes already performed on this layer.
    relocate_count: u8 = 0,
    /// True iff every spilled logical block `[0 .. spilled_blocks)` is currently resident
    /// in `gpu_slab` at the slot index recorded in `host_lut[bid]`.
    all_resident: bool = true,
    /// Host mirror of `logical_bid -> gpu_slab slot_idx` while `all_resident`.
    host_lut: std.ArrayList(i32) = .empty,
    /// Cached GPU-resident `[spilled_blocks]` `int32` LUT array (rebuilt lazily only when `lut_dirty`).
    gpu_lut: mlx.mlx_array = .{ .ctx = null },
    lut_dirty: bool = true,
    /// Number of `host_lut` entries modified since the last `gpu_lut` upload (throttles DMA churn).
    lut_dirty_count: u32 = 0,
    /// True when an eviction could not be patched in-place into `gpu_lut` (must upload before attend!).
    lut_has_stale_evict: bool = false,
    /// Async GPU-LUT step counter (throttles background RAID-0 backfill waves).
    async_steps: u32 = 0,
    /// Retained handle to the prior step's `blocks` tensor for non-blocking async GPU-LUT backfill.
    pending_async_blocks: mlx.mlx_array = .{ .ctx = null },
    pub fn freeGpuLut(self: *LayerMeta) void {
        if (self.gpu_lut.ctx != null) {
            _ = mlx.mlx_array_free(self.gpu_lut);
            self.gpu_lut = .{ .ctx = null };
        }
        self.lut_dirty = true;
    }

    pub fn freePendingAsyncBlocks(self: *LayerMeta) void {
        if (self.pending_async_blocks.ctx != null) {
            _ = mlx.mlx_array_free(self.pending_async_blocks);
            self.pending_async_blocks = .{ .ctx = null };
        }
    }

    pub fn ensureGpuLut(self: *LayerMeta, nb: u32) !mlx.mlx_array {
        if (!self.lut_dirty and self.gpu_lut.ctx != null and mlx.getShape(self.gpu_lut)[0] == @as(c_int, @intCast(nb))) {
            return self.gpu_lut;
        }
        self.freeGpuLut();
        const shape = [_]c_int{@intCast(nb)};
        self.gpu_lut = mlx.mlx_array_new_data(self.host_lut.items.ptr, &shape, 1, .int32);
        self.lut_dirty = false;
        self.lut_dirty_count = 0;
        self.lut_has_stale_evict = false;
        return self.gpu_lut;
    }

    pub fn deinit(self: *LayerMeta, allocator: std.mem.Allocator) void {
        self.freeGpuLut();
        self.freePendingAsyncBlocks();
        self.host_lut.deinit(allocator);
        self.last_selected.deinit(allocator);
    }
};

/// Persistent unified-memory GPU block slab paired 1:1 with a global logical-block `CachePlanner`.
/// Slot `s` (`0 .. block_cap - 1`) occupies token rows `[s * block_tokens .. (s + 1) * block_tokens)`
/// in `k` and `v`. Read-only during attention (zero copy on hits; miss-delta-only updates on misses).
pub const GpuBlockSlab = struct {
    geom: BlockGeometry,
    elem_bytes: usize,
    k_row_bytes: usize,
    v_row_bytes: usize,
    k_head_bytes: usize,
    v_head_bytes: usize,
    k_blk_bytes: usize,
    v_blk_bytes: usize,
    ppb: u32,
    disk_blk_bytes: usize,
    block_cap: u32,
    total_tokens: usize,
    k: mlx.mlx_array,
    v: mlx.mlx_array,
    k_ptr: [*]u8,
    v_ptr: [*]u8,
    planner: mflash_planner.CachePlanner,
    /// Maps logical `(history_id, layer, logical_bid, gen)` -> starting 4 KiB SSD LBA.
    lba_map: std.AutoHashMapUnmanaged(BlockKey, u64) = .{},
    next_lba: u64 = 0,
    free_lbas: std.ArrayList(u64) = .empty,
    /// Reusable page-aligned DMA scratch buffer for NVMe cold-miss reads (sized to max miss wave).
    io_scratch: []align(BLOCK_BYTES) u8 = &.{},
    last_seen_evictions: u64 = 0,
    /// True when slot `s` holds a hot-installed block whose authoritative copy is in `gpu_slab`
    /// and has NOT yet been written back to NVMe. Flushed lazily only if/when `s` is evicted.
    slot_dirty: []bool,

    pub fn init(
        allocator: std.mem.Allocator,
        geom: BlockGeometry,
        ram_budget_bytes: u64,
        s: mlx.mlx_stream,
    ) !GpuBlockSlab {
        const elem_bytes = try geom.elemBytes();
        const k_head_bytes = try geom.kHeadBytes();
        const v_head_bytes = try geom.vHeadBytes();
        const k_blk_bytes = try geom.kBytes();
        const v_blk_bytes = try geom.vBytes();
        const ppb = try geom.pagesPerBlock();
        const disk_blk_bytes: usize = @as(usize, ppb) * BLOCK_BYTES;
        const raw_cap = ram_budget_bytes / disk_blk_bytes;
        if (raw_cap == 0) return error.SlabTooSmallForBlock;
        const block_cap: u32 = @intCast(@min(raw_cap, @as(u64, std.math.maxInt(u32))));
        const total_tokens: usize = @as(usize, block_cap) * @as(usize, geom.block_tokens);

        var planner = try mflash_planner.CachePlanner.init(allocator, block_cap);
        errdefer planner.deinit();
        const slot_dirty = try allocator.alloc(bool, block_cap);
        errdefer allocator.free(slot_dirty);
        @memset(slot_dirty, false);

        const k_shape = [_]c_int{ 1, @intCast(geom.h_kv), @intCast(total_tokens), @intCast(geom.head_dim) };
        const v_shape = [_]c_int{ 1, @intCast(geom.h_kv), @intCast(total_tokens), @intCast(geom.v_head_dim) };
        var k_arr = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(k_arr);
        var v_arr = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(v_arr);
        try mlx.check(mlx.mlx_zeros(&k_arr, &k_shape, 4, geom.dtype, s));
        try mlx.check(mlx.mlx_zeros(&v_arr, &v_shape, 4, geom.dtype, s));
        const ev = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(ev);
        _ = mlx.mlx_vector_array_append_value(ev, k_arr);
        _ = mlx.mlx_vector_array_append_value(ev, v_arr);
        try mlx.check(mlx.mlx_eval(ev));

        const k_const = mlx.mlx_array_data_uint8(k_arr) orelse return error.UnreadableArray;
        const v_const = mlx.mlx_array_data_uint8(v_arr) orelse return error.UnreadableArray;

        return .{
            .geom = geom,
            .elem_bytes = elem_bytes,
            .k_row_bytes = @as(usize, geom.head_dim) * elem_bytes,
            .v_row_bytes = @as(usize, geom.v_head_dim) * elem_bytes,
            .k_head_bytes = k_head_bytes,
            .v_head_bytes = v_head_bytes,
            .k_blk_bytes = k_blk_bytes,
            .v_blk_bytes = v_blk_bytes,
            .ppb = ppb,
            .disk_blk_bytes = disk_blk_bytes,
            .block_cap = block_cap,
            .total_tokens = total_tokens,
            .k = k_arr,
            .v = v_arr,
            .k_ptr = @constCast(k_const),
            .v_ptr = @constCast(v_const),
            .planner = planner,
            .slot_dirty = slot_dirty,
        };
    }

    pub fn deinit(self: *GpuBlockSlab, allocator: std.mem.Allocator) void {
        if (self.k.ctx != null) _ = mlx.mlx_array_free(self.k);
        if (self.v.ctx != null) _ = mlx.mlx_array_free(self.v);
        self.k = .{ .ctx = null };
        self.v = .{ .ctx = null };
        self.planner.deinit();
        allocator.free(self.slot_dirty);
        self.slot_dirty = &.{};
        self.lba_map.deinit(allocator);
        self.free_lbas.deinit(allocator);
        if (self.io_scratch.len > 0) allocator.free(self.io_scratch);
        self.io_scratch = &.{};
    }

    pub fn matchesGeom(self: *const GpuBlockSlab, geom: BlockGeometry) bool {
        return std.meta.eql(self.geom, geom);
    }
    pub fn writeSlotFromHostSpan(
        self: *GpuBlockSlab,
        slot_idx: u32,
        k_raw: [*]const u8,
        v_raw: [*]const u8,
        span_tokens: usize,
        b_rel: usize,
    ) void {
        const bt: usize = self.geom.block_tokens;
        const slot_tok: usize = @as(usize, slot_idx) * bt;
        for (0..self.geom.h_kv) |h| {
            const k_src_off = (h * span_tokens + b_rel * bt) * self.k_row_bytes;
            const k_dst_off = (h * self.total_tokens + slot_tok) * self.k_row_bytes;
            @memcpy(self.k_ptr[k_dst_off .. k_dst_off + self.k_head_bytes], k_raw[k_src_off .. k_src_off + self.k_head_bytes]);

            const v_src_off = (h * span_tokens + b_rel * bt) * self.v_row_bytes;
            const v_dst_off = (h * self.total_tokens + slot_tok) * self.v_row_bytes;
            @memcpy(self.v_ptr[v_dst_off .. v_dst_off + self.v_head_bytes], v_raw[v_src_off .. v_src_off + self.v_head_bytes]);
        }
    }

    pub fn unpackDiskBlockIntoSlot(self: *GpuBlockSlab, slot_idx: u32, blk_flat: []const u8) void {
        const bt: usize = self.geom.block_tokens;
        const slot_tok: usize = @as(usize, slot_idx) * bt;
        for (0..self.geom.h_kv) |h| {
            const k_src_off = h * self.k_head_bytes;
            const k_dst_off = (h * self.total_tokens + slot_tok) * self.k_row_bytes;
            @memcpy(self.k_ptr[k_dst_off .. k_dst_off + self.k_head_bytes], blk_flat[k_src_off .. k_src_off + self.k_head_bytes]);

            const v_src_off = self.k_blk_bytes + h * self.v_head_bytes;
            const v_dst_off = (h * self.total_tokens + slot_tok) * self.v_row_bytes;
            @memcpy(self.v_ptr[v_dst_off .. v_dst_off + self.v_head_bytes], blk_flat[v_src_off .. v_src_off + self.v_head_bytes]);
        }
    }
    pub fn packSlotToFlat(self: *const GpuBlockSlab, slot_idx: u32, blk_flat: []u8) void {
        const bt: usize = self.geom.block_tokens;
        const slot_tok: usize = @as(usize, slot_idx) * bt;
        @memset(blk_flat, 0);
        for (0..self.geom.h_kv) |h| {
            const k_src_off = (h * self.total_tokens + slot_tok) * self.k_row_bytes;
            const k_dst_off = h * self.k_head_bytes;
            @memcpy(blk_flat[k_dst_off .. k_dst_off + self.k_head_bytes], self.k_ptr[k_src_off .. k_src_off + self.k_head_bytes]);

            const v_src_off = (h * self.total_tokens + slot_tok) * self.v_row_bytes;
            const v_dst_off = self.k_blk_bytes + h * self.v_head_bytes;
            @memcpy(blk_flat[v_dst_off .. v_dst_off + self.v_head_bytes], self.v_ptr[v_src_off .. v_src_off + self.v_head_bytes]);
        }
    }


    pub fn copySlotToHostGather(
        self: *const GpuBlockSlab,
        slot_idx: u32,
        k_out: []u8,
        v_out: []u8,
        sel_tokens: usize,
        dst_blk_idx: usize,
    ) void {
        const bt: usize = self.geom.block_tokens;
        const slot_tok: usize = @as(usize, slot_idx) * bt;
        for (0..self.geom.h_kv) |h| {
            const k_src_off = (h * self.total_tokens + slot_tok) * self.k_row_bytes;
            const k_dst_off = (h * sel_tokens + dst_blk_idx * bt) * self.k_row_bytes;
            @memcpy(k_out[k_dst_off .. k_dst_off + self.k_head_bytes], self.k_ptr[k_src_off .. k_src_off + self.k_head_bytes]);

            const v_src_off = (h * self.total_tokens + slot_tok) * self.v_row_bytes;
            const v_dst_off = (h * sel_tokens + dst_blk_idx * bt) * self.v_row_bytes;
            @memcpy(v_out[v_dst_off .. v_dst_off + self.v_head_bytes], self.v_ptr[v_src_off .. v_src_off + self.v_head_bytes]);
        }
    }

    pub fn lookupLba(self: *const GpuBlockSlab, key: BlockKey) ?u64 {
        var k = key;
        if (k.generation == 0) k.generation = self.planner.currentGeneration(k.history_id);
        return self.lba_map.get(k);
    }

    pub fn getOrAllocLba(self: *GpuBlockSlab, allocator: std.mem.Allocator, key: BlockKey) !u64 {
        var k = key;
        if (k.generation == 0) k.generation = self.planner.currentGeneration(k.history_id);
        if (self.lba_map.get(k)) |lba| return lba;
        const lba = if (self.free_lbas.items.len > 0) self.free_lbas.pop().? else blk: {
            const v = self.next_lba;
            self.next_lba += self.ppb;
            break :blk v;
        };
        try self.lba_map.put(allocator, k, lba);
        return lba;
    }

    /// Allocate `n_blocks` strictly contiguous LBAs at the monotonic tail for spatial extent co-location.
    pub fn allocContiguousLbas(self: *GpuBlockSlab, n_blocks: usize) u64 {
        const base = self.next_lba;
        self.next_lba += @as(u64, @intCast(n_blocks)) * @as(u64, self.ppb);
        return base;
    }

    pub fn releaseHistory(self: *GpuBlockSlab, allocator: std.mem.Allocator, history_id: u32) !void {
        _ = try self.planner.invalidateHistory(history_id);
        for (self.planner.meta, 0..) |m, s_idx| {
            if (m.key.history_id == history_id) self.slot_dirty[s_idx] = false;
        }
        var to_remove: std.ArrayList(BlockKey) = .empty;
        defer to_remove.deinit(allocator);
        var it = self.lba_map.iterator();
        while (it.next()) |e| {
            if (e.key_ptr.history_id == history_id) {
                try to_remove.append(allocator, e.key_ptr.*);
                try self.free_lbas.append(allocator, e.value_ptr.*);
            }
        }
        for (to_remove.items) |k| _ = self.lba_map.remove(k);
        if (self.lba_map.count() == 0) {
            // All histories cleared: reset monotonic LBA allocator so the next session gets
            // 100% sequential LBAs (zero random-order fragmentation across requests).
            self.next_lba = 0;
            self.free_lbas.clearRetainingCapacity();
        } else if (self.free_lbas.items.len > 1) {
            // Sort descending so pop() hands out contiguous ascending LBAs.
            std.mem.sort(u64, self.free_lbas.items, {}, std.sort.desc(u64));
        }
    }
};

pub const PendingWrite = struct {
    buf: []align(BLOCK_BYTES) u8,
    requests: []mflash_io.IoRequest,
    results: []mflash_io.IoStatus,
    bytes_total: u64,

    pub fn deinit(self: *PendingWrite, allocator: std.mem.Allocator) void {
        allocator.free(self.buf);
        allocator.free(self.requests);
        allocator.free(self.results);
    }
};

pub const PendingRelocate = struct {
    history_id: u32,
    layer: u16,
    generation: u32,
    keys: []BlockKey,
    new_lbas: []u64,
    buf: []align(BLOCK_BYTES) u8,
    requests: []mflash_io.IoRequest,
    results: []mflash_io.IoStatus,
    bytes_total: u64,

    pub fn deinit(self: *PendingRelocate, allocator: std.mem.Allocator) void {
        allocator.free(self.keys);
        allocator.free(self.new_lbas);
        allocator.free(self.buf);
        allocator.free(self.requests);
        allocator.free(self.results);
    }
};

pub const DirtyWriteback = struct {
    buf: []align(BLOCK_BYTES) u8 = &.{},
    reqs: []mflash_io.IoRequest = &.{},
    results: []mflash_io.IoStatus = &.{},
    n_blocks: usize = 0,

    pub fn deinit(self: *DirtyWriteback, allocator: std.mem.Allocator) void {
        if (self.buf.len > 0) allocator.free(self.buf);
        if (self.reqs.len > 0) allocator.free(self.reqs);
        if (self.results.len > 0) allocator.free(self.results);
        self.* = .{};
    }
};

pub const ExtentRange = struct {
    start: u32,
    end: u32,
};

pub const FusedUnpackCtx = struct {
    slab: ?*GpuBlockSlab = null,
    misses: []const mflash_planner.Miss = &.{},
    order: []const usize = &.{},
    miss_offs: []const usize = &.{},
    ranges: []const ExtentRange = &.{},
    scratch: []const u8 = &.{},

    pub fn run(raw: *anyopaque, ei: usize) void {
        const c: *@This() = @ptrCast(@alignCast(raw));
        const slab = c.slab orelse return;
        const r = c.ranges[ei];
        const dbb = slab.disk_blk_bytes;
        for (c.order[r.start..r.end]) |mi| {
            const miss = c.misses[mi];
            const off = c.miss_offs[mi];
            slab.unpackDiskBlockIntoSlot(miss.slot_idx, c.scratch[off .. off + dbb]);
        }
    }
};

pub const PendingSpec = struct {
    history_id: u32,
    layer: u16,
    plan: mflash_planner.LayerPlan,
    n_extents: usize = 0,
    bytes_read: u64 = 0,
    need_sync: bool = false,
    fused_unpack: bool = false,

    pub fn deinit(self: *PendingSpec, allocator: std.mem.Allocator) void {
        self.plan.deinit(allocator);
    }
};

pub const SENTINEL_SLOT: i32 = std.math.minInt(i32);

pub const CoalescedPlan = struct {
    n_extents: usize,
    total_bytes: u64,
    need_sync: bool,
};
pub fn ensureAlignedBuf(allocator: std.mem.Allocator, buf: *[]align(BLOCK_BYTES) u8, need_bytes: usize) ![]align(BLOCK_BYTES) u8 {
    if (need_bytes == 0) return buf.*[0..0];
    if (buf.*.len < need_bytes) {
        const next_len = ((need_bytes + BLOCK_BYTES - 1) / BLOCK_BYTES) * BLOCK_BYTES;
        const fresh = try allocator.alignedAlloc(u8, .fromByteUnits(BLOCK_BYTES), next_len);
        if (buf.*.len > 0) allocator.free(buf.*);
        buf.* = fresh;
    }
    return buf.*[0..need_bytes];
}

/// Sort `misses` by SSD LBA and coalesce consecutive misses within `MAX_COALESCE_GAP_BLOCKS`
/// up to `MAX_COALESCE_EXTENT_BLOCKS` into contiguous page-aligned `IoRequest` extents.
pub fn buildCoalescedReadPlan(
    allocator: std.mem.Allocator,
    misses: []const mflash_planner.Miss,
    ppb: u32,
    disk_blk_bytes: usize,
    scratch_buf: *[]align(BLOCK_BYTES) u8,
    order_buf: *std.ArrayList(usize),
    reqs_buf: *std.ArrayList(mflash_io.IoRequest),
    miss_offs_buf: *std.ArrayList(usize),
    ranges_buf: *std.ArrayList(ExtentRange),
) !CoalescedPlan {
    order_buf.clearRetainingCapacity();
    reqs_buf.clearRetainingCapacity();
    miss_offs_buf.clearRetainingCapacity();
    ranges_buf.clearRetainingCapacity();
    if (misses.len == 0) return .{ .n_extents = 0, .total_bytes = 0, .need_sync = false };
    try order_buf.resize(allocator, misses.len);
    try miss_offs_buf.resize(allocator, misses.len);
    for (0..misses.len) |i| order_buf.items[i] = i;

    const SortCtx = struct {
        misses: []const mflash_planner.Miss,
        pub fn lessThan(ctx: @This(), a: usize, b: usize) bool {
            return ctx.misses[a].ssd_block_id < ctx.misses[b].ssd_block_id;
        }
    };
    if (misses.len > 1) {
        std.mem.sort(usize, order_buf.items, SortCtx{ .misses = misses }, SortCtx.lessThan);
    }

    const max_gap: usize = MAX_COALESCE_GAP_BLOCKS;
    const max_ext: usize = MAX_COALESCE_EXTENT_BLOCKS;

    // Pass 1: measure total extent span (including bridged gaps) and check `need_sync`.
    var total_span_blocks: usize = 0;
    var need_sync = false;
    const ppb_u64: u64 = ppb;
    var idx: usize = 0;
    while (idx < misses.len) {
        const m0 = misses[order_buf.items[idx]];
        if (m0.reused_slot) need_sync = true;
        const start_lba = m0.ssd_block_id;
        var end_lba = start_lba + ppb_u64;
        var j = idx + 1;
        while (j < misses.len) : (j += 1) {
            const mj = misses[order_buf.items[j]];
            if (mj.ssd_block_id < end_lba) break;
            const gap_pages = mj.ssd_block_id - end_lba;
            if (gap_pages % ppb_u64 != 0) break;
            const gap_blocks = gap_pages / ppb_u64;
            if (gap_blocks > max_gap) break;
            const cand_end = mj.ssd_block_id + ppb_u64;
            if ((cand_end - 1) / mflash_io.RAID_STRIPE_PAGES != start_lba / mflash_io.RAID_STRIPE_PAGES) break;
            const cand_span = (cand_end - start_lba) / ppb_u64;
            if (cand_span > max_ext) break;
            if (mj.reused_slot) need_sync = true;
            end_lba = cand_end;
        }
        total_span_blocks += @intCast((end_lba - start_lba) / ppb_u64);
        idx = j;
    }

    const scratch = try ensureAlignedBuf(allocator, scratch_buf, total_span_blocks * disk_blk_bytes);

    // Pass 2: emit coalesced `IoRequest`s and per-miss unpack byte offsets inside `scratch`.
    var cur_byte_off: usize = 0;
    idx = 0;
    while (idx < misses.len) {
        const first_orig = order_buf.items[idx];
        const start_lba = misses[first_orig].ssd_block_id;
        var end_lba = start_lba + ppb_u64;
        miss_offs_buf.items[first_orig] = cur_byte_off;
        var j = idx + 1;
        while (j < misses.len) : (j += 1) {
            const orig = order_buf.items[j];
            const mj = misses[orig];
            if (mj.ssd_block_id < end_lba) break;
            const gap_pages = mj.ssd_block_id - end_lba;
            if (gap_pages % ppb_u64 != 0) break;
            const gap_blocks = gap_pages / ppb_u64;
            if (gap_blocks > max_gap) break;
            const cand_end = mj.ssd_block_id + ppb_u64;
            if ((cand_end - 1) / mflash_io.RAID_STRIPE_PAGES != start_lba / mflash_io.RAID_STRIPE_PAGES) break;
            const cand_span = (cand_end - start_lba) / ppb_u64;
            if (cand_span > max_ext) break;
            const rel_blocks: usize = @intCast((mj.ssd_block_id - start_lba) / ppb_u64);
            miss_offs_buf.items[orig] = cur_byte_off + rel_blocks * disk_blk_bytes;
            end_lba = cand_end;
        }
        const span_blocks: usize = @intCast((end_lba - start_lba) / ppb_u64);
        const span_bytes = span_blocks * disk_blk_bytes;
        try reqs_buf.append(allocator, .{
            .block_id = start_lba,
            .address = scratch[cur_byte_off..].ptr,
            .len = @intCast(span_bytes),
        });
        try ranges_buf.append(allocator, .{ .start = @intCast(idx), .end = @intCast(j) });
        cur_byte_off += span_bytes;
        idx = j;
    }
    return .{
        .n_extents = reqs_buf.items.len,
        .total_bytes = @intCast(cur_byte_off),
        .need_sync = need_sync,
    };
}

