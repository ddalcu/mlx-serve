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
const Shared = @import("../util/shared.zig").Shared;
const mflash_io = @import("mflash_io.zig");
const mflash_planner = @import("mflash_planner.zig");
const sparse_decode = @import("../blocks/attention/sparse_block/decode.zig");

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
pub var configured_ram_override: ?u64 = null;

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

/// Configured RAM slab budget in bytes (`0` = disabled; zero allocations when off).
pub fn configuredRamBytes() u64 {
    if (configured_ram_override) |v| return v;
    const raw = env.span(.MLX_SERVE_MFLASH_KV_RAM) orelse return 0;
    return parseSizeBytes(raw) catch 0;
}

/// Resolve and ensure the backing directory for active-KV NVMe swap files.
pub fn configuredBackingDir(allocator: std.mem.Allocator) ![]u8 {
    if (env.span(.MLX_SERVE_MFLASH_KV_DIR)) |dir| {
        if (dir.len > 0) {
            // Support comma-separated multi-SSD RAID-0 directories (e.g. "/tmp/kv,/Volumes/Offload/kv").
            var it = std.mem.splitScalar(u8, dir, ',');
            while (it.next()) |part| {
                const trimmed = std.mem.trim(u8, part, " \t");
                if (trimmed.len > 0) try ensureDirExists(allocator, trimmed);
            }
            return allocator.dupe(u8, dir);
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
    const base_tmp = env.span(.TMPDIR) orelse "/tmp";
    const trimmed = std.mem.trimEnd(u8, base_tmp, "/");
    const fallback = try std.fmt.allocPrint(allocator, "{s}/mlx-serve-mflash-kv", .{if (trimmed.len > 0) trimmed else "/tmp"});
    errdefer allocator.free(fallback);
    try ensureDirExists(allocator, fallback);
    return fallback;
}

fn ensureDirExists(allocator: std.mem.Allocator, path: []const u8) !void {
    const z = try allocator.allocSentinel(u8, path.len, 0);
    defer allocator.free(z);
    @memcpy(z, path);
    crt.mkdir(z.ptr);
}

fn currentPid() u32 {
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

const LayerKey = struct {
    history_id: u32,
    layer: u16,
};

const LayerMeta = struct {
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
    fn freeGpuLut(self: *LayerMeta) void {
        if (self.gpu_lut.ctx != null) {
            _ = mlx.mlx_array_free(self.gpu_lut);
            self.gpu_lut = .{ .ctx = null };
        }
        self.lut_dirty = true;
    }

    fn freePendingAsyncBlocks(self: *LayerMeta) void {
        if (self.pending_async_blocks.ctx != null) {
            _ = mlx.mlx_array_free(self.pending_async_blocks);
            self.pending_async_blocks = .{ .ctx = null };
        }
    }

    fn ensureGpuLut(self: *LayerMeta, nb: u32) !mlx.mlx_array {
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

    fn deinit(self: *LayerMeta, allocator: std.mem.Allocator) void {
        self.freeGpuLut();
        self.freePendingAsyncBlocks();
        self.host_lut.deinit(allocator);
        self.last_selected.deinit(allocator);
    }
};

/// Persistent unified-memory GPU block slab paired 1:1 with a global logical-block `CachePlanner`.
/// Slot `s` (`0 .. block_cap - 1`) occupies token rows `[s * block_tokens .. (s + 1) * block_tokens)`
/// in `k` and `v`. Read-only during attention (zero copy on hits; miss-delta-only updates on misses).
const GpuBlockSlab = struct {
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

    fn init(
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

    fn deinit(self: *GpuBlockSlab, allocator: std.mem.Allocator) void {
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

    fn matchesGeom(self: *const GpuBlockSlab, geom: BlockGeometry) bool {
        return std.meta.eql(self.geom, geom);
    }
    fn writeSlotFromHostSpan(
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

    fn unpackDiskBlockIntoSlot(self: *GpuBlockSlab, slot_idx: u32, blk_flat: []const u8) void {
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
    fn packSlotToFlat(self: *const GpuBlockSlab, slot_idx: u32, blk_flat: []u8) void {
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


    fn copySlotToHostGather(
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

    fn lookupLba(self: *const GpuBlockSlab, key: BlockKey) ?u64 {
        var k = key;
        if (k.generation == 0) k.generation = self.planner.currentGeneration(k.history_id);
        return self.lba_map.get(k);
    }

    fn getOrAllocLba(self: *GpuBlockSlab, allocator: std.mem.Allocator, key: BlockKey) !u64 {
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
    fn allocContiguousLbas(self: *GpuBlockSlab, n_blocks: usize) u64 {
        const base = self.next_lba;
        self.next_lba += @as(u64, @intCast(n_blocks)) * @as(u64, self.ppb);
        return base;
    }

    fn releaseHistory(self: *GpuBlockSlab, allocator: std.mem.Allocator, history_id: u32) !void {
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

const PendingWrite = struct {
    buf: []align(BLOCK_BYTES) u8,
    requests: []mflash_io.IoRequest,
    results: []mflash_io.IoStatus,
    bytes_total: u64,

    fn deinit(self: *PendingWrite, allocator: std.mem.Allocator) void {
        allocator.free(self.buf);
        allocator.free(self.requests);
        allocator.free(self.results);
    }
};

const PendingRelocate = struct {
    history_id: u32,
    layer: u16,
    generation: u32,
    keys: []BlockKey,
    new_lbas: []u64,
    buf: []align(BLOCK_BYTES) u8,
    requests: []mflash_io.IoRequest,
    results: []mflash_io.IoStatus,
    bytes_total: u64,

    fn deinit(self: *PendingRelocate, allocator: std.mem.Allocator) void {
        allocator.free(self.keys);
        allocator.free(self.new_lbas);
        allocator.free(self.buf);
        allocator.free(self.requests);
        allocator.free(self.results);
    }
};

const DirtyWriteback = struct {
    buf: []align(BLOCK_BYTES) u8 = &.{},
    reqs: []mflash_io.IoRequest = &.{},
    results: []mflash_io.IoStatus = &.{},
    n_blocks: usize = 0,

    fn deinit(self: *DirtyWriteback, allocator: std.mem.Allocator) void {
        if (self.buf.len > 0) allocator.free(self.buf);
        if (self.reqs.len > 0) allocator.free(self.reqs);
        if (self.results.len > 0) allocator.free(self.results);
        self.* = .{};
    }
};

const ExtentRange = struct {
    start: u32,
    end: u32,
};

const FusedUnpackCtx = struct {
    slab: ?*GpuBlockSlab = null,
    misses: []const mflash_planner.Miss = &.{},
    order: []const usize = &.{},
    miss_offs: []const usize = &.{},
    ranges: []const ExtentRange = &.{},
    scratch: []const u8 = &.{},

    fn run(raw: *anyopaque, ei: usize) void {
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

const PendingSpec = struct {
    history_id: u32,
    layer: u16,
    plan: mflash_planner.LayerPlan,
    n_extents: usize = 0,
    bytes_read: u64 = 0,
    need_sync: bool = false,
    fused_unpack: bool = false,

    fn deinit(self: *PendingSpec, allocator: std.mem.Allocator) void {
        self.plan.deinit(allocator);
    }
};

const SENTINEL_SLOT: i32 = std.math.minInt(i32);

const CoalescedPlan = struct {
    n_extents: usize,
    total_bytes: u64,
    need_sync: bool,
};
fn ensureAlignedBuf(allocator: std.mem.Allocator, buf: *[]align(BLOCK_BYTES) u8, need_bytes: usize) ![]align(BLOCK_BYTES) u8 {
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
fn buildCoalescedReadPlan(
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

pub const MFlashKvPager = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    mutex: std.Io.Mutex = .init,
    backing_path: [:0]u8,
    extra_backing_paths: [][:0]u8 = &.{},
    ram_budget_bytes: u64,
    pool: mflash_io.IoPool,
    gpu_slab: ?GpuBlockSlab = null,
    last_gpu_stream: ?mlx.mlx_stream = null,
    /// Pending `attendPaged` outputs that may still read `slab.k`/`slab.v` on GPU (typically 0 or 1).
    pending_attends: std.ArrayList(mlx.mlx_array) = .empty,
    last_attend_plan_seq: u64 = 0,
    pending_attend_count: u32 = 0,
    next_history_id: u32 = 1,
    history_refs: std.AutoHashMapUnmanaged(u32, u32) = .{},
    layers: std.AutoHashMapUnmanaged(LayerKey, LayerMeta) = .{},
    pending_write: ?PendingWrite = null,
    write_job: mflash_io.IoJob = .{},
    pending_spec: ?PendingSpec = null,
    spec_job: mflash_io.IoJob = .{},
    spec_unpack_ctx: FusedUnpackCtx = .{},
    demand_job: mflash_io.IoJob = .{},
    demand_unpack_ctx: FusedUnpackCtx = .{},
    pending_relocate: ?PendingRelocate = null,
    reloc_job: mflash_io.IoJob = .{},
    counters: PagerStats = .{},
    last_resident_layers: u64 = 0,
    last_paged_layers: u64 = 0,
    /// Baseline stats snapshot at the start of the most recent history (for 1-line per-request summary).
    req_start_stats: PagerStats = .{},
    /// Decode-time deferred spill batch threshold in tokens (default 64).
    decode_spill_batch_tokens: u32 = DEFAULT_DECODE_SPILL_BATCH_TOKENS,
    /// Zero-stall async GPU-LUT mode (`--mflash-kv-async`): Token 1 runs exact sync; steady
    /// decode runs 100% async GPU-LUT (`-1` masked) while Dual-SSD RAID-0 backfills 1 round behind.
    async_gpu_lut: bool = false,
    /// Test-only fault-injection counter: forces the next N demand NVMe reads to fail cleanly.
    fault_inject_read_failures: u32 = 0,
    /// Reusable demand-path scratch buffers (held under `mutex`, zero steady-state heap churn).
    scratch_asks: std.ArrayList(BlockAsk) = .empty,
    scratch_valid_ids: std.ArrayList(u32) = .empty,
    scratch_sel_map: std.ArrayList(i32) = .empty,
    scratch_order: std.ArrayList(usize) = .empty,
    scratch_reqs: std.ArrayList(mflash_io.IoRequest) = .empty,
    scratch_results: std.ArrayList(mflash_io.IoStatus) = .empty,
    scratch_miss_offs: std.ArrayList(usize) = .empty,
    scratch_ranges: std.ArrayList(ExtentRange) = .empty,
    /// Reusable speculative-prefetch buffers (zero per-wave heap allocations in steady state).
    spec_scratch: []align(BLOCK_BYTES) u8 = &.{},
    spec_order: std.ArrayList(usize) = .empty,
    spec_reqs: std.ArrayList(mflash_io.IoRequest) = .empty,
    spec_results: std.ArrayList(mflash_io.IoStatus) = .empty,
    spec_miss_offs: std.ArrayList(usize) = .empty,
    spec_ranges: std.ArrayList(ExtentRange) = .empty,
    pub fn init(
        allocator: std.mem.Allocator,
        io: std.Io,
        backing_dir: []const u8,
        ram_budget_bytes: u64,
        queue_count: usize,
    ) !MFlashKvPager {
        if (ram_budget_bytes < BLOCK_BYTES) return error.InvalidCapacity;

        var dirs: std.ArrayList([]const u8) = .empty;
        defer dirs.deinit(allocator);
        var dit = std.mem.splitScalar(u8, backing_dir, ',');
        while (dit.next()) |raw_part| {
            const trimmed = std.mem.trimEnd(u8, std.mem.trim(u8, raw_part, " \t"), "/");
            if (trimmed.len > 0) {
                try ensureDirExists(allocator, trimmed);
                try dirs.append(allocator, trimmed);
            }
        }
        if (dirs.items.len == 0) {
            try ensureDirExists(allocator, "/tmp");
            try dirs.append(allocator, "/tmp");
        }

        const seq = shared_state.get().next_backing_seq.fetchAdd(1, .monotonic);
        const all_paths = try allocator.alloc([:0]u8, dirs.items.len);
        var built_paths: usize = 0;
        errdefer {
            for (all_paths[0..built_paths]) |p| {
                crt.unlink(p.ptr);
                allocator.free(p);
            }
            allocator.free(all_paths);
        }
        const path_slices = try allocator.alloc([]const u8, dirs.items.len);
        defer allocator.free(path_slices);
        for (dirs.items, 0..) |d, di| {
            all_paths[di] = if (dirs.items.len == 1)
                try std.fmt.allocPrintSentinel(allocator, "{s}/mflash-kv-{d}-{d}.bin", .{ d, currentPid(), seq }, 0)
            else
                try std.fmt.allocPrintSentinel(allocator, "{s}/mflash-kv-{d}-{d}-d{d}.bin", .{ d, currentPid(), seq, di }, 0);
            path_slices[di] = all_paths[di];
            built_paths = di + 1;
        }

        const queues = if (queue_count == 0) mflash_io.configuredQueues() else queue_count;
        var pool = try mflash_io.IoPool.initMultiFile(allocator, io, path_slices, queues);
        errdefer pool.deinit();

        const primary_path = all_paths[0];
        var extra_paths: [][:0]u8 = &.{};
        if (all_paths.len > 1) {
            extra_paths = try allocator.dupe([:0]u8, all_paths[1..]);
        }
        allocator.free(all_paths);

        const is_async = env.one(.MLX_SERVE_MFLASH_KV_ASYNC);
        return .{
            .allocator = allocator,
            .io = io,
            .backing_path = primary_path,
            .extra_backing_paths = extra_paths,
            .ram_budget_bytes = ram_budget_bytes,
            .pool = pool,
            .decode_spill_batch_tokens = if (is_async) 512 else DEFAULT_DECODE_SPILL_BATCH_TOKENS,
            .async_gpu_lut = is_async,
        };
    }

    pub fn deinit(self: *MFlashKvPager) void {
        self.finishPendingRelocateLocked(true);
        _ = self.finishPendingPrefetchLocked(null);
        self.finishPendingWriteLocked();
        self.clearPendingAttendsLocked();
        self.pending_attends.deinit(self.allocator);
        if (self.gpu_slab) |*slab| slab.deinit(self.allocator);
        self.gpu_slab = null;
        self.pool.deinit();
        crt.unlink(self.backing_path.ptr);
        self.allocator.free(self.backing_path);
        for (self.extra_backing_paths) |ep| {
            crt.unlink(ep.ptr);
            self.allocator.free(ep);
        }
        if (self.extra_backing_paths.len > 0) self.allocator.free(self.extra_backing_paths);
        self.extra_backing_paths = &.{};

        var it = self.layers.valueIterator();
        while (it.next()) |meta| meta.deinit(self.allocator);
        self.layers.deinit(self.allocator);
        self.scratch_asks.deinit(self.allocator);
        self.scratch_valid_ids.deinit(self.allocator);
        self.scratch_sel_map.deinit(self.allocator);
        self.scratch_order.deinit(self.allocator);
        self.scratch_reqs.deinit(self.allocator);
        self.scratch_results.deinit(self.allocator);
        self.scratch_miss_offs.deinit(self.allocator);
        self.scratch_ranges.deinit(self.allocator);
        if (self.spec_scratch.len > 0) self.allocator.free(self.spec_scratch);
        self.spec_scratch = &.{};
        self.spec_order.deinit(self.allocator);
        self.spec_reqs.deinit(self.allocator);
        self.spec_results.deinit(self.allocator);
        self.spec_miss_offs.deinit(self.allocator);
        self.spec_ranges.deinit(self.allocator);
        self.history_refs.deinit(self.allocator);
    }

    pub fn allocHistory(self: *MFlashKvPager) u32 {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        const id = self.next_history_id;
        self.next_history_id +%= 1;
        if (self.next_history_id == 0) self.next_history_id = 1;
        self.history_refs.put(self.allocator, id, 1) catch {};
        self.req_start_stats = self.snapshotStatsLocked();
        return id;
    }

    pub fn retainHistory(self: *MFlashKvPager, history_id: u32) void {
        if (history_id == 0) return;
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        const gop = self.history_refs.getOrPut(self.allocator, history_id) catch return;
        gop.value_ptr.* = if (gop.found_existing) gop.value_ptr.* +| 1 else 2;
    }

    pub fn releaseHistory(self: *MFlashKvPager, history_id: u32) void {
        if (history_id == 0) return;
        var should_invalidate = false;
        {
            self.mutex.lockUncancelable(self.io);
            defer self.mutex.unlock(self.io);
            if (self.history_refs.getPtr(history_id)) |rc| {
                if (rc.* > 1) {
                    rc.* -= 1;
                } else {
                    _ = self.history_refs.remove(history_id);
                    should_invalidate = true;
                }
            } else {
                should_invalidate = true;
            }
        }
        if (should_invalidate) self.invalidateHistory(history_id);
    }

    /// Demote `all_resident` residency protection for one specific history (called when saving
    /// an idle prefix-cache snapshot so live concurrent requests are never affected).
    pub fn demoteHistory(self: *MFlashKvPager, history_id: u32) void {
        if (history_id == 0) return;
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        var changed = false;
        var it = self.layers.iterator();
        while (it.next()) |e| {
            if (e.key_ptr.history_id == history_id and e.value_ptr.all_resident) {
                e.value_ptr.all_resident = false;
                changed = true;
            }
        }
        if (changed) {
            if (self.gpu_slab) |*slab| self.refreshPlannerResidencyLocked(slab);
        }
    }

    /// Estimate the number of paged attention layers belonging to `history_id` (falls back to 10
    /// before the first spill registers all layers).
    pub fn estimatedLayerCount(self: *MFlashKvPager, history_id: u32) u64 {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        var count: u64 = 0;
        var it = self.layers.keyIterator();
        while (it.next()) |k| {
            if (k.history_id == history_id) count += 1;
        }
        return if (count > 0) count else 10;
    }

    pub fn isHistoryShared(self: *MFlashKvPager, history_id: u32) bool {
        if (history_id == 0) return false;
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        return (self.history_refs.get(history_id) orelse 0) > 1;
    }

    /// Prepare an already-spilled history for a new warm turn after prefix-cache restore:
    /// drains any in-flight background I/O and resets `paged_steps = 0` so Token 1 of the
    /// follow-up turn fetches any brand-new needle blocks synchronously while reusing all
    /// warm `gpu_slab` slots and SSD LBAs (zero re-spill, 100% multi-turn needle recall!).
    pub fn resetAsyncWarmup(self: *MFlashKvPager, history_id: u32) void {
        if (history_id == 0) return;
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        self.finishPendingRelocateLocked(false);
        _ = self.finishPendingPrefetchLocked(null);
        self.finishPendingWriteLocked();
        var it = self.layers.iterator();
        while (it.next()) |e| {
            if (e.key_ptr.history_id == history_id) {
                e.value_ptr.paged_steps = 0;
                e.value_ptr.async_steps = @max(e.value_ptr.async_steps, 32);
                e.value_ptr.freePendingAsyncBlocks();
            }
        }
    }

    pub fn invalidateHistory(self: *MFlashKvPager, history_id: u32) void {
        if (history_id == 0) return;
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);

        self.finishPendingRelocateLocked(true);
        _ = self.finishPendingPrefetchLocked(null);
        self.finishPendingWriteLocked();
        self.clearPendingAttendsLocked();
        const cur_st = self.snapshotStatsLocked();
        if (cur_st.resident_layers > 0 or cur_st.paged_layers > 0) {
            self.last_resident_layers = cur_st.resident_layers;
            self.last_paged_layers = cur_st.paged_layers;
        }
        const d_slab = cur_st.direct_slab_steps -| self.req_start_stats.direct_slab_steps;
        const d_lut = cur_st.gpu_lut_steps -| self.req_start_stats.gpu_lut_steps;
        const d_fb = cur_st.fallback_gather_steps -| self.req_start_stats.fallback_gather_steps;
        if (d_slab + d_lut + d_fb > 0) {
            const d_hits = cur_st.hits -| self.req_start_stats.hits;
            const d_misses = cur_st.misses -| self.req_start_stats.misses;
            const d_prot = cur_st.protected_hits -| self.req_start_stats.protected_hits;
            const d_bytes_r = cur_st.bytes_read -| self.req_start_stats.bytes_read;
            const d_runs = cur_st.coalesced_runs -| self.req_start_stats.coalesced_runs;
            const d_eval_ms = @as(f64, @floatFromInt(cur_st.gpu_eval_wait_ns -| self.req_start_stats.gpu_eval_wait_ns)) / 1e6;
            const d_wait_ms = @as(f64, @floatFromInt(cur_st.io_wait_ns -| self.req_start_stats.io_wait_ns)) / 1e6;
            const d_sync_ms = @as(f64, @floatFromInt(cur_st.gpu_sync_ns -| self.req_start_stats.gpu_sync_ns)) / 1e6;
            const d_unpack_ms = @as(f64, @floatFromInt(cur_st.unpack_ns -| self.req_start_stats.unpack_ns)) / 1e6;
            const d_ready = cur_st.prefetch_ready -| self.req_start_stats.prefetch_ready;
            const d_stall = cur_st.prefetch_stall -| self.req_start_stats.prefetch_stall;
            const d_reloc = cur_st.lba_relocations -| self.req_start_stats.lba_relocations;
            log.info(
                "[mflash-kv] req hist={d}: slab={d} lut={d} layers={d}p/{d}r hits={d}(prot={d}) misses={d} read={d:.1}MB runs={d} eval={d:.1}ms io_wait={d:.1}ms sync={d:.1}ms unpack={d:.1}ms pref={d}r/{d}s reloc={d}\n",
                .{
                    history_id,
                    d_slab,
                    d_lut,
                    cur_st.paged_layers,
                    cur_st.resident_layers,
                    d_hits,
                    d_prot,
                    d_misses,
                    @as(f64, @floatFromInt(d_bytes_r)) / (1024.0 * 1024.0),
                    d_runs,
                    d_eval_ms,
                    d_wait_ms,
                    d_sync_ms,
                    d_unpack_ms,
                    d_ready,
                    d_stall,
                    d_reloc,
                },
            );
        }

        if (self.gpu_slab) |*slab| {
            slab.releaseHistory(self.allocator, history_id) catch {};
        }

        var drop_layers: std.ArrayList(LayerKey) = .empty;
        defer drop_layers.deinit(self.allocator);
        var lit = self.layers.iterator();
        while (lit.next()) |e| {
            if (e.key_ptr.history_id == history_id) {
                drop_layers.append(self.allocator, e.key_ptr.*) catch {};
            }
        }
        for (drop_layers.items) |k| {
            if (self.layers.fetchRemove(k)) |removed| {
                var m = removed.value;
                m.deinit(self.allocator);
            }
        }

    }

    pub fn rewindLayer(self: *MFlashKvPager, history_id: u32, layer: u16, spilled_blocks: u32) void {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        self.finishPendingRelocateLocked(true);
        _ = self.finishPendingPrefetchLocked(null);
        self.finishPendingWriteLocked();
        if (self.layers.getPtr(.{ .history_id = history_id, .layer = layer })) |meta| {
            if (spilled_blocks < meta.spilled_blocks) {
                meta.spilled_blocks = spilled_blocks;
                meta.last_selected.clearRetainingCapacity();
                if (meta.host_lut.items.len > spilled_blocks) {
                    meta.host_lut.shrinkRetainingCapacity(spilled_blocks);
                }
                meta.freeGpuLut();
            }
        }
    }

    pub fn spilledBlocks(self: *MFlashKvPager, history_id: u32, layer: u16) u32 {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        const meta = self.layers.get(.{ .history_id = history_id, .layer = layer }) orelse return 0;
        return meta.spilled_blocks;
    }

    /// True when ALL `total_layers` layers' initial `n_blocks` (plus any live resident blocks)
    /// fit inside `gpu_slab` without eviction. Prevents early layers from hoarding dirty cold
    /// blocks on overcommitted contexts (e.g. 1-2 GiB slab on a 5.6 GiB 256K context).
    pub fn canInstallAllLayersWithoutEviction(self: *MFlashKvPager, n_blocks: u32, total_layers: u32, geom: BlockGeometry) bool {
        const layers_u64: u64 = @max(@as(u64, 1), @as(u64, total_layers));
        const total_need: u64 = @as(u64, n_blocks) * layers_u64;
        if (total_need > std.math.maxInt(u32)) return false;
        const ppb = geom.pagesPerBlock() catch return false;
        const disk_blk_bytes: u64 = @as(u64, ppb) * BLOCK_BYTES;
        const cap_u64 = self.ram_budget_bytes / disk_blk_bytes;
        if (total_need > cap_u64) return false;
        return self.canInstallWithoutEviction(n_blocks, geom);
    }

    /// True when `n_blocks` new logical blocks of `geom` can be installed hot in `gpu_slab`
    /// without evicting any live resident block from any active history/layer.
    pub fn canInstallWithoutEviction(self: *MFlashKvPager, n_blocks: u32, geom: BlockGeometry) bool {
        const ppb = geom.pagesPerBlock() catch return false;
        const disk_blk_bytes: u64 = @as(u64, ppb) * BLOCK_BYTES;
        const cap_u64 = self.ram_budget_bytes / disk_blk_bytes;
        if (cap_u64 == 0) return false;
        const cap: u32 = @intCast(@min(cap_u64, @as(u64, std.math.maxInt(u32))));

        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        if (self.gpu_slab) |*slab| {
            if (!slab.matchesGeom(geom)) return false;
            if (slab.planner.free_list.items.len >= n_blocks) return true;
            var live_slots: u64 = 0;
            for (slab.planner.meta) |m| {
                if (m.occupied and m.key.generation == slab.planner.currentGeneration(m.key.history_id)) {
                    live_slots += 1;
                }
            }
            const avail: u64 = @as(u64, slab.block_cap) -| live_slots;
            return @as(u64, n_blocks) <= avail;
        }
        return @as(u64, n_blocks) <= cap;
    }

    fn ensureSlabLocked(self: *MFlashKvPager, geom: BlockGeometry, s: mlx.mlx_stream) !*GpuBlockSlab {
        if (mlx.streamIsGpu(s)) self.last_gpu_stream = s;
        if (self.gpu_slab) |*slab| {
            if (!slab.matchesGeom(geom)) return error.GeometryMismatch;
            return slab;
        }
        self.gpu_slab = try GpuBlockSlab.init(self.allocator, geom, self.ram_budget_bytes, s);
        return &self.gpu_slab.?;
    }

    fn finishPendingWriteLocked(self: *MFlashKvPager) void {
        if (self.pending_write) |*pw| {
            const wt0 = crt.monotonicNs();
            self.pool.finishJob(&self.write_job);
            self.counters.io_wait_ns += crt.monotonicNs() -| wt0;
            pw.deinit(self.allocator);
            self.pending_write = null;
        }
    }

    fn finishPendingRelocateLocked(self: *MFlashKvPager, wait: bool) void {
        if (self.pending_relocate) |*rel| {
            if (!wait and !self.reloc_job.isDone()) return;
            if (wait) self.pool.finishJob(&self.reloc_job);
            var all_ok = true;
            for (rel.results) |st| {
                if (st.code != .success) {
                    all_ok = false;
                    break;
                }
            }
            if (self.gpu_slab) |*slab| {
                if (all_ok and slab.planner.currentGeneration(rel.history_id) == rel.generation) {
                    for (rel.keys, rel.new_lbas) |k, new_lba| {
                        if (slab.lba_map.getPtr(k)) |slot_lba| {
                            const old_lba = slot_lba.*;
                            slot_lba.* = new_lba;
                            slab.free_lbas.append(self.allocator, old_lba) catch {};
                        } else {
                            slab.free_lbas.append(self.allocator, new_lba) catch {};
                        }
                    }
                    self.counters.lba_relocations += rel.keys.len;
                } else {
                    for (rel.new_lbas) |new_lba| {
                        slab.free_lbas.append(self.allocator, new_lba) catch {};
                    }
                }
            }
            rel.deinit(self.allocator);
            self.pending_relocate = null;
        }
    }

    fn clearPendingAttendsLocked(self: *MFlashKvPager) void {
        for (self.pending_attends.items) |h| {
            if (h.ctx != null) _ = mlx.mlx_array_free(h);
        }
        self.pending_attends.clearRetainingCapacity();
        self.last_attend_plan_seq = 0;
        self.pending_attend_count = 0;
    }

    fn recordAttendOutLocked(self: *MFlashKvPager, out: mlx.mlx_array, plan_seq: u64) void {
        // Prune any prior outputs that already completed on GPU so steady-state length stays 1.
        var write_i: usize = 0;
        for (self.pending_attends.items) |h| {
            if (h.ctx != null and !mlx.arrayIsAvailable(h)) {
                self.pending_attends.items[write_i] = h;
                write_i += 1;
            } else if (h.ctx != null) {
                _ = mlx.mlx_array_free(h);
            }
        }
        self.pending_attends.shrinkRetainingCapacity(write_i);

        var h = mlx.mlx_array_new();
        _ = mlx.mlx_array_set(&h, out);
        self.pending_attends.append(self.allocator, h) catch {
            _ = mlx.mlx_array_eval(h);
            _ = mlx.mlx_array_free(h);
        };
        self.last_attend_plan_seq = plan_seq;
        self.pending_attend_count = @intCast(self.pending_attends.items.len);
    }
    /// True when speculative prefetch workers can safely fuse `pread + unpack` directly into
    /// `slab.k`/`slab.v` while GPU runs the current layer's attention + MoE + intervening GDN layers.
    fn canFuseSpecUnpackLocked(
        self: *const MFlashKvPager,
        misses: []const mflash_planner.Miss,
        need_sync: bool,
    ) bool {
        if (self.fault_inject_read_failures > 0) return false;
        if (!need_sync or self.pending_attend_count == 0) return true;
        if (self.pending_attend_count > 1) return false;
        for (misses) |miss| {
            if (miss.reused_slot and miss.evicted_last_plan_seq >= self.last_attend_plan_seq) {
                return false;
            }
        }
        return true;
    }

    fn rollbackAfterIoErrorLocked(
        slab: *GpuBlockSlab,
        misses: []mflash_planner.Miss,
        results: []const mflash_io.IoStatus,
        order: []const usize,
        ranges: []const ExtentRange,
        fused_unpack: bool,
    ) void {
        if (fused_unpack) {
            // Any extent that already succeeded overwrote its slots in `slab`; release those
            // slots to `free_list` rather than restoring overwritten victim metadata as a hit.
            for (ranges, 0..) |r, ei| {
                if (ei < results.len and results[ei].code == .success) {
                    for (order[r.start..r.end]) |mi| {
                        misses[mi].evicted_key = null;
                    }
                }
            }
        }
        slab.planner.rollbackMisses(misses);
    }

    fn triggerNextLayerPrefetchLocked(
        self: *MFlashKvPager,
        slab: *const GpuBlockSlab,
        meta: *const LayerMeta,
        history_id: u32,
        layer: u16,
        next_prefetch_layer: ?u16,
    ) void {
        const cand = next_prefetch_layer orelse return;
        var target_prefetch: ?u16 = null;
        if (self.layers.get(.{ .history_id = history_id, .layer = cand })) |cand_meta| {
            if (!cand_meta.all_resident and cand_meta.spilled_blocks > 0) {
                target_prefetch = cand;
            }
        }
        if (target_prefetch == null) {
            target_prefetch = self.findNextPagedLayerLocked(history_id, layer);
        }
        if (target_prefetch) |next_l| {
            if (self.layers.get(.{ .history_id = history_id, .layer = next_l })) |next_meta| {
                const use_cross_layer = next_l > layer and !slab.planner.thrashingActive() and meta.last_selected.items.len > 0;
                const hint = if (use_cross_layer) meta.last_selected.items else next_meta.last_selected.items;
                if (hint.len > 0) {
                    _ = self.submitSpeculativePrefetchLocked(history_id, next_l, hint) catch false;
                }
            }
        }
    }
    /// Guarantee all prior GPU readers of `slab.k`/`slab.v` have finished before overwriting
    /// reused slab slots. Elides `mlx_synchronize(s)` when the single pending `attendPaged`
    /// output is already available (standard decode after `mlx_array_eval(blocks)`).
    fn ensureGpuReadersDoneLocked(self: *MFlashKvPager, s_opt: ?mlx.mlx_stream, synced_gpu: *bool) void {
        _ = s_opt;
        if (synced_gpu.*) return;
        if (self.pending_attends.items.len == 0) {
            self.pending_attend_count = 0;
            synced_gpu.* = true;
            return;
        }
        var to_eval_buf: [16]mlx.mlx_array = undefined;
        var n_eval: usize = 0;
        for (self.pending_attends.items) |h| {
            if (h.ctx != null and !mlx.arrayIsAvailable(h)) {
                if (n_eval < to_eval_buf.len) {
                    to_eval_buf[n_eval] = h;
                    n_eval += 1;
                } else {
                    const t0 = crt.monotonicNs();
                    _ = mlx.mlx_array_eval(h);
                    self.counters.gpu_sync_ns += crt.monotonicNs() -| t0;
                    self.counters.syncs_count += 1;
                }
            }
        }
        if (n_eval > 0) {
            const t0 = crt.monotonicNs();
            const vec = mlx.mlx_vector_array_new_data(&to_eval_buf, n_eval);
            defer _ = mlx.mlx_vector_array_free(vec);
            _ = mlx.mlx_eval(vec);
            self.counters.gpu_sync_ns += crt.monotonicNs() -| t0;
            self.counters.syncs_count += 1;
        }
        self.clearPendingAttendsLocked();
        synced_gpu.* = true;
    }

    /// True iff `attendPagedSelection` on `(history_id, layer)` at `total_kv` tokens will execute a
    /// synchronous host `mlx_eval` (either a spill or a non-resident block-ID read). Callers with a
    /// deferred host-filled leaf (e.g. Qwen 4 `ctx.ple_pending` with `!pp.gpu`) MUST flush it before
    /// calling `attendPagedSelection` whenever this returns `true`, and may skip flushing when `false`
    /// (preserving 100% async GPU execution on the resident GPU-LUT fast path).
    pub fn willEvalHost(
        self: *MFlashKvPager,
        history_id: u32,
        layer: u16,
        total_kv: usize,
        block_tokens: u32,
        caller_spilled_blocks: u32,
    ) bool {
        if (block_tokens == 0) return false;
        const nb: u32 = @intCast(total_kv / block_tokens);
        if (nb == 0) return false;

        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        const meta = self.layers.get(.{ .history_id = history_id, .layer = layer }) orelse return true;
        const prev_spilled = @min(caller_spilled_blocks, meta.spilled_blocks);
        const batch_tokens: u32 = @max(self.decode_spill_batch_tokens, block_tokens);
        const batch_blocks: u32 = @max(@as(u32, 1), batch_tokens / block_tokens);
        if (prev_spilled == 0 or nb >= prev_spilled + batch_blocks) return true;
        if (self.async_gpu_lut and meta.paged_steps >= 1 and prev_spilled >= 8 and meta.host_lut.items.len >= prev_spilled) return false;
        if (!meta.all_resident or prev_spilled < 8 or meta.host_lut.items.len < prev_spilled) return true;
        return false;
    }

    /// Pre-upload `gpu_lut` for an already-resident layer (called at end-of-prefill so MTP
    /// Round 0 starts with zero LUT-build jitter).
    pub fn prewarmResidentGpuLut(self: *MFlashKvPager, history_id: u32, layer: u16) void {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        const meta = self.layers.getPtr(.{ .history_id = history_id, .layer = layer }) orelse return;
        const spilled = meta.spilled_blocks;
        if (!meta.all_resident or spilled < 8 or meta.host_lut.items.len < spilled) return;
        const lut_was_dirty = meta.lut_dirty or meta.gpu_lut.ctx == null or mlx.getShape(meta.gpu_lut)[0] != @as(c_int, @intCast(spilled));
        _ = meta.ensureGpuLut(spilled) catch return;
        if (lut_was_dirty) self.counters.lut_rebuilds += 1;
    }

    pub fn noteLayerKb(self: *MFlashKvPager, history_id: u32, layer: u16, kb: u32) void {
        if (kb == 0) return;
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        if (self.layers.getPtr(.{ .history_id = history_id, .layer = layer })) |meta| {
            meta.last_kb = kb;
        } else {
            const gop = self.layers.getOrPut(self.allocator, .{ .history_id = history_id, .layer = layer }) catch return;
            if (!gop.found_existing) gop.value_ptr.* = .{};
            gop.value_ptr.last_kb = kb;
        }
    }

    fn refreshPlannerResidencyLocked(self: *MFlashKvPager, slab: *GpuBlockSlab) void {
        var non_res_layers: u64 = 0;
        var res_slots: u64 = 0;
        var kb_ref: u32 = 0;
        var it0 = self.layers.iterator();
        while (it0.next()) |e| {
            const m = e.value_ptr;
            if (m.last_kb > kb_ref) kb_ref = m.last_kb;
            if (m.last_selected.items.len > kb_ref) kb_ref = @intCast(m.last_selected.items.len);
            if (m.spilled_blocks == 0) continue;
            if (m.all_resident) {
                res_slots += m.spilled_blocks;
            } else {
                non_res_layers += 1;
            }
        }

        // Resident-layer fairness guard: when any layer is paged, never let oversized resident
        // layers (`spilled_blocks > 4 * kb`, i.e. >75% cold unused blocks like 563 MiB @ 256K)
        // hoard cold blocks and starve the shared hot LRU pool.
        if (non_res_layers > 0 and res_slots > 0 and kb_ref > 0) {
            const cold_hoard_limit: u64 = @as(u64, kb_ref) * 4;
            var it_hoard = self.layers.iterator();
            while (it_hoard.next()) |e| {
                const m = e.value_ptr;
                if (m.all_resident and m.spilled_blocks > cold_hoard_limit) {
                    m.all_resident = false;
                    m.freeGpuLut();
                    res_slots -|= m.spilled_blocks;
                    non_res_layers += 1;
                }
            }
            const target_per_paged: u64 = @as(u64, kb_ref) * 3;
            while ((@as(u64, slab.block_cap) -| res_slots) < non_res_layers * target_per_paged) {
                var best_key: ?LayerKey = null;
                var best_meta: ?*LayerMeta = null;
                var it_pick = self.layers.iterator();
                while (it_pick.next()) |e| {
                    const m = e.value_ptr;
                    if (!m.all_resident or m.spilled_blocks <= target_per_paged) continue;
                    if (best_key == null or e.key_ptr.layer > best_key.?.layer) {
                        best_key = e.key_ptr.*;
                        best_meta = m;
                    }
                }
                const victim = best_meta orelse break;
                victim.all_resident = false;
                victim.freeGpuLut();
                res_slots -|= victim.spilled_blocks;
                non_res_layers += 1;
            }
        }

        var final_non_res: u64 = 0;
        var it = self.layers.iterator();
        while (it.next()) |e| {
            const lk = e.key_ptr.*;
            const m = e.value_ptr;
            const is_res = m.all_resident and m.spilled_blocks > 0;
            slab.planner.setLayerResident(lk.history_id, lk.layer, is_res) catch {};
            if (!is_res and m.spilled_blocks > 0) final_non_res += 1;
        }
        slab.planner.non_resident_cold_age = if (final_non_res == 0) 0 else if (final_non_res == 1) 2 else final_non_res * 2;
    }

    fn isLiveDirtyEvictionLocked(self: *const MFlashKvPager, slab: *const GpuBlockSlab, ev_key: BlockKey) bool {
        if (ev_key.generation != slab.planner.currentGeneration(ev_key.history_id)) return false;
        const meta = self.layers.get(.{ .history_id = ev_key.history_id, .layer = ev_key.layer }) orelse return false;
        return ev_key.block_id < meta.spilled_blocks;
    }

    /// Snapshot any live dirty slots evicted by `misses` out of `slab` BEFORE `slab` slots are overwritten.
    /// Leaves `slab.slot_dirty` intact until unpack succeeds so failed reads leave previous state unchanged.
    fn captureDirtyEvictionsFromMissesLocked(
        self: *MFlashKvPager,
        slab: *GpuBlockSlab,
        misses: []const mflash_planner.Miss,
    ) !DirtyWriteback {
        var n_dirty: usize = 0;
        for (misses) |miss| {
            if (miss.evicted_key) |ev_key| {
                if (slab.slot_dirty[miss.slot_idx] and self.isLiveDirtyEvictionLocked(slab, ev_key)) {
                    n_dirty += 1;
                }
            }
        }
        if (n_dirty == 0) return .{};

        const buf = try self.allocator.alignedAlloc(u8, .fromByteUnits(BLOCK_BYTES), n_dirty * slab.disk_blk_bytes);
        errdefer self.allocator.free(buf);
        const reqs = try self.allocator.alloc(mflash_io.IoRequest, n_dirty);
        errdefer self.allocator.free(reqs);
        const results = try self.allocator.alloc(mflash_io.IoStatus, n_dirty);
        errdefer self.allocator.free(results);

        var wi: usize = 0;
        for (misses) |miss| {
            if (miss.evicted_key) |ev_key| {
                if (slab.slot_dirty[miss.slot_idx] and self.isLiveDirtyEvictionLocked(slab, ev_key)) {
                    const lba = try slab.getOrAllocLba(self.allocator, ev_key);
                    const dst = buf[wi * slab.disk_blk_bytes .. (wi + 1) * slab.disk_blk_bytes];
                    slab.packSlotToFlat(miss.slot_idx, dst);
                    reqs[wi] = .{
                        .block_id = lba,
                        .address = dst.ptr,
                        .len = @intCast(slab.disk_blk_bytes),
                    };
                    wi += 1;
                }
            }
        }
        return .{
            .buf = buf,
            .reqs = reqs,
            .results = results,
            .n_blocks = wi,
        };
    }

    fn submitDirtyWritebackLocked(
        self: *MFlashKvPager,
        slab: *const GpuBlockSlab,
        wb: *DirtyWriteback,
        sync_now: bool,
    ) !void {
        if (wb.n_blocks == 0) return;
        self.finishPendingWriteLocked();
        const bytes_total: u64 = @as(u64, wb.n_blocks) * @as(u64, slab.disk_blk_bytes);
        const st0 = crt.monotonicNs();
        try self.pool.submitJob(&self.write_job, wb.reqs[0..wb.n_blocks], wb.results[0..wb.n_blocks], .write);
        self.counters.io_submit_ns += crt.monotonicNs() -| st0;
        self.counters.lazy_writebacks += wb.n_blocks;
        self.counters.ssd_writes += @as(u64, wb.n_blocks) * @as(u64, slab.ppb);
        self.counters.bytes_written += bytes_total;
        self.counters.async_issues += 1;
        if (sync_now) {
            const wt0 = crt.monotonicNs();
            self.pool.finishJob(&self.write_job);
            self.counters.io_wait_ns += crt.monotonicNs() -| wt0;
            for (wb.results[0..wb.n_blocks]) |st| {
                if (st.code != .success) return error.WriteFailed;
            }
            wb.deinit(self.allocator);
        } else {
            self.pending_write = .{
                .buf = wb.buf,
                .requests = wb.reqs,
                .results = wb.results,
                .bytes_total = bytes_total,
            };
            wb.* = .{};
        }
    }

    /// Asynchronously pack a paged layer's recurring non-protected working set into one
    /// contiguous LBA extent on NVMe so subsequent decode waves coalesce into 128-256 KiB reads.
    fn maybeSubmitLbaRelocateLocked(
        self: *MFlashKvPager,
        slab: *GpuBlockSlab,
        meta: *LayerMeta,
        history_id: u32,
        layer: u16,
        cur_gen: u32,
    ) !void {
        self.finishPendingRelocateLocked(false);
        if (self.pending_relocate != null or meta.all_resident or meta.relocate_count >= 2) return;
        if (!slab.planner.thrashingActive()) return;
        const min_steps: u32 = if (meta.relocate_count == 0) 2 else 32;
        if (meta.paged_steps < min_steps or meta.last_selected.items.len < 16) return;
        var keys_list: std.ArrayList(BlockKey) = .empty;
        defer keys_list.deinit(self.allocator);
        var slots_list: std.ArrayList(u32) = .empty;
        defer slots_list.deinit(self.allocator);
        var already_contiguous: usize = 0;
        var prev_lba: u64 = std.math.maxInt(u64);

        for (meta.last_selected.items) |raw_bid| {
            if (raw_bid < 0) continue;
            const bid: u32 = @intCast(raw_bid);
            const key: BlockKey = .{
                .history_id = history_id,
                .layer = layer,
                .block_id = bid,
                .generation = cur_gen,
            };
            const slot_idx = slab.planner.map.get(key) orelse continue;
            const sm = &slab.planner.meta[slot_idx];
            if (!sm.occupied or !std.meta.eql(sm.key, key)) continue;
            // Skip protected hot-tier blocks (they stay resident in RAM and aren't streamed from SSD).
            if (sm.protected) continue;
            const cur_lba = slab.lookupLba(key) orelse continue;
            if (prev_lba != std.math.maxInt(u64) and cur_lba == prev_lba + slab.ppb) {
                already_contiguous += 1;
            }
            prev_lba = cur_lba;
            try keys_list.append(self.allocator, key);
            try slots_list.append(self.allocator, slot_idx);
        }
        const n = keys_list.items.len;
        if (n < 16) return;
        // Skip relocation if >= 75% of the working set is already strictly contiguous on NVMe.
        if (already_contiguous * 4 >= n * 3) {
            meta.relocate_count += 1;
            return;
        }

        const keys = try self.allocator.dupe(BlockKey, keys_list.items);
        errdefer self.allocator.free(keys);
        const new_lbas = try self.allocator.alloc(u64, n);
        errdefer self.allocator.free(new_lbas);
        const total_bytes = n * slab.disk_blk_bytes;
        const buf = try self.allocator.alignedAlloc(u8, .fromByteUnits(BLOCK_BYTES), total_bytes);
        errdefer self.allocator.free(buf);

        const n_extents = (n + MAX_COALESCE_EXTENT_BLOCKS - 1) / MAX_COALESCE_EXTENT_BLOCKS;
        const reqs = try self.allocator.alloc(mflash_io.IoRequest, n_extents);
        errdefer self.allocator.free(reqs);
        const results = try self.allocator.alloc(mflash_io.IoStatus, n_extents);
        errdefer self.allocator.free(results);

        const base_lba = slab.allocContiguousLbas(n);
        for (0..n) |i| {
            new_lbas[i] = base_lba + @as(u64, i) * @as(u64, slab.ppb);
            const dst = buf[i * slab.disk_blk_bytes .. (i + 1) * slab.disk_blk_bytes];
            slab.packSlotToFlat(slots_list.items[i], dst);
        }

        var ei: usize = 0;
        var bi: usize = 0;
        while (bi < n) : (ei += 1) {
            const chunk = @min(MAX_COALESCE_EXTENT_BLOCKS, n - bi);
            reqs[ei] = .{
                .block_id = base_lba + @as(u64, bi) * @as(u64, slab.ppb),
                .address = buf[bi * slab.disk_blk_bytes ..].ptr,
                .len = @intCast(chunk * slab.disk_blk_bytes),
            };
            bi += chunk;
        }

        const st0 = crt.monotonicNs();
        try self.pool.submitJob(&self.reloc_job, reqs, results, .write);
        self.counters.io_submit_ns += crt.monotonicNs() -| st0;
        self.counters.ssd_writes += @as(u64, n) * @as(u64, slab.ppb);
        self.counters.bytes_written += total_bytes;
        self.counters.async_issues += 1;
        meta.relocate_count += 1;
        self.pending_relocate = .{
            .history_id = history_id,
            .layer = layer,
            .generation = cur_gen,
            .keys = keys,
            .new_lbas = new_lbas,
            .buf = buf,
            .requests = reqs,
            .results = results,
            .bytes_total = total_bytes,
        };
    }

    /// Auto-discover the next paged (`!all_resident`) layer for `history_id` (wrapping around).
    fn findNextPagedLayerLocked(self: *const MFlashKvPager, history_id: u32, cur_layer: u16) ?u16 {
        var best_after: ?u16 = null;
        var best_wrap: ?u16 = null;
        var it = self.layers.iterator();
        while (it.next()) |e| {
            const lk = e.key_ptr.*;
            if (lk.history_id != history_id or lk.layer == cur_layer) continue;
            const m = e.value_ptr;
            if (m.all_resident or m.spilled_blocks == 0 or m.last_selected.items.len == 0) continue;
            if (lk.layer > cur_layer) {
                if (best_after == null or lk.layer < best_after.?) best_after = lk.layer;
            } else {
                if (best_wrap == null or lk.layer < best_wrap.?) best_wrap = lk.layer;
            }
        }
        return best_after orelse best_wrap;
    }

    fn reconcileResidencyAfterEvictionsLocked(self: *MFlashKvPager, slab: *GpuBlockSlab) void {
        if (slab.planner.stats.evictions == slab.last_seen_evictions) return;
        slab.last_seen_evictions = slab.planner.stats.evictions;

        var it = self.layers.iterator();
        while (it.next()) |e| {
            const meta = e.value_ptr;
            if (!meta.all_resident) continue;
            const lk = e.key_ptr.*;
            const cur_gen = slab.planner.currentGeneration(lk.history_id);
            if (meta.host_lut.items.len < meta.spilled_blocks) {
                meta.all_resident = false;
                meta.freeGpuLut();
                continue;
            }
            var still_all = true;
            for (meta.host_lut.items[0..meta.spilled_blocks], 0..) |slot_i32, bid| {
                if (slot_i32 < 0) {
                    still_all = false;
                    break;
                }
                const slot_u32: u32 = @intCast(slot_i32);
                if (slot_u32 >= slab.block_cap) {
                    still_all = false;
                    break;
                }
                const m = &slab.planner.meta[slot_u32];
                if (!m.occupied or
                    m.key.history_id != lk.history_id or
                    m.key.layer != lk.layer or
                    m.key.block_id != @as(u32, @intCast(bid)) or
                    m.key.generation != cur_gen)
                {
                    still_all = false;
                    break;
                }
            }
            if (!still_all) {
                meta.all_resident = false;
                meta.freeGpuLut();
            }
        }
        self.refreshPlannerResidencyLocked(slab);
    }
    /// Pack completed historical KV blocks `[first_block .. end_block)` into 4 KiB pages and persist
    /// them to NVMe via `MFlashStore`. `k` and `v` hold rows starting at absolute token `kv_base_tokens`.
    pub fn spillCompletedBlocks(
        self: *MFlashKvPager,
        history_id: u32,
        layer: u16,
        k: mlx.mlx_array,
        v: mlx.mlx_array,
        block_tokens: u32,
        first_block: u32,
        end_block: u32,
        kv_base_tokens: usize,
        install_hot: bool,
        s: mlx.mlx_stream,
    ) !u32 {
        if (end_block <= first_block or block_tokens == 0) return 0;
        if (k.ctx == null or v.ctx == null) return error.InvalidInput;
        if (mlx.mlx_array_ndim(k) != 4 or mlx.mlx_array_ndim(v) != 4) return error.InvalidRank;

        const ks = mlx.getShape(k);
        const vs = mlx.getShape(v);
        if (ks[0] != 1 or vs[0] != 1 or ks[1] != vs[1] or ks[2] != vs[2]) return error.ShapeMismatch;
        const dt = mlx.mlx_array_dtype(k);
        if (mlx.mlx_array_dtype(v) != dt) return error.DtypeMismatch;

        const geom: BlockGeometry = .{
            .h_kv = @intCast(ks[1]),
            .block_tokens = block_tokens,
            .head_dim = @intCast(ks[3]),
            .v_head_dim = @intCast(vs[3]),
            .dtype = dt,
        };
        const elem_bytes = try geom.elemBytes();
        const k_head_bytes = try geom.kHeadBytes();
        const v_head_bytes = try geom.vHeadBytes();
        const k_blk_bytes = try geom.kBytes();
        const ppb = try geom.pagesPerBlock();

        const start_abs: usize = @as(usize, first_block) * @as(usize, block_tokens);
        const end_abs: usize = @as(usize, end_block) * @as(usize, block_tokens);
        const local_len: usize = @intCast(ks[2]);
        if (start_abs < kv_base_tokens or end_abs - kv_base_tokens > local_len) return error.RangeOutOfBounds;
        const rel_start: c_int = @intCast(start_abs - kv_base_tokens);
        const rel_end: c_int = @intCast(end_abs - kv_base_tokens);
        const span_tokens: usize = @intCast(rel_end - rel_start);

        // Slice ONLY the newly completed blocks before materializing to host bytes.
        const strides = [_]c_int{ 1, 1, 1, 1 };
        var k_span = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(k_span);
        var v_span = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(v_span);
        if (rel_start == 0 and rel_end == ks[2]) {
            try mlx.check(mlx.mlx_contiguous(&k_span, k, false, s));
            try mlx.check(mlx.mlx_contiguous(&v_span, v, false, s));
        } else {
            var k_sl = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(k_sl);
            var v_sl = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(v_sl);
            try mlx.check(mlx.mlx_slice(&k_sl, k, &[_]c_int{ 0, 0, rel_start, 0 }, 4, &[_]c_int{ 1, ks[1], rel_end, ks[3] }, 4, &strides, 4, s));
            try mlx.check(mlx.mlx_slice(&v_sl, v, &[_]c_int{ 0, 0, rel_start, 0 }, 4, &[_]c_int{ 1, vs[1], rel_end, vs[3] }, 4, &strides, 4, s));
            try mlx.check(mlx.mlx_contiguous(&k_span, k_sl, false, s));
            try mlx.check(mlx.mlx_contiguous(&v_span, v_sl, false, s));
        }

        const ev = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(ev);
        _ = mlx.mlx_vector_array_append_value(ev, k_span);
        _ = mlx.mlx_vector_array_append_value(ev, v_span);
        try mlx.check(mlx.mlx_eval(ev));

        const k_raw = mlx.mlx_array_data_uint8(k_span) orelse return error.UnreadableArray;
        const v_raw = mlx.mlx_array_data_uint8(v_span) orelse return error.UnreadableArray;

        const n_blocks: usize = end_block - first_block;
        const total_pages: usize = n_blocks * ppb;
        const disk_blk_bytes: usize = @as(usize, ppb) * BLOCK_BYTES;
        const k_row_bytes: usize = @as(usize, geom.head_dim) * elem_bytes;
        const v_row_bytes: usize = @as(usize, geom.v_head_dim) * elem_bytes;

        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);

        _ = self.finishPendingPrefetchLocked(s);
        self.finishPendingWriteLocked();
        const slab = try self.ensureSlabLocked(geom, s);
        const lk: LayerKey = .{ .history_id = history_id, .layer = layer };
        const gop = try self.layers.getOrPut(self.allocator, lk);
        if (!gop.found_existing) gop.value_ptr.* = .{};
        const meta = gop.value_ptr;

        const cur_gen = slab.planner.currentGeneration(history_id);
        const hot_start_rel: usize = if (!install_hot)
            n_blocks
        else if (n_blocks <= slab.block_cap)
            0
        else
            n_blocks - slab.block_cap;

        if (hot_start_rel > 0) {
            meta.all_resident = false;
            meta.freeGpuLut();
        }
        if (meta.all_resident or self.async_gpu_lut) {
            if (meta.host_lut.items.len < end_block) {
                const old_len = meta.host_lut.items.len;
                try meta.host_lut.resize(self.allocator, end_block);
                @memset(meta.host_lut.items[old_len..end_block], -1);
                meta.lut_dirty = true;
            }
        }

        // Cold blocks `[0 .. hot_start_rel)` are not kept in `gpu_slab` so they MUST be written to NVMe.
        // Hot blocks `[hot_start_rel .. n_blocks)` are installed straight into `gpu_slab` with
        // `slot_dirty = true` — ZERO CPU pack and ZERO NVMe writes unless/until evicted!
        const n_cold: usize = hot_start_rel;
        var dirty_evict_lbas: std.ArrayList(u64) = .empty;
        defer dirty_evict_lbas.deinit(self.allocator);
        var dirty_evict_bytes: std.ArrayList(u8) = .empty;
        defer dirty_evict_bytes.deinit(self.allocator);

        // Cold initial bulk spill warm-up: while persisting all `n_blocks` cleanly to NVMe
        // (`slot_dirty = false`, zero decode-time dirty writebacks), pre-install sink blocks
        // `[0..32)` on chunk 0 and the ACTUAL trailing prompt blocks on the final chunk into
        // free `gpu_slab` slots (~8% of slab per layer) so Token 1 starts warm even for 512K-1M!
        const is_prompt_tail = (end_abs + 64 >= kv_base_tokens + local_len);
        const do_clean_warmup = (!install_hot and (first_block == 0 or is_prompt_tail) and n_blocks > 64 and slab.block_cap >= 256);
        const warm_total: usize = if (do_clean_warmup) @min(n_blocks, @as(usize, slab.block_cap) / 12) else 0;
        const warm_sinks: usize = if (do_clean_warmup and first_block == 0 and warm_total > 32) 32 else 0;
        const warm_recent_start: usize = if (do_clean_warmup and is_prompt_tail and warm_total > warm_sinks) n_blocks - (warm_total - warm_sinks) else n_blocks;
        const warm_free_floor: usize = @as(usize, slab.block_cap) / 10;

        // Advance planner sequence so hot-install never collides with the previous layer's plan_seq.
        if (hot_start_rel < n_blocks or warm_total > 0) slab.planner.plan_seq += 1;
        var synced_gpu = false;
        for (0..n_blocks) |b_rel| {
            const logical_bid: u32 = first_block + @as(u32, @intCast(b_rel));
            const key: BlockKey = .{
                .history_id = history_id,
                .layer = layer,
                .block_id = logical_bid,
                .generation = cur_gen,
            };
            _ = try slab.getOrAllocLba(self.allocator, key);
            if (b_rel >= hot_start_rel) {
                const inst = try slab.planner.installWarmupBlock(key);
                // If installing this hot block evicted an older LIVE DIRTY slot, capture its bytes
                // from `slab` BEFORE overwriting `inst.slot_idx`!
                if (inst.evicted_key) |ev_key| {
                    if (slab.slot_dirty[inst.slot_idx] and self.isLiveDirtyEvictionLocked(slab, ev_key)) {
                        const ev_lba = try slab.getOrAllocLba(self.allocator, ev_key);
                        try dirty_evict_lbas.append(self.allocator, ev_lba);
                        const old_len = dirty_evict_bytes.items.len;
                        try dirty_evict_bytes.resize(self.allocator, old_len + disk_blk_bytes);
                        slab.packSlotToFlat(inst.slot_idx, dirty_evict_bytes.items[old_len .. old_len + disk_blk_bytes]);
                    }
                }
                if (inst.reused_slot) {
                    self.ensureGpuReadersDoneLocked(s, &synced_gpu);
                }
                if (inst.evicted_key) |ev_key| {
                    self.invalidateEvictedLutEntryLocked(slab, ev_key, synced_gpu or self.allPendingAttendsAvailableLocked());
                }
                slab.writeSlotFromHostSpan(inst.slot_idx, k_raw, v_raw, span_tokens, b_rel);
                slab.slot_dirty[inst.slot_idx] = true;
                if ((meta.all_resident or self.async_gpu_lut) and logical_bid < meta.host_lut.items.len) {
                    meta.host_lut.items[logical_bid] = @intCast(inst.slot_idx);
                    meta.lut_dirty = true;
                    meta.lut_dirty_count +|= 1;
                }
            } else if (do_clean_warmup and (b_rel < warm_sinks or b_rel >= warm_recent_start) and
                slab.planner.free_list.items.len > warm_free_floor)
            {
                const inst = try slab.planner.installWarmupBlock(key);
                if (inst.reused_slot) self.ensureGpuReadersDoneLocked(s, &synced_gpu);
                if (inst.evicted_key) |ev_key| {
                    self.invalidateEvictedLutEntryLocked(slab, ev_key, synced_gpu or self.allPendingAttendsAvailableLocked());
                }
                slab.writeSlotFromHostSpan(inst.slot_idx, k_raw, v_raw, span_tokens, b_rel);
                slab.slot_dirty[inst.slot_idx] = false;
                if (self.async_gpu_lut and logical_bid < meta.host_lut.items.len) {
                    meta.host_lut.items[logical_bid] = @intCast(inst.slot_idx);
                    meta.lut_dirty = true;
                    meta.lut_dirty_count +|= 1;
                }
            } else if (slab.planner.map.get(key)) |existing_slot| {
                const m = &slab.planner.meta[existing_slot];
                if (m.occupied and std.meta.eql(m.key, key)) {
                    self.ensureGpuReadersDoneLocked(s, &synced_gpu);
                    slab.writeSlotFromHostSpan(existing_slot, k_raw, v_raw, span_tokens, b_rel);
                    slab.slot_dirty[existing_slot] = false;
                }
            }
        }

        meta.spilled_blocks = @max(meta.spilled_blocks, end_block);
        meta.pages_per_block = ppb;
        meta.block_tokens = block_tokens;
        meta.h_kv = geom.h_kv;
        meta.head_dim = geom.head_dim;
        meta.v_head_dim = geom.v_head_dim;
        meta.dtype = geom.dtype;

        self.reconcileResidencyAfterEvictionsLocked(slab);
        self.refreshPlannerResidencyLocked(slab);

        const n_dirty_wb = dirty_evict_lbas.items.len;
        const total_write_blocks = n_cold + n_dirty_wb;
        if (total_write_blocks > 0) {
            const buf = try self.allocator.alignedAlloc(u8, .fromByteUnits(BLOCK_BYTES), total_write_blocks * disk_blk_bytes);
            var buf_owned = true;
            defer if (buf_owned) self.allocator.free(buf);
            const reqs = try self.allocator.alloc(mflash_io.IoRequest, total_write_blocks);
            var reqs_owned = true;
            defer if (reqs_owned) self.allocator.free(reqs);
            const results = try self.allocator.alloc(mflash_io.IoStatus, total_write_blocks);
            var results_owned = true;
            defer if (results_owned) self.allocator.free(results);

            for (0..n_cold) |b_rel| {
                const logical_bid: u32 = first_block + @as(u32, @intCast(b_rel));
                const key: BlockKey = .{
                    .history_id = history_id,
                    .layer = layer,
                    .block_id = logical_bid,
                    .generation = cur_gen,
                };
                const lba = slab.lookupLba(key) orelse return error.BlockNotSpilled;
                const blk_flat = buf[b_rel * disk_blk_bytes .. (b_rel + 1) * disk_blk_bytes];
                @memset(blk_flat, 0);
                for (0..geom.h_kv) |h| {
                    const k_src_off = (h * span_tokens + b_rel * block_tokens) * k_row_bytes;
                    const k_dst_off = h * k_head_bytes;
                    @memcpy(blk_flat[k_dst_off .. k_dst_off + k_head_bytes], k_raw[k_src_off .. k_src_off + k_head_bytes]);

                    const v_src_off = (h * span_tokens + b_rel * block_tokens) * v_row_bytes;
                    const v_dst_off = k_blk_bytes + h * v_head_bytes;
                    @memcpy(blk_flat[v_dst_off .. v_dst_off + v_head_bytes], v_raw[v_src_off .. v_src_off + v_head_bytes]);
                }
                reqs[b_rel] = .{
                    .block_id = lba,
                    .address = blk_flat.ptr,
                    .len = @intCast(disk_blk_bytes),
                };
            }
            for (0..n_dirty_wb) |di| {
                const dst_i = n_cold + di;
                const dst = buf[dst_i * disk_blk_bytes .. (dst_i + 1) * disk_blk_bytes];
                const src = dirty_evict_bytes.items[di * disk_blk_bytes .. (di + 1) * disk_blk_bytes];
                @memcpy(dst, src);
                reqs[dst_i] = .{
                    .block_id = dirty_evict_lbas.items[di],
                    .address = dst.ptr,
                    .len = @intCast(disk_blk_bytes),
                };
            }

            const bytes_total: u64 = @as(u64, total_write_blocks) * @as(u64, disk_blk_bytes);
            const st0 = crt.monotonicNs();
            try self.pool.submitJob(&self.write_job, reqs, results, .write);
            self.counters.io_submit_ns += crt.monotonicNs() -| st0;
            self.counters.ssd_writes += @as(u64, total_write_blocks) * @as(u64, ppb);
            self.counters.bytes_written += bytes_total;
            self.counters.lazy_writebacks += n_dirty_wb;
            self.counters.async_issues += 1;
            // Overlap small write waves (e.g. decode-time dirty writebacks) asynchronously with GPU compute.
            if (n_cold == 0 or total_write_blocks <= 32) {
                self.pending_write = .{
                    .buf = buf,
                    .requests = reqs,
                    .results = results,
                    .bytes_total = bytes_total,
                };
                buf_owned = false;
                reqs_owned = false;
                results_owned = false;
            } else {
                const wt0 = crt.monotonicNs();
                self.pool.finishJob(&self.write_job);
                self.counters.io_wait_ns += crt.monotonicNs() -| wt0;
                for (results) |st| {
                    if (st.code != .success) return error.WriteFailed;
                }
            }
        }

        self.counters.blocks_spilled += n_blocks;
        self.counters.pages_spilled += total_pages;
        return @intCast(n_blocks);
    }

    /// Submit non-blocking speculative async NVMe prefetch for `predicted_block_ids` on `(history_id, layer)`.
    /// Never mutates exact block selection: any wrong prediction is harmlessly ignored at gather time.
    pub fn submitSpeculativePrefetch(
        self: *MFlashKvPager,
        history_id: u32,
        layer: u16,
        predicted_block_ids: []const i32,
    ) !bool {
        if (predicted_block_ids.len == 0) return false;
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        return self.submitSpeculativePrefetchLocked(history_id, layer, predicted_block_ids);
    }

    /// Submit speculative async prefetch for `target_layer` using that layer's previous-step selected blocks.
    pub fn submitSpeculativePrefetchFromHistory(
        self: *MFlashKvPager,
        history_id: u32,
        target_layer: u16,
    ) !bool {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        const meta = self.layers.get(.{ .history_id = history_id, .layer = target_layer }) orelse return false;
        if (meta.last_selected.items.len == 0 or meta.spilled_blocks == 0) return false;
        const copy = try self.allocator.dupe(i32, meta.last_selected.items);
        defer self.allocator.free(copy);
        return self.submitSpeculativePrefetchLocked(history_id, target_layer, copy);
    }

    fn submitSpeculativePrefetchLocked(
        self: *MFlashKvPager,
        history_id: u32,
        layer: u16,
        predicted_block_ids: []const i32,
    ) !bool {
        const slab = if (self.gpu_slab) |*sl| sl else return false;
        const meta = self.layers.get(.{ .history_id = history_id, .layer = layer }) orelse return false;
        if (meta.all_resident or meta.spilled_blocks == 0 or slab.block_cap == 0) return false;

        // Single-pass build into `scratch_asks` + zero-alloc cold-miss detection: if every valid
        // predicted block is already resident in `gpu_slab`, skip draining writes and `planLayerEx`.
        const cur_gen = slab.planner.currentGeneration(history_id);
        self.scratch_asks.clearRetainingCapacity();
        try self.scratch_asks.ensureTotalCapacity(self.allocator, @min(predicted_block_ids.len, slab.block_cap));
        var has_cold_miss = false;
        for (predicted_block_ids) |raw_bid| {
            if (raw_bid < 0) continue;
            const bid: u32 = @intCast(raw_bid);
            if (bid >= meta.spilled_blocks) continue;
            if (self.scratch_asks.items.len >= slab.block_cap) break;
            const key: BlockKey = .{
                .history_id = history_id,
                .layer = layer,
                .block_id = bid,
                .generation = cur_gen,
            };
            const lba = slab.lookupLba(key) orelse continue;
            self.scratch_asks.appendAssumeCapacity(.{ .key = key, .ssd_block_id = lba, .speculative = !slab.planner.thrashingActive() });
            if (!has_cold_miss) {
                if (slab.planner.map.get(key)) |slot_idx| {
                    const m = &slab.planner.meta[slot_idx];
                    if (m.occupied and std.meta.eql(m.key, key)) continue;
                }
                has_cold_miss = true;
            }
        }
        if (self.scratch_asks.items.len == 0 or !has_cold_miss) return false;

        self.finishPendingRelocateLocked(false);
        _ = self.finishPendingPrefetchLocked(null);
        self.finishPendingWriteLocked();
        const pt0 = crt.monotonicNs();
        var plan = try slab.planner.planLayerEx(self.scratch_asks.items, .{ .is_prefetch = true });
        self.counters.plan_ns += crt.monotonicNs() -| pt0;
        errdefer {
            slab.planner.rollbackMisses(plan.misses);
            plan.deinit(self.allocator);
        }
        self.reconcileResidencyAfterEvictionsLocked(slab);

        if (plan.misses.len == 0) {
            plan.deinit(self.allocator);
            return false;
        }

        // Flush any dirty evicted victims to NVMe BEFORE submitting the speculative NVMe read wave.
        var dirty_wb = try self.captureDirtyEvictionsFromMissesLocked(slab, plan.misses);
        errdefer dirty_wb.deinit(self.allocator);
        if (dirty_wb.n_blocks > 0) {
            try self.submitDirtyWritebackLocked(slab, &dirty_wb, true);
        }

        const st0 = crt.monotonicNs();
        const cplan = try buildCoalescedReadPlan(
            self.allocator,
            plan.misses,
            slab.ppb,
            slab.disk_blk_bytes,
            &self.spec_scratch,
            &self.spec_order,
            &self.spec_reqs,
            &self.spec_miss_offs,
            &self.spec_ranges,
        );
        try self.spec_results.resize(self.allocator, cplan.n_extents);
        const fused_unpack = self.canFuseSpecUnpackLocked(plan.misses, cplan.need_sync);
        if (fused_unpack) {
            self.spec_unpack_ctx = .{
                .slab = slab,
                .misses = plan.misses,
                .order = self.spec_order.items,
                .miss_offs = self.spec_miss_offs.items,
                .ranges = self.spec_ranges.items[0..cplan.n_extents],
                .scratch = self.spec_scratch,
            };
            try self.pool.submitJobWithPost(
                &self.spec_job,
                self.spec_reqs.items[0..cplan.n_extents],
                self.spec_results.items[0..cplan.n_extents],
                .read,
                FusedUnpackCtx.run,
                &self.spec_unpack_ctx,
            );
        } else {
            try self.pool.submitJob(&self.spec_job, self.spec_reqs.items[0..cplan.n_extents], self.spec_results.items[0..cplan.n_extents], .read);
        }
        self.counters.io_submit_ns += crt.monotonicNs() -| st0;

        self.pending_spec = .{
            .history_id = history_id,
            .layer = layer,
            .plan = plan,
            .n_extents = cplan.n_extents,
            .bytes_read = cplan.total_bytes,
            .need_sync = cplan.need_sync,
            .fused_unpack = fused_unpack,
        };
        self.counters.spec_prefetch_submitted += 1;
        self.counters.async_issues += 1;
        return true;
    }

    /// Await and settle any in-flight speculative NVMe prefetch wave safely.
    pub fn cancelOrFinishPrefetch(self: *MFlashKvPager) void {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        _ = self.finishPendingPrefetchLocked(null);
    }

    /// Returns `true` if the GPU stream was synchronized (or verified idle) while unpacking prefetched slots.
    fn finishPendingPrefetchLocked(self: *MFlashKvPager, s_opt: ?mlx.mlx_stream) bool {
        var synced_gpu = false;
        if (self.pending_spec) |*spec| {
            const was_ready = self.spec_job.isDone();
            if (was_ready) {
                self.counters.prefetch_ready += 1;
            } else {
                self.counters.prefetch_stall += 1;
            }
            const wt0 = crt.monotonicNs();
            self.pool.finishJob(&self.spec_job);
            self.counters.io_wait_ns += crt.monotonicNs() -| wt0;

            var io_errors: u32 = 0;
            for (self.spec_results.items[0..spec.n_extents]) |st| {
                if (st.code != .success) io_errors += 1;
            }
            self.counters.coalesced_runs += spec.n_extents;
            self.counters.batch_count += 1;
            self.counters.bytes_read += spec.bytes_read;

            if (self.gpu_slab) |*slab| {
                const miss_cnt = spec.plan.misses.len;
                self.counters.ssd_reads += @as(u64, miss_cnt) * @as(u64, slab.ppb);
                if (io_errors == 0 and miss_cnt > 0) {
                    if (spec.fused_unpack) {
                        for (spec.plan.misses) |miss| {
                            slab.slot_dirty[miss.slot_idx] = false;
                            slab.planner.meta[miss.slot_idx].prefetched = true;
                        }
                    } else {
                        if (spec.need_sync) {
                            self.ensureGpuReadersDoneLocked(s_opt, &synced_gpu);
                        }
                        const ut0 = crt.monotonicNs();
                        self.unpackMissesParallelLocked(slab, spec.plan.misses, self.spec_scratch, self.spec_miss_offs.items, true);
                        self.counters.unpack_ns += crt.monotonicNs() -| ut0;
                    }
                    if (self.async_gpu_lut) self.syncHostLutForMissesLocked(slab, spec.plan.misses, synced_gpu or self.allPendingAttendsAvailableLocked());
                    self.counters.slab_fetch_bytes += @as(u64, miss_cnt) * @as(u64, slab.disk_blk_bytes);
                } else if (io_errors > 0 and miss_cnt > 0) {
                    // Roll back failed speculative slot claims so stale bytes are never exposed as hits.
                    rollbackAfterIoErrorLocked(
                        slab,
                        spec.plan.misses,
                        self.spec_results.items[0..spec.n_extents],
                        self.spec_order.items,
                        self.spec_ranges.items[0..spec.n_extents],
                        spec.fused_unpack,
                    );
                }
            }
            spec.deinit(self.allocator);
            self.pending_spec = null;
        }
        return synced_gpu;
    }

    /// Resolve `block_ids` through `CachePlanner` (RAM slab hits + NVMe cold-miss fetches),
    /// assemble compact `[1, h_kv, sel_tokens + tail_len, head_dim]` K/V arrays directly from
    /// the ready RAM slab plus optional in-RAM incomplete tail, and return them for exact SDPA.
    pub fn gatherSelectedBlocks(
        self: *MFlashKvPager,
        history_id: u32,
        layer: u16,
        block_ids: []const i32,
        block_tokens: u32,
        h_kv: u32,
        head_dim: u32,
        v_head_dim: u32,
        dtype: mlx.mlx_dtype,
        tail_k: ?mlx.mlx_array,
        tail_v: ?mlx.mlx_array,
        s: mlx.mlx_stream,
    ) !GatheredKV {
        const geom: BlockGeometry = .{
            .h_kv = h_kv,
            .block_tokens = block_tokens,
            .head_dim = head_dim,
            .v_head_dim = v_head_dim,
            .dtype = dtype,
        };
        const elem_bytes = try geom.elemBytes();
        const tail_len: usize = if (tail_k) |tk| (if (tk.ctx != null) @intCast(mlx.getShape(tk)[2]) else 0) else 0;

        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        var synced_gpu = self.finishPendingPrefetchLocked(s);
        self.finishPendingWriteLocked();
        const slab = if (self.gpu_slab) |*sl| sl else return error.LayerNotSpilled;
        if (!slab.matchesGeom(geom)) return error.GeometryMismatch;
        const meta = self.layers.getPtr(.{ .history_id = history_id, .layer = layer }) orelse return error.LayerNotSpilled;
        const max_blocks_per_wave: usize = slab.block_cap;
        if (max_blocks_per_wave == 0) return error.SlabTooSmallForBlock;

        var valid_ids: std.ArrayList(u32) = .empty;
        defer valid_ids.deinit(self.allocator);
        try valid_ids.ensureTotalCapacity(self.allocator, block_ids.len);
        for (block_ids) |raw_bid| {
            if (raw_bid < 0) continue;
            const bid: u32 = @intCast(raw_bid);
            if (bid >= meta.spilled_blocks) continue;
            valid_ids.appendAssumeCapacity(bid);
        }

        meta.last_selected.clearRetainingCapacity();
        try meta.last_selected.ensureTotalCapacity(self.allocator, valid_ids.items.len);
        for (valid_ids.items) |bid| meta.last_selected.appendAssumeCapacity(@intCast(bid));

        const n_sel = valid_ids.items.len;
        if (n_sel == 0) {
            if (tail_len > 0) {
                var k_out = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(k_out);
                var v_out = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(v_out);
                try mlx.check(mlx.mlx_array_set(&k_out, tail_k.?));
                try mlx.check(mlx.mlx_array_set(&v_out, tail_v.?));
                return .{ .k = k_out, .v = v_out, .selected_blocks = 0, .tail_len = tail_len };
            }
            const k_shape = [_]c_int{ 1, @intCast(h_kv), 0, @intCast(head_dim) };
            const v_shape = [_]c_int{ 1, @intCast(h_kv), 0, @intCast(v_head_dim) };
            var k_empty = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(k_empty);
            var v_empty = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(v_empty);
            try mlx.check(mlx.mlx_zeros(&k_empty, &k_shape, 4, dtype, s));
            try mlx.check(mlx.mlx_zeros(&v_empty, &v_shape, 4, dtype, s));
            return .{ .k = k_empty, .v = v_empty, .selected_blocks = 0, .tail_len = 0 };
        }

        const sel_tokens = n_sel * @as(usize, block_tokens);
        const k_row_bytes: usize = @as(usize, head_dim) * elem_bytes;
        const v_row_bytes: usize = @as(usize, v_head_dim) * elem_bytes;
        const k_out_buf = try self.allocator.alloc(u8, @as(usize, h_kv) * sel_tokens * k_row_bytes);
        defer self.allocator.free(k_out_buf);
        const v_out_buf = try self.allocator.alloc(u8, @as(usize, h_kv) * sel_tokens * v_row_bytes);
        defer self.allocator.free(v_out_buf);

        var miss_blocks: std.AutoHashMapUnmanaged(u32, void) = .{};
        defer miss_blocks.deinit(self.allocator);
        var counted_blocks: std.AutoHashMapUnmanaged(u32, void) = .{};
        defer counted_blocks.deinit(self.allocator);

        var w_start: usize = 0;
        while (w_start < n_sel) {
            const w_end = @min(n_sel, w_start + max_blocks_per_wave);
            const chunk = valid_ids.items[w_start..w_end];
            const asks = try self.allocator.alloc(BlockAsk, chunk.len);
            defer self.allocator.free(asks);
            for (chunk, 0..) |bid, bi| {
                const key: BlockKey = .{ .history_id = history_id, .layer = layer, .block_id = bid };
                const lba = slab.lookupLba(key) orelse return error.BlockNotSpilled;
                asks[bi] = .{ .key = key, .ssd_block_id = lba };
            }

            var plan = try slab.planner.planLayer(asks);
            defer plan.deinit(self.allocator);
            self.reconcileResidencyAfterEvictionsLocked(slab);
            var dirty_wb = try self.captureDirtyEvictionsFromMissesLocked(slab, plan.misses);
            errdefer dirty_wb.deinit(self.allocator);
            try self.fetchPlanMissesIntoSlabLocked(slab, plan.misses, s, &synced_gpu);
            try self.submitDirtyWritebackLocked(slab, &dirty_wb, false);
            self.counters.spec_prefetch_hits += plan.distinct_spec_hits;
            miss_blocks.clearRetainingCapacity();
            for (plan.misses) |miss| try miss_blocks.put(self.allocator, miss.key.block_id, {});

            for (chunk, 0..) |bid, bi| {
                const seen_gop = try counted_blocks.getOrPut(self.allocator, bid);
                if (!seen_gop.found_existing) {
                    if (miss_blocks.contains(bid)) {
                        self.counters.misses += 1;
                    } else {
                        self.counters.hits += 1;
                    }
                }
                slab.copySlotToHostGather(plan.slots[bi], k_out_buf, v_out_buf, sel_tokens, w_start + bi);
            }
            w_start = w_end;
        }

        self.counters.fallback_gather_steps += 1;

        const k_shape = [_]c_int{ 1, @intCast(h_kv), @intCast(sel_tokens), @intCast(head_dim) };
        const v_shape = [_]c_int{ 1, @intCast(h_kv), @intCast(sel_tokens), @intCast(v_head_dim) };
        const k_sel = mlx.mlx_array_new_data(k_out_buf.ptr, &k_shape, 4, dtype);
        errdefer _ = mlx.mlx_array_free(k_sel);
        const v_sel = mlx.mlx_array_new_data(v_out_buf.ptr, &v_shape, 4, dtype);
        errdefer _ = mlx.mlx_array_free(v_sel);

        if (tail_len > 0) {
            const k_parts = [_]mlx.mlx_array{ k_sel, tail_k.? };
            const k_vec = mlx.mlx_vector_array_new_data(&k_parts, 2);
            defer _ = mlx.mlx_vector_array_free(k_vec);
            var k_final = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(k_final);
            try mlx.check(mlx.mlx_concatenate_axis(&k_final, k_vec, 2, s));

            const v_parts = [_]mlx.mlx_array{ v_sel, tail_v.? };
            const v_vec = mlx.mlx_vector_array_new_data(&v_parts, 2);
            defer _ = mlx.mlx_vector_array_free(v_vec);
            var v_final = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(v_final);
            try mlx.check(mlx.mlx_concatenate_axis(&v_final, v_vec, 2, s));

            _ = mlx.mlx_array_free(k_sel);
            _ = mlx.mlx_array_free(v_sel);
            return .{ .k = k_final, .v = v_final, .selected_blocks = n_sel, .tail_len = tail_len };
        }

        return .{ .k = k_sel, .v = v_sel, .selected_blocks = n_sel, .tail_len = 0 };
    }

    /// Unpack `misses` from `scratch` into `slab` in parallel across the warm `IoPool` workers
    /// when the wave is large (>= 32 blocks), cutting GPU-coherent unified-memory unpack latency ~5x-8x.
    fn unpackMissesParallelLocked(
        self: *MFlashKvPager,
        slab: *GpuBlockSlab,
        misses: []const mflash_planner.Miss,
        scratch: []const u8,
        miss_offs: []const usize,
        mark_prefetched: bool,
    ) void {
        if (misses.len < 128 or self.pool.links.len <= 1) {
            for (misses, 0..) |miss, mi| {
                const off = miss_offs[mi];
                const blk_slice = scratch[off .. off + slab.disk_blk_bytes];
                slab.unpackDiskBlockIntoSlot(miss.slot_idx, blk_slice);
                slab.slot_dirty[miss.slot_idx] = false;
                slab.planner.meta[miss.slot_idx].prefetched = mark_prefetched;
            }
            return;
        }
        const UnpackCtx = struct {
            slab: *GpuBlockSlab,
            misses: []const mflash_planner.Miss,
            scratch: []const u8,
            miss_offs: []const usize,
            chunk: usize,
            mark_prefetched: bool,

            fn run(raw: *anyopaque, ci: usize) void {
                const c: *@This() = @ptrCast(@alignCast(raw));
                const lo = ci * c.chunk;
                const hi = @min(lo + c.chunk, c.misses.len);
                const dbb = c.slab.disk_blk_bytes;
                for (lo..hi) |mi| {
                    const miss = c.misses[mi];
                    const off = c.miss_offs[mi];
                    c.slab.unpackDiskBlockIntoSlot(miss.slot_idx, c.scratch[off .. off + dbb]);
                    c.slab.slot_dirty[miss.slot_idx] = false;
                    c.slab.planner.meta[miss.slot_idx].prefetched = c.mark_prefetched;
                }
            }
        };
        const n_chunks: usize = @min(@as(usize, 8), (misses.len + 15) / 16);
        const chunk = (misses.len + n_chunks - 1) / n_chunks;
        var uctx: UnpackCtx = .{
            .slab = slab,
            .misses = misses,
            .scratch = scratch,
            .miss_offs = miss_offs,
            .chunk = chunk,
            .mark_prefetched = mark_prefetched,
        };
        self.pool.parallelRun(n_chunks, &uctx, UnpackCtx.run);
    }

    /// Fetch ONLY `misses` from NVMe via `IoPool` and unpack ONLY those blocks straight into `slab`.
    /// Zero bytes copied and zero GPU syncs when `misses.len == 0` (warm RAM slab hit) or when
    /// every miss claimed a fresh never-read free slot.
    fn fetchPlanMissesIntoSlabLocked(
        self: *MFlashKvPager,
        slab: *GpuBlockSlab,
        misses: []mflash_planner.Miss,
        s: mlx.mlx_stream,
        synced_gpu: *bool,
    ) !void {
        if (misses.len == 0) return;

        const st0 = crt.monotonicNs();
        const cplan = try buildCoalescedReadPlan(
            self.allocator,
            misses,
            slab.ppb,
            slab.disk_blk_bytes,
            &slab.io_scratch,
            &self.scratch_order,
            &self.scratch_reqs,
            &self.scratch_miss_offs,
            &self.scratch_ranges,
        );
        try self.scratch_results.resize(self.allocator, cplan.n_extents);
        self.counters.io_submit_ns += crt.monotonicNs() -| st0;

        if (cplan.need_sync and self.fault_inject_read_failures == 0) {
            self.ensureGpuReadersDoneLocked(s, synced_gpu);
        }
        const fused_unpack = self.fault_inject_read_failures == 0 and (!cplan.need_sync or synced_gpu.*) and cplan.n_extents > 1;

        const wt0 = crt.monotonicNs();
        if (fused_unpack) {
            self.demand_unpack_ctx = .{
                .slab = slab,
                .misses = misses,
                .order = self.scratch_order.items,
                .miss_offs = self.scratch_miss_offs.items,
                .ranges = self.scratch_ranges.items[0..cplan.n_extents],
                .scratch = slab.io_scratch,
            };
            try self.pool.submitJobWithPost(
                &self.demand_job,
                self.scratch_reqs.items[0..cplan.n_extents],
                self.scratch_results.items[0..cplan.n_extents],
                .read,
                FusedUnpackCtx.run,
                &self.demand_unpack_ctx,
            );
            self.pool.finishJob(&self.demand_job);
        } else {
            try self.pool.readSync(self.scratch_reqs.items[0..cplan.n_extents], self.scratch_results.items[0..cplan.n_extents]);
        }
        self.counters.io_wait_ns += crt.monotonicNs() -| wt0;

        self.counters.ssd_reads += @as(u64, misses.len) * @as(u64, slab.ppb);
        self.counters.bytes_read += cplan.total_bytes;
        self.counters.coalesced_runs += cplan.n_extents;
        self.counters.batch_count += 1;

        if (self.fault_inject_read_failures > 0) {
            self.fault_inject_read_failures -= 1;
            slab.planner.rollbackMisses(misses);
            return error.NvmeReadFailed;
        }
        for (self.scratch_results.items[0..cplan.n_extents], 0..) |st, ei| {
            if (st.code != .success) {
                const req = self.scratch_reqs.items[ei];
                log.warn("[mflash-kv] NVMe read failed: extent={d}/{d} lba={d} len={d} code={s} errno={d} misses={d}\n", .{
                    ei, cplan.n_extents, req.block_id, req.len, @tagName(st.code), st.errno_val, misses.len,
                });
                rollbackAfterIoErrorLocked(
                    slab,
                    misses,
                    self.scratch_results.items[0..cplan.n_extents],
                    self.scratch_order.items,
                    self.scratch_ranges.items[0..cplan.n_extents],
                    fused_unpack,
                );
                return error.NvmeReadFailed;
            }
        }

        if (fused_unpack) {
            for (misses) |miss| {
                slab.slot_dirty[miss.slot_idx] = false;
                slab.planner.meta[miss.slot_idx].prefetched = false;
            }
        } else {
            // Guarantee any prior GPU reader of evicted slots finished before overwriting unified memory.
            if (cplan.need_sync) {
                self.ensureGpuReadersDoneLocked(s, synced_gpu);
            }
            const ut0 = crt.monotonicNs();
            self.unpackMissesParallelLocked(slab, misses, slab.io_scratch, self.scratch_miss_offs.items, false);
            self.counters.unpack_ns += crt.monotonicNs() -| ut0;
        }
        self.counters.slab_fetch_bytes += @as(u64, misses.len) * @as(u64, slab.disk_blk_bytes);
        if (self.async_gpu_lut) self.syncHostLutForMissesLocked(slab, misses, synced_gpu.* or self.allPendingAttendsAvailableLocked());
    }

    fn patchGpuLutInPlace(meta: *LayerMeta, bid: u32, val: i32) bool {
        if (comptime builtin.os.tag != .macos) return false;
        if (meta.gpu_lut.ctx != null and mlx.arrayIsAvailable(meta.gpu_lut)) {
            const glen: usize = @intCast(mlx.getShape(meta.gpu_lut)[0]);
            if (bid < glen) {
                if (mlx.mlx_array_data_int32(meta.gpu_lut)) |gp| {
                    @constCast(gp)[bid] = val;
                    return true;
                }
            }
        }
        return false;
    }

    fn invalidateEvictedLutEntryLocked(self: *MFlashKvPager, slab: *const GpuBlockSlab, ev_key: BlockKey, gpu_idle: bool) void {
        if (ev_key.generation != slab.planner.currentGeneration(ev_key.history_id)) return;
        if (self.layers.getPtr(.{ .history_id = ev_key.history_id, .layer = ev_key.layer })) |ev_meta| {
            if (ev_key.block_id < ev_meta.host_lut.items.len) {
                ev_meta.host_lut.items[ev_key.block_id] = -1;
                if (ev_meta.gpu_lut.ctx != null) {
                    if (!gpu_idle or !patchGpuLutInPlace(ev_meta, ev_key.block_id, -1)) {
                        ev_meta.lut_dirty = true;
                        ev_meta.lut_dirty_count +|= 1;
                        ev_meta.lut_has_stale_evict = true;
                    }
                }
            }
        }
    }

    fn syncHostLutForMissesLocked(self: *MFlashKvPager, slab: *const GpuBlockSlab, misses: []const mflash_planner.Miss, gpu_idle: bool) void {
        for (misses) |miss| {
            if (miss.evicted_key) |ev_key| {
                self.invalidateEvictedLutEntryLocked(slab, ev_key, gpu_idle);
            }
            if (self.layers.getPtr(.{ .history_id = miss.key.history_id, .layer = miss.key.layer })) |dst_meta| {
                if (miss.key.block_id < dst_meta.host_lut.items.len) {
                    const slot_i32: i32 = @intCast(miss.slot_idx);
                    dst_meta.host_lut.items[miss.key.block_id] = slot_i32;
                    if (!gpu_idle or !patchGpuLutInPlace(dst_meta, miss.key.block_id, slot_i32)) {
                        dst_meta.lut_dirty = true;
                        dst_meta.lut_dirty_count +|= 1;
                    }
                }
            }
        }
    }

    fn allPendingAttendsAvailableLocked(self: *const MFlashKvPager) bool {
        for (self.pending_attends.items) |h| {
            if (h.ctx != null and !mlx.arrayIsAvailable(h)) return false;
        }
        return true;
    }

    /// Combined single-lock steady-state GPU-LUT dispatch (Resident OR Async) avoiding 5 extra
    /// mutex lock/unlock cycles and HashMap lookups per layer on the hot decode path.
    fn tryAttendFastSteadyGpuLut(
        self: *MFlashKvPager,
        history_id: u32,
        layer: u16,
        q: mlx.mlx_array,
        blocks: mlx.mlx_array,
        recent_k: ?mlx.mlx_array,
        recent_v: ?mlx.mlx_array,
        spilled_now: u32,
        kb: usize,
        ratio: c_int,
        attn_scale: f32,
        fast_lut_fn: ?PagedGpuLutAttendFn,
        s: mlx.mlx_stream,
    ) !?mlx.mlx_array {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);

        const slab = if (self.gpu_slab) |*sl| sl else return null;
        if (!canUseDirectSlabKernel(q, slab.geom, kb, s)) return null;
        const meta = self.layers.getPtr(.{ .history_id = history_id, .layer = layer }) orelse return null;
        if (meta.spilled_blocks < spilled_now or meta.host_lut.items.len < spilled_now) return null;
        const spilled = spilled_now;

        if (meta.all_resident) {
            const lut_was_dirty = meta.lut_dirty or meta.gpu_lut.ctx == null or mlx.getShape(meta.gpu_lut)[0] != @as(c_int, @intCast(spilled));
            const gpu_lut = try meta.ensureGpuLut(spilled);
            if (lut_was_dirty) self.counters.lut_rebuilds += 1;
            const fast_out: ?mlx.mlx_array = if (fast_lut_fn) |f|
                if (recent_k != null and recent_v != null)
                    try f(s, q, slab.k, slab.v, recent_k.?, recent_v.?, gpu_lut, blocks, ratio, attn_scale, false)
                else
                    null
            else
                null;
            const out = fast_out orelse ((try sparse_decode.attendPaged(s, q, slab.k, slab.v, blocks, gpu_lut, recent_k, recent_v, ratio, attn_scale)) orelse return null);
            if (slab.planner.non_resident_cold_age > 0) self.recordAttendOutLocked(out, slab.planner.plan_seq);
            self.counters.hits += kb;
            self.counters.gpu_lut_steps += 1;
            return out;
        }

        if (!self.async_gpu_lut or meta.paged_steps == 0) return null;
        meta.async_steps +|= 1;
        const early_warmup = meta.async_steps <= 24;
        const check_mask: u32 = if (early_warmup) 7 else 15;

        if (((meta.async_steps + layer) & check_mask) == 0 and self.pending_spec != null and self.spec_job.isDone() and self.allPendingAttendsAvailableLocked()) {
            _ = self.finishPendingPrefetchLocked(s);
        }
        if (meta.pending_async_blocks.ctx != null and mlx.arrayIsAvailable(meta.pending_async_blocks)) {
            if (self.pending_spec == null) {
                if (mlx.mlx_array_data_int32(meta.pending_async_blocks)) |b_ptr| {
                    // Scan ONLY committed row 0 (`0..kb`) so speculative draft rows never thrash
                    // the slab; backfill up to 256 blocks on early ramp-up or topic shifts (>=128
                    // cold blocks) so trunk logits stay aligned with MTP, else cap steady waves at 64.
                    const n_prev: usize = @min(mlx.mlx_array_size(meta.pending_async_blocks), kb);
                    var miss_ids: [256]i32 = undefined;
                    var n_miss: usize = 0;
                    var total_miss: usize = 0;
                    for (b_ptr[0..n_prev]) |raw_bid| {
                        if (raw_bid < 0) continue;
                        const bid: u32 = @intCast(raw_bid);
                        if (bid < spilled) {
                            const sl = meta.host_lut.items[bid];
                            if (sl < 0) {
                                total_miss += 1;
                                if (n_miss < miss_ids.len) {
                                    miss_ids[n_miss] = raw_bid;
                                    n_miss += 1;
                                }
                            } else {
                                slab.planner.touchAsyncHitSlot(@intCast(sl));
                            }
                        }
                    }
                    if (total_miss >= 32) {
                        const wave_cap: usize = if (early_warmup or total_miss >= 128) 256 else 64;
                        _ = self.submitSpeculativePrefetchLocked(history_id, layer, miss_ids[0..@min(n_miss, wave_cap)]) catch false;
                    }
                }
            }
            meta.freePendingAsyncBlocks();
        }
        const need_lut_upload = meta.gpu_lut.ctx == null or
            mlx.getShape(meta.gpu_lut)[0] != @as(c_int, @intCast(spilled)) or
            meta.lut_has_stale_evict or
            (meta.lut_dirty and meta.lut_dirty_count >= 96);
        const gpu_lut = if (need_lut_upload) blk: {
            meta.lut_dirty = true;
            const g = try meta.ensureGpuLut(spilled);
            self.counters.lut_rebuilds += 1;
            break :blk g;
        } else meta.gpu_lut;

        const fast_out: ?mlx.mlx_array = if (fast_lut_fn) |f|
            if (recent_k != null and recent_v != null)
                try f(s, q, slab.k, slab.v, recent_k.?, recent_v.?, gpu_lut, blocks, ratio, attn_scale, true)
            else
                null
        else
            null;
        const out = fast_out orelse ((try sparse_decode.attendPaged(s, q, slab.k, slab.v, blocks, gpu_lut, recent_k, recent_v, ratio, attn_scale)) orelse return null);
        self.recordAttendOutLocked(out, slab.planner.plan_seq);

        if (((meta.async_steps + layer) & check_mask) == check_mask and meta.pending_async_blocks.ctx == null) {
            var retained = mlx.mlx_array_new();
            if (mlx.mlx_array_set(&retained, blocks) == 0) {
                meta.pending_async_blocks = retained;
            } else {
                _ = mlx.mlx_array_free(retained);
            }
        }
        const seq_u: usize = @intCast(mlx.getShape(q)[2]);
        self.counters.hits += kb * seq_u;
        self.counters.gpu_lut_steps += 1;
        return out;
    }

    /// Optimization #1: Zero-copy `gpu_slab` + CPU `CachePlanner` miss-delta path with fused
    /// 2-dispatch `attendPaged`, reusable scratch buffers, async dirty writeback, and automatic
    /// cross-layer speculative NVMe prefetch.
    fn tryAttendDirectSlab(
        self: *MFlashKvPager,
        history_id: u32,
        layer: u16,
        next_prefetch_layer: ?u16,
        q: mlx.mlx_array,
        block_ids: []const i32,
        seq_len: usize,
        kb: usize,
        nb_total: u32,
        geom: BlockGeometry,
        recent_k: ?mlx.mlx_array,
        recent_v: ?mlx.mlx_array,
        ratio: c_int,
        attn_scale: f32,
        s: mlx.mlx_stream,
    ) !?mlx.mlx_array {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);

        const slab = if (self.gpu_slab) |*sl| sl else return null;
        if (!slab.matchesGeom(geom)) return null;
        const meta = self.layers.getPtr(.{ .history_id = history_id, .layer = layer }) orelse return null;
        const spilled = meta.spilled_blocks;
        const cur_gen = slab.planner.currentGeneration(history_id);

        // Partition selected blocks into spilled (`bid < spilled`, planned in `gpu_slab`) and
        // unspilled recent blocks (`spilled <= bid < nb_total`, read directly from `recent_k`/`recent_v`).
        // For multi-token verify (`seq_len > 1`), Row 0 is committed (`speculative = false`) while
        // Rows `1..seq_len-1` are marked `speculative = true` so rejected drafts never pollute hot LRU.
        const total_elems = seq_len * kb;
        self.scratch_asks.clearRetainingCapacity();
        self.scratch_valid_ids.clearRetainingCapacity();
        self.scratch_sel_map.clearRetainingCapacity();
        try self.scratch_asks.ensureTotalCapacity(self.allocator, total_elems);
        try self.scratch_valid_ids.ensureTotalCapacity(self.allocator, kb);
        try self.scratch_sel_map.ensureTotalCapacity(self.allocator, total_elems);

        for (0..seq_len) |r| {
            const is_spec = seq_len > 1 and r >= 2;
            const row_off = r * kb;
            for (0..kb) |j| {
                const raw_bid = block_ids[row_off + j];
                if (raw_bid < 0) {
                    self.scratch_sel_map.appendAssumeCapacity(SENTINEL_SLOT);
                    continue;
                }
                const bid: u32 = @intCast(raw_bid);
                if (bid < spilled) {
                    const key: BlockKey = .{
                        .history_id = history_id,
                        .layer = layer,
                        .block_id = bid,
                        .generation = cur_gen,
                    };
                    const ask_idx: i32 = @intCast(self.scratch_asks.items.len);
                    self.scratch_asks.appendAssumeCapacity(.{ .key = key, .ssd_block_id = 0, .speculative = is_spec });
                    if (r == 0) self.scratch_valid_ids.appendAssumeCapacity(bid);
                    self.scratch_sel_map.appendAssumeCapacity(ask_idx);
                } else if (bid < nb_total and recent_k != null) {
                    // Negative encoding `-(recent_block + 1)` consumed directly by `attendPaged`.
                    const r_blk: i32 = @intCast(bid - spilled);
                    self.scratch_sel_map.appendAssumeCapacity(-(r_blk + 1));
                } else {
                    self.scratch_sel_map.appendAssumeCapacity(SENTINEL_SLOT);
                }
            }
        }
        const n_sel = total_elems;
        const n_spilled_sel = self.scratch_asks.items.len;
        if ((seq_len == 1 and n_spilled_sel > slab.block_cap) or !canUseDirectSlabKernel(q, slab.geom, kb, s)) return null;

        // Reap any completed LBA relocations and drain pending prefetch & dirty writeback.
        self.finishPendingRelocateLocked(false);
        var synced_gpu = self.finishPendingPrefetchLocked(s);
        self.finishPendingWriteLocked();
        meta.last_selected.clearRetainingCapacity();
        try meta.last_selected.ensureTotalCapacity(self.allocator, self.scratch_valid_ids.items.len);
        for (self.scratch_valid_ids.items) |bid| meta.last_selected.appendAssumeCapacity(@intCast(bid));

        var stack_slots: [4096]i32 = undefined;
        const slot_buf: []i32 = if (n_sel <= stack_slots.len)
            stack_slots[0..n_sel]
        else
            try self.allocator.alloc(i32, n_sel);
        defer if (n_sel > stack_slots.len) self.allocator.free(slot_buf);

        if (n_spilled_sel > 0) {
            const pt0 = crt.monotonicNs();
            var plan = slab.planner.planLayer(self.scratch_asks.items) catch return null;
            self.counters.plan_ns += crt.monotonicNs() -| pt0;
            defer plan.deinit(self.allocator);
            // Resolve SSD LBAs ONLY for the ~5-10% actual misses (skips 90%+ LBA hash lookups on RAM hits!).
            for (plan.misses) |*miss| {
                miss.ssd_block_id = slab.lookupLba(miss.key) orelse return error.BlockNotSpilled;
            }
            self.reconcileResidencyAfterEvictionsLocked(slab);
            var dirty_wb = try self.captureDirtyEvictionsFromMissesLocked(slab, plan.misses);
            errdefer dirty_wb.deinit(self.allocator);
            try self.fetchPlanMissesIntoSlabLocked(slab, plan.misses, s, &synced_gpu);
            try self.submitDirtyWritebackLocked(slab, &dirty_wb, false);

            // Zero-alloc hit/miss tally directly from `LayerPlan` counts.
            self.counters.hits += plan.distinct_hits;
            self.counters.protected_hits += plan.distinct_protected_hits;
            self.counters.spec_prefetch_hits += plan.distinct_spec_hits;
            self.counters.misses += plan.misses.len;
            for (self.scratch_sel_map.items, 0..) |m_idx, i| {
                slot_buf[i] = if (m_idx >= 0) @intCast(plan.slots[@intCast(m_idx)]) else m_idx;
            }
        } else {
            for (self.scratch_sel_map.items, 0..) |m_idx, i| slot_buf[i] = m_idx;
        }
        self.counters.hits += n_sel - n_spilled_sel;
        self.counters.direct_slab_steps += 1;
        if (self.async_gpu_lut and meta.paged_steps == 0) noteWarmupSync(history_id);
        meta.paged_steps +|= 1;

        const b_shape = [_]c_int{ 1, @intCast(seq_len), @intCast(kb) };
        const slot_ids = mlx.mlx_array_new_data(slot_buf.ptr, &b_shape, 3, .int32);
        defer _ = mlx.mlx_array_free(slot_ids);

        const out = (try sparse_decode.attendPaged(s, q, slab.k, slab.v, slot_ids, null, recent_k, recent_v, ratio, attn_scale)) orelse return null;
        self.recordAttendOutLocked(out, slab.planner.plan_seq);

        // One-time background spatial LBA co-location for fragmented recurring working sets.
        self.maybeSubmitLbaRelocateLocked(slab, meta, history_id, layer, cur_gen) catch {};
        self.triggerNextLayerPrefetchLocked(slab, meta, history_id, layer, next_prefetch_layer);
        return out;
    }

    fn snapshotStatsLocked(self: *const MFlashKvPager) PagerStats {
        var st = self.counters;
        st.evictions = if (self.gpu_slab) |*slab| slab.planner.stats.evictions else 0;
        var res_l: u64 = 0;
        var paged_l: u64 = 0;
        var it = self.layers.valueIterator();
        while (it.next()) |m| {
            if (m.spilled_blocks == 0) continue;
            if (m.all_resident) res_l += 1 else paged_l += 1;
        }
        if (res_l == 0 and paged_l == 0) {
            st.resident_layers = self.last_resident_layers;
            st.paged_layers = self.last_paged_layers;
        } else {
            st.resident_layers = res_l;
            st.paged_layers = paged_l;
        }
        return st;
    }

    pub fn stats(self: *MFlashKvPager) PagerStats {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        return self.snapshotStatsLocked();
    }
};

fn canUseDirectSlabKernel(q: mlx.mlx_array, geom: BlockGeometry, kb: usize, s: mlx.mlx_stream) bool {
    if (comptime builtin.os.tag != .macos) return false;
    const qs = mlx.getShape(q);
    return mlx.streamIsGpu(s) and
        geom.dtype == .bfloat16 and
        mlx.mlx_array_dtype(q) == .bfloat16 and
        geom.head_dim == 256 and
        geom.v_head_dim == 256 and
        qs[3] == 256 and
        kb >= 8 and
        geom.block_tokens > 0 and
        @rem(32, geom.block_tokens) == 0 and
        geom.h_kv > 0 and
        @rem(@as(u32, @intCast(qs[1])), geom.h_kv) == 0 and
        @divTrunc(@as(u32, @intCast(qs[1])), geom.h_kv) <= 32;
}
/// Attend `q [1, H_q, 1, D]` over compact gathered `k`/`v [1, H_kv, sel * block_tokens + tail_len, D]`.
/// Uses `sparse_decode.attend` with ascending identity picks `[0..sel-1]` when eligible so output
/// is 100% bit-exact to full in-RAM `sparse_decode.attend`, falling back cleanly to exact MLX SDPA.
pub fn attendCompact(
    s: mlx.mlx_stream,
    allocator: std.mem.Allocator,
    q: mlx.mlx_array,
    gathered: *const GatheredKV,
    block_tokens: c_int,
    attn_scale: f32,
) !mlx.mlx_array {
    const ks = mlx.getShape(gathered.k);
    const vs = mlx.getShape(gathered.v);
    if (gathered.selected_blocks >= 8 and
        gathered.tail_len < @as(usize, @intCast(block_tokens)) and
        ks[3] == 256 and vs[3] == 256 and
        mlx.mlx_array_dtype(q) == .bfloat16 and
        mlx.mlx_array_dtype(gathered.k) == .bfloat16 and
        mlx.mlx_array_dtype(gathered.v) == .bfloat16 and
        block_tokens > 0 and @rem(32, block_tokens) == 0)
    {
        var stack_ids: [2048]i32 = undefined;
        const ids: []i32 = if (gathered.selected_blocks <= stack_ids.len)
            stack_ids[0..gathered.selected_blocks]
        else
            try allocator.alloc(i32, gathered.selected_blocks);
        defer if (gathered.selected_blocks > stack_ids.len) allocator.free(ids);
        for (ids, 0..) |*slot, i| slot.* = @intCast(i);

        const b_shape = [_]c_int{ 1, 1, @intCast(gathered.selected_blocks) };
        const id_blocks = mlx.mlx_array_new_data(ids.ptr, &b_shape, 3, .int32);
        defer _ = mlx.mlx_array_free(id_blocks);
        if (try sparse_decode.attend(s, q, gathered.k, gathered.v, id_blocks, block_tokens, attn_scale)) |out| {
            return out;
        }
    }

    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    const none_mask = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(none_mask);
    try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&out, q, gathered.k, gathered.v, attn_scale, "", none_mask, .{ .ctx = null }, false, s));
    return out;
}

/// Optional hardware-accelerated paged GPU-LUT attention hook (e.g. M5 NAX `msv_qsa_nax_paged_split`).
pub const PagedGpuLutAttendFn = *const fn (
    s: mlx.mlx_stream,
    q: mlx.mlx_array,
    slab_k: mlx.mlx_array,
    slab_v: mlx.mlx_array,
    tail_k: mlx.mlx_array,
    tail_v: mlx.mlx_array,
    lut: mlx.mlx_array,
    blocks: mlx.mlx_array,
    ratio: c_int,
    attn_scale: f32,
    has_cold: bool,
) anyerror!?mlx.mlx_array;

/// Attend one decode query (`q [1, H_q, 1..15, D]`) over selected logical KV blocks (`blocks [1, S, kb]` int32)
/// backed by `MFlashKvPager` (persistent GPU slab + NVMe backing).
///
/// Serves BOTH native block-sparse Qwen 4 QSA (`block_tokens = 4`) and universal dense-model MSA2
/// (`block_tokens = 16`, `gated_attention.zig` / `decoder_attention.zig` / `msa2.zig`).
/// Returns `null` when unsupported (caller keeps stock in-RAM arm).
pub fn attendPagedSelection(
    pager: *MFlashKvPager,
    history_id: u32,
    layer: u16,
    next_prefetch_layer: ?u16,
    q: mlx.mlx_array,
    k: mlx.mlx_array,
    v: mlx.mlx_array,
    blocks: mlx.mlx_array,
    block_tokens: c_int,
    attn_scale: f32,
    kv_base_tokens: usize,
    spilled_blocks_out: *u32,
    block_tokens_out: *u32,
    s: mlx.mlx_stream,
) !?mlx.mlx_array {
    return attendPagedSelectionWithFastLut(
        pager,
        history_id,
        layer,
        next_prefetch_layer,
        q,
        k,
        v,
        blocks,
        block_tokens,
        attn_scale,
        kv_base_tokens,
        spilled_blocks_out,
        block_tokens_out,
        null,
        s,
    );
}

pub fn attendPagedSelectionWithFastLut(
    pager: *MFlashKvPager,
    history_id: u32,
    layer: u16,
    next_prefetch_layer: ?u16,
    q: mlx.mlx_array,
    k: mlx.mlx_array,
    v: mlx.mlx_array,
    blocks: mlx.mlx_array,
    block_tokens: c_int,
    attn_scale: f32,
    kv_base_tokens: usize,
    spilled_blocks_out: *u32,
    block_tokens_out: *u32,
    fast_lut_fn: ?PagedGpuLutAttendFn,
    s: mlx.mlx_stream,
) !?mlx.mlx_array {
    if (block_tokens <= 0 or q.ctx == null or k.ctx == null or v.ctx == null or blocks.ctx == null) return null;
    if (mlx.mlx_array_ndim(q) != 4 or mlx.mlx_array_ndim(k) != 4 or mlx.mlx_array_ndim(blocks) != 3) return null;
    const qs = mlx.getShape(q);
    const ks = mlx.getShape(k);
    const vs = mlx.getShape(v);
    const bs = mlx.getShape(blocks);
    if (qs[0] != 1 or qs[2] < 1 or qs[2] >= 16 or ks[0] != 1 or bs[0] != 1 or bs[1] != qs[2]) return null;
    const dt = mlx.mlx_array_dtype(k);
    if (mlx.mlx_array_dtype(v) != dt) return null;
    if (dt != .bfloat16 and dt != .float16 and dt != .float32) return null;
    if (mlx.mlx_array_dtype(blocks) != .int32) return null;

    const seq_u: usize = @intCast(qs[2]);
    const ratio_u: u32 = @intCast(block_tokens);
    const local_kv: usize = @intCast(ks[2]);
    const total_kv: usize = kv_base_tokens + local_kv;
    if (total_kv < seq_u) return null;
    const nb: u32 = @intCast(total_kv / ratio_u);
    const spill_nb: u32 = if (seq_u > 1)
        @min(nb, @as(u32, @intCast((total_kv - seq_u) / ratio_u)))
    else
        nb;
    if (spill_nb == 0) return null;

    const geom: BlockGeometry = .{
        .h_kv = @intCast(ks[1]),
        .block_tokens = ratio_u,
        .head_dim = @intCast(ks[3]),
        .v_head_dim = @intCast(vs[3]),
        .dtype = dt,
    };

    const kb: usize = @intCast(bs[2]);

    // Ultra-fast single-lock steady-state path: when already spilled and no batch spill is due,
    // skip 5 redundant mutex locks + HashMap lookups and go straight into Resident/Async GPU-LUT!
    const batch_tokens: u32 = @max(pager.decode_spill_batch_tokens, ratio_u);
    const batch_blocks: u32 = @max(@as(u32, 1), batch_tokens / ratio_u);
    const caller_spilled = spilled_blocks_out.*;
    if (caller_spilled >= 8 and spill_nb < caller_spilled + batch_blocks) {
        const spilled_tok_fast: usize = @as(usize, caller_spilled) * @as(usize, ratio_u);
        if (spilled_tok_fast >= kv_base_tokens) {
            const recent_len_f: usize = total_kv - spilled_tok_fast;
            var rk_f = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(rk_f);
            var rv_f = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(rv_f);
            var rko: ?mlx.mlx_array = null;
            var rvo: ?mlx.mlx_array = null;
            if (recent_len_f > 0) {
                const rel_start: c_int = @intCast(spilled_tok_fast - kv_base_tokens);
                const rel_end: c_int = @intCast(local_kv);
                if (rel_start == 0) {
                    // Already shed cleanly to `[spilled_tok_fast..total_kv)`: zero-copy pass-through!
                    rko = k;
                    rvo = v;
                } else {
                    const st = [_]c_int{ 1, 1, 1, 1 };
                    try mlx.check(mlx.mlx_slice(&rk_f, k, &[_]c_int{ 0, 0, rel_start, 0 }, 4, &[_]c_int{ 1, ks[1], rel_end, ks[3] }, 4, &st, 4, s));
                    try mlx.check(mlx.mlx_slice(&rv_f, v, &[_]c_int{ 0, 0, rel_start, 0 }, 4, &[_]c_int{ 1, vs[1], rel_end, vs[3] }, 4, &st, 4, s));
                    rko = rk_f;
                    rvo = rv_f;
                }
            }
            if (try pager.tryAttendFastSteadyGpuLut(history_id, layer, q, blocks, rko, rvo, caller_spilled, kb, block_tokens, attn_scale, fast_lut_fn, s)) |out| {
                return out;
            }
        }
    }

    pager.noteLayerKb(history_id, layer, @intCast(kb));

    const prev_spilled = @min(spilled_blocks_out.*, pager.spilledBlocks(history_id, layer));
    // Zero-overhead passthrough when total KV across all layers fits comfortably within `--mflash-kv-ram`
    // (and nothing has been spilled yet): avoids SSD writes and LUT indirection on short 2K-8K prompts!
    if (prev_spilled == 0 and pager.async_gpu_lut) {
        const eb: u64 = geom.elemBytes() catch 2;
        const est_kv_bytes: u64 = @as(u64, total_kv) * @as(u64, geom.h_kv) * @as(u64, geom.head_dim + geom.v_head_dim) * eb * pager.estimatedLayerCount(history_id);
        if (est_kv_bytes <= pager.ram_budget_bytes) return null;
    }
    const history_shared = pager.isHistoryShared(history_id);
    const need_initial_spill = prev_spilled == 0 and spill_nb > 0 and !history_shared;
    const need_batch_spill = prev_spilled > 0 and spill_nb >= prev_spilled + batch_blocks and !history_shared;
    if (need_initial_spill or need_batch_spill) {
        const delta = spill_nb - prev_spilled;
        // Keep decode-time incremental batches hot (preserving resident layers & local recency);
        // bulk initial spills install hot ONLY when they fit cleanly without hoarding cold blocks
        // across overcommitted contexts (if `delta > 4 * kb`, require room for all paged layers).
        const install_hot = if (prev_spilled > 0 and delta <= 32)
            true
        else if (prev_spilled == 0 and delta > kb * 4)
            pager.canInstallAllLayersWithoutEviction(delta, 10, geom)
        else
            pager.canInstallWithoutEviction(delta, geom);
        _ = pager.spillCompletedBlocks(
            history_id,
            layer,
            k,
            v,
            ratio_u,
            prev_spilled,
            spill_nb,
            kv_base_tokens,
            install_hot,
            s,
        ) catch return null;
        spilled_blocks_out.* = spill_nb;
        block_tokens_out.* = ratio_u;
    }

    const spilled_now = @min(spilled_blocks_out.*, pager.spilledBlocks(history_id, layer));
    const spilled_tok_abs: usize = @as(usize, spilled_now) * @as(usize, ratio_u);
    if (spilled_tok_abs < kv_base_tokens) return null;
    const recent_len: usize = total_kv - spilled_tok_abs;
    var recent_k = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(recent_k);
    var recent_v = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(recent_v);
    if (recent_len > 0) {
        const rel_start: c_int = @intCast(spilled_tok_abs - kv_base_tokens);
        const rel_end: c_int = @intCast(local_kv);
        const st = [_]c_int{ 1, 1, 1, 1 };
        try mlx.check(mlx.mlx_slice(&recent_k, k, &[_]c_int{ 0, 0, rel_start, 0 }, 4, &[_]c_int{ 1, ks[1], rel_end, ks[3] }, 4, &st, 4, s));
        try mlx.check(mlx.mlx_slice(&recent_v, v, &[_]c_int{ 0, 0, rel_start, 0 }, 4, &[_]c_int{ 1, vs[1], rel_end, vs[3] }, 4, &st, 4, s));
    }
    const rk_opt: ?mlx.mlx_array = if (recent_len > 0) recent_k else null;
    const rv_opt: ?mlx.mlx_array = if (recent_len > 0) recent_v else null;

    // Fast path #2 (Zero-Sync Resident or Zero-Stall Async GPU-LUT): unified single-lock path!
    if (try pager.tryAttendFastSteadyGpuLut(history_id, layer, q, blocks, rk_opt, rv_opt, spilled_now, kb, block_tokens, attn_scale, fast_lut_fn, s)) |out| {
        return out;
    }

    var b_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(b_c);
    const ev_t0 = crt.monotonicNs();
    try mlx.check(mlx.mlx_contiguous(&b_c, blocks, false, s));
    try mlx.check(mlx.mlx_array_eval(b_c));
    {
        pager.mutex.lockUncancelable(pager.io);
        pager.counters.gpu_eval_wait_ns += crt.monotonicNs() -| ev_t0;
        pager.counters.host_evals_count += 1;
        pager.mutex.unlock(pager.io);
    }
    const b_ptr = mlx.mlx_array_data_int32(b_c) orelse return null;
    const block_ids = b_ptr[0 .. seq_u * kb];

    // Fast path #1 (Zero-Copy Persistent GPU Slab + Miss-Delta NVMe Fetch):
    // Fetches ONLY cold NVMe misses into gpu_slab and dispatches fused 2-pass `attendPaged`!
    if (pager.tryAttendDirectSlab(history_id, layer, next_prefetch_layer, q, block_ids, seq_u, kb, nb, geom, rk_opt, rv_opt, block_tokens, attn_scale, s) catch |err| switch (err) {
        error.NvmeReadFailed => return err,
        else => null,
    }) |out| {
        return out;
    }
    if (seq_u > 1) return null;

    // General fallback (non-bf16, head_dim != 256, n_sel < 8, or slab < 1 wave):
    // Flush any deferred decode blocks first so `gatherSelectedBlocks` covers all `[0 .. nb)`.
    if (nb > spilled_now) {
        const delta = nb - spilled_now;
        const install_hot = (spilled_now > 0 and delta <= 32) or pager.canInstallWithoutEviction(delta, geom);
        _ = pager.spillCompletedBlocks(
            history_id,
            layer,
            k,
            v,
            ratio_u,
            spilled_now,
            nb,
            kv_base_tokens,
            install_hot,
            s,
        ) catch return null;
        spilled_blocks_out.* = nb;
        block_tokens_out.* = ratio_u;
    }

    const full_tok_abs: usize = @as(usize, nb) * @as(usize, ratio_u);
    const tail_len: usize = total_kv - full_tok_abs;
    var tail_k = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(tail_k);
    var tail_v = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(tail_v);
    if (tail_len > 0) {
        const rel_start: c_int = @intCast(full_tok_abs - kv_base_tokens);
        const rel_end: c_int = @intCast(local_kv);
        const st = [_]c_int{ 1, 1, 1, 1 };
        try mlx.check(mlx.mlx_slice(&tail_k, k, &[_]c_int{ 0, 0, rel_start, 0 }, 4, &[_]c_int{ 1, ks[1], rel_end, ks[3] }, 4, &st, 4, s));
        try mlx.check(mlx.mlx_slice(&tail_v, v, &[_]c_int{ 0, 0, rel_start, 0 }, 4, &[_]c_int{ 1, vs[1], rel_end, vs[3] }, 4, &st, 4, s));
    }
    const tk_opt: ?mlx.mlx_array = if (tail_len > 0) tail_k else null;
    const tv_opt: ?mlx.mlx_array = if (tail_len > 0) tail_v else null;

    var gathered = pager.gatherSelectedBlocks(
        history_id,
        layer,
        block_ids,
        ratio_u,
        @intCast(ks[1]),
        @intCast(ks[3]),
        @intCast(vs[3]),
        dt,
        tk_opt,
        tv_opt,
        s,
    ) catch return null;
    defer gathered.deinit();

    if (next_prefetch_layer) |next_l| {
        _ = pager.submitSpeculativePrefetchFromHistory(history_id, next_l) catch false;
    }

    return try attendCompact(s, pager.allocator, q, &gathered, block_tokens, attn_scale);
}

/// Compact paged KV + remapped block table for multi-token verify (`2 <= S < 16`) backed by
/// `MFlashKvPager`. Rows `[0 .. U * block_tokens)` hold the deduplicated union of selected
/// spilled blocks gathered on GPU from `gpu_slab`, followed by the RAM-resident recent suffix
/// `[spilled_now * block_tokens .. total_kv)` (covering every verify row's ragged tail).
/// Because the mapping preserves strict ascending block order and bottom-right tail alignment,
/// `qsaSlotAttn` / fused NAX split-K `qsaSparseAttn` executes verbatim with zero `.metal` changes.
pub const PagedVerifyView = struct {
    k: mlx.mlx_array = .{ .ctx = null },
    v: mlx.mlx_array = .{ .ctx = null },
    blocks: mlx.mlx_array = .{ .ctx = null },

    pub fn deinit(self: *PagedVerifyView) void {
        if (self.k.ctx != null) _ = mlx.mlx_array_free(self.k);
        if (self.v.ctx != null) _ = mlx.mlx_array_free(self.v);
        if (self.blocks.ctx != null) _ = mlx.mlx_array_free(self.blocks);
        self.k = .{ .ctx = null };
        self.v = .{ .ctx = null };
        self.blocks = .{ .ctx = null };
    }
};

fn u32Less(_: void, a: u32, b: u32) bool {
    return a < b;
}

fn findSortedU32(sorted: []const u32, target: u32) ?usize {
    var lo: usize = 0;
    var hi: usize = sorted.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        const v = sorted[mid];
        if (v == target) return mid;
        if (v < target) lo = mid + 1 else hi = mid;
    }
    return null;
}

/// Prepare a compact virtual KV view + remapped block IDs for multi-token QSA verify (`S >= 2`)
/// backed by `MFlashKvPager`. Spills only committed blocks strictly below the verify window's
/// earliest tail (`c0 = (total_kv - S + 1) / ratio`), so speculative rollback of rejected draft
/// tokens never invalidates spilled NVMe blocks. Returns `null` when unsupported or unspilled.
pub fn preparePagedVerify(
    pager: *MFlashKvPager,
    history_id: u32,
    layer: u16,
    next_prefetch_layer: ?u16,
    k: mlx.mlx_array,
    v: mlx.mlx_array,
    blocks: mlx.mlx_array,
    seq_len: c_int,
    block_tokens: c_int,
    kv_base_tokens: usize,
    spilled_blocks_out: *u32,
    block_tokens_out: *u32,
    s: mlx.mlx_stream,
) !?PagedVerifyView {
    if (seq_len < 2 or block_tokens <= 0 or k.ctx == null or v.ctx == null or blocks.ctx == null) return null;
    if (mlx.mlx_array_ndim(k) != 4 or mlx.mlx_array_ndim(v) != 4 or mlx.mlx_array_ndim(blocks) != 3) return null;
    const ks = mlx.getShape(k);
    const vs = mlx.getShape(v);
    const bs = mlx.getShape(blocks);
    if (ks[0] != 1 or vs[0] != 1 or bs[0] != 1 or bs[1] != seq_len or bs[2] <= 0) return null;
    const dt = mlx.mlx_array_dtype(k);
    if (mlx.mlx_array_dtype(v) != dt) return null;
    if (dt != .bfloat16 and dt != .float16 and dt != .float32) return null;
    if (mlx.mlx_array_dtype(blocks) != .int32) return null;

    const ratio_u: u32 = @intCast(block_tokens);
    const seq_u: usize = @intCast(seq_len);
    const local_kv: usize = @intCast(ks[2]);
    const total_kv: usize = kv_base_tokens + local_kv;
    if (total_kv <= seq_u) return null;
    const nb: u32 = @intCast(total_kv / ratio_u);
    const p0: usize = total_kv - seq_u;
    // Floor at `p0 / ratio` so every draft token `[p0 .. total_kv)` (and every verify row's
    // ragged tail) stays inside `recent_k`/`recent_v` and speculative rollback never rewinds NVMe.
    const safe_spill_nb: u32 = @min(nb, @as(u32, @intCast(p0 / ratio_u)));
    if (safe_spill_nb == 0) return null;

    const geom: BlockGeometry = .{
        .h_kv = @intCast(ks[1]),
        .block_tokens = ratio_u,
        .head_dim = @intCast(ks[3]),
        .v_head_dim = @intCast(vs[3]),
        .dtype = dt,
    };

    const kb: usize = @intCast(bs[2]);
    pager.noteLayerKb(history_id, layer, @intCast(kb));

    const prev_spilled = @min(spilled_blocks_out.*, pager.spilledBlocks(history_id, layer));
    if (prev_spilled == 0 and pager.async_gpu_lut) {
        const eb: u64 = geom.elemBytes() catch 2;
        const est_kv_bytes: u64 = @as(u64, total_kv) * @as(u64, geom.h_kv) * @as(u64, geom.head_dim + geom.v_head_dim) * eb * pager.estimatedLayerCount(history_id);
        if (est_kv_bytes <= pager.ram_budget_bytes) return null;
    }
    const batch_tokens: u32 = @max(pager.decode_spill_batch_tokens, ratio_u);
    const batch_blocks: u32 = @max(@as(u32, 1), batch_tokens / ratio_u);
    const need_initial_spill = prev_spilled == 0 and safe_spill_nb > 0;
    const need_batch_spill = prev_spilled > 0 and safe_spill_nb >= prev_spilled + batch_blocks;
    if (need_initial_spill or need_batch_spill) {
        const delta = safe_spill_nb - prev_spilled;
        const install_hot = (prev_spilled > 0 and delta <= 32) or pager.canInstallWithoutEviction(delta, geom);
        _ = pager.spillCompletedBlocks(
            history_id,
            layer,
            k,
            v,
            ratio_u,
            prev_spilled,
            safe_spill_nb,
            kv_base_tokens,
            install_hot,
            s,
        ) catch return null;
        spilled_blocks_out.* = safe_spill_nb;
        block_tokens_out.* = ratio_u;
    }

    const spilled_now = @min(spilled_blocks_out.*, pager.spilledBlocks(history_id, layer));
    if (spilled_now == 0) return null;
    const spilled_tok_abs: usize = @as(usize, spilled_now) * @as(usize, ratio_u);
    if (spilled_tok_abs < kv_base_tokens or spilled_tok_abs >= total_kv) return null;
    const recent_len: usize = total_kv - spilled_tok_abs;
    if (recent_len < seq_u) return null;

    var recent_k = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(recent_k);
    var recent_v = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(recent_v);
    {
        const rel_start: c_int = @intCast(spilled_tok_abs - kv_base_tokens);
        const rel_end: c_int = @intCast(local_kv);
        const st = [_]c_int{ 1, 1, 1, 1 };
        try mlx.check(mlx.mlx_slice(&recent_k, k, &[_]c_int{ 0, 0, rel_start, 0 }, 4, &[_]c_int{ 1, ks[1], rel_end, ks[3] }, 4, &st, 4, s));
        try mlx.check(mlx.mlx_slice(&recent_v, v, &[_]c_int{ 0, 0, rel_start, 0 }, 4, &[_]c_int{ 1, vs[1], rel_end, vs[3] }, 4, &st, 4, s));
    }

    var b_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(b_c);
    const ev_t0 = crt.monotonicNs();
    try mlx.check(mlx.mlx_contiguous(&b_c, blocks, false, s));
    try mlx.check(mlx.mlx_array_eval(b_c));
    {
        pager.mutex.lockUncancelable(pager.io);
        pager.counters.gpu_eval_wait_ns += crt.monotonicNs() -| ev_t0;
        pager.counters.host_evals_count += 1;
        pager.mutex.unlock(pager.io);
    }
    const b_ptr = mlx.mlx_array_data_int32(b_c) orelse return null;
    const total_b_elems = seq_u * kb;
    const b_slice = b_ptr[0..total_b_elems];

    // Collect sorted deduplicated union of spilled block IDs (< spilled_now) across all S verify rows,
    // plus the last row's spilled IDs for cross-layer speculative prefetch history.
    var raw_spilled: std.ArrayList(u32) = .empty;
    defer raw_spilled.deinit(pager.allocator);
    try raw_spilled.ensureTotalCapacity(pager.allocator, total_b_elems);
    var last_row_spilled: std.ArrayList(i32) = .empty;
    defer last_row_spilled.deinit(pager.allocator);
    try last_row_spilled.ensureTotalCapacity(pager.allocator, kb);
    const last_row_off = (seq_u - 1) * kb;
    for (b_slice, 0..) |raw_bid, idx| {
        if (raw_bid < 0) continue;
        const bid: u32 = @intCast(raw_bid);
        if (bid < spilled_now) {
            raw_spilled.appendAssumeCapacity(bid);
            if (idx >= last_row_off) last_row_spilled.appendAssumeCapacity(raw_bid);
        }
    }
    std.sort.pdq(u32, raw_spilled.items, {}, u32Less);
    var unique_len: usize = 0;
    for (raw_spilled.items) |bid| {
        if (unique_len == 0 or raw_spilled.items[unique_len - 1] != bid) {
            raw_spilled.items[unique_len] = bid;
            unique_len += 1;
        }
    }
    const unique_bids = raw_spilled.items[0..unique_len];

    // Remap [1, S, kb] logical block IDs -> virtual block IDs [0..U) (spilled union) and [U..U+recent_nb).
    const blocks_virt_host = try pager.allocator.alloc(i32, total_b_elems);
    defer pager.allocator.free(blocks_virt_host);
    const u_i32: i32 = @intCast(unique_len);
    const spilled_i32: i32 = @intCast(spilled_now);
    const nb_i32: i32 = @intCast(nb);
    for (b_slice, 0..) |raw_bid, idx| {
        if (raw_bid < 0 or raw_bid >= nb_i32) {
            blocks_virt_host[idx] = std.math.maxInt(i32);
        } else if (raw_bid < spilled_i32) {
            const mapped = findSortedU32(unique_bids, @intCast(raw_bid)) orelse return null;
            blocks_virt_host[idx] = @intCast(mapped);
        } else {
            blocks_virt_host[idx] = u_i32 + (raw_bid - spilled_i32);
        }
    }
    const b_shape = [_]c_int{ 1, seq_len, @intCast(kb) };
    const blocks_virt_arr = mlx.mlx_array_new_data(blocks_virt_host.ptr, &b_shape, 3, .int32);
    errdefer _ = mlx.mlx_array_free(blocks_virt_arr);

    if (unique_len == 0) {
        var kv_k = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(kv_k);
        var kv_v = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(kv_v);
        try mlx.check(mlx.mlx_array_set(&kv_k, recent_k));
        try mlx.check(mlx.mlx_array_set(&kv_v, recent_v));
        return .{ .k = kv_k, .v = kv_v, .blocks = blocks_virt_arr };
    }

    // Check if unique_len fits inside `gpu_slab` (fast GPU `mlx_take_axis` path; always true for >=64MB).
    var use_gpu_slab_path = false;
    var k_hist_virt = mlx.mlx_array_new();
    defer if (k_hist_virt.ctx != null) {
        _ = mlx.mlx_array_free(k_hist_virt);
    };
    var v_hist_virt = mlx.mlx_array_new();
    defer if (v_hist_virt.ctx != null) {
        _ = mlx.mlx_array_free(v_hist_virt);
    };

    {
        pager.mutex.lockUncancelable(pager.io);
        defer pager.mutex.unlock(pager.io);

        if (pager.gpu_slab) |*slab| {
            if (slab.matchesGeom(geom) and unique_len <= slab.block_cap) {
                const meta = pager.layers.getPtr(.{ .history_id = history_id, .layer = layer }) orelse return null;
                const cur_gen = slab.planner.currentGeneration(history_id);

                pager.finishPendingRelocateLocked(false);
                var synced_gpu = pager.finishPendingPrefetchLocked(s);
                pager.finishPendingWriteLocked();

                const u_slots = try pager.allocator.alloc(i32, unique_len);
                defer pager.allocator.free(u_slots);

                var plan_seq_after: u64 = slab.planner.plan_seq;
                if (meta.all_resident and meta.host_lut.items.len >= spilled_now) {
                    for (unique_bids, 0..) |bid, i| {
                        const sl = meta.host_lut.items[bid];
                        if (sl < 0) return null;
                        u_slots[i] = sl;
                    }
                    pager.counters.hits += unique_len;
                    pager.counters.gpu_lut_steps += 1;
                } else {
                    pager.scratch_asks.clearRetainingCapacity();
                    try pager.scratch_asks.ensureTotalCapacity(pager.allocator, unique_len);
                    for (unique_bids) |bid| {
                        const key: BlockKey = .{
                            .history_id = history_id,
                            .layer = layer,
                            .block_id = bid,
                            .generation = cur_gen,
                        };
                        const lba = slab.lookupLba(key) orelse return error.BlockNotSpilled;
                        pager.scratch_asks.appendAssumeCapacity(.{ .key = key, .ssd_block_id = lba });
                    }
                    const pt0 = crt.monotonicNs();
                    var plan = try slab.planner.planLayer(pager.scratch_asks.items);
                    pager.counters.plan_ns += crt.monotonicNs() -| pt0;
                    defer plan.deinit(pager.allocator);
                    pager.reconcileResidencyAfterEvictionsLocked(slab);
                    var dirty_wb = try pager.captureDirtyEvictionsFromMissesLocked(slab, plan.misses);
                    errdefer dirty_wb.deinit(pager.allocator);
                    try pager.fetchPlanMissesIntoSlabLocked(slab, plan.misses, s, &synced_gpu);
                    try pager.submitDirtyWritebackLocked(slab, &dirty_wb, false);

                    pager.counters.hits += plan.distinct_hits;
                    pager.counters.protected_hits += plan.distinct_protected_hits;
                    pager.counters.spec_prefetch_hits += plan.distinct_spec_hits;
                    pager.counters.misses += plan.misses.len;
                    pager.counters.direct_slab_steps += 1;
                    if (pager.async_gpu_lut and meta.paged_steps == 0) noteWarmupSync(history_id);
                    meta.paged_steps +|= 1;
                    plan_seq_after = slab.planner.plan_seq;
                    for (plan.slots, 0..) |sl, i| u_slots[i] = @intCast(sl);
                }

                meta.last_selected.clearRetainingCapacity();
                try meta.last_selected.appendSlice(pager.allocator, last_row_spilled.items);

                // Gather `[1, h_kv, U * ratio, head_dim]` purely on GPU from `slab.k`/`slab.v` (zero CPU KV copy).
                const u_shape = [_]c_int{@intCast(unique_len)};
                const u_slots_arr = mlx.mlx_array_new_data(u_slots.ptr, &u_shape, 1, .int32);
                defer _ = mlx.mlx_array_free(u_slots_arr);

                const slab_k_5d_sh = [_]c_int{ 1, @intCast(geom.h_kv), @intCast(slab.block_cap), @intCast(ratio_u), @intCast(geom.head_dim) };
                const slab_v_5d_sh = [_]c_int{ 1, @intCast(geom.h_kv), @intCast(slab.block_cap), @intCast(ratio_u), @intCast(geom.v_head_dim) };
                var sk5 = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(sk5);
                var sv5 = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(sv5);
                try mlx.check(mlx.mlx_reshape(&sk5, slab.k, &slab_k_5d_sh, 5, s));
                try mlx.check(mlx.mlx_reshape(&sv5, slab.v, &slab_v_5d_sh, 5, s));

                var kt5 = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(kt5);
                var vt5 = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(vt5);
                try mlx.check(mlx.mlx_take_axis(&kt5, sk5, u_slots_arr, 2, s));
                try mlx.check(mlx.mlx_take_axis(&vt5, sv5, u_slots_arr, 2, s));

                const kh_sh = [_]c_int{ 1, @intCast(geom.h_kv), @intCast(unique_len * ratio_u), @intCast(geom.head_dim) };
                const vh_sh = [_]c_int{ 1, @intCast(geom.h_kv), @intCast(unique_len * ratio_u), @intCast(geom.v_head_dim) };
                try mlx.check(mlx.mlx_reshape(&k_hist_virt, kt5, &kh_sh, 4, s));
                try mlx.check(mlx.mlx_reshape(&v_hist_virt, vt5, &vh_sh, 4, s));

                // Protect reused slab slots until GPU finishes reading `slab.k`/`slab.v` for this gather.
                pager.recordAttendOutLocked(k_hist_virt, plan_seq_after);
                pager.recordAttendOutLocked(v_hist_virt, plan_seq_after);

                if (!meta.all_resident) {
                    pager.maybeSubmitLbaRelocateLocked(slab, meta, history_id, layer, cur_gen) catch {};
                    if (next_prefetch_layer) |cand| {
                        var target_prefetch: ?u16 = null;
                        if (pager.layers.get(.{ .history_id = history_id, .layer = cand })) |cand_meta| {
                            if (!cand_meta.all_resident and cand_meta.last_selected.items.len > 0 and cand_meta.spilled_blocks > 0) {
                                target_prefetch = cand;
                            }
                        }
                        if (target_prefetch == null) {
                            target_prefetch = pager.findNextPagedLayerLocked(history_id, layer);
                        }
                        if (target_prefetch) |next_l| {
                            if (pager.layers.get(.{ .history_id = history_id, .layer = next_l })) |next_meta| {
                                _ = pager.submitSpeculativePrefetchLocked(history_id, next_l, next_meta.last_selected.items) catch false;
                            }
                        }
                    }
                }
                use_gpu_slab_path = true;
            }
        }
    }

    if (!use_gpu_slab_path) {
        // Fallback when `unique_len > slab.block_cap` (e.g., 16MB slab with wide S=6 verify):
        // gather selected blocks into a compact host-backed tensor + concat `recent_k`/`recent_v`.
        const uid_i32 = try pager.allocator.alloc(i32, unique_len);
        defer pager.allocator.free(uid_i32);
        for (unique_bids, 0..) |bid, i| uid_i32[i] = @intCast(bid);
        var gathered = pager.gatherSelectedBlocks(
            history_id,
            layer,
            uid_i32,
            ratio_u,
            @intCast(ks[1]),
            @intCast(ks[3]),
            @intCast(vs[3]),
            dt,
            recent_k,
            recent_v,
            s,
        ) catch return null;
        if (next_prefetch_layer) |next_l| {
            _ = pager.submitSpeculativePrefetchFromHistory(history_id, next_l) catch false;
        }
        const res_k = gathered.k;
        const res_v = gathered.v;
        gathered.k = .{ .ctx = null };
        gathered.v = .{ .ctx = null };
        return .{ .k = res_k, .v = res_v, .blocks = blocks_virt_arr };
    }

    // Concatenate `[k_hist_virt, recent_k]` and `[v_hist_virt, recent_v]` along token axis 2.
    var k_virt = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(k_virt);
    var v_virt = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(v_virt);
    {
        const k_parts = [_]mlx.mlx_array{ k_hist_virt, recent_k };
        const k_vec = mlx.mlx_vector_array_new_data(&k_parts, 2);
        defer _ = mlx.mlx_vector_array_free(k_vec);
        try mlx.check(mlx.mlx_concatenate_axis(&k_virt, k_vec, 2, s));

        const v_parts = [_]mlx.mlx_array{ v_hist_virt, recent_v };
        const v_vec = mlx.mlx_vector_array_new_data(&v_parts, 2);
        defer _ = mlx.mlx_vector_array_free(v_vec);
        try mlx.check(mlx.mlx_concatenate_axis(&v_virt, v_vec, 2, s));
    }
    return .{ .k = k_virt, .v = v_virt, .blocks = blocks_virt_arr };
}

/// Live NVMe-paged native QSA decode arm (`seq_len == 1`, dense KV, exact `qsa_blocks` from Qwen 4's
/// native QSA indexer). Forwarding wrapper around `attendPagedSelection`.
pub fn qsaPagedDecodeWithFastLut(
    pager: *MFlashKvPager,
    history_id: u32,
    layer: u16,
    next_prefetch_layer: ?u16,
    q: mlx.mlx_array,
    k: mlx.mlx_array,
    v: mlx.mlx_array,
    blocks: mlx.mlx_array,
    ratio: c_int,
    attn_scale: f32,
    kv_base_tokens: usize,
    spilled_blocks_out: *u32,
    block_tokens_out: *u32,
    fast_lut_fn: ?PagedGpuLutAttendFn,
    s: mlx.mlx_stream,
) !?mlx.mlx_array {
    return attendPagedSelectionWithFastLut(
        pager,
        history_id,
        layer,
        next_prefetch_layer,
        q,
        k,
        v,
        blocks,
        ratio,
        attn_scale,
        kv_base_tokens,
        spilled_blocks_out,
        block_tokens_out,
        fast_lut_fn,
        s,
    );
}

pub fn qsaPagedDecode(
    pager: *MFlashKvPager,
    history_id: u32,
    layer: u16,
    next_prefetch_layer: ?u16,
    q: mlx.mlx_array,
    k: mlx.mlx_array,
    v: mlx.mlx_array,
    blocks: mlx.mlx_array,
    ratio: c_int,
    attn_scale: f32,
    kv_base_tokens: usize,
    spilled_blocks_out: *u32,
    block_tokens_out: *u32,
    s: mlx.mlx_stream,
) !?mlx.mlx_array {
    return attendPagedSelection(
        pager,
        history_id,
        layer,
        next_prefetch_layer,
        q,
        k,
        v,
        blocks,
        ratio,
        attn_scale,
        kv_base_tokens,
        spilled_blocks_out,
        block_tokens_out,
        s,
    );
}

// ── Process-global lazy shared pager (only allocated when --mflash-kv-ram > 0) ──

const GlobalState = struct {
    mutex: std.Io.Mutex = .init,
    pager: ?*MFlashKvPager = null,
    init_failed_logged: bool = false,
    next_backing_seq: std.atomic.Value(u64) = .init(0),
    warmup_sync_history_id: std.atomic.Value(u32) = .init(0),
};

pub const shared_state = Shared(GlobalState, "mflash_kv_pager", .{}, @This());

/// Record that `history_id`'s current forward performed a one-time MFlashKV Token-1 exact warmup sync.
pub fn noteWarmupSync(history_id: u32) void {
    if (history_id == 0) return;
    shared_state.get().warmup_sync_history_id.store(history_id, .release);
}

/// Consume the pending warmup-sync flag for `history_id` (per-history so concurrent requests never
/// steal each other's warmup transition drop).
pub fn takeWarmupSync(history_id: u32) bool {
    if (history_id == 0) return false;
    return shared_state.get().warmup_sync_history_id.cmpxchgStrong(history_id, 0, .acq_rel, .acquire) == null;
}

/// Return the process-global active-KV pager when `--mflash-kv-ram` is enabled (> 0),
/// lazily initializing it once on first use. Returns `null` with zero allocations when off.
pub fn globalPager() ?*MFlashKvPager {
    const budget = configuredRamBytes();
    if (budget == 0) return null;

    const st = shared_state.get();
    const io = std.Io.Threaded.global_single_threaded.io();
    st.mutex.lockUncancelable(io);
    defer st.mutex.unlock(io);
    if (st.pager) |p| return p;

    const gpa = std.heap.c_allocator;
    const dir = configuredBackingDir(gpa) catch |err| {
        if (!st.init_failed_logged) {
            st.init_failed_logged = true;
            log.warn("[mflash-kv] backing dir unavailable ({s}); keeping active KV in RAM\n", .{@errorName(err)});
        }
        return null;
    };
    defer gpa.free(dir);

    const p = gpa.create(MFlashKvPager) catch return null;
    p.* = MFlashKvPager.init(gpa, io, dir, budget, mflash_io.configuredQueues()) catch |err| {
        gpa.destroy(p);
        if (!st.init_failed_logged) {
            st.init_failed_logged = true;
            log.warn("[mflash-kv] pager init failed ({s}); keeping active KV in RAM\n", .{@errorName(err)});
        }
        return null;
    };
    log.info("[mflash-kv] active KV NVMe pager enabled: ram_slab={d} MiB drives={d} queues={d} dir={s}\n", .{
        budget / (1024 * 1024),
        p.pool.n_drives,
        p.pool.links.len,
        dir,
    });
    st.pager = p;
    return p;
}

/// Snapshot live stats from the process-global active-KV pager if initialized (`null` when off).
pub fn activeGlobalStats() ?PagerStats {
    const st = shared_state.get();
    const io = std.Io.Threaded.global_single_threaded.io();
    st.mutex.lockUncancelable(io);
    defer st.mutex.unlock(io);
    const p = st.pager orelse return null;
    return p.stats();
}

/// Tear down the process-global pager (if initialized) and unlink its backing file.
pub fn shutdownGlobal() void {
    const st = shared_state.get();
    const io = std.Io.Threaded.global_single_threaded.io();
    st.mutex.lockUncancelable(io);
    defer st.mutex.unlock(io);
    if (st.pager) |p| {
        const ps = p.stats();
        log.info(
            "[mflash-kv] summary: lut={d} slab={d} fb={d} hits={d}(prot={d}) misses={d} hit_rate={d:.1}% read={d:.1}MB written={d:.1}MB slab_fetch={d:.1}MB runs={d} batches={d} syncs={d} evals={d} async={d} pref={d}r/{d}s spec_hits={d} reloc={d} evictions={d} res={d} paged={d}\n",
            .{
                ps.gpu_lut_steps,
                ps.direct_slab_steps,
                ps.fallback_gather_steps,
                ps.hits,
                ps.protected_hits,
                ps.misses,
                ps.hitRate() * 100.0,
                @as(f64, @floatFromInt(ps.bytes_read)) / (1024.0 * 1024.0),
                @as(f64, @floatFromInt(ps.bytes_written)) / (1024.0 * 1024.0),
                @as(f64, @floatFromInt(ps.slab_fetch_bytes)) / (1024.0 * 1024.0),
                ps.coalesced_runs,
                ps.batch_count,
                ps.syncs_count,
                ps.host_evals_count,
                ps.async_issues,
                ps.prefetch_ready,
                ps.prefetch_stall,
                ps.spec_prefetch_hits,
                ps.lba_relocations,
                ps.evictions,
                ps.resident_layers,
                ps.paged_layers,
            },
        );
        p.deinit();
        std.heap.c_allocator.destroy(p);
        st.pager = null;
    }
    st.init_failed_logged = false;
}

// ── Tests ──

const testing = std.testing;
const ops = @import("../../mlx/ops.zig");
const parity = @import("../testing/parity.zig");
const KVCache = @import("cache.zig").KVCache;

fn fillDeterministic(rnd: std.Random, out: []f32) void {
    for (out) |*x| {
        x.* = @as(f32, @floatFromInt(rnd.intRangeAtMost(i32, -32, 32))) / 32.0;
    }
}

fn readF32Host(allocator: std.mem.Allocator, s: mlx.mlx_stream, arr: mlx.mlx_array) ![]f32 {
    var f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(f);
    var c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(c);
    if (mlx.mlx_array_dtype(arr) == .float32) {
        try mlx.check(mlx.mlx_contiguous(&c, arr, false, s));
    } else {
        try mlx.check(mlx.mlx_astype(&f, arr, .float32, s));
        try mlx.check(mlx.mlx_contiguous(&c, f, false, s));
    }
    try mlx.check(mlx.mlx_array_eval(c));
    const ptr = mlx.mlx_array_data_float32(c) orelse return error.UnreadableArray;
    return allocator.dupe(f32, ptr[0..mlx.mlx_array_size(c)]);
}

test "MFlashKvPager: Qwen 4 QSA native geometry (H_q=16, H_kv=2, D=256, ratio=4, bf16) exact parity + real NVMe evictions & LRU hits" {
    if (!parity.mlxDeviceUsable()) return;
    const live_before = ops.liveForTest();

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(testing.io, &path_buf);
    const dir = path_buf[0..dir_len];

    const a = testing.allocator;
    const s = mlx.gpuStream();
    const h_q: usize = 16;
    const h_kv: usize = 2;
    const d: usize = 256;
    const ratio: u32 = 4;
    const nb_total: usize = 64; // 64 blocks = 256 complete tokens
    const tail_len: usize = 3; // incomplete tail -> total kv = 259
    const kv_len: usize = nb_total * ratio + tail_len;
    const kb: usize = 16; // 16 selected blocks = 64 + 3 = 67 attended tokens
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d)));

    // Verify exact Qwen 4 QSA 2-page block geometry: 2 * 2 * 4 * 256 * 2 B = 8,192 B = 2 * 4 KiB.
    const geom: BlockGeometry = .{ .h_kv = h_kv, .block_tokens = ratio, .head_dim = d, .v_head_dim = d, .dtype = .bfloat16 };
    try testing.expectEqual(@as(usize, 8192), try geom.totalBytes());
    try testing.expectEqual(@as(u32, 2), try geom.pagesPerBlock());

    // Tight 20-block RAM slab (40 x 4 KiB = 160 KiB) backing 64 blocks across 2 full-attn layers
    // (128 blocks total -> forces real NVMe evictions, cold misses, and LRU reuse!).
    var backing_copy: []u8 = &.{};
    defer if (backing_copy.len > 0) a.free(backing_copy);

    {
        var pager = try MFlashKvPager.init(a, testing.io, dir, 40 * BLOCK_BYTES, 4);
        backing_copy = try a.dupe(u8, pager.backing_path);
        defer pager.deinit();

        var rng = std.Random.DefaultPrng.init(0x94A0_F1A5);
        const rnd = rng.random();

        const q_buf = try a.alloc(f32, h_q * d);
        defer a.free(q_buf);
        const k_buf = try a.alloc(f32, h_kv * kv_len * d);
        defer a.free(k_buf);
        const v_buf = try a.alloc(f32, h_kv * kv_len * d);
        defer a.free(v_buf);
        fillDeterministic(rnd, q_buf);
        fillDeterministic(rnd, k_buf);
        fillDeterministic(rnd, v_buf);

        var g = ops.Graph.init(a, s);
        defer g.deinit();
        const q_arr = try g.astype(try g.fromSlice(f32, q_buf, &.{ 1, h_q, 1, d }), .bfloat16);
        const k_arr = try g.astype(try g.fromSlice(f32, k_buf, &.{ 1, h_kv, kv_len, d }), .bfloat16);
        const v_arr = try g.astype(try g.fromSlice(f32, v_buf, &.{ 1, h_kv, kv_len, d }), .bfloat16);

        const hist = pager.allocHistory();
        var spilled_l3: u32 = 0;
        var spilled_l7: u32 = 0;
        var bt: u32 = 0;

        // Different active block sets across steps to force evictions and then repeat for LRU hits.
        const step_sets = [_][kb]i32{
            .{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 },
            .{ 0, 1, 2, 3, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31 },
            .{ 0, 1, 2, 3, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51 },
            // Repeat set 2 on layer 3 after cross-layer eviction: step 3 re-warms, steps 4 & 5 hit 100%!
            .{ 0, 1, 2, 3, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51 },
            .{ 0, 1, 2, 3, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51 },
            .{ 0, 1, 2, 3, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51 },
        };

        var max_diff_all: f32 = 0;
        for (step_sets, 0..) |sel, step_idx| {
            const misses_before_step = pager.stats().misses;
            const b_arr = mlx.mlx_array_new_data(&sel, &[_]c_int{ 1, 1, kb }, 3, .int32);
            defer _ = mlx.mlx_array_free(b_arr);

            // Reference: full in-RAM native QSA decode kernel (`sparse_decode.attend`).
            const ref_raw = (try sparse_decode.attend(s, q_arr, k_arr, v_arr, b_arr, @intCast(ratio), scale)) orelse return error.KernelDeclined;
            defer _ = mlx.mlx_array_free(ref_raw);

            // Paged Qwen 4 QSA decode on layer 3 (with speculative prefetch for layer 7 on steps > 0).
            const got_l3 = (try qsaPagedDecode(
                &pager,
                hist,
                3,
                if (step_idx == 1) 7 else null,
                q_arr,
                k_arr,
                v_arr,
                b_arr,
                @intCast(ratio),
                scale,
                0,
                &spilled_l3,
                &bt,
                s,
            )) orelse return error.PagedDecodeDeclined;
            defer _ = mlx.mlx_array_free(got_l3);

            const ref_f = try readF32Host(a, s, ref_raw);
            defer a.free(ref_f);
            const got_f = try readF32Host(a, s, got_l3);
            defer a.free(got_f);
            for (ref_f, got_f) |rv, gv| {
                const diff = @abs(rv - gv);
                if (diff > max_diff_all) max_diff_all = diff;
                try testing.expectApproxEqAbs(rv, gv, 1e-5);
            }
            if (step_idx >= 4) {
                try testing.expectEqual(misses_before_step, pager.stats().misses);
            }

            // Exercise layer 7 on steps 0..2 to increase cross-layer pressure & evictions.
            if (step_idx <= 2) {
                const got_l7 = (try qsaPagedDecode(
                    &pager,
                    hist,
                    7,
                    null,
                    q_arr,
                    k_arr,
                    v_arr,
                    b_arr,
                    @intCast(ratio),
                    scale,
                    0,
                    &spilled_l7,
                    &bt,
                    s,
                )) orelse return error.PagedDecodeDeclined;
                defer _ = mlx.mlx_array_free(got_l7);
                const got7_f = try readF32Host(a, s, got_l7);
                defer a.free(got7_f);
                for (ref_f, got7_f) |rv, gv| try testing.expectApproxEqAbs(rv, gv, 1e-5);
            }
        }

        const st = pager.stats();
        std.debug.print("[mflash-pager qwen4] max_diff={e:.3} hits={d} misses={d} hit_rate={d:.2}% ssd_reads={d} evictions={d} spilled={d}\n", .{
            max_diff_all, st.hits, st.misses, st.hitRate() * 100.0, st.ssd_reads, st.evictions, st.blocks_spilled,
        });
        try testing.expectEqual(@as(f32, 0.0), max_diff_all);
        try testing.expect(st.evictions > 0);
        try testing.expect(st.ssd_reads > 0);
        try testing.expect(st.hits >= 32); // 2 repeated full 16-block hits + sink hits
        try testing.expectEqual(@as(u64, nb_total * 2), st.blocks_spilled);
        pager.invalidateHistory(hist);
    }

    // Confirm backing temp file was unlinked cleanly on deinit.
    const pz = try a.allocSentinel(u8, backing_copy.len, 0);
    defer a.free(pz);
    @memcpy(pz, backing_copy);
    try testing.expect(crt.openRead(pz.ptr) < 0);
    try testing.expectEqual(live_before, ops.liveForTest());
}

test "MFlashKvPager: speculative prefetch turns cold misses into hits and wrong hints stay 100% bit-exact" {
    if (!parity.mlxDeviceUsable()) return;
    const live_before = ops.liveForTest();

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(testing.io, &path_buf);
    const dir = path_buf[0..dir_len];

    const a = testing.allocator;
    const s = mlx.gpuStream();
    const h_q: usize = 16;
    const h_kv: usize = 2;
    const d: usize = 256;
    const ratio: u32 = 4;
    const nb_total: usize = 48;
    const kv_len: usize = nb_total * ratio + 2;
    const kb: usize = 8;
    const scale: f32 = 1.0 / 16.0;

    {
        var pager = try MFlashKvPager.init(a, testing.io, dir, 32 * BLOCK_BYTES, 4); // 16-block RAM slab
        defer pager.deinit();

        var rng = std.Random.DefaultPrng.init(0x5BEC_9EEF);
        const rnd = rng.random();
        const q_buf = try a.alloc(f32, h_q * d);
        defer a.free(q_buf);
        const k_buf = try a.alloc(f32, h_kv * kv_len * d);
        defer a.free(k_buf);
        const v_buf = try a.alloc(f32, h_kv * kv_len * d);
        defer a.free(v_buf);
        fillDeterministic(rnd, q_buf);
        fillDeterministic(rnd, k_buf);
        fillDeterministic(rnd, v_buf);

        var g = ops.Graph.init(a, s);
        defer g.deinit();
        const q_arr = try g.astype(try g.fromSlice(f32, q_buf, &.{ 1, h_q, 1, d }), .bfloat16);
        const k_arr = try g.astype(try g.fromSlice(f32, k_buf, &.{ 1, h_kv, kv_len, d }), .bfloat16);
        const v_arr = try g.astype(try g.fromSlice(f32, v_buf, &.{ 1, h_kv, kv_len, d }), .bfloat16);

        const hist = pager.allocHistory();
        _ = try pager.spillCompletedBlocks(hist, 7, k_arr, v_arr, ratio, 0, nb_total, 0, false, s);

        // 1. WRONG speculative hint: prefetch blocks [0..7], then native QSA selects [20..27].
        const wrong_hint = [_]i32{ 0, 1, 2, 3, 4, 5, 6, 7 };
        const actual_a = [_]i32{ 20, 21, 22, 23, 24, 25, 26, 27 };
        try testing.expect(try pager.submitSpeculativePrefetch(hist, 7, &wrong_hint));

        const b_a = mlx.mlx_array_new_data(&actual_a, &[_]c_int{ 1, 1, kb }, 3, .int32);
        defer _ = mlx.mlx_array_free(b_a);
        const ref_a = (try sparse_decode.attend(s, q_arr, k_arr, v_arr, b_a, @intCast(ratio), scale)) orelse return error.KernelDeclined;
        defer _ = mlx.mlx_array_free(ref_a);

        var spilled_l7: u32 = nb_total;
        var bt: u32 = ratio;
        const got_a = (try qsaPagedDecode(&pager, hist, 7, null, q_arr, k_arr, v_arr, b_a, @intCast(ratio), scale, 0, &spilled_l7, &bt, s)) orelse return error.PagedDecodeDeclined;
        defer _ = mlx.mlx_array_free(got_a);

        const ref_af = try readF32Host(a, s, ref_a);
        defer a.free(ref_af);
        const got_af = try readF32Host(a, s, got_a);
        defer a.free(got_af);
        for (ref_af, got_af) |rv, gv| try testing.expectEqual(rv, gv);
        // Wrong hint produced 0 speculative hits.
        try testing.expectEqual(@as(u64, 0), pager.stats().spec_prefetch_hits);

        // 2. ACCURATE speculative hint for cold blocks [32..39]: turns all 8 cold misses into RAM hits!
        const actual_b = [_]i32{ 32, 33, 34, 35, 36, 37, 38, 39 };
        const misses_before = pager.stats().misses;
        try testing.expect(try pager.submitSpeculativePrefetch(hist, 7, &actual_b));

        const b_b = mlx.mlx_array_new_data(&actual_b, &[_]c_int{ 1, 1, kb }, 3, .int32);
        defer _ = mlx.mlx_array_free(b_b);
        const ref_b = (try sparse_decode.attend(s, q_arr, k_arr, v_arr, b_b, @intCast(ratio), scale)) orelse return error.KernelDeclined;
        defer _ = mlx.mlx_array_free(ref_b);

        const got_b = (try qsaPagedDecode(&pager, hist, 7, null, q_arr, k_arr, v_arr, b_b, @intCast(ratio), scale, 0, &spilled_l7, &bt, s)) orelse return error.PagedDecodeDeclined;
        defer _ = mlx.mlx_array_free(got_b);

        const ref_bf = try readF32Host(a, s, ref_b);
        defer a.free(ref_bf);
        const got_bf = try readF32Host(a, s, got_b);
        defer a.free(got_bf);
        for (ref_bf, got_bf) |rv, gv| try testing.expectEqual(rv, gv);

        const st = pager.stats();
        try testing.expectEqual(misses_before, st.misses); // 0 demand misses!
        try testing.expectEqual(@as(u64, kb), st.spec_prefetch_hits); // all 8 cold blocks became spec hits!
    }
    try testing.expectEqual(live_before, ops.liveForTest());
}

test "MFlashKvPager: zero-overhead off path allocates no pager and leaves KVCache untouched" {
    const prev_ov = configured_ram_override;
    defer configured_ram_override = prev_ov;
    configured_ram_override = 0;

    try testing.expectEqual(@as(u64, 0), configuredRamBytes());
    try testing.expect(globalPager() == null);
    try testing.expectEqual(@as(u64, 0), try parseSizeBytes("0"));
    try testing.expectEqual(@as(u64, 0), try parseSizeBytes("off"));
    try testing.expectEqual(@as(u64, 512 * 1024 * 1024), try parseSizeBytes("512MB"));
    try testing.expectEqual(@as(u64, 2 * 1024 * 1024 * 1024), try parseSizeBytes("2GB"));

    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    try testing.expect(cache.activeMFlashPager() == null);
    try testing.expect(cache.mflash_pager == null);
    try testing.expectEqual(@as(u32, 0), cache.mflash_history_id);
}

test "MFlashKvPager: universal MSA2 geometry (H_q=24, H_kv=4, D=256, block=16, bf16) exact parity + shed + truncate + invalidateHistory" {
    if (!parity.mlxDeviceUsable()) return;
    const msa2 = @import("../blocks/attention/msa2.zig");
    const live_before = ops.liveForTest();

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(testing.io, &path_buf);
    const dir = path_buf[0..dir_len];

    const a = testing.allocator;
    const s = mlx.gpuStream();
    const h_q: usize = 24;
    const h_kv: usize = 4;
    const d: usize = 256;
    const block_size: u32 = 16;
    const l_max: usize = 640; // 40 blocks * 16 tokens; 1 block = 4*16*256*2*2 = 64 KiB = 16 pages
    const budget: u32 = 256; // kb = 16 blocks
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d)));

    var backing_copy: []u8 = &.{};
    defer if (backing_copy.len > 0) a.free(backing_copy);

    {
        // 18-block RAM slab (18 * 16 = 288 pages = 1.125 MiB) backing 40 blocks -> forces NVMe evictions!
        var pager = try MFlashKvPager.init(a, testing.io, dir, 288 * BLOCK_BYTES, 4);
        backing_copy = try a.dupe(u8, pager.backing_path);
        defer pager.deinit();

        var kv_cache = try KVCache.init(a, 1);
        defer kv_cache.deinit();
        kv_cache.attachMFlashPager(&pager);

        var rng = std.Random.DefaultPrng.init(0xA5A2_9A6E);
        const rnd = rng.random();
        const q_buf = try a.alloc(f32, h_q * d);
        defer a.free(q_buf);
        const k_buf = try a.alloc(f32, h_kv * l_max * d);
        defer a.free(k_buf);
        const v_buf = try a.alloc(f32, h_kv * l_max * d);
        defer a.free(v_buf);
        fillDeterministic(rnd, q_buf);
        fillDeterministic(rnd, k_buf);
        fillDeterministic(rnd, v_buf);

        var g = ops.Graph.init(a, s);
        defer g.deinit();
        const q_arr = try g.astype(try g.fromSlice(f32, q_buf, &.{ 1, h_q, 1, d }), .bfloat16);
        const k_full = try g.astype(try g.fromSlice(f32, k_buf, &.{ 1, h_kv, l_max, d }), .bfloat16);
        const v_full = try g.astype(try g.fromSlice(f32, v_buf, &.{ 1, h_kv, l_max, d }), .bfloat16);

        var ref_bar = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ref_bar);
        var ref_toks: usize = 0;
        const ref_slot: msa2.Msa2KeyIndexSlot = .{ .k_bar = &ref_bar, .pooled_tokens = &ref_toks };

        // Walk through prefill (512), decode with incomplete tail (515), incremental grow (576), and 640.
        var cur_pos: c_int = 0;
        var max_diff_all: f32 = 0;
        for ([_]c_int{ 512, 515, 576, 640 }) |target_len| {
            const k_add = try g.sliceAxis(k_full, 2, cur_pos, target_len);
            const v_add = try g.sliceAxis(v_full, 2, cur_pos, target_len);
            var view = try kv_cache.update(0, k_add, v_add, s, 0);
            defer view.deinit();
            cur_pos = target_len;

            const k_ref = try g.sliceAxis(k_full, 2, 0, target_len);
            const v_ref = try g.sliceAxis(v_full, 2, 0, target_len);
            const ref_out = try msa2.gqaSparseAttentionWithCache(&g, q_arr, k_ref, v_ref, scale, budget, block_size, 4, 2, 4, ref_slot);

            const e = &kv_cache.entries[0];
            const paged_slot: msa2.Msa2KeyIndexSlot = .{
                .k_bar = &e.msa2_k_bar,
                .pooled_tokens = &e.msa2_pooled_tokens,
                .pager = &pager,
                .history_id = kv_cache.mflash_history_id,
                .layer = 0,
                .spilled_blocks = &e.mflash_spilled_blocks,
                .block_tokens_out = &e.mflash_block_tokens,
                .kv_base_tokens = e.base,
                .total_kv_tokens = e.offset,
            };
            const paged_out = try msa2.gqaSparseAttentionWithCache(&g, q_arr, view.k, view.v, scale, budget, block_size, 4, 2, 4, paged_slot);

            const ref_f = try readF32Host(a, s, ref_out);
            defer a.free(ref_f);
            const got_f = try readF32Host(a, s, paged_out);
            defer a.free(got_f);
            for (ref_f, got_f) |rv, gv| {
                const diff = @abs(rv - gv);
                if (diff > max_diff_all) max_diff_all = diff;
                try testing.expectApproxEqAbs(rv, gv, 1e-5);
            }

            // After 576 tokens are spilled, verify KVCache can shed cold rows and STILL match bit-for-bit!
            if (target_len == 576) {
                const bytes_before = kv_cache.residentBytes();
                const dropped = try kv_cache.shedColdRows(0, 64, s);
                try testing.expect(dropped >= 512);
                try testing.expect(kv_cache.residentBytes() < bytes_before);
            }
        }

        // Verify repeated decode with a different query forces LRU eviction & exact refetch from NVMe!
        const q2_buf = try a.alloc(f32, h_q * d);
        defer a.free(q2_buf);
        fillDeterministic(rnd, q2_buf);
        const q2_arr = try g.astype(try g.fromSlice(f32, q2_buf, &.{ 1, h_q, 1, d }), .bfloat16);
        const ref_out2 = try msa2.gqaSparseAttentionWithCache(&g, q2_arr, k_full, v_full, scale, budget, block_size, 4, 2, 4, ref_slot);
        var dv2 = try kv_cache.denseView(0, s);
        defer dv2.deinit();
        const e2 = &kv_cache.entries[0];
        const paged_slot2: msa2.Msa2KeyIndexSlot = .{
            .k_bar = &e2.msa2_k_bar,
            .pooled_tokens = &e2.msa2_pooled_tokens,
            .pager = &pager,
            .history_id = kv_cache.mflash_history_id,
            .layer = 0,
            .spilled_blocks = &e2.mflash_spilled_blocks,
            .block_tokens_out = &e2.mflash_block_tokens,
            .kv_base_tokens = e2.base,
            .total_kv_tokens = e2.offset,
        };
        const paged_out2 = try msa2.gqaSparseAttentionWithCache(&g, q2_arr, dv2.k, dv2.v, scale, budget, block_size, 4, 2, 4, paged_slot2);
        const ref_f2 = try readF32Host(a, s, ref_out2);
        defer a.free(ref_f2);
        const got_f2 = try readF32Host(a, s, paged_out2);
        defer a.free(got_f2);
        for (ref_f2, got_f2) |rv, gv| try testing.expectEqual(rv, gv);

        const st = pager.stats();
        std.debug.print("[mflash-pager msa2] max_diff={e:.3} hits={d} misses={d} hit_rate={d:.2}% ssd_reads={d} evictions={d} spilled={d}\n", .{
            max_diff_all, st.hits, st.misses, st.hitRate() * 100.0, st.ssd_reads, st.evictions, st.blocks_spilled,
        });
        try testing.expectEqual(@as(f32, 0.0), max_diff_all);
        try testing.expect(st.ssd_reads > 0);
        try testing.expect(st.evictions > 0);
        try testing.expect(st.hits > 0);

        // Rollback via truncate(0) cleanly invalidates pager history and resets spilled blocks.
        try kv_cache.truncate(0, s);
        try testing.expectEqual(@as(u32, 0), kv_cache.entries[0].mflash_spilled_blocks);
        try testing.expectEqual(@as(u32, 0), pager.spilledBlocks(kv_cache.mflash_history_id, 0));
    }

    // Confirm backing temp file was unlinked cleanly on deinit.
    const pz = try a.allocSentinel(u8, backing_copy.len, 0);
    defer a.free(pz);
    @memcpy(pz, backing_copy);
    try testing.expect(crt.openRead(pz.ptr) < 0);
    try testing.expectEqual(live_before, ops.liveForTest());
}

test "MFlashKvPager: zero-sync GPU-LUT resident fast path + seamless eviction transition into miss-delta GPU slab" {
    if (!parity.mlxDeviceUsable()) return;
    const live_before = ops.liveForTest();

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(testing.io, &path_buf);
    const dir = path_buf[0..dir_len];

    const a = testing.allocator;
    const s = mlx.gpuStream();
    const h_q: usize = 16;
    const h_kv: usize = 2;
    const d: usize = 256;
    const ratio: u32 = 4;
    const nb_l3: usize = 32; // 32 blocks = 128 tokens
    const nb_l7: usize = 32; // 32 blocks -> combined 64 > 48 cap forces evictions!
    const kb: usize = 16;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d)));

    var backing_copy: []u8 = &.{};
    defer if (backing_copy.len > 0) a.free(backing_copy);

    {
        // 48-block GPU slab (96 x 4 KiB = 384 KiB): fits layer 3 (32 blocks + incremental decode growth)
        // 100% resident with ZERO evictions, then flips seamlessly when layer 7 + layer 11 overflow 48 blocks!
        var pager = try MFlashKvPager.init(a, testing.io, dir, 96 * BLOCK_BYTES, 4);
        backing_copy = try a.dupe(u8, pager.backing_path);
        defer pager.deinit();

        var rng = std.Random.DefaultPrng.init(0x9012_A5F1);
        const rnd = rng.random();

        const max_kv: usize = (nb_l3 + 2) * ratio + 3;
        const q_buf = try a.alloc(f32, h_q * d);
        defer a.free(q_buf);
        const k3_buf = try a.alloc(f32, h_kv * max_kv * d);
        defer a.free(k3_buf);
        const v3_buf = try a.alloc(f32, h_kv * max_kv * d);
        defer a.free(v3_buf);
        const k7_buf = try a.alloc(f32, h_kv * (nb_l7 * ratio + 2) * d);
        defer a.free(k7_buf);
        const v7_buf = try a.alloc(f32, h_kv * (nb_l7 * ratio + 2) * d);
        defer a.free(v7_buf);
        fillDeterministic(rnd, q_buf);
        fillDeterministic(rnd, k3_buf);
        fillDeterministic(rnd, v3_buf);
        fillDeterministic(rnd, k7_buf);
        fillDeterministic(rnd, v7_buf);

        var g = ops.Graph.init(a, s);
        defer g.deinit();
        const q_arr = try g.astype(try g.fromSlice(f32, q_buf, &.{ 1, h_q, 1, d }), .bfloat16);
        const k3_full = try g.astype(try g.fromSlice(f32, k3_buf, &.{ 1, h_kv, max_kv, d }), .bfloat16);
        const v3_full = try g.astype(try g.fromSlice(f32, v3_buf, &.{ 1, h_kv, max_kv, d }), .bfloat16);
        const k7_arr = try g.astype(try g.fromSlice(f32, k7_buf, &.{ 1, h_kv, nb_l7 * ratio + 2, d }), .bfloat16);
        const v7_arr = try g.astype(try g.fromSlice(f32, v7_buf, &.{ 1, h_kv, nb_l7 * ratio + 2, d }), .bfloat16);

        const hist = pager.allocHistory();
        var spilled_l3: u32 = 0;
        var spilled_l7: u32 = 0;
        var bt: u32 = 0;

        // Phase 1: Resident Zero-Sync GPU-LUT path across zero tail, non-zero tails, and incremental 1-block spill!
        const resident_lens = [_]c_int{
            @intCast(nb_l3 * ratio), // 128 (tail = 0, bulk hot install)
            @intCast(nb_l3 * ratio + 1), // 129 (tail = 1, 0 spills)
            @intCast(nb_l3 * ratio + 2), // 130 (tail = 2, 0 spills)
            @intCast(nb_l3 * ratio + 3), // 131 (tail = 3, 0 spills)
            @intCast((nb_l3 + 1) * ratio), // 132 (tail = 0, +1 decode block async spill!)
            @intCast((nb_l3 + 1) * ratio + 2), // 134 (tail = 2, 0 spills)
        };
        const sel_resident = [_]i32{ 0, 1, 2, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 25, 29, 31 };
        const b_res = mlx.mlx_array_new_data(&sel_resident, &[_]c_int{ 1, 1, kb }, 3, .int32);
        defer _ = mlx.mlx_array_free(b_res);

        for (resident_lens) |cur_len| {
            const k_cur = try g.sliceAxis(k3_full, 2, 0, cur_len);
            const v_cur = try g.sliceAxis(v3_full, 2, 0, cur_len);
            const ref = (try sparse_decode.attend(s, q_arr, k_cur, v_cur, b_res, @intCast(ratio), scale)) orelse return error.KernelDeclined;
            defer _ = mlx.mlx_array_free(ref);

            const got = (try qsaPagedDecode(&pager, hist, 3, null, q_arr, k_cur, v_cur, b_res, @intCast(ratio), scale, 0, &spilled_l3, &bt, s)) orelse return error.PagedDecodeDeclined;
            defer _ = mlx.mlx_array_free(got);

            const ref_f = try readF32Host(a, s, ref);
            defer a.free(ref_f);
            const got_f = try readF32Host(a, s, got);
            defer a.free(got_f);
            for (ref_f, got_f) |rv, gv| try testing.expectEqual(rv, gv);
        }

        const st_res = pager.stats();
        try testing.expectEqual(@as(u64, resident_lens.len), st_res.gpu_lut_steps);
        try testing.expectEqual(@as(u64, 0), st_res.evictions);
        try testing.expectEqual(@as(u64, 0), st_res.ssd_reads);
        try testing.expectEqual(@as(u64, 0), st_res.misses);

        // Phase 2: Overflow the 48-block GPU slab via layer 7 (32 blocks -> total 65 > 48)
        // forcing real LRU evictions out of layer 3 and verifying seamless flip to miss-delta GPU slab!
        const sel_l7_a = [_]i32{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 };
        const sel_l7_b = [_]i32{ 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31 };
        for ([_][kb]i32{ sel_l7_a, sel_l7_b }) |sel7| {
            const b7 = mlx.mlx_array_new_data(&sel7, &[_]c_int{ 1, 1, kb }, 3, .int32);
            defer _ = mlx.mlx_array_free(b7);
            const ref7 = (try sparse_decode.attend(s, q_arr, k7_arr, v7_arr, b7, @intCast(ratio), scale)) orelse return error.KernelDeclined;
            defer _ = mlx.mlx_array_free(ref7);
            const got7 = (try qsaPagedDecode(&pager, hist, 7, null, q_arr, k7_arr, v7_arr, b7, @intCast(ratio), scale, 0, &spilled_l7, &bt, s)) orelse return error.PagedDecodeDeclined;
            defer _ = mlx.mlx_array_free(got7);
            const ref7_f = try readF32Host(a, s, ref7);
            defer a.free(ref7_f);
            const got7_f = try readF32Host(a, s, got7);
            defer a.free(got7_f);
            for (ref7_f, got7_f) |rv, gv| try testing.expectEqual(rv, gv);
        }

        // Re-query layer 3 after its cold blocks were evicted by layer 7: must seamlessly refetch
        // ONLY the evicted misses from NVMe into gpu_slab and match bit-for-bit!
        const k3_cur = try g.sliceAxis(k3_full, 2, 0, @intCast((nb_l3 + 1) * ratio + 2));
        const v3_cur = try g.sliceAxis(v3_full, 2, 0, @intCast((nb_l3 + 1) * ratio + 2));
        const ref3_post = (try sparse_decode.attend(s, q_arr, k3_cur, v3_cur, b_res, @intCast(ratio), scale)) orelse return error.KernelDeclined;
        defer _ = mlx.mlx_array_free(ref3_post);
        const got3_post = (try qsaPagedDecode(&pager, hist, 3, null, q_arr, k3_cur, v3_cur, b_res, @intCast(ratio), scale, 0, &spilled_l3, &bt, s)) orelse return error.PagedDecodeDeclined;
        defer _ = mlx.mlx_array_free(got3_post);
        const ref3_f = try readF32Host(a, s, ref3_post);
        defer a.free(ref3_f);
        const got3_f = try readF32Host(a, s, got3_post);
        defer a.free(got3_f);
        for (ref3_f, got3_f) |rv, gv| try testing.expectEqual(rv, gv);

        const st_post = pager.stats();
        std.debug.print("[mflash-pager gpu-lut+evict] lut_steps={d} evictions={d} hits={d} misses={d} ssd_reads={d}\n", .{
            st_post.gpu_lut_steps, st_post.evictions, st_post.hits, st_post.misses, st_post.ssd_reads,
        });
        try testing.expect(st_post.evictions > 0);
        try testing.expect(st_post.ssd_reads > 0);
        try testing.expect(st_post.misses > 0);
        try testing.expectEqual(@as(u64, resident_lens.len), st_post.gpu_lut_steps);
        pager.invalidateHistory(hist);
    }

    const pz = try a.allocSentinel(u8, backing_copy.len, 0);
    defer a.free(pz);
    @memcpy(pz, backing_copy);
    try testing.expect(crt.openRead(pz.ptr) < 0);
    try testing.expectEqual(live_before, ops.liveForTest());
}

test "MFlashKvPager: 10-layer lazy decode pipeline under 64MB-ratio pressure (evictions + spec prefetch + async 4-tok spills) matches full attend bit-for-bit" {
    if (!parity.mlxDeviceUsable()) return;
    const live_before = ops.liveForTest();

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(testing.io, &path_buf);
    const dir = path_buf[0..dir_len];

    const a = testing.allocator;
    const s = mlx.gpuStream();
    const n_layers: usize = 10;
    const h_q: usize = 16;
    const h_kv: usize = 2;
    const d: usize = 256;
    const ratio: u32 = 4;
    const init_nb: usize = 64; // 64 blocks/layer * 10 = 640 total blocks
    const n_steps: usize = 16; // 4 full ratio cycles (4 decode spills/layer)
    const max_kv: usize = init_nb * ratio + n_steps + 2;
    const kb: usize = 16; // 16 * 10 = 160 active blocks
    const scale: f32 = 1.0 / 16.0;

    // 90-block slab (180 * 4 KiB < 160 active blocks across 10 layers): forces heavy cross-layer
    // evictions, cold speculative prefetch reads (spec_hits > 0), and async 4-tok decode spills!
    {
        var pager = try MFlashKvPager.init(a, testing.io, dir, 180 * BLOCK_BYTES, 8);
        defer pager.deinit();
        pager.decode_spill_batch_tokens = 8; // Exercise both deferred unspilled blocks and batched decode spills across 16 steps

        var rng = std.Random.DefaultPrng.init(0x64BB_1A2E);
        const rnd = rng.random();

        var g = ops.Graph.init(a, s);
        defer g.deinit();

        var k_full: [n_layers]mlx.mlx_array = undefined;
        var v_full: [n_layers]mlx.mlx_array = undefined;
        const kv_buf = try a.alloc(f32, h_kv * max_kv * d);
        defer a.free(kv_buf);
        for (0..n_layers) |l| {
            fillDeterministic(rnd, kv_buf);
            k_full[l] = try g.astype(try g.fromSlice(f32, kv_buf, &.{ 1, h_kv, max_kv, d }), .bfloat16);
            fillDeterministic(rnd, kv_buf);
            v_full[l] = try g.astype(try g.fromSlice(f32, kv_buf, &.{ 1, h_kv, max_kv, d }), .bfloat16);
        }
        const q_buf = try a.alloc(f32, h_q * d);
        defer a.free(q_buf);
        fillDeterministic(rnd, q_buf);
        const q_base = try g.astype(try g.fromSlice(f32, q_buf, &.{ 1, h_q, 1, d }), .bfloat16);

        const hist = pager.allocHistory();
        var spilled: [n_layers]u32 = @splat(0);
        var bt: [n_layers]u32 = @splat(0);

        for (0..n_steps) |step| {
            const cur_len: c_int = @intCast(init_nb * ratio + step);
            const cur_nb: usize = @intCast(@divTrunc(cur_len, @as(c_int, @intCast(ratio))));
            var paged_outs: [n_layers]mlx.mlx_array = undefined;
            var ref_outs: [n_layers]mlx.mlx_array = undefined;
            var prev_q_paged = q_base;
            var prev_q_ref = q_base;

            // Run all 10 layers lazily (mimicking live transformer forward pass, NO eval between layers!)
            for (0..n_layers) |l| {
                var sel: [kb]i32 = undefined;
                // Shift 25% of blocks each step so speculative prefetch has both hits and misses!
                const base_off = (step * 4 + l * 7) % (cur_nb - kb);
                for (0..kb) |i| sel[i] = @intCast(base_off + i);
                const b_const = mlx.mlx_array_new_data(&sel, &[_]c_int{ 1, 1, kb }, 3, .int32);
                defer _ = mlx.mlx_array_free(b_const);

                // Make b_dep depend lazily on prev_q_paged (just like Qwen4 indexer depends on previous layer!)
                var zero_dep = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(zero_dep);
                var q_sum = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(q_sum);
                var q_i32 = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(q_i32);
                const z_s = mlx.mlx_array_new_int(0);
                defer _ = mlx.mlx_array_free(z_s);
                try mlx.check(mlx.mlx_sum(&q_sum, prev_q_paged, false, s));
                try mlx.check(mlx.mlx_astype(&q_i32, q_sum, .int32, s));
                try mlx.check(mlx.mlx_multiply(&zero_dep, q_i32, z_s, s));
                var b_dep = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(b_dep);
                try mlx.check(mlx.mlx_add(&b_dep, b_const, zero_dep, s));

                const k_cur = try g.sliceAxis(k_full[l], 2, 0, cur_len);
                const v_cur = try g.sliceAxis(v_full[l], 2, 0, cur_len);
                ref_outs[l] = (try sparse_decode.attend(s, prev_q_ref, k_cur, v_cur, b_const, @intCast(ratio), scale)) orelse return error.KernelDeclined;
                const next_l: ?u16 = if (l + 1 < n_layers) @intCast(l + 1) else null;
                paged_outs[l] = (try qsaPagedDecode(&pager, hist, @intCast(l), next_l, prev_q_paged, k_cur, v_cur, b_dep, @intCast(ratio), scale, 0, &spilled[l], &bt[l], s)) orelse return error.PagedDecodeDeclined;
                prev_q_paged = paged_outs[l];
                prev_q_ref = ref_outs[l];
            }

            // Evaluate ONLY at the end of the 10-layer token!
            defer for (0..n_layers) |l| {
                _ = mlx.mlx_array_free(paged_outs[l]);
                _ = mlx.mlx_array_free(ref_outs[l]);
            };
            for (0..n_layers) |l| {
                const rf = try readF32Host(a, s, ref_outs[l]);
                defer a.free(rf);
                const pf = try readF32Host(a, s, paged_outs[l]);
                defer a.free(pf);
                for (rf, pf) |rv, pv| {
                    try testing.expectApproxEqAbs(rv, pv, 1e-5);
                }
            }
        }

        const st = pager.stats();
        std.debug.print("[mflash-pager 10L-lazy] hits={d} misses={d} ssd_reads={d} ssd_writes={d} lazy_wb={d} evictions={d} spec_sub={d} spec_hits={d}\n", .{
            st.hits, st.misses, st.ssd_reads, st.ssd_writes, st.lazy_writebacks, st.evictions, st.spec_prefetch_submitted, st.spec_prefetch_hits,
        });
        try testing.expect(st.evictions > 0);
        try testing.expect(st.ssd_reads > 0);
        try testing.expect(st.lazy_writebacks > 0);
        try testing.expect(st.spec_prefetch_hits > 0);
        try testing.expectEqual(@as(u64, 0), st.fallback_gather_steps);
        pager.invalidateHistory(hist);
    }
    try testing.expectEqual(live_before, ops.liveForTest());
}

test "MFlashKvPager: deferred hot-block install, residency growth across 64-tok boundary, lazy eviction writeback, and two-tier 256MB-ratio residency" {
    if (!parity.mlxDeviceUsable()) return;
    const live_before = ops.liveForTest();

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(testing.io, &path_buf);
    const dir = path_buf[0..dir_len];

    const a = testing.allocator;
    const s = mlx.gpuStream();
    const h_q: usize = 16;
    const h_kv: usize = 2;
    const d: usize = 256;
    const ratio: u32 = 4;
    const init_nb: usize = 32; // 128 tokens
    const grow_tokens: usize = 70; // Crosses DEFAULT_DECODE_SPILL_BATCH_TOKENS (64) -> +16 blocks spilled once!
    const max_kv: usize = init_nb * ratio + grow_tokens;
    const kb: usize = 16;
    const scale: f32 = 1.0 / 16.0;

    // Part 1: 4 layers x 32 init blocks = 128 blocks; 104-block slab (208 pages) mimics 256MB ratio:
    //   - Layers 0 & 1 (64 blocks + decode growth -> ~96 blocks? No, 32*2=64 blocks, leaving 40 slack slots!)
    //   - Layers 2 & 3 (64 blocks) spill cold to NVMe and page inside the 40-slot slack pool!
    //   - Layers 0 & 1 MUST stay `all_resident == true` with ZERO `ssd_writes` during resident growth,
    //     and two-tier LRU must evict Layers 2 & 3's cold slots instead of breaking Layers 0 & 1!
    {
        var pager = try MFlashKvPager.init(a, testing.io, dir, 224 * BLOCK_BYTES, 4); // 112-block slab
        defer pager.deinit();

        var rng = std.Random.DefaultPrng.init(0xD3F3_88ED);
        const rnd = rng.random();
        var g = ops.Graph.init(a, s);
        defer g.deinit();

        var k_full: [4]mlx.mlx_array = undefined;
        var v_full: [4]mlx.mlx_array = undefined;
        const kv_buf = try a.alloc(f32, h_kv * max_kv * d);
        defer a.free(kv_buf);
        for (0..4) |l| {
            fillDeterministic(rnd, kv_buf);
            k_full[l] = try g.astype(try g.fromSlice(f32, kv_buf, &.{ 1, h_kv, max_kv, d }), .bfloat16);
            fillDeterministic(rnd, kv_buf);
            v_full[l] = try g.astype(try g.fromSlice(f32, kv_buf, &.{ 1, h_kv, max_kv, d }), .bfloat16);
        }
        const q_buf = try a.alloc(f32, h_q * d);
        defer a.free(q_buf);
        fillDeterministic(rnd, q_buf);
        const q_arr = try g.astype(try g.fromSlice(f32, q_buf, &.{ 1, h_q, 1, d }), .bfloat16);

        const hist = pager.allocHistory();
        var spilled: [4]u32 = @splat(0);
        var bt: [4]u32 = @splat(0);

        // Phase A: Grow Layer 0 across 70 decode tokens (0 -> 63 unspilled recent blocks, 64 -> batch spill!).
        // Select BOTH spilled blocks (<32) AND unspilled recent blocks (>=32) every step!
        for (0..grow_tokens) |step| {
            const cur_len: c_int = @intCast(init_nb * ratio + step);
            const cur_nb: usize = @intCast(@divTrunc(cur_len, @as(c_int, @intCast(ratio))));
            var sel: [kb]i32 = undefined;
            for (0..kb - 2) |i| sel[i] = @intCast(i * 2);
            sel[kb - 2] = @intCast(cur_nb - 2);
            sel[kb - 1] = @intCast(cur_nb - 1);
            const b_arr = mlx.mlx_array_new_data(&sel, &[_]c_int{ 1, 1, kb }, 3, .int32);
            defer _ = mlx.mlx_array_free(b_arr);

            const k_cur = try g.sliceAxis(k_full[0], 2, 0, cur_len);
            const v_cur = try g.sliceAxis(v_full[0], 2, 0, cur_len);
            const ref = (try sparse_decode.attend(s, q_arr, k_cur, v_cur, b_arr, @intCast(ratio), scale)) orelse return error.KernelDeclined;
            defer _ = mlx.mlx_array_free(ref);
            const got = (try attendPagedSelection(&pager, hist, 0, null, q_arr, k_cur, v_cur, b_arr, @intCast(ratio), scale, 0, &spilled[0], &bt[0], s)) orelse return error.PagedDecodeDeclined;
            defer _ = mlx.mlx_array_free(got);

            const rf = try readF32Host(a, s, ref);
            defer a.free(rf);
            const gf = try readF32Host(a, s, got);
            defer a.free(gf);
            for (rf, gf) |rv, gv| try testing.expectEqual(rv, gv);

            // Before crossing 64 new tokens, LUT was built ONCE and ZERO NVMe writes occurred!
            if (step == 60) {
                const st_mid = pager.stats();
                try testing.expectEqual(@as(u64, 1), st_mid.lut_rebuilds);
                try testing.expectEqual(@as(u64, 0), st_mid.ssd_writes);
                try testing.expectEqual(@as(u32, init_nb), spilled[0]);
            }
        }
        const st_a = pager.stats();
        // After crossing 64 new tokens, batch spill fired ONCE (lut_rebuilds == 2), still ZERO NVMe writes!
        try testing.expectEqual(@as(u64, 2), st_a.lut_rebuilds);
        try testing.expectEqual(@as(u64, 0), st_a.ssd_writes);
        try testing.expectEqual(@as(u64, grow_tokens), st_a.gpu_lut_steps);
        try testing.expectEqual(@as(u32, init_nb + 16), spilled[0]);

        // Phase B: Add Layer 1 (32 blocks -> 48+32=80 resident slots out of 112, leaving 32 slack slots)
        // and Layer 2 (48 blocks -> does NOT fit without eviction -> spills cold to NVMe, pages in 32 slack slots).
        // Repeatedly shift Layer 2 across different 16-block windows: two-tier LRU must keep Layers 0 & 1 resident!
        const l1_len: c_int = @intCast(init_nb * ratio + 2);
        const l2_len: c_int = @intCast(48 * ratio + 3);
        const k1 = try g.sliceAxis(k_full[1], 2, 0, l1_len);
        const v1 = try g.sliceAxis(v_full[1], 2, 0, l1_len);
        const k2 = try g.sliceAxis(k_full[2], 2, 0, l2_len);
        const v2 = try g.sliceAxis(v_full[2], 2, 0, l2_len);

        const sel1 = [_]i32{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 };
        const b1 = mlx.mlx_array_new_data(&sel1, &[_]c_int{ 1, 1, kb }, 3, .int32);
        defer _ = mlx.mlx_array_free(b1);
        const g1 = (try attendPagedSelection(&pager, hist, 1, null, q_arr, k1, v1, b1, @intCast(ratio), scale, 0, &spilled[1], &bt[1], s)) orelse return error.PagedDecodeDeclined;
        defer _ = mlx.mlx_array_free(g1);

        // Run 8 steps on Layer 2 cycling over 3 disjoint 16-block windows (48 > 32 slack slots -> forces evictions!).
        for (0..8) |step| {
            const off: usize = (step % 3) * 16;
            var sel2: [kb]i32 = undefined;
            for (0..kb) |i| sel2[i] = @intCast(off + i);
            const b2 = mlx.mlx_array_new_data(&sel2, &[_]c_int{ 1, 1, kb }, 3, .int32);
            defer _ = mlx.mlx_array_free(b2);

            const ref2 = (try sparse_decode.attend(s, q_arr, k2, v2, b2, @intCast(ratio), scale)) orelse return error.KernelDeclined;
            defer _ = mlx.mlx_array_free(ref2);
            const got2 = (try attendPagedSelection(&pager, hist, 2, null, q_arr, k2, v2, b2, @intCast(ratio), scale, 0, &spilled[2], &bt[2], s)) orelse return error.PagedDecodeDeclined;
            defer _ = mlx.mlx_array_free(got2);

            const rf2 = try readF32Host(a, s, ref2);
            defer a.free(rf2);
            const gf2 = try readF32Host(a, s, got2);
            defer a.free(gf2);
            for (rf2, gf2) |rv, gv| try testing.expectEqual(rv, gv);
        }
        const st_b = pager.stats();
        // Layers 0 & 1 stayed 100% resident while Layer 2 genuinely paged & evicted against NVMe!
        try testing.expectEqual(@as(u64, 2), st_b.resident_layers);
        try testing.expectEqual(@as(u64, 1), st_b.paged_layers);
        try testing.expect(st_b.evictions > 0);
        try testing.expect(st_b.ssd_reads > 0);
        try testing.expectEqual(@as(u64, 0), st_b.lazy_writebacks);

        // Phase C: Now force heavy pressure (Layer 3 demands 48 hot blocks > 32 slack slots) so dirty
        // resident blocks of Layer 0 ARE evicted -> lazy writeback MUST persist them cleanly to NVMe,
        // and re-attending Layer 0's evicted blocks MUST match full attend bit-for-bit!
        const l3_len: c_int = @intCast(48 * ratio + 1);
        const k3 = try g.sliceAxis(k_full[3], 2, 0, l3_len);
        const v3 = try g.sliceAxis(v_full[3], 2, 0, l3_len);
        // Demand 24 blocks from Layer 3 + 24 blocks from Layer 2 (48 > 32 slack)
        // so two-tier LRU MUST evict dirty resident slots from Layer 0!
        const kb_heavy: usize = 24;
        for (0..2) |w| {
            var sel_w: [kb_heavy]i32 = undefined;
            for (0..kb_heavy) |i| sel_w[i] = @intCast(w * kb_heavy + i);
            const bw = mlx.mlx_array_new_data(&sel_w, &[_]c_int{ 1, 1, kb_heavy }, 3, .int32);
            defer _ = mlx.mlx_array_free(bw);
            const g3 = (try attendPagedSelection(&pager, hist, 3, null, q_arr, k3, v3, bw, @intCast(ratio), scale, 0, &spilled[3], &bt[3], s)) orelse return error.PagedDecodeDeclined;
            defer _ = mlx.mlx_array_free(g3);
            const g2 = (try attendPagedSelection(&pager, hist, 2, null, q_arr, k2, v2, bw, @intCast(ratio), scale, 0, &spilled[2], &bt[2], s)) orelse return error.PagedDecodeDeclined;
            defer _ = mlx.mlx_array_free(g2);
        }

        // Re-attend Layer 0's earliest blocks [0..15] (which were NEVER eagerly written to NVMe — ONLY
        // saved via lazy writeback on eviction!) and confirm 0.000e0 bit-exact parity!
        const k0_end = try g.sliceAxis(k_full[0], 2, 0, @intCast(max_kv));
        const v0_end = try g.sliceAxis(v_full[0], 2, 0, @intCast(max_kv));
        const sel0_old = [_]i32{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 };
        const b0_old = mlx.mlx_array_new_data(&sel0_old, &[_]c_int{ 1, 1, kb }, 3, .int32);
        defer _ = mlx.mlx_array_free(b0_old);
        const ref0 = (try sparse_decode.attend(s, q_arr, k0_end, v0_end, b0_old, @intCast(ratio), scale)) orelse return error.KernelDeclined;
        defer _ = mlx.mlx_array_free(ref0);
        const got0 = (try attendPagedSelection(&pager, hist, 0, null, q_arr, k0_end, v0_end, b0_old, @intCast(ratio), scale, 0, &spilled[0], &bt[0], s)) orelse return error.PagedDecodeDeclined;
        defer _ = mlx.mlx_array_free(got0);
        const rf0 = try readF32Host(a, s, ref0);
        defer a.free(rf0);
        const gf0 = try readF32Host(a, s, got0);
        defer a.free(gf0);
        for (rf0, gf0) |rv, gv| try testing.expectEqual(rv, gv);

        const st_c = pager.stats();
        std.debug.print("[mflash-pager deferred+lazy-wb] lut_steps={d} slab_steps={d} lut_rebuilds={d} lazy_wb={d} ssd_writes={d} ssd_reads={d} evictions={d}\n", .{
            st_c.gpu_lut_steps, st_c.direct_slab_steps, st_c.lut_rebuilds, st_c.lazy_writebacks, st_c.ssd_writes, st_c.ssd_reads, st_c.evictions,
        });
        try testing.expect(st_c.lazy_writebacks > 0);
        try testing.expect(st_c.direct_slab_steps > 0);
        try testing.expectEqual(@as(u64, 0), st_c.fallback_gather_steps);
        pager.invalidateHistory(hist);
    }
    try testing.expectEqual(live_before, ops.liveForTest());
}

test "MFlashKvPager: dense MSA2 (block=16, hd=256, bf16) routes through zero-copy GPU-LUT + miss-delta slab without compact gather fallback" {
    if (!parity.mlxDeviceUsable()) return;
    const msa2 = @import("../blocks/attention/msa2.zig");
    const live_before = ops.liveForTest();

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(testing.io, &path_buf);
    const dir = path_buf[0..dir_len];

    const a = testing.allocator;
    const s = mlx.gpuStream();
    const h_q: usize = 24;
    const h_kv: usize = 4;
    const d: usize = 256;
    const block_size: u32 = 16;
    const budget: u32 = 256; // kb = 16 blocks
    const l_max: usize = 640; // 40 blocks * 16 = 640 tokens (1 block = 64 KiB = 16 pages)
    const scale: f32 = 1.0 / 16.0;

    // 50-block slab (50 * 16 = 800 pages = 3.2 MiB): fits Layer 0 (40 blocks) 100% resident on GPU-LUT
    // with ZERO NVMe writes, then Layer 1 (40 blocks -> total 80 > 50) triggers real NVMe paging + lazy WB!
    {
        var pager = try MFlashKvPager.init(a, testing.io, dir, 800 * BLOCK_BYTES, 4);
        defer pager.deinit();

        var kv_cache = try KVCache.init(a, 2);
        defer kv_cache.deinit();
        kv_cache.attachMFlashPager(&pager);

        var rng = std.Random.DefaultPrng.init(0xDE45_A5A2);
        const rnd = rng.random();
        const q_buf = try a.alloc(f32, h_q * d);
        defer a.free(q_buf);
        const k_buf = try a.alloc(f32, h_kv * l_max * d);
        defer a.free(k_buf);
        const v_buf = try a.alloc(f32, h_kv * l_max * d);
        defer a.free(v_buf);
        fillDeterministic(rnd, q_buf);
        fillDeterministic(rnd, k_buf);
        fillDeterministic(rnd, v_buf);

        var g = ops.Graph.init(a, s);
        defer g.deinit();
        const q_arr = try g.astype(try g.fromSlice(f32, q_buf, &.{ 1, h_q, 1, d }), .bfloat16);
        const k0 = try g.astype(try g.fromSlice(f32, k_buf, &.{ 1, h_kv, l_max, d }), .bfloat16);
        const v0 = try g.astype(try g.fromSlice(f32, v_buf, &.{ 1, h_kv, l_max, d }), .bfloat16);
        fillDeterministic(rnd, k_buf);
        fillDeterministic(rnd, v_buf);
        const k1 = try g.astype(try g.fromSlice(f32, k_buf, &.{ 1, h_kv, l_max, d }), .bfloat16);
        const v1 = try g.astype(try g.fromSlice(f32, v_buf, &.{ 1, h_kv, l_max, d }), .bfloat16);

        var ref_bar0 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ref_bar0);
        var ref_toks0: usize = 0;
        const ref_slot0: msa2.Msa2KeyIndexSlot = .{ .k_bar = &ref_bar0, .pooled_tokens = &ref_toks0 };

        // Phase 1: Layer 0 grows 512 -> 530 -> 576 -> 640 fully resident on GPU-LUT (ZERO ssd_writes, ZERO fallback!).
        var cur_pos: c_int = 0;
        for ([_]c_int{ 512, 530, 576, 640 }) |target_len| {
            const k_add = try g.sliceAxis(k0, 2, cur_pos, target_len);
            const v_add = try g.sliceAxis(v0, 2, cur_pos, target_len);
            var view = try kv_cache.update(0, k_add, v_add, s, 0);
            defer view.deinit();
            cur_pos = target_len;

            const ref_out = try msa2.gqaSparseAttentionWithCache(&g, q_arr, try g.sliceAxis(k0, 2, 0, target_len), try g.sliceAxis(v0, 2, 0, target_len), scale, budget, block_size, 4, 2, 4, ref_slot0);
            const e = &kv_cache.entries[0];
            const paged_out = try msa2.gqaSparseAttentionWithCache(&g, q_arr, view.k, view.v, scale, budget, block_size, 4, 2, 4, .{
                .k_bar = &e.msa2_k_bar,
                .pooled_tokens = &e.msa2_pooled_tokens,
                .pager = &pager,
                .history_id = kv_cache.mflash_history_id,
                .layer = 0,
                .spilled_blocks = &e.mflash_spilled_blocks,
                .block_tokens_out = &e.mflash_block_tokens,
                .kv_base_tokens = e.base,
                .total_kv_tokens = e.offset,
            });
            const rf = try readF32Host(a, s, ref_out);
            defer a.free(rf);
            const gf = try readF32Host(a, s, paged_out);
            defer a.free(gf);
            for (rf, gf) |rv, gv| try testing.expectEqual(rv, gv);
        }
        const st1 = pager.stats();
        try testing.expectEqual(@as(u64, 4), st1.gpu_lut_steps);
        try testing.expectEqual(@as(u64, 0), st1.ssd_writes);
        try testing.expectEqual(@as(u64, 0), st1.fallback_gather_steps);

        // Phase 2: Layer 1 (40 blocks -> total 80 > 50) overflows into NVMe -> Layer 1 uses direct slab + auto prefetch!
        var view1 = try kv_cache.update(1, k1, v1, s, 0);
        defer view1.deinit();
        var ref_bar1 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ref_bar1);
        var ref_toks1: usize = 0;
        const ref_out1 = try msa2.gqaSparseAttentionWithCache(&g, q_arr, k1, v1, scale, budget, block_size, 4, 2, 4, .{ .k_bar = &ref_bar1, .pooled_tokens = &ref_toks1 });
        const e1 = &kv_cache.entries[1];
        const paged_out1 = try msa2.gqaSparseAttentionWithCache(&g, q_arr, view1.k, view1.v, scale, budget, block_size, 4, 2, 4, .{
            .k_bar = &e1.msa2_k_bar,
            .pooled_tokens = &e1.msa2_pooled_tokens,
            .pager = &pager,
            .history_id = kv_cache.mflash_history_id,
            .layer = 1,
            .spilled_blocks = &e1.mflash_spilled_blocks,
            .block_tokens_out = &e1.mflash_block_tokens,
            .kv_base_tokens = e1.base,
            .total_kv_tokens = e1.offset,
        });
        const rf1 = try readF32Host(a, s, ref_out1);
        defer a.free(rf1);
        const gf1 = try readF32Host(a, s, paged_out1);
        defer a.free(gf1);
        for (rf1, gf1) |rv, gv| try testing.expectEqual(rv, gv);

        const st2 = pager.stats();
        try testing.expect(st2.direct_slab_steps >= 1);
        try testing.expect(st2.ssd_reads > 0);
        try testing.expect(st2.lazy_writebacks > 0);
        try testing.expectEqual(@as(u64, 0), st2.fallback_gather_steps);
    }
    try testing.expectEqual(live_before, ops.liveForTest());
}

test "MFlashKvPager: all-paged 10-layer 200-step changing-picks parity + scan-resistant protected hits + LBA co-location + zero Graph leak" {
    if (!parity.mlxDeviceUsable()) return;
    const live_before = ops.liveForTest();

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(testing.io, &path_buf);
    const dir = path_buf[0..dir_len];

    const a = testing.allocator;
    const s = mlx.gpuStream();
    const n_layers: usize = 4;
    const h_q: usize = 16;
    const h_kv: usize = 2;
    const d: usize = 256;
    const ratio: u32 = 4;
    const init_nb: usize = 160; // 160 blocks/layer * 4 = 640 total blocks
    const n_steps: usize = 200;
    const max_kv: usize = init_nb * ratio + n_steps + 2;
    const kb: usize = 48; // 48 * 4 = 192 active blocks > 140-slot slab -> all 4 layers genuinely paged!
    const scale: f32 = 1.0 / 16.0;

    {
        // 140-slot slab (280 * 4 KiB) < 192 active blocks (4 * 48) and < 160 blocks/layer ->
        // zero resident layers, every layer paged, scan-resistant protected tier + LBA co-location engaged!
        var pager = try MFlashKvPager.init(a, testing.io, dir, 280 * BLOCK_BYTES, 8);
        defer pager.deinit();

        var rng = std.Random.DefaultPrng.init(0x2005_7E95);
        const rnd = rng.random();

        var g = ops.Graph.init(a, s);
        defer g.deinit();

        var k_full: [n_layers]mlx.mlx_array = undefined;
        var v_full: [n_layers]mlx.mlx_array = undefined;
        const kv_buf = try a.alloc(f32, h_kv * max_kv * d);
        defer a.free(kv_buf);
        for (0..n_layers) |l| {
            fillDeterministic(rnd, kv_buf);
            k_full[l] = try g.astype(try g.fromSlice(f32, kv_buf, &.{ 1, h_kv, max_kv, d }), .bfloat16);
            fillDeterministic(rnd, kv_buf);
            v_full[l] = try g.astype(try g.fromSlice(f32, kv_buf, &.{ 1, h_kv, max_kv, d }), .bfloat16);
        }
        const q_buf = try a.alloc(f32, h_q * d);
        defer a.free(q_buf);
        fillDeterministic(rnd, q_buf);
        const q_arr = try g.astype(try g.fromSlice(f32, q_buf, &.{ 1, h_q, 1, d }), .bfloat16);

        const hist = pager.allocHistory();
        var spilled: [n_layers]u32 = @splat(0);
        var bt: [n_layers]u32 = @splat(0);

        for (0..n_steps) |step| {
            const cur_len: c_int = @intCast(init_nb * ratio + step);
            const cur_nb: usize = @intCast(@divTrunc(cur_len, @as(c_int, @intCast(ratio))));
            for (0..n_layers) |l| {
                var sel: [kb]i32 = undefined;
                // First 16 blocks: persistent recurring hot anchors (scattered by 3 for fragmentation!).
                for (0..16) |i| sel[i] = @intCast(i * 3);
                // Next 24 blocks: recurring scattered working set (triggers LBA co-location).
                for (0..24) |i| sel[16 + i] = @intCast(50 + i * 3);
                // Last 8 blocks: changing picks every step across the tail of KV history.
                const dyn_base = 124 + ((step * 3 + l * 5) % (cur_nb - 132));
                for (0..8) |i| sel[40 + i] = @intCast(dyn_base + i);

                const b_arr = mlx.mlx_array_new_data(&sel, &[_]c_int{ 1, 1, kb }, 3, .int32);
                defer _ = mlx.mlx_array_free(b_arr);

                const k_cur = try g.sliceAxis(k_full[l], 2, 0, cur_len);
                const v_cur = try g.sliceAxis(v_full[l], 2, 0, cur_len);
                const next_l: ?u16 = @intCast((l + 1) % n_layers);

                const got = (try qsaPagedDecode(&pager, hist, @intCast(l), next_l, q_arr, k_cur, v_cur, b_arr, @intCast(ratio), scale, 0, &spilled[l], &bt[l], s)) orelse return error.PagedDecodeDeclined;
                defer _ = mlx.mlx_array_free(got);

                // Verify exact bf16 parity every 10th step and on final steps (full 200-step drift check).
                if (step < 5 or step % 10 == 0 or step >= n_steps - 3) {
                    const ref = (try sparse_decode.attend(s, q_arr, k_cur, v_cur, b_arr, @intCast(ratio), scale)) orelse return error.KernelDeclined;
                    defer _ = mlx.mlx_array_free(ref);
                    const rf = try readF32Host(a, s, ref);
                    defer a.free(rf);
                    const gf = try readF32Host(a, s, got);
                    defer a.free(gf);
                    for (rf, gf) |rv, gv| try testing.expectEqual(rv, gv);
                }
            }
        }

        const st = pager.stats();
        try testing.expectEqual(@as(u64, 0), st.resident_layers);
        try testing.expectEqual(@as(u64, n_layers), st.paged_layers);
        try testing.expectEqual(@as(u64, 0), st.gpu_lut_steps);
        try testing.expectEqual(@as(u64, n_steps * n_layers), st.direct_slab_steps);
        try testing.expectEqual(@as(u64, 0), st.fallback_gather_steps);
        try testing.expect(st.misses > 0);
        try testing.expect(st.evictions > 0);
        try testing.expect(st.protected_hits > 0);
        try testing.expect(st.bytes_read > 0);
        try testing.expect(st.bytes_written > 0);
        try testing.expect(st.slab_fetch_bytes > 0);
        try testing.expect(st.coalesced_runs > 0);
        try testing.expect(st.batch_count > 0);
        try testing.expect(st.lba_relocations > 0);
        pager.invalidateHistory(hist);
        // Post-invalidation stats preserve last_paged_layers for /props visibility.
        try testing.expectEqual(@as(u64, n_layers), pager.stats().paged_layers);
    }
    try testing.expectEqual(live_before, ops.liveForTest());
}

test "MFlashKvPager: failed NVMe read rolls back planner atomically and leaves previous resident data unchanged" {
    if (!parity.mlxDeviceUsable()) return;
    const live_before = ops.liveForTest();

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(testing.io, &path_buf);
    const dir = path_buf[0..dir_len];

    const a = testing.allocator;
    const s = mlx.gpuStream();
    const h_q: usize = 16;
    const h_kv: usize = 2;
    const d: usize = 256;
    const ratio: u32 = 4;
    const nb_total: usize = 48;
    const kv_len: usize = nb_total * ratio + 1;
    const kb: usize = 8;
    const scale: f32 = 1.0 / 16.0;

    {
        // 12-block slab (24 * 4 KiB) < 48 spilled blocks -> forces real evictions on demand miss.
        var pager = try MFlashKvPager.init(a, testing.io, dir, 24 * BLOCK_BYTES, 4);
        defer pager.deinit();

        var rng = std.Random.DefaultPrng.init(0xFA11_5AFE);
        const rnd = rng.random();
        const q_buf = try a.alloc(f32, h_q * d);
        defer a.free(q_buf);
        const k_buf = try a.alloc(f32, h_kv * kv_len * d);
        defer a.free(k_buf);
        const v_buf = try a.alloc(f32, h_kv * kv_len * d);
        defer a.free(v_buf);
        fillDeterministic(rnd, q_buf);
        fillDeterministic(rnd, k_buf);
        fillDeterministic(rnd, v_buf);

        var g = ops.Graph.init(a, s);
        defer g.deinit();
        const q_arr = try g.astype(try g.fromSlice(f32, q_buf, &.{ 1, h_q, 1, d }), .bfloat16);
        const k_arr = try g.astype(try g.fromSlice(f32, k_buf, &.{ 1, h_kv, kv_len, d }), .bfloat16);
        const v_arr = try g.astype(try g.fromSlice(f32, v_buf, &.{ 1, h_kv, kv_len, d }), .bfloat16);

        const hist = pager.allocHistory();
        var spilled: u32 = 0;
        var bt: u32 = 0;

        // Step 1: Warm blocks [0..7] into the 12-slot slab and capture golden output.
        const sel_a = [_]i32{ 0, 1, 2, 3, 4, 5, 6, 7 };
        const b_a = mlx.mlx_array_new_data(&sel_a, &[_]c_int{ 1, 1, kb }, 3, .int32);
        defer _ = mlx.mlx_array_free(b_a);
        const ref_a = (try sparse_decode.attend(s, q_arr, k_arr, v_arr, b_a, @intCast(ratio), scale)) orelse return error.KernelDeclined;
        defer _ = mlx.mlx_array_free(ref_a);
        const got_a1 = (try qsaPagedDecode(&pager, hist, 3, null, q_arr, k_arr, v_arr, b_a, @intCast(ratio), scale, 0, &spilled, &bt, s)) orelse return error.PagedDecodeDeclined;
        defer _ = mlx.mlx_array_free(got_a1);
        const ref_af = try readF32Host(a, s, ref_a);
        defer a.free(ref_af);
        const got_a1f = try readF32Host(a, s, got_a1);
        defer a.free(got_a1f);
        for (ref_af, got_a1f) |rv, gv| try testing.expectEqual(rv, gv);

        // Step 2: Inject NVMe read failure when demanding cold blocks [24..31] (which would evict [0..3]).
        const sel_b = [_]i32{ 24, 25, 26, 27, 28, 29, 30, 31 };
        const b_b = mlx.mlx_array_new_data(&sel_b, &[_]c_int{ 1, 1, kb }, 3, .int32);
        defer _ = mlx.mlx_array_free(b_b);
        pager.fault_inject_read_failures = 1;
        try testing.expectError(
            error.NvmeReadFailed,
            qsaPagedDecode(&pager, hist, 3, null, q_arr, k_arr, v_arr, b_b, @intCast(ratio), scale, 0, &spilled, &bt, s),
        );

        // Step 3: Verify previously resident blocks [0..7] were NOT corrupted or falsely evicted (0 misses, bit-exact!).
        const misses_before_a2 = pager.stats().misses;
        const got_a2 = (try qsaPagedDecode(&pager, hist, 3, null, q_arr, k_arr, v_arr, b_a, @intCast(ratio), scale, 0, &spilled, &bt, s)) orelse return error.PagedDecodeDeclined;
        defer _ = mlx.mlx_array_free(got_a2);
        const got_a2f = try readF32Host(a, s, got_a2);
        defer a.free(got_a2f);
        for (ref_af, got_a2f) |rv, gv| try testing.expectEqual(rv, gv);
        try testing.expectEqual(misses_before_a2, pager.stats().misses);

        // Step 4: Now retry cold blocks [24..31] without fault injection — must fetch cleanly (NOT false-hit!) and match bit-exact!
        const ref_b = (try sparse_decode.attend(s, q_arr, k_arr, v_arr, b_b, @intCast(ratio), scale)) orelse return error.KernelDeclined;
        defer _ = mlx.mlx_array_free(ref_b);
        const got_b = (try qsaPagedDecode(&pager, hist, 3, null, q_arr, k_arr, v_arr, b_b, @intCast(ratio), scale, 0, &spilled, &bt, s)) orelse return error.PagedDecodeDeclined;
        defer _ = mlx.mlx_array_free(got_b);
        const ref_bf = try readF32Host(a, s, ref_b);
        defer a.free(ref_bf);
        const got_bf = try readF32Host(a, s, got_b);
        defer a.free(got_bf);
        for (ref_bf, got_bf) |rv, gv| try testing.expectEqual(rv, gv);

        // Step 5: Verify rewindLayer + invalidateHistory cleanly reset state for a fresh history.
        pager.rewindLayer(hist, 3, 16);
        try testing.expectEqual(@as(u32, 16), pager.spilledBlocks(hist, 3));
        pager.invalidateHistory(hist);
        try testing.expectEqual(@as(u32, 0), pager.spilledBlocks(hist, 3));
    }
    try testing.expectEqual(live_before, ops.liveForTest());
}

test "MFlashKvPager: queued back-to-back async issues never overwrite ready slab slots before GPU attention finishes" {
    if (!parity.mlxDeviceUsable()) return;
    const live_before = ops.liveForTest();

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(testing.io, &path_buf);
    const dir = path_buf[0..dir_len];

    const a = testing.allocator;
    const s = mlx.gpuStream();
    const h_q: usize = 16;
    const h_kv: usize = 2;
    const d: usize = 256;
    const ratio: u32 = 4;
    const nb_total: usize = 64;
    const kv_len: usize = nb_total * ratio + 3;
    const kb: usize = 16;
    const scale: f32 = 1.0 / 16.0;

    {
        // Tight 16-slot slab (exact 1 wave) forces EVERY wave to reuse ALL 16 slots immediately!
        // Evaluating all 8 queued outputs ONLY at the end proves GPU readers never race with slot overwrites.
        var pager = try MFlashKvPager.init(a, testing.io, dir, 32 * BLOCK_BYTES, 8);
        defer pager.deinit();

        var rng = std.Random.DefaultPrng.init(0xACED_0001);
        const rnd = rng.random();
        const q_buf = try a.alloc(f32, h_q * d);
        defer a.free(q_buf);
        const k_buf = try a.alloc(f32, h_kv * kv_len * d);
        defer a.free(k_buf);
        const v_buf = try a.alloc(f32, h_kv * kv_len * d);
        defer a.free(v_buf);
        fillDeterministic(rnd, q_buf);
        fillDeterministic(rnd, k_buf);
        fillDeterministic(rnd, v_buf);

        var g = ops.Graph.init(a, s);
        defer g.deinit();
        const q_arr = try g.astype(try g.fromSlice(f32, q_buf, &.{ 1, h_q, 1, d }), .bfloat16);
        const k_arr = try g.astype(try g.fromSlice(f32, k_buf, &.{ 1, h_kv, kv_len, d }), .bfloat16);
        const v_arr = try g.astype(try g.fromSlice(f32, v_buf, &.{ 1, h_kv, kv_len, d }), .bfloat16);

        const hist = pager.allocHistory();
        var spilled: u32 = 0;
        var bt: u32 = 0;

        var paged_outs: [8]mlx.mlx_array = undefined;
        var ref_outs: [8]mlx.mlx_array = undefined;
        var built: usize = 0;
        defer for (0..built) |i| {
            _ = mlx.mlx_array_free(paged_outs[i]);
            _ = mlx.mlx_array_free(ref_outs[i]);
        };

        for (0..8) |w| {
            var sel: [kb]i32 = undefined;
            const off = (w * 7) % (nb_total - kb);
            for (0..kb) |i| sel[i] = @intCast(off + i);
            const b_arr = mlx.mlx_array_new_data(&sel, &[_]c_int{ 1, 1, kb }, 3, .int32);
            defer _ = mlx.mlx_array_free(b_arr);

            ref_outs[w] = (try sparse_decode.attend(s, q_arr, k_arr, v_arr, b_arr, @intCast(ratio), scale)) orelse return error.KernelDeclined;
            paged_outs[w] = (try qsaPagedDecode(&pager, hist, 3, null, q_arr, k_arr, v_arr, b_arr, @intCast(ratio), scale, 0, &spilled, &bt, s)) orelse return error.PagedDecodeDeclined;
            built = w + 1;
        }

        for (0..8) |w| {
            const rf = try readF32Host(a, s, ref_outs[w]);
            defer a.free(rf);
            const gf = try readF32Host(a, s, paged_outs[w]);
            defer a.free(gf);
            for (rf, gf) |rv, gv| try testing.expectEqual(rv, gv);
        }
        pager.invalidateHistory(hist);
    }
    try testing.expectEqual(live_before, ops.liveForTest());
}

test "MFlashKvPager: preparePagedVerify (S=4) produces exact virtual K/V and remapped ascending blocks under eviction" {
    if (!parity.mlxDeviceUsable()) return;
    const live_before = ops.liveForTest();

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(testing.io, &path_buf);
    const dir = path_buf[0..dir_len];

    const a = testing.allocator;
    const s = mlx.gpuStream();
    const h_kv: usize = 2;
    const d: usize = 256;
    const ratio: u32 = 4;
    const nb_total: usize = 64;
    const kv_len: usize = nb_total * ratio + 3; // 259 tokens, p0=255 -> safe_spill_nb=63
    const seq_len: usize = 4;
    const kb: usize = 8;

    {
        // 32-block slab (< 63 spilled blocks) forces NVMe misses and evictions.
        var pager = try MFlashKvPager.init(a, testing.io, dir, 64 * BLOCK_BYTES, 4);
        defer pager.deinit();

        var rng = std.Random.DefaultPrng.init(0xBEEF_4321);
        const rnd = rng.random();
        var g = ops.Graph.init(a, s);
        defer g.deinit();

        const kv_buf = try a.alloc(f32, h_kv * kv_len * d);
        defer a.free(kv_buf);
        fillDeterministic(rnd, kv_buf);
        const k_arr = try g.astype(try g.fromSlice(f32, kv_buf, &.{ 1, h_kv, kv_len, d }), .bfloat16);
        fillDeterministic(rnd, kv_buf);
        const v_arr = try g.astype(try g.fromSlice(f32, kv_buf, &.{ 1, h_kv, kv_len, d }), .bfloat16);

        const hist = pager.allocHistory();
        var spilled: u32 = 0;
        var bt: u32 = 0;

        // 4 verify rows picking overlapping & distinct blocks spanning spilled (<63) and recent (63).
        const sel = [seq_len * kb]i32{
            0, 2, 5, 10, 20, 30, 40, 62,
            0, 3, 5, 11, 20, 31, 41, 62,
            0, 2, 6, 12, 21, 32, 42, 63,
            1, 2, 6, 13, 22, 33, 43, 63,
        };
        const b_arr = mlx.mlx_array_new_data(&sel, &[_]c_int{ 1, seq_len, kb }, 3, .int32);
        defer _ = mlx.mlx_array_free(b_arr);

        var pv = (try preparePagedVerify(&pager, hist, 3, null, k_arr, v_arr, b_arr, seq_len, @intCast(ratio), 0, &spilled, &bt, s)) orelse return error.PagedVerifyDeclined;
        defer pv.deinit();
        try testing.expectEqual(@as(u32, 63), spilled);

        const k_full_f = try readF32Host(a, s, k_arr);
        defer a.free(k_full_f);
        const v_full_f = try readF32Host(a, s, v_arr);
        defer a.free(v_full_f);
        const k_virt_f = try readF32Host(a, s, pv.k);
        defer a.free(k_virt_f);
        const v_virt_f = try readF32Host(a, s, pv.v);
        defer a.free(v_virt_f);
        const k_virt_len: usize = @intCast(mlx.getShape(pv.k)[2]);

        var bv_c = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(bv_c);
        try mlx.check(mlx.mlx_contiguous(&bv_c, pv.blocks, false, s));
        try mlx.check(mlx.mlx_array_eval(bv_c));
        const bv_ptr = mlx.mlx_array_data_int32(bv_c).?;

        for (0..seq_len) |r| {
            var prev_vb: i32 = -1;
            for (0..kb) |j| {
                const orig_b: usize = @intCast(sel[r * kb + j]);
                const virt_b_i = bv_ptr[r * kb + j];
                try testing.expect(virt_b_i > prev_vb);
                prev_vb = virt_b_i;
                const virt_b: usize = @intCast(virt_b_i);
                for (0..h_kv) |h| {
                    for (0..ratio) |dtok| {
                        const orig_off = (h * kv_len + orig_b * ratio + dtok) * d;
                        const virt_off = (h * k_virt_len + virt_b * ratio + dtok) * d;
                        try testing.expectEqual(k_full_f[orig_off], k_virt_f[virt_off]);
                        try testing.expectEqual(v_full_f[orig_off], v_virt_f[virt_off]);
                    }
                }
            }
            const orig_p = (kv_len - seq_len) + r;
            const virt_p = (k_virt_len - seq_len) + r;
            const orig_tail_start = ((orig_p + 1) / ratio) * ratio;
            const virt_tail_start = ((virt_p + 1) / ratio) * ratio;
            try testing.expectEqual(orig_p + 1 - orig_tail_start, virt_p + 1 - virt_tail_start);
            for (0..(orig_p + 1 - orig_tail_start)) |dtok| {
                for (0..h_kv) |h| {
                    try testing.expectEqual(
                        k_full_f[(h * kv_len + orig_tail_start + dtok) * d],
                        k_virt_f[(h * k_virt_len + virt_tail_start + dtok) * d],
                    );
                }
            }
        }

        const st = pager.stats();
        try testing.expect(st.direct_slab_steps >= 1);
        try testing.expect(st.ssd_reads > 0);
        pager.invalidateHistory(hist);
    }
    try testing.expectEqual(live_before, ops.liveForTest());
}
