//! Exact pure-BF16 QSA SSD KV-offload controller, dense extent tracking, and `SsdPrefix` chaining.

const std = @import("std");
const builtin = @import("builtin");
const mlx = @import("../../mlx/ffi.zig");
const kv_view = @import("../blocks/attention/kv_view.zig");
const cache_mod = @import("cache.zig");
const os_mutex = @import("../util/os_mutex.zig");
const shared_mod = @import("../util/shared.zig");
const system_mod = @import("../util/system.zig");
const io = @import("qsa_ssd_io.zig");
const ssd_ops = @import("qsa_ssd_ops.zig");

const KVCacheEntry = cache_mod.KVCacheEntry;
pub const MAX_SLOTS: usize = 64;
const MAX_PREFIX_CHAIN: u32 = 16;

pub const MIN_FREE_DISK_BYTES = io.MIN_FREE_DISK_BYTES;
pub const willSpillLayer = ssd_ops.willSpillLayer;
pub const pendingSpillBytes = ssd_ops.pendingSpillBytes;
pub const hasSpillDiskRoom = ssd_ops.hasSpillDiskRoom;
pub const hasSpillDiskRoomWithFloor = ssd_ops.hasSpillDiskRoomWithFloor;
pub const maybeSpillLayer = ssd_ops.maybeSpillLayer;
pub const maybeSpillLayerWithFloor = ssd_ops.maybeSpillLayerWithFloor;
pub const spillReadyLayers = ssd_ops.spillReadyLayers;

/// Rejects `--kv-offload-ssd` when combined with `--kv-quant` (issue #2082).
pub fn validateKvQuantCompat(offload_enabled: bool, kv_quant_enabled: bool) !void {
    if (offload_enabled and kv_quant_enabled) return error.KvOffloadIncompatibleWithQuant;
}

/// Verifies that an unlinked `O_EXCL`/`0600` spill file can be created in `dir_path`.
pub fn probeSpillDir(dir_path: []const u8) !void {
    const fd = try io.openSpillFile(dir_path, &cli().temp_seq);
    io.closeFd(fd);
}

/// Validates `--kv-offload-ssd` spill directory availability at CLI startup before serving.
pub fn validateStartup() !void {
    if (!cli().enabled) return;
    try probeSpillDir(cli().dir());
}

/// Computes the automatic decode host-RAM block cache budget (MiB) from total system RAM.
/// Scales as `total_ram / 64` clamped to `[128, 1024]` MiB (128 MiB on 8 GB, 1024 MiB on >=64 GB).
pub fn defaultCacheMb(total_ram_bytes: u64) u32 {
    if (total_ram_bytes == 0) return 128;
    return @intCast(std.math.clamp(total_ram_bytes >> 26, @as(u64, 128), @as(u64, 1024)));
}

/// Computes the maximum block-ID gap coalesced into one contiguous `pread` for `block_bytes`.
pub fn readCoalesceMaxGap(block_bytes: usize) u32 {
    return @intCast(@max(@as(usize, 2), (64 * 1024) / @max(@as(usize, 1), block_bytes)));
}

pub const CacheTag = struct { hid: u64 = 0, layer: u32 = 0, blk: u32 = 0 };

/// Process-wide configuration and bounded decode-only host-RAM block cache for QSA SSD offload.
pub const CliConfig = struct {
    enabled: bool = false,
    tail_window: u32 = 4096,
    spill_min: u32 = 4096,
    temp_seq: std.atomic.Value(u64) = .init(0),
    next_history_id: std.atomic.Value(u64) = .init(1),
    cache_mu: os_mutex.Mutex = .{},
    cache_buf: []u8 = &.{},
    cache_tags: []CacheTag = &.{},
    cache_block_bytes: usize = 0,

    /// Returns the RAM-scaled decode host-RAM block cache budget in MiB (`128..1024`).
    pub fn effectiveCacheMb(self: *const CliConfig) u32 {
        _ = self;
        return defaultCacheMb(system_mod.getTotalMemBytes());
    }

    /// Returns the spill directory from `TMPDIR`, falling back to `/tmp`.
    pub fn dir(self: *const CliConfig) []const u8 {
        _ = self;
        if (comptime builtin.os.tag != .windows) {
            if (std.c.getenv("TMPDIR")) |raw| {
                const s = std.mem.trimEnd(u8, std.mem.sliceTo(raw, 0), "/");
                if (s.len > 0) return s;
            }
        }
        return "/tmp";
    }

    /// Returns the power-of-two slot count for a `mb`-MiB host cache with `block_bytes` blocks.
    pub fn cacheCapacityFor(mb: u32, block_bytes: usize) usize {
        if (mb == 0 or block_bytes == 0) return 0;
        const raw = (@as(usize, mb) << 20) / block_bytes;
        if (raw == 0) return 0;
        return @as(usize, 1) << @intCast(std.math.log2_int(usize, raw));
    }

    /// Maps `tag` to a slot index in `self.cache_tags`.
    pub fn cacheSlot(self: *const CliConfig, tag: CacheTag) usize {
        var h = tag.hid *% 0x9e3779b97f4a7c15;
        h ^= @as(u64, tag.layer) *% 0xbf58476d1ce4e5b9;
        h ^= @as(u64, tag.blk) *% 0x94d049bb133111eb;
        return @intCast((h ^ (h >> 32)) & (self.cache_tags.len - 1));
    }

    fn freeCacheLocked(self: *CliConfig) void {
        if (self.cache_buf.len > 0) std.heap.page_allocator.free(self.cache_buf);
        if (self.cache_tags.len > 0) std.heap.c_allocator.free(self.cache_tags);
        self.cache_buf = &.{};
        self.cache_tags = &.{};
        self.cache_block_bytes = 0;
    }

    /// Allocates or resizes the decode host block cache under `self.cache_mu`.
    pub fn ensureCacheLocked(self: *CliConfig, block_bytes: usize) bool {
        const cap = cacheCapacityFor(self.effectiveCacheMb(), block_bytes);
        if (cap == 0) {
            self.freeCacheLocked();
            return false;
        }
        if (self.cache_tags.len == cap and self.cache_block_bytes == block_bytes) return true;
        self.freeCacheLocked();
        self.cache_buf = std.heap.page_allocator.alloc(u8, cap * block_bytes) catch return false;
        self.cache_tags = std.heap.c_allocator.alloc(CacheTag, cap) catch {
            self.freeCacheLocked();
            return false;
        };
        @memset(self.cache_tags, .{});
        self.cache_block_bytes = block_bytes;
        return true;
    }

    /// Releases the shared decode host-RAM block cache.
    pub fn releaseCache(self: *CliConfig) void {
        self.cache_mu.lock();
        defer self.cache_mu.unlock();
        self.freeCacheLocked();
    }
};

/// Shared cell registered in `shared_all.zig` so all units share one `CliConfig`.
pub const cli_shared = shared_mod.Shared(CliConfig, "qsa_ssd_offload_cli", .{}, @This());

/// Returns the process-wide QSA SSD offload configuration cell.
pub inline fn cli() *CliConfig {
    return cli_shared.get();
}

/// One densely packed contiguous block range written at `file_off` (16 KiB-aligned).
pub const Extent = struct {
    first_blk: u32,
    n_blocks: u32,
    file_off: u64,
};

/// Per-layer spill geometry, spilled block count, and slice range in `SsdPrefix.extents`.
pub const LayerState = struct {
    ratio: u32 = 0,
    h_kv: u32 = 0,
    head_dim: u32 = 0,
    spilled_blocks: u32 = 0,
    ext_start: u32 = 0,
    ext_len: u32 = 0,
};

/// Reference-counted immutable SSD snapshot owned by prefix-cache entries and chained sessions.
pub const SsdPrefix = struct {
    allocator: std.mem.Allocator,
    refs: std.atomic.Value(u32),
    fd: c_int,
    parent: ?*SsdPrefix,
    chain_depth: u32,
    layers: []LayerState,
    extents: []Extent,

    /// Increments the reference count and returns `self`.
    pub fn retain(self: *SsdPrefix) *SsdPrefix {
        _ = self.refs.fetchAdd(1, .acq_rel);
        return self;
    }

    /// Decrements the reference count and closes the owned spill fd on the last release.
    pub fn release(self: *SsdPrefix) void {
        if (self.refs.fetchSub(1, .acq_rel) != 1) return;
        io.closeFd(self.fd);
        self.allocator.free(self.extents);
        self.allocator.free(self.layers);
        if (self.parent) |p| p.release();
        self.allocator.destroy(self);
    }
};

/// Compact gathered KV view and remapped block indices returned by `QsaSsdOffload.gatherCompact`.
/// Owns `blocks`, `view.prefix_k`, `view.prefix_v`, and (when `view.owned`) `view.k`/`view.v`.
pub const CompactView = struct {
    view: kv_view.DenseKVView,
    blocks: mlx.mlx_array,

    /// Releases all owned `mlx_array` handles inside `self`.
    pub fn deinit(self: *CompactView) void {
        self.view.deinit();
        io.freeArrs(&.{ self.blocks, self.view.prefix_k, self.view.prefix_v });
        self.view.prefix_k = .{ .ctx = null };
        self.view.prefix_v = .{ .ctx = null };
        self.blocks = .{ .ctx = null };
    }
};

const BlockLoc = struct { fd: c_int, file_off: u64, avail: u32 };

fn findExtent(exts: []const Extent, blk: u32, fd: c_int, bb: usize) ?BlockLoc {
    var lo: usize = 0;
    var hi: usize = exts.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        const e = exts[mid];
        if (blk < e.first_blk) {
            hi = mid;
        } else if (blk >= e.first_blk + e.n_blocks) {
            lo = mid + 1;
        } else {
            const rel = blk - e.first_blk;
            return .{
                .fd = fd,
                .file_off = e.file_off + @as(u64, rel) * bb,
                .avail = e.n_blocks - rel,
            };
        }
    }
    return null;
}

/// Per-slot QSA SSD KV-offload controller managing densely packed spills, snapshots, and gathers.
pub const QsaSsdOffload = struct {
    allocator: std.mem.Allocator,
    mu: os_mutex.Mutex = .{},
    fd: c_int = -1,
    file_end: u64 = 0,
    parent: ?*SsdPrefix = null,
    history_id: u64 = 0,
    layers: []LayerState,
    layer_extents: []std.ArrayListUnmanaged(Extent),
    dec_buf: []u8 = &.{},
    logged_engaged: bool = false,

    /// Allocates a new offload controller for `num_layers` transformer layers.
    pub fn init(allocator: std.mem.Allocator, num_layers: usize) !*QsaSsdOffload {
        const self = try allocator.create(QsaSsdOffload);
        errdefer allocator.destroy(self);
        const layers = try allocator.alloc(LayerState, num_layers);
        errdefer allocator.free(layers);
        @memset(layers, .{});
        const layer_extents = try allocator.alloc(std.ArrayListUnmanaged(Extent), num_layers);
        @memset(layer_extents, .empty);
        self.* = .{
            .allocator = allocator,
            .history_id = cli().next_history_id.fetchAdd(1, .monotonic),
            .layers = layers,
            .layer_extents = layer_extents,
        };
        return self;
    }

    fn clearState(self: *QsaSsdOffload, free_all: bool) void {
        if (self.fd >= 0) {
            io.closeFd(self.fd);
            self.fd = -1;
        }
        self.file_end = 0;
        if (self.parent) |p| {
            p.release();
            self.parent = null;
        }
        @memset(self.layers, .{});
        for (self.layer_extents) |*le| {
            if (free_all) le.deinit(self.allocator) else le.clearRetainingCapacity();
        }
        if (free_all and self.dec_buf.len > 0) {
            std.heap.page_allocator.free(self.dec_buf);
            self.dec_buf = &.{};
        }
    }

    /// Drains async writes, closes the spill file, and frees all resources.
    pub fn deinit(self: *QsaSsdOffload) void {
        self.mu.lock();
        self.clearState(true);
        self.mu.unlock();
        self.allocator.free(self.layer_extents);
        self.allocator.free(self.layers);
        self.allocator.destroy(self);
    }

    /// Resets the slot for a new sequence and assigns a fresh `history_id`.
    pub fn reset(self: *QsaSsdOffload) void {
        self.mu.lock();
        defer self.mu.unlock();
        self.clearState(false);
        self.history_id = cli().next_history_id.fetchAdd(1, .monotonic);
    }

    /// Returns true if any layer currently has blocks spilled to SSD.
    pub fn hasAnySpill(self: *const QsaSsdOffload) bool {
        for (self.layers) |ls| {
            if (ls.spilled_blocks > 0) return true;
        }
        return false;
    }

    fn locateBlock(self: *const QsaSsdOffload, layer: usize, blk: u32, bb: usize) ?BlockLoc {
        if (blk >= self.layers[layer].spilled_blocks) return null;
        const p_end: u32 = if (self.parent) |p| p.layers[layer].spilled_blocks else 0;
        if (self.fd >= 0 and blk >= p_end) {
            return findExtent(self.layer_extents[layer].items, blk, self.fd, bb);
        }
        var cur = self.parent;
        while (cur) |p| {
            if (layer < p.layers.len and p.fd >= 0) {
                const pl = p.layers[layer];
                const exts = p.extents[pl.ext_start..][0..pl.ext_len];
                if (findExtent(exts, blk, p.fd, bb)) |loc| return loc;
            }
            cur = p.parent;
        }
        return null;
    }

    fn flattenToNewFd(
        self: *const QsaSsdOffload,
        snap_layers: []LayerState,
    ) !struct { fd: c_int, extents: []Extent } {
        const flat_fd = try io.openSpillFile(cli().dir(), &cli().temp_seq);
        errdefer io.closeFd(flat_fd);
        var active_layers: usize = 0;
        var total_bytes: u64 = 0;
        for (snap_layers) |sl| {
            if (sl.spilled_blocks == 0) continue;
            active_layers += 1;
            const bb: u64 = 2 * @as(u64, sl.h_kv) * @as(u64, sl.ratio) * sl.head_dim * 2;
            total_bytes +|= @as(u64, sl.spilled_blocks) *| bb;
        }
        const avail = io.availDiskBytes(flat_fd) orelse 0;
        if (!io.freeSpaceSufficient(avail, total_bytes, io.MIN_FREE_DISK_BYTES)) {
            return error.SsdOffloadLowDiskSpace;
        }
        const flat_exts = try self.allocator.alloc(Extent, active_layers);
        errdefer self.allocator.free(flat_exts);
        var tmp: []u8 = &.{};
        defer if (tmp.len > 0) std.heap.page_allocator.free(tmp);
        var flat_off: u64 = 0;
        var ext_idx: u32 = 0;
        for (snap_layers, 0..) |*sl, li| {
            sl.ext_start = ext_idx;
            sl.ext_len = 0;
            if (sl.spilled_blocks == 0) continue;
            const bb = 2 * @as(usize, sl.h_kv) * @as(usize, sl.ratio) * sl.head_dim * 2;
            const layer_start_off = flat_off;
            var blk: u32 = 0;
            while (blk < sl.spilled_blocks) {
                const loc = self.locateBlock(li, blk, bb) orelse return error.SsdOffloadReadFailed;
                const bytes = @as(usize, loc.avail) * bb;
                try io.ensurePageBuf(&tmp, bytes);
                if (!io.rwAll(false, loc.fd, tmp[0..bytes], loc.file_off)) {
                    return error.SsdOffloadReadFailed;
                }
                if (!io.rwAll(true, flat_fd, tmp[0..bytes], flat_off)) {
                    return error.SsdOffloadWriteFailed;
                }
                flat_off += bytes;
                blk += loc.avail;
            }
            flat_exts[ext_idx] = .{
                .first_blk = 0,
                .n_blocks = sl.spilled_blocks,
                .file_off = layer_start_off,
            };
            sl.ext_len = 1;
            ext_idx += 1;
        }
        return .{ .fd = flat_fd, .extents = flat_exts };
    }

    /// Captures an immutable refcounted `SsdPrefix` snapshot of all currently spilled blocks.
    pub fn createPrefixSnapshot(self: *QsaSsdOffload) !*SsdPrefix {
        self.mu.lock();
        defer self.mu.unlock();
        if (self.fd < 0 or self.file_end == 0) {
            if (self.fd >= 0) {
                io.closeFd(self.fd);
                self.fd = -1;
            }
            if (self.parent) |p| return p.retain();
            return error.SsdOffloadNoSpill;
        }
        const snap = try self.allocator.create(SsdPrefix);
        errdefer self.allocator.destroy(snap);
        const snap_layers = try self.allocator.dupe(LayerState, self.layers);
        errdefer self.allocator.free(snap_layers);
        const next_depth: u32 = if (self.parent) |p| p.chain_depth + 1 else 1;
        if (next_depth > MAX_PREFIX_CHAIN) {
            const flat = try self.flattenToNewFd(snap_layers);
            io.closeFd(self.fd);
            if (self.parent) |p| p.release();
            snap.* = .{
                .allocator = self.allocator,
                .refs = .init(2),
                .fd = flat.fd,
                .parent = null,
                .chain_depth = 1,
                .layers = snap_layers,
                .extents = flat.extents,
            };
        } else {
            var total_exts: usize = 0;
            for (self.layer_extents) |le| total_exts += le.items.len;
            const snap_exts = try self.allocator.alloc(Extent, total_exts);
            var pos: usize = 0;
            for (self.layer_extents, 0..) |le, li| {
                snap_layers[li].ext_start = @intCast(pos);
                snap_layers[li].ext_len = @intCast(le.items.len);
                @memcpy(snap_exts[pos..][0..le.items.len], le.items);
                pos += le.items.len;
            }
            snap.* = .{
                .allocator = self.allocator,
                .refs = .init(2),
                .fd = self.fd,
                .parent = self.parent,
                .chain_depth = next_depth,
                .layers = snap_layers,
                .extents = snap_exts,
            };
        }
        self.fd = -1;
        self.file_end = 0;
        for (self.layer_extents) |*le| le.clearRetainingCapacity();
        self.parent = snap;
        return snap;
    }

    /// Restores spilled metadata from `prefix` without duplicating SSD blocks.
    pub fn restorePrefix(self: *QsaSsdOffload, prefix: *SsdPrefix) void {
        self.reset();
        self.mu.lock();
        defer self.mu.unlock();
        self.parent = prefix.retain();
        const n = @min(self.layers.len, prefix.layers.len);
        @memcpy(self.layers[0..n], prefix.layers[0..n]);
    }

    /// Plans byte-budgeted coalesced contiguous `pread` runs for sorted `misses`.
    pub fn appendPlannedRuns(
        self: *QsaSsdOffload,
        layer: u32,
        misses: []const io.MissItem,
        bb: usize,
        runs: *std.ArrayListUnmanaged(io.ReadRun),
    ) !void {
        const max_gap = readCoalesceMaxGap(bb);
        var i: usize = 0;
        while (i < misses.len) {
            const first_blk = misses[i].blk_id;
            const loc = self.locateBlock(layer, first_blk, bb) orelse {
                return error.SsdOffloadReadFailed;
            };
            var last_blk = first_blk;
            const max_end = first_blk + loc.avail;
            var j = i + 1;
            while (j < misses.len) : (j += 1) {
                const nb = misses[j].blk_id;
                if (nb >= max_end or nb - last_blk > max_gap) break;
                last_blk = nb;
            }
            const run: io.ReadRun = .{
                .fd = loc.fd,
                .file_off = loc.file_off,
                .first_blk = first_blk,
                .n_blocks = last_blk - first_blk + 1,
                .m_start = @intCast(i),
                .m_end = @intCast(j),
            };
            try runs.append(self.allocator, run);
            i = j;
        }
    }

    /// Gathers cold blocks referenced by `blocks` from host cache / SSD and concatenates them
    /// ahead of the resident tail in `entry`, returning a caller-owned `CompactView`.
    pub fn gatherCompact(
        self: *QsaSsdOffload,
        entry: *const KVCacheEntry,
        layer: u32,
        blocks: mlx.mlx_array,
        ratio: u32,
        s: mlx.mlx_stream,
    ) !CompactView {
        return ssd_ops.gatherCompact(self, entry, layer, blocks, ratio, s);
    }
};
