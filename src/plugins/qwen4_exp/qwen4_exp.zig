//! Qwen3.8-Flash-Next (`model_type` qwen4_exp) host-side pieces: the hashed
//! n-gram embedding (PLE) id math and the mmapped quantized n-gram table.
//!
//! The 51B-parameter table (320M rows x 160) is never copied to the GPU:
//! a token touches 16 rows, so the rows are dequantized from the mmap on the
//! host and only the [T, 2560] result is sent, or (serial forwards, when the
//! working set fits it) a kernel reads the mapping in place (`ple_gpu.zig`).
//! Format: `ngram_table.bin` is a safetensors-format file holding one merged
//! affine table (`weight` U32 [R, dim*bits/32], `scales`/`biases` BF16
//! [R, dim/gs]) written by `tests/convert_qwen38_flash_next.py`, or one
//! merged RAW BF16 table (`weight` BF16 [R, dim], no scales/biases,
//! `"bits":"16"`) for bit-exact PLE lookups. An EXL3 pack names its own file
//! (`ngram_table.file`): `exl3_ngram_trellis` rows, K-bit MUL1 trellis rings
//! decoded on the host (`trellisRow`) plus a per-head bias its shards hold.

const std = @import("std");
const crt = @import("../../sdk/util/crt.zig");
const io_util = @import("../../sdk/util/io_util.zig");
const log = @import("../../sdk/util/log.zig");
const startup_work = @import("../../sdk/util/startup_work.zig");
const ple_gpu = @import("ple_gpu.zig");
const embedded_ple = @import("ple_table.zig");
const gguf = @import("../../sdk/quant/gguf/core.zig");
pub const EmbeddedSpec = embedded_ple.EmbeddedSpec;
pub const EmbeddedInfo = embedded_ple.EmbeddedInfo;
pub const inspectEmbedded = embedded_ple.inspectEmbedded;
pub const embeddedTensorName = embedded_ple.embeddedTensorName;

const SPLITMIX_GAMMA: u64 = 0x9E3779B97F4A7C15;
const SPLITMIX_M1: u64 = 0xBF58476D1CE4E5B9;
const SPLITMIX_M2: u64 = 0x94D049BB133111EB;
const PRIME_1: u64 = 10007;

fn splitmix64(v0: u64) u64 {
    var v = v0 +% SPLITMIX_GAMMA;
    v = (v ^ (v >> 30)) *% SPLITMIX_M1;
    v = (v ^ (v >> 27)) *% SPLITMIX_M2;
    return v ^ (v >> 31);
}

fn isPrime(v: u64) bool {
    if (v < 2) return false;
    if (v % 2 == 0) return v == 2;
    var d: u64 = 3;
    while (d * d <= v) : (d += 2) {
        if (v % d == 0) return false;
    }
    return true;
}

fn nthPrimeAfter(start: u64, count: u32) u64 {
    var p = start;
    for (0..count) |_| {
        p += 1;
        while (!isPrime(p)) p += 1;
    }
    return p;
}

/// Config-driven bounds; `model.validateQwen4Config` refuses a checkpoint past them at load.
pub const MAX_HEADS = embedded_ple.max_heads;
pub const MAX_NGRAM_SIZE = 8;

/// Everything `Qwen4ExpTextNGramEmbedding.__init__` derives from the config.
pub const NgramHash = struct {
    ngram_size: u32,
    heads_per_ngram: u32,
    n_heads: u32,
    eos: u32,
    multipliers: [8]i64,
    vocab: [MAX_HEADS]i64,
    offsets: [MAX_HEADS]i64,
    total_rows: u64,

    /// `ple_layer_index` is the PLE's ordinal among the config's injection points (0 for the
    /// one we support). Fallible: every bound writes a fixed array.
    pub fn init(unigram_vocab: u32, ngram_size: u32, heads_per_ngram: u32, vocab_base: u64, divisor: u64, seed: u64, ple_layer_index: u32, eos: u32) !NgramHash {
        if (ngram_size < 2 or ngram_size > MAX_NGRAM_SIZE) return error.InvalidQwen4NgramSize;
        if (heads_per_ngram == 0 or (ngram_size - 1) * heads_per_ngram > MAX_HEADS) {
            return error.InvalidQwen4NgramHeads;
        }
        if (divisor == 0 or vocab_base < 2) return error.InvalidQwen4NgramVocab;
        var h: NgramHash = .{
            .ngram_size = ngram_size,
            .heads_per_ngram = heads_per_ngram,
            .n_heads = (ngram_size - 1) * heads_per_ngram,
            .eos = eos,
            .multipliers = @splat(0),
            .vocab = @splat(0),
            .offsets = @splat(0),
            .total_rows = 0,
        };
        const max_long: u64 = (1 << 63) - 1;
        const half_bound: u64 = @max(1, (max_long / @max(unigram_vocab, 1)) / 2);
        const base_seed: u64 = seed +% PRIME_1 *% ple_layer_index;
        for (0..ngram_size) |i| {
            const v = base_seed +% SPLITMIX_GAMMA *% (@as(u64, i) + 1);
            h.multipliers[i] = @intCast(2 * (splitmix64(v) % half_bound) + 1);
        }
        var total: u64 = 0;
        for (0..h.n_heads) |i| {
            const global = ple_layer_index * h.n_heads + @as(u32, @intCast(i));
            const size = nthPrimeAfter(vocab_base - 1, global + 1);
            h.vocab[i] = @intCast(size);
            h.offsets[i] = @intCast(total);
            total += size;
        }
        h.total_rows = (total + divisor - 1) / divisor * divisor;
        return h;
    }

    /// A table serves the hash when it holds every row the hash reaches; a split pack pads it to `total_rows`.
    pub fn fitsTableRows(self: *const NgramHash, rows: u64) bool {
        const reach: u64 = @intCast(self.offsets[self.n_heads - 1] + self.vocab[self.n_heads - 1]);
        return rows >= reach and rows <= self.total_rows;
    }

    /// Row ids for `ids`, given the (ngram_size-1) tokens that precede them
    /// (`eos` for a fresh sequence). `out` is `[ids.len][n_heads]` row-major.
    /// Mirrors `_shift_right_ignore_eos` + the mixed-id hash: a shifted token
    /// is `eos` when the shift crosses the most recent eos before it.
    pub fn rowIds(self: *const NgramHash, prev: []const u32, ids: []const u32, out: []i64) void {
        const ctx: usize = self.ngram_size - 1;
        std.debug.assert(prev.len == ctx and out.len == ids.len * self.n_heads);
        var last_eos: i64 = -1;
        var t: usize = 0;
        while (t < ctx + ids.len) : (t += 1) {
            const tok = tokAt(prev, ids, t);
            if (t >= ctx) {
                const seg_pos: i64 = @as(i64, @intCast(t)) - (last_eos + 1);
                var mixed: i64 = @as(i64, tok) *% self.multipliers[0];
                const row = out[(t - ctx) * self.n_heads ..][0..self.n_heads];
                var n: usize = 2;
                var pos: usize = 1;
                while (n <= self.ngram_size) : (n += 1) {
                    while (pos < n) : (pos += 1) {
                        const shifted: u32 = if (seg_pos >= @as(i64, @intCast(pos)) and t >= pos) tokAt(prev, ids, t - pos) else self.eos;
                        mixed ^= @as(i64, shifted) *% self.multipliers[pos];
                    }
                    const h0 = (n - 2) * self.heads_per_ngram;
                    for (h0..h0 + self.heads_per_ngram) |h| {
                        row[h] = @mod(mixed, self.vocab[h]) + self.offsets[h];
                    }
                }
            }
            if (tok == self.eos) last_eos = @intCast(t);
        }
    }

    fn tokAt(prev: []const u32, ids: []const u32, i: usize) u32 {
        return if (i < prev.len) prev[i] else ids[i - prev.len];
    }
};

/// The merged quantized table, mmapped read-only.
pub var warm_override: ?bool = null;

fn warmEnabled() bool {
    return warm_override orelse true;
}

/// Process-wide under `-Dunits` (sdk/util/shared.zig): one copy in the host.
const WarmState = struct {
    /// What the background page-cache warm has read so far, and the table's total size. Published
    /// by the warm thread, read lock-free by metrics and `/props`; zero when nothing is warming.
    live_warm_bytes: std.atomic.Value(u64) = .init(0),
    live_warm_total: std.atomic.Value(u64) = .init(0),
    /// Table bytes the page cache holds right now (`mincore`), sampled when the warm ends and at
    /// most once a minute after that: the warm's completion says nothing about what stayed.
    live_resident_bytes: std.atomic.Value(u64) = .init(0),
    resident_at_ns: std.atomic.Value(u64) = .init(0),
    /// The open table a probe reads, under `probe_mu` so `close` cannot unmap beneath it.
    probe_mu: std.Io.Mutex = .init,
    table: ?*const NgramTable = null,
};
pub const warm_shared = @import("../../sdk/util/shared.zig").Shared(WarmState, "qwen4_warm", .{}, @This());
pub inline fn warmBytes() *WarmState {
    return warm_shared.get();
}

const RESIDENT_REFRESH_NS: u64 = 60 * std.time.ns_per_s;

fn bootNs(io: std.Io) u64 {
    return @intCast(std.Io.Timestamp.now(io, .boot).nanoseconds);
}

/// Re-samples `live_resident_bytes` when the last sample is a minute old; `/props` calls it.
pub fn refreshResident() void {
    const w = warmBytes();
    const io = std.Io.Threaded.global_single_threaded.io();
    const now = bootNs(io);
    if (now - w.resident_at_ns.load(.acquire) < RESIDENT_REFRESH_NS) return;
    w.probe_mu.lockUncancelable(io);
    defer w.probe_mu.unlock(io);
    const t = w.table orelse return;
    w.live_resident_bytes.store(t.residentBytes(), .release);
    w.resident_at_ns.store(now, .release);
}
const empty_embedded_map: [0]u8 align(std.heap.page_size_min) = .{};

/// A progress line at each 8 GB step or after 10 s of silence, never twice per step. Pure.
pub const WARM_LOG_BYTES: u64 = 8 << 30;
pub const WARM_LOG_NS: u64 = 10_000_000_000;

pub const WarmProgress = struct {
    next_bytes: u64 = WARM_LOG_BYTES,
    last_ns: u64 = 0,

    pub fn should(self: *WarmProgress, bytes: u64, elapsed_ns: u64) bool {
        const by_bytes = bytes >= self.next_bytes;
        const by_time = elapsed_ns -| self.last_ns >= WARM_LOG_NS;
        if (!by_bytes and !by_time) return false;
        while (self.next_bytes <= bytes) self.next_bytes += WARM_LOG_BYTES;
        self.last_ns = elapsed_ns;
        return true;
    }
};

fn asGb(bytes: u64) f64 {
    return @as(f64, @floatFromInt(bytes)) / 1073741824.0;
}

pub const NgramTable = struct {
    map: []align(std.heap.page_size_min) const u8,
    rows: u64,
    dim: u32,
    bits: u32,
    group_size: u32,
    w_off: usize,
    s_off: usize,
    b_off: usize,
    wcols: u32,
    scols: u32,
    /// Kept open for the pool's `pread` gather (page faults on one mapping
    /// serialize on the VM map lock; preads run in parallel).
    fd: c_int = -1,
    pool: ?*PrefetchPool = null,
    /// Boot-time page-cache warm: the weights load evicts this file, and the
    /// first long prompt then faults 48 rows/token from SSD (38k: 174 s vs
    /// 55 s warm). preads through the kept fd, never the mapping.
    warm_thread: ?std.Thread = null,
    warm_stop: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    warm_bytes: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    /// Set once `ple_gpu.wrap` hands the mapping to a no-copy Metal buffer: MLX unmaps it
    /// when its last reference drops, so a kernel still in flight never reads freed pages.
    gpu_owns_map: bool = false,
    embedded: ?*embedded_ple.EmbeddedTable = null,
    fmt: embedded_ple.Format = .affine,
    /// True when an `.affine` table stores `scales`/`biases` as IEEE F16 instead of BF16.
    scale_f16: bool = false,
    /// A GGUF table (`fmt == .ggml`): its rows' block type and bytes; a trellis table's row bytes.
    ggml: gguf.quants.GgmlType = .f32,
    row_bytes: u32 = 0,
    /// A trellis table's per-hash-head bias, `[n_heads][dim]` (`setHeadBias`): row i of a gather adds head
    /// `i % n_heads`'s, as the rows arrive token-major, head-minor (`NgramHash.rowIds`).
    head_bias: ?[]f32 = null,
    n_heads: u32 = 0,

    pub fn openEmbedded(model_dir: []const u8, expected: EmbeddedSpec) !NgramTable {
        var source = (try embedded_ple.openEmbedded(model_dir, expected)) orelse return error.EmbeddedPleMissing;
        errdefer source.close();
        const ptr = try std.heap.page_allocator.create(embedded_ple.EmbeddedTable);
        ptr.* = source;
        var table: NgramTable = .{
            .map = empty_embedded_map[0..],
            .rows = ptr.rows,
            .dim = ptr.dim,
            .bits = ptr.bits,
            .group_size = ptr.group_size,
            .w_off = 0,
            .s_off = 0,
            .b_off = 0,
            .wcols = ptr.wcols,
            .scols = ptr.scols,
            .embedded = ptr,
            .fmt = ptr.fmt,
            .scale_f16 = ptr.scale_f16,
        };
        table.pool = PrefetchPool.create() catch null;
        return table;
    }

    pub fn embeddedPayloadBytes(self: *const NgramTable) u64 {
        return if (self.embedded) |source| source.payload_bytes else 0;
    }

    pub fn open(path: []const u8) !NgramTable {
        if (comptime @import("builtin").os.tag == .windows) return error.NgramTableUnsupportedOnWindows;
        var pbuf: [std.fs.max_path_bytes]u8 = undefined;
        if (path.len >= pbuf.len) return error.NameTooLong;
        @memcpy(pbuf[0..path.len], path);
        pbuf[path.len] = 0;
        const fd = crt.openRead(pbuf[0..path.len :0]);
        if (fd < 0) return error.FileNotFound;
        errdefer crt.close(fd);
        // File size via lseek-to-end: 0.17 has no portable fstat wrapper on
        // Linux (std.c.Stat is void there) and this loader has no `std.Io`.
        const size: usize = @intCast(@max(crt.seekEnd(fd), 0));
        if (size == 0) return error.StatFailed;
        const map = try std.posix.mmap(null, size, .{ .READ = true }, .{ .TYPE = .PRIVATE }, fd, 0);
        errdefer std.posix.munmap(map);
        if (size < 8) return error.NgramTableTruncated;
        if (std.mem.eql(u8, map[0..4], "GGUF")) {
            std.posix.munmap(map);
            crt.close(fd);
            return openGguf(path);
        }
        const hlen: usize = @intCast(std.mem.readInt(u64, map[0..8], .little));
        if (hlen > size - 8) return error.NgramTableTruncated;
        var t = try parse(map, map[8 .. 8 + hlen], 8 + hlen);
        t.fd = fd;
        t.pool = PrefetchPool.create() catch null;
        return t;
    }

    /// A GGUF's `per_layer_token_embd` read in place from the shard that holds it (`path` names the set's first shard).
    fn openGguf(path: []const u8) !NgramTable {
        const a = std.heap.page_allocator;
        var f = try gguf.gguf.File.open(a, path);
        defer f.deinit();
        const at = f.locate(gguf.arch.qwen4exp.table_name) orelse return error.NgramTableHeader;
        const t = at.tensor;
        if (t.n_dims != 2 or !t.ty.isQuantized() or t.dims[0] > std.math.maxInt(u32)) return error.NgramTableHeader;
        const dim: u32 = @intCast(t.dims[0]);
        const row_bytes: u32 = @intCast(dim / t.ty.blockElems() * t.ty.blockBytes());
        var probe: [4096]f32 = undefined;
        if (dim > probe.len) return error.NgramTableHeader;
        gguf.quants.dequantize(t.ty, t.data[0..row_bytes], probe[0..dim]) catch return error.NgramTableBits;

        var pbuf: [std.fs.max_path_bytes]u8 = undefined;
        if (at.path.len >= pbuf.len) return error.NameTooLong;
        @memcpy(pbuf[0..at.path.len], at.path);
        pbuf[at.path.len] = 0;
        const fd = crt.openRead(pbuf[0..at.path.len :0]);
        if (fd < 0) return error.FileNotFound;
        errdefer crt.close(fd);
        const size: usize = @intCast(@max(crt.seekEnd(fd), 0));
        if (size < at.offset + t.data.len) return error.NgramTableTruncated;
        const map = try std.posix.mmap(null, size, .{ .READ = true }, .{ .TYPE = .PRIVATE }, fd, 0);
        var table: NgramTable = .{
            .map = map,
            .rows = t.dims[1],
            .dim = dim,
            .bits = 0,
            .group_size = @intCast(t.ty.blockElems()),
            .w_off = at.offset,
            .s_off = 0,
            .b_off = 0,
            .wcols = 0,
            .scols = 0,
            .fd = fd,
            .fmt = .ggml,
            .ggml = t.ty,
            .row_bytes = row_bytes,
        };
        table.pool = PrefetchPool.create() catch null;
        log.info("[qwen4] n-gram table: {s} rows read in place from {s}\n", .{ @tagName(t.ty), std.fs.path.basename(at.path) });
        return table;
    }

    /// Bytes of one row's `part` (weight, scales, biases; a GGUF row is all weight).
    fn partLen(self: *const NgramTable, part: usize) usize {
        if (self.fmt == .ggml or self.fmt == .trellis) return if (part == 0) self.row_bytes else 0;
        return if (part == 0) self.wcols * 4 else self.scols * embedded_ple.scaleBytes(self.fmt);
    }

    /// Widths `mx.quantize` packs and `dequantRow` unpacks, plus 16 = raw
    /// BF16 rows (no scales/biases; `row` copies them out converted to f32).
    fn bitsSupported(bits: u32) bool {
        return switch (bits) {
            2, 3, 4, 5, 6, 8, 16 => true,
            else => false,
        };
    }

    const HeaderRegion = embedded_ple.HeaderRegion;

    /// One header entry, every access checked and the region proven to hold exactly
    /// `rows x cols x elem` bytes inside the mapping.
    fn headerRegion(
        obj: std.json.ObjectMap,
        key: []const u8,
        dtype: []const u8,
        elem: u64,
        map_len: usize,
        data_off: usize,
    ) !HeaderRegion {
        const r = embedded_ple.headerRegion(obj, key, dtype, elem, map_len, data_off, .matrix) catch |err| return switch (err) {
            error.TensorHeader, error.TensorDtype => error.NgramTableHeader,
            error.TensorRegion => error.NgramTableRegion,
            error.TensorTruncated => error.NgramTableTruncated,
        };
        if (r.cols > std.math.maxInt(u32) or r.rows > std.math.maxInt(u32)) return error.NgramTableRegion;
        return r;
    }

    /// Absent `format` stamp is accepted once, loudly; a different format is a refusal.
    var stamp_warned: bool = false;

    fn parse(map: []align(std.heap.page_size_min) const u8, header: []const u8, data_off: usize) !NgramTable {
        var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
        defer arena.deinit();
        const a = arena.allocator();
        const parsed = std.json.parseFromSliceLeaky(std.json.Value, a, header, .{}) catch return error.NgramTableHeader;
        if (parsed != .object) return error.NgramTableHeader;
        const obj = parsed.object;
        const meta_v = obj.get("__metadata__") orelse return error.NgramTableHeader;
        if (meta_v != .object) return error.NgramTableHeader;
        const meta = meta_v.object;
        if (meta.get("format")) |f| if (f == .string and std.mem.eql(u8, f.string, "exl3_ngram_trellis")) return parseTrellis(map, obj, meta, data_off);
        if (meta.get("format")) |f| {
            if (f != .string or !std.mem.eql(u8, f.string, "mlx-serve-ngram")) return error.NgramTableHeader;
        } else if (!stamp_warned) {
            stamp_warned = true;
            log.info("[qwen4] ngram table has no \"format\" stamp (written before the converter added it); accepting\n", .{});
        }
        const bits_v = meta.get("bits") orelse return error.NgramTableHeader;
        const gs_v = meta.get("group_size") orelse return error.NgramTableHeader;
        if (bits_v != .string or gs_v != .string) return error.NgramTableHeader;
        const bits: u32 = std.fmt.parseInt(u32, bits_v.string, 10) catch return error.NgramTableHeader;
        const gs: u32 = std.fmt.parseInt(u32, gs_v.string, 10) catch return error.NgramTableHeader;
        if (!bitsSupported(bits)) return error.NgramTableBits;

        // Raw BF16 mode: one `weight` BF16 [rows, dim] region, no
        // scales/biases. `wcols`/`scols` stay 0; only `row`'s raw arm reads it.
        if (bits == 16) {
            const w = try headerRegion(obj, "weight", "BF16", 2, map.len, data_off);
            if (w.cols > std.math.maxInt(u32)) return error.NgramTableRegion;
            return .{
                .map = map,
                .rows = w.rows,
                .dim = @intCast(w.cols),
                .bits = bits,
                .group_size = gs,
                .w_off = data_off + @as(usize, @intCast(w.start)),
                .s_off = 0,
                .b_off = 0,
                .wcols = 0,
                .scols = 0,
            };
        }

        if (gs == 0 or gs > 1024) return error.NgramTableBits;

        const w = try headerRegion(obj, "weight", "U32", 4, map.len, data_off);
        var scale_f16 = false;
        const sc = headerRegion(obj, "scales", "BF16", 2, map.len, data_off) catch |err| blk: {
            if (err != error.NgramTableHeader) return err;
            scale_f16 = true;
            break :blk try headerRegion(obj, "scales", "F16", 2, map.len, data_off);
        };
        const bi = try headerRegion(obj, "biases", if (scale_f16) "F16" else "BF16", 2, map.len, data_off);
        // The three regions describe the same rows and may not overlap.
        if (sc.rows != w.rows or bi.rows != w.rows or sc.cols != bi.cols) return error.NgramTableRegion;
        if (w.overlaps(sc) or w.overlaps(bi) or sc.overlaps(bi)) return error.NgramTableRegion;

        const dim: u64 = sc.cols * gs;
        if (dim > std.math.maxInt(u32)) return error.NgramTableRegion;
        if (dim * bits != w.cols * 32) return error.NgramTableHeader;

        return .{
            .map = map,
            .rows = w.rows,
            .dim = @intCast(dim),
            .bits = bits,
            .group_size = gs,
            .w_off = data_off + @as(usize, @intCast(w.start)),
            .s_off = data_off + @as(usize, @intCast(sc.start)),
            .b_off = data_off + @as(usize, @intCast(bi.start)),
            .wcols = @intCast(w.cols),
            .scols = @intCast(sc.cols),
            .scale_f16 = scale_f16,
        };
    }

    /// The `exl3_ngram_trellis` format: one I16 tensor `<name>.trellis` [rows, 1 + dim*K/16], each row its ring's
    /// f16 scale and then its dim*K-bit stream (symbol i at stream bits [i*K, (i+1)*K)). Metadata: `K` 2..8,
    /// `row_dim`, codebook MUL1.
    fn parseTrellis(map: []align(std.heap.page_size_min) const u8, obj: std.json.ObjectMap, meta: std.json.ObjectMap, data_off: usize) !NgramTable {
        const k_v = meta.get("K") orelse return error.NgramTableHeader;
        const dim_v = meta.get("row_dim") orelse return error.NgramTableHeader;
        if (k_v != .string or dim_v != .string) return error.NgramTableHeader;
        const k = std.fmt.parseInt(u32, k_v.string, 10) catch return error.NgramTableHeader;
        if (k < 2 or k > 8) return error.NgramTableBits;
        const dim = std.fmt.parseInt(u32, dim_v.string, 10) catch return error.NgramTableHeader;
        if (dim == 0 or dim > max_trellis_dim or (dim * k) % 16 != 0) return error.NgramTableHeader;
        if (meta.get("codebook")) |c| if (c != .string or !std.mem.eql(u8, c.string, "mul1")) return error.NgramTableHeader;
        var key: ?[]const u8 = null;
        var it = obj.iterator();
        while (it.next()) |e| if (std.mem.endsWith(u8, e.key_ptr.*, ".trellis")) {
            if (key != null) return error.NgramTableHeader;
            key = e.key_ptr.*;
        };
        const r = try headerRegion(obj, key orelse return error.NgramTableHeader, "I16", 2, map.len, data_off);
        if (r.cols != 1 + (dim * k) / 16) return error.NgramTableHeader;
        return .{
            .map = map,
            .rows = r.rows,
            .dim = dim,
            .bits = k,
            .group_size = 0,
            .w_off = data_off + @as(usize, @intCast(r.start)),
            .s_off = 0,
            .b_off = 0,
            .wcols = @intCast(r.cols),
            .scols = 0,
            .fmt = .trellis,
            .row_bytes = @intCast(r.cols * 2),
        };
    }

    /// A trellis table's per-head bias, `n_heads` rows of `dim` (copied).
    pub fn setHeadBias(self: *NgramTable, bias: []const f32, n_heads: u32) !void {
        if (self.fmt != .trellis or n_heads == 0 or bias.len != @as(usize, n_heads) * self.dim) return error.NgramTableMismatch;
        const own = try std.heap.page_allocator.dupe(f32, bias);
        if (self.head_bias) |old| std.heap.page_allocator.free(old);
        self.head_bias = own;
        self.n_heads = n_heads;
    }

    pub fn close(self: *NgramTable) void {
        if (self.head_bias) |hb| std.heap.page_allocator.free(hb);
        self.head_bias = null;
        if (self.warm_thread) |th| {
            self.warm_stop.store(true, .release);
            th.join();
            self.warm_thread = null;
        }
        warmBytes().live_warm_bytes.store(0, .release);
        warmBytes().live_warm_total.store(0, .release);
        {
            const io = std.Io.Threaded.global_single_threaded.io();
            warmBytes().probe_mu.lockUncancelable(io);
            defer warmBytes().probe_mu.unlock(io);
            if (warmBytes().table == self) warmBytes().table = null;
            warmBytes().live_resident_bytes.store(0, .release);
            warmBytes().resident_at_ns.store(0, .release);
        }
        if (self.pool) |p| p.destroy();
        self.pool = null;
        if (self.fd >= 0) crt.close(self.fd);
        self.fd = -1;
        if (self.embedded) |source| {
            source.close();
            std.heap.page_allocator.destroy(source);
            self.embedded = null;
        } else if (!self.gpu_owns_map and !(comptime @import("builtin").os.tag == .windows)) std.posix.munmap(self.map); // never mapped on Windows
    }

    /// Sample before background warming; explicit read-path overrides skip calibration.
    pub fn calibrateArm(self: *const NgramTable) void {
        self.calibrate(.load);
    }

    /// Only the inference thread may use the reader pool or update its measured policy.
    fn refreshAfterWarm(self: *const NgramTable, rows: usize, kv_len: u64) void {
        const p = self.pool orelse return;
        if (plePrefillPrefetchMode() != .kv_gated) return;
        const min_kv = plePrefillPrefetchMinKv();
        const kv_step = pleKvRecheckStep(kv_len, min_kv);
        if (kv_step == 0) p.kv_calib_step = 0;
        if (p.warm_finished.swap(false, .acq_rel)) {
            self.calibrate(.warmed);
            p.kv_calib_step = kv_step;
        } else if (kv_step > p.kv_calib_step and rows >= PREFILL_SAY_MIN_ROWS) {
            // Re-measure at `min_kv` and every `PLE_KV_RECHECK_STEP` (64K) thereafter: resident
            // hosts stay SERIAL (~10x faster than 131k preads), while a host that evicts PLE
            // mid-band flips to POOLED within 8 chunks instead of waiting until the next 256K mark.
            self.calibrate(.recheck);
            if (p.calib.serial_ns > 0 and p.calib.pool_ns > 0) p.kv_calib_step = kv_step;
        } else if (p.recheckDue(rows)) {
            self.calibrate(.recheck);
        }
    }

    fn calibrate(self: *const NgramTable, phase: CalibrationPhase) void {
        if (self.bits == 16 or plePrefillPrefetchMode() != .kv_gated) return;
        const p = self.pool orelse return;
        if ((self.fd < 0 and self.embedded == null) or self.rows < 2 * PLE_CALIBRATION_ROWS) return;
        if (self.partLen(0) + 2 * self.partLen(1) > PrefetchPool.ROW_BUF) return;

        // Each arm times the gather's own read + dequant on fresh rows, and the verdict is
        // the median trial, so one stalled sample cannot pick the arm.
        const out = std.heap.page_allocator.alloc(f32, PLE_CALIBRATION_ROWS * @as(usize, self.dim)) catch return;
        defer std.heap.page_allocator.free(out);
        const io = std.Io.Threaded.global_single_threaded.io();
        var serial_ns: [PLE_CALIBRATION_TRIALS]u64 = undefined;
        var pool_ns: [PLE_CALIBRATION_TRIALS]u64 = undefined;
        for (0..PLE_CALIBRATION_TRIALS) |trial| {
            var serial_rows: [PLE_CALIBRATION_ROWS]i64 = undefined;
            var pool_rows: [PLE_CALIBRATION_ROWS]i64 = undefined;
            calibrationRows(self.rows, &serial_rows, &pool_rows, phase, @as(usize, p.rechecks) * PLE_CALIBRATION_TRIALS + trial);
            var sw = io_util.Stopwatch.init(io);
            self.gatherSerial(&serial_rows, out);
            serial_ns[trial] = sw.read();
            sw.reset();
            if (!self.gatherPooled(p, &pool_rows, out)) return;
            pool_ns[trial] = sw.read();
        }
        const serial = medianNs(&serial_ns);
        const pool = medianNs(&pool_ns);
        if (serial == 0 or pool == 0) return;
        p.recordCalibration(.{ .serial_ns = serial, .pool_ns = pool, .phase = phase });
        var next_buf: [64]u8 = undefined;
        const next: []const u8 = if (p.recheck_in == 0) "" else std.fmt.bufPrint(&next_buf, "; re-measure {d}/{d} after {d} prefill gathers", .{ p.rechecks + 1, PLE_RECHECKS, p.recheck_in }) catch "";
        log.info("[qwen4] ngram gather calibration ({s}): {s} (median of {d} trials, {d} rows per arm: serial {d:.2} ms, pool {d:.2} ms){s}\n", .{
            @tagName(phase),
            if (p.prefer_pool) "POOLED" else "SERIAL",
            PLE_CALIBRATION_TRIALS,
            PLE_CALIBRATION_ROWS,
            @as(f64, @floatFromInt(serial)) / 1e6,
            @as(f64, @floatFromInt(pool)) / 1e6,
            next,
        });
    }

    fn gatherSerial(self: *const NgramTable, row_ids: []const i64, out: []f32) void {
        for (row_ids, 0..) |r, i| self.row(@intCast(r), out[i * self.dim ..][0..self.dim]);
    }

    /// For decode-width gathers (`<= MAX_ROWS`), fan out `(row, part)` preads across
    /// workers and dequantize on the caller. For prefill-width gathers, run one dispatch
    /// where each worker reads and dequantizes whole rows into `out` via a stack buffer,
    /// avoiding per-64-row barrier rounds. False when any pread fails; `out` is then
    /// partial and the caller re-reads it serially.
    fn gatherPooled(self: *const NgramTable, p: *PrefetchPool, row_ids: []const i64, out: []f32) bool {
        if (row_ids.len == 0) return true;
        if (row_ids.len > PrefetchPool.MAX_ROWS) return p.run(self, row_ids, out);
        const wl: usize = self.partLen(0);
        const sl: usize = self.partLen(1);
        if (!p.run(self, row_ids, null)) return false;
        for (0..row_ids.len) |i| {
            const b = &p.bufs[i];
            self.dequantRow(b[0..wl], b[wl .. wl + sl], b[wl + sl .. wl + 2 * sl], out[i * self.dim ..][0..self.dim]);
        }
        return true;
    }

    const WARM_CHUNK: usize = 8 << 20;

    /// The `i`-th byte range the warm reads: the whole file, or an embedded pack's shard parts.
    fn warmRegion(self: *const NgramTable, i: usize) ?embedded_ple.Region {
        if (self.embedded) |source| return source.region(i);
        if (i != 0 or self.fd < 0) return null;
        // A GGUF shard holds other tensors beside the table.
        if (self.fmt == .ggml) return .{ .fd = self.fd, .off = self.w_off, .len = self.rows * self.row_bytes };
        return .{ .fd = self.fd, .off = 0, .len = self.map.len };
    }

    /// Read the whole table through its fds once, in the background, so the
    /// first prompt's PLE gathers hit a warm page cache. Call only once the
    /// table sits at its final address (the thread holds `self`).
    pub fn startWarm(self: *NgramTable) void {
        if (self.warmRegion(0) == null or self.warm_thread != null) return;
        // The off arm says so: a cold first request faults rows off the SSD (38k prompt: 174 s vs 55 s).
        if (!warmEnabled()) {
            log.info("[qwen4] ngram table warm: disabled - the first long prompt faults the table in from SSD\n", .{});
            return;
        }
        var total: u64 = 0;
        var i: usize = 0;
        while (self.warmRegion(i)) |r| : (i += 1) total += r.len;
        self.warm_stop.store(false, .release);
        self.warm_bytes.store(0, .release);
        warmBytes().live_warm_bytes.store(0, .release);
        warmBytes().live_warm_total.store(total, .release);
        {
            const io = std.Io.Threaded.global_single_threaded.io();
            warmBytes().probe_mu.lockUncancelable(io);
            defer warmBytes().probe_mu.unlock(io);
            warmBytes().table = self;
        }
        log.info("[qwen4] ngram table warm: started, {d:.1} GB in the background (page cache)\n", .{asGb(total)});
        // A prompt beside the warm reads the table off the SSD: `/health` answers `warming` until it ends.
        startup_work.begin();
        self.warm_thread = std.Thread.spawn(.{}, warmMain, .{ self, total }) catch blk: {
            startup_work.end();
            break :blk null;
        };
    }

    fn warmMain(self: *NgramTable, total: u64) void {
        defer startup_work.end();
        var scratch: [WARM_CHUNK]u8 align(16) = undefined;
        const wio = std.Io.Threaded.global_single_threaded.io();
        const t0 = std.Io.Timestamp.now(wio, .boot);
        var done: u64 = 0;
        var prog: WarmProgress = .{};
        var i: usize = 0;
        while (self.warmRegion(i)) |r| : (i += 1) {
            var off: u64 = 0;
            while (off < r.len) {
                if (self.warm_stop.load(.acquire)) return;
                const want: usize = @intCast(@min(r.len - off, WARM_CHUNK));
                const got = crt.pread(r.fd, &scratch, want, @intCast(r.off + off));
                if (got <= 0) return;
                off += @intCast(got);
                done += @intCast(got);
                self.warm_bytes.store(done, .release);
                warmBytes().live_warm_bytes.store(done, .release);
                // One clock read per 8 MB pread is free next to the read itself.
                const el: u64 = @intCast(t0.untilNow(wio, .boot).nanoseconds);
                if (prog.should(done, el)) log.info("[qwen4] ngram table warm: {d:.1}/{d:.1} GB after {d:.0} s\n", .{ asGb(done), asGb(total), @as(f64, @floatFromInt(el)) / 1e9 });
            }
        }
        // Completion does not imply residency when the table exceeds available RAM.
        // Publish a request; recalibration must not race the inference thread's pool use.
        if (self.pool) |p| p.warm_finished.store(true, .release);
        const secs: f64 = @as(f64, @floatFromInt(t0.untilNow(wio, .boot).nanoseconds)) / 1e9;
        warmBytes().live_resident_bytes.store(self.residentBytes(), .release);
        warmBytes().resident_at_ns.store(bootNs(wio), .release);
        log.info("[qwen4] ngram table warm: done, {d:.1} GB in {d:.1} s, {d:.1} GB resident (page cache)\n", .{ asGb(total), secs, asGb(warmBytes().live_resident_bytes.load(.acquire)) });
    }

    /// Table bytes the page cache holds: `mincore` over a fresh mapping of every region, in
    /// 256 MB windows so the vector stays on the stack. Zero where the probe cannot run.
    pub fn residentBytes(self: *const NgramTable) u64 {
        if (comptime @import("builtin").os.tag == .windows) return 0;
        const page = std.heap.pageSize();
        const window: usize = 256 << 20;
        var vec: [(256 << 20) / std.heap.page_size_min]u8 = undefined;
        var resident: u64 = 0;
        var total: u64 = 0;
        var i: usize = 0;
        while (self.warmRegion(i)) |r| : (i += 1) {
            total += r.len;
            const head = r.off % page;
            const len: usize = @intCast(r.len + head);
            const map = std.posix.mmap(null, len, .{ .READ = true }, .{ .TYPE = .SHARED }, r.fd, @intCast(r.off - head)) catch continue;
            defer std.posix.munmap(map);
            var off: usize = 0;
            while (off < len) : (off += window) {
                const n = @min(window, len - off);
                if (std.c.mincore(@ptrCast(@alignCast(map.ptr + off)), n, &vec) != 0) break;
                const pages = (n + page - 1) / page;
                for (vec[0..pages]) |v| resident += @as(u64, v & 1);
            }
        }
        return @min(resident * page, total);
    }

    /// Dequantize one row into `out[0..dim]` (mx.quantize packing: element i
    /// sits at bit offset i * bits of the little-endian u32 stream and may
    /// straddle a word boundary at 3/5/6 bits).
    pub fn row(self: *const NgramTable, r: u64, out: []f32) void {
        std.debug.assert(r < self.rows and out.len >= self.dim);
        if (self.embedded) |source| {
            const parts = source.rowParts(r);
            self.dequantRow(parts.weight, parts.scales, parts.biases, out);
            return;
        }
        if (self.fmt == .ggml or self.fmt == .trellis) return self.dequantRow(self.map[self.w_off + r * self.row_bytes ..][0..self.row_bytes], &.{}, &.{}, out);
        // Raw BF16 arm: straight convert, no scales/biases.
        if (self.bits == 16) {
            const raw = self.map[self.w_off + r * self.dim * 2 ..][0 .. self.dim * 2];
            var i: u32 = 0;
            while (i < self.dim) : (i += 1) {
                out[i] = bf16ToF32(std.mem.readInt(u16, raw[i * 2 ..][0..2], .little));
            }
            return;
        }
        const words = self.map[self.w_off + r * self.wcols * 4 ..][0 .. self.wcols * 4];
        const scales = self.map[self.s_off + r * self.scols * 2 ..][0 .. self.scols * 2];
        const biases = self.map[self.b_off + r * self.scols * 2 ..][0 .. self.scols * 2];
        self.dequantRow(words, scales, biases, out);
    }

    fn dequantRow(self: *const NgramTable, words: []const u8, scales: []const u8, biases: []const u8, out: []f32) void {
        if (self.fmt == .fp8) {
            // e4m3 rows times the pack's global weight scale; the NaN code propagates.
            const ws: f32 = self.embedded.?.scale;
            for (out[0..self.dim], 0..) |*o, i| {
                const v = embedded_ple.f8e4m3ToBf16(words[i]) orelse {
                    o.* = std.math.nan(f32);
                    continue;
                };
                o.* = bf16ToF32(v) * ws;
            }
            return;
        }
        if (self.fmt == .bf16) {
            for (out[0..self.dim], 0..) |*o, i| o.* = bf16ToF32(std.mem.readInt(u16, words[i * 2 ..][0..2], .little));
            return;
        }
        if (self.fmt == .nvfp4) return dequantNvfp4Row(words, scales, self.embedded.?.scale, out[0..self.dim]);
        if (self.fmt == .trellis) return trellisRow(words, self.bits, out[0..self.dim]);
        // The type and the row length were proven by a row at open.
        if (self.fmt == .ggml) return gguf.quants.dequantize(self.ggml, words, out[0..self.dim]) catch unreachable;
        // An embedded pack's global weight scale; 1.0 leaves every other table exact.
        const ws: f32 = if (self.embedded) |source| source.scale else 1.0;
        // Eight codes occupy a whole number of bytes for every affine width.
        if (self.group_size % 8 == 0) {
            const complete = if (self.scale_f16) switch (self.bits) {
                inline 2, 3, 4, 5, 6, 8 => |bits| dequantAffineGroups(bits, true, self.group_size, words, scales, biases, ws, out),
                else => false,
            } else switch (self.bits) {
                inline 2, 3, 4, 5, 6, 8 => |bits| dequantAffineGroups(bits, false, self.group_size, words, scales, biases, ws, out),
                else => false,
            };
            if (complete) return;
        }
        const mask: u32 = (@as(u32, 1) << @intCast(self.bits)) - 1;
        var i: u32 = 0;
        while (i < self.dim) : (i += 1) {
            const off = i * self.bits;
            const w = off / 32;
            const shift = off % 32;
            var v: u64 = std.mem.readInt(u32, words[w * 4 ..][0..4], .little);
            if (shift + self.bits > 32) v |= @as(u64, std.mem.readInt(u32, words[w * 4 + 4 ..][0..4], .little)) << 32;
            const q: u32 = @truncate((v >> @intCast(shift)) & mask);
            const g = i / self.group_size;
            const raw_sc = std.mem.readInt(u16, scales[g * 2 ..][0..2], .little);
            const raw_bi = std.mem.readInt(u16, biases[g * 2 ..][0..2], .little);
            const sc = if (self.scale_f16) f16ToF32(raw_sc) else bf16ToF32(raw_sc);
            const bi = if (self.scale_f16) f16ToF32(raw_bi) else bf16ToF32(raw_bi);
            out[i] = (@as(f32, @floatFromInt(q)) * sc + bi) * ws;
        }
    }

    /// Gather + concatenate the `n_heads` rows of each token: `out` is
    /// `[ids.len / n_heads][n_heads * dim]` row-major. `kv_len` is the context position this
    /// gather runs at and picks the wide arm; the output is byte-identical either way.
    pub fn gather(self: *const NgramTable, row_ids: []const i64, out: []f32, kv_len: u64) void {
        defer self.addHeadBias(row_ids.len, out);
        // Raw BF16 arm rides no pool (single region, no dequant): serial walk.
        if (self.bits == 16) return self.gatherSerial(row_ids, out);
        const need: usize = self.partLen(0) + 2 * self.partLen(1);
        // Avoid pool wakeups on resident tables unless calibration or uncalibrated long KV warrants them.
        const wide = row_ids.len > PrefetchPool.MAX_ROWS;
        if (wide) self.refreshAfterWarm(row_ids.len, kv_len);
        const prefer_pool = if (self.pool) |p| p.prefer_pool else false;
        const min_kv = plePrefillPrefetchMinKv();
        const kv_step = pleKvRecheckStep(kv_len, min_kv);
        const kv_calibrated = if (self.pool) |p| (kv_step > 0 and p.kv_calib_step >= kv_step) else false;
        const wide_ok = !wide or plePrefillPrefetchEnabled(kv_len, prefer_pool, kv_calibrated);
        // Announce the arm that actually runs, not the lever that permits it.
        const readable = self.fd >= 0 or self.embedded != null;
        const pooled = wide_ok and self.pool != null and readable and need <= PrefetchPool.ROW_BUF;
        if (wide) notePrefillGatherArm(pooled, row_ids.len, prefer_pool);
        if (self.pool) |p| if (readable and need <= PrefetchPool.ROW_BUF and wide_ok) {
            if (self.gatherPooled(p, row_ids, out)) return;
        };
        self.gatherSerial(row_ids, out);
    }

    /// Row i of a gather's `rows` rows plus its head's bias (a trellis table's; others carry none).
    fn addHeadBias(self: *const NgramTable, rows: usize, out: []f32) void {
        const hb = self.head_bias orelse return;
        const dim: usize = self.dim;
        for (0..rows) |i| {
            const b = hb[(i % self.n_heads) * dim ..][0..dim];
            for (out[i * dim ..][0..dim], b) |*o, v| o.* += v;
        }
    }

    /// One (row, region) pread into the pool's row buffer. False on a short read.
    fn preadSite(self: *const NgramTable, r: u64, region: usize, buf: []u8) bool {
        if (comptime @import("builtin").os.tag == .windows) unreachable; // `open` refuses on Windows
        const wl: usize = self.partLen(0);
        const sl: usize = self.partLen(1);
        const off: usize, const dst: []u8 = switch (region) {
            0 => .{ self.w_off + r * wl, buf[0..wl] },
            1 => .{ self.s_off + r * sl, buf[wl .. wl + sl] },
            else => .{ self.b_off + r * sl, buf[wl + sl .. wl + 2 * sl] },
        };
        if (self.embedded) |source| return source.preadPart(r, region, dst);
        return crt.pread(self.fd, dst.ptr, dst.len, @intCast(off)) == @as(isize, @intCast(dst.len));
    }
};

/// False leaves a partial row for the caller to overwrite with the scalar decoder.
fn dequantAffineGroups(comptime bits: u32, comptime scale_f16: bool, group_size: usize, words: []const u8, scales: []const u8, biases: []const u8, weight_scale: f32, out: []f32) bool {
    const U32x4 = @Vector(4, u32);
    const F32x4 = @Vector(4, f32);
    const shifts: @Vector(4, u5) = .{ 0, bits, bits * 2, bits * 3 };
    const mask: U32x4 = @splat((1 << bits) - 1);
    const ws: F32x4 = @splat(weight_scale);
    const Packed = @Int(.unsigned, bits * 8);
    const blocks = group_size / 8;
    const group_bytes = blocks * bits;
    // A pack may pad its scale columns: only the groups `out` covers belong to this row.
    if (out.len % group_size != 0) return false;
    const groups = out.len / group_size;
    if (scales.len / 2 != groups or biases.len / 2 != groups or words.len < groups * group_bytes) return false;
    for (0..groups) |group| {
        const raw_s = std.mem.readInt(u16, scales[group * 2 ..][0..2], .little);
        const raw_b = std.mem.readInt(u16, biases[group * 2 ..][0..2], .little);
        const scale = if (scale_f16) f16ToF32(raw_s) else bf16ToF32(raw_s);
        const bias = if (scale_f16) f16ToF32(raw_b) else bf16ToF32(raw_b);
        // The scalar and vector instructions can select different NaN payloads.
        if (!std.math.isFinite(scale) or !std.math.isFinite(bias)) return false;
        const sc: F32x4 = @splat(scale);
        const bi: F32x4 = @splat(bias);
        const input = words[group * group_bytes ..][0..group_bytes];
        const dst = out[group * group_size ..][0..group_size];
        for (0..blocks) |block| {
            const packed_word: u64 = std.mem.readInt(Packed, input[block * bits ..][0..bits], .little);
            inline for (0..2) |half| {
                const word: U32x4 = @splat(@as(u32, @truncate(packed_word >> (half * bits * 4))));
                const codes: F32x4 = @floatFromInt((word >> shifts) & mask);
                dst[block * 8 + half * 4 ..][0..4].* = (codes * sc + bi) * ws;
            }
        }
    }
    return true;
}

/// The widest trellis ring a table may have: `trellisRow`'s stack buffer.
const max_trellis_dim = 1024;

/// One `exl3_ngram_trellis` row (`raw`: its f16 scale, then dim*K bits) into `out` (dim values): value i is the MUL1
/// codeword of state i times the scale, state i the K-bit symbols i, i-1, ... (circular over the row) stacked from
/// bit 0 and cut to 16 bits.
fn trellisRow(raw: []const u8, k: u32, out: []f32) void {
    const dim = out.len;
    const scale: f32 = @as(f16, @bitCast(std.mem.readInt(u16, raw[0..2], .little)));
    const stream = raw[2..][0 .. dim * k / 8];
    const mask: u32 = (@as(u32, 1) << @intCast(k)) - 1;
    var syms: [max_trellis_dim]u32 = undefined;
    for (syms[0..dim], 0..) |*sym, i| {
        const bit = i * k;
        const lo: u32 = stream[bit >> 3];
        // A symbol spans at most two bytes; the last one may end on the stream's last byte.
        const hi: u32 = if ((bit >> 3) + 1 < stream.len) stream[(bit >> 3) + 1] else 0;
        sym.* = ((lo | hi << 8) >> @intCast(bit & 7)) & mask;
    }
    const stack: usize = (15 + k) / k;
    for (out, 0..) |*o, i| {
        var state: u32 = 0;
        for (0..stack) |j| state |= syms[(i + dim * stack - j) % dim] << @intCast(j * k);
        o.* = mul1(@truncate(state)) * scale;
    }
}

/// EXL3's MUL1 codebook: a 16-bit trellis state as the f16 value it decodes to.
fn mul1(state: u16) f32 {
    var byte_sum: u16 = 0;
    for (std.mem.toBytes(@as(u32, state) *% 0x83DCD12D)) |b| byte_sum += b;
    const h: f32 = @as(f16, @bitCast(0x6400 + byte_sum));
    const inverse: f32 = @as(f16, @bitCast(@as(u16, 0x1EEE)));
    const bias: f32 = @as(f16, @bitCast(@as(u16, 0xC931)));
    return @as(f16, @floatCast(@mulAdd(f32, h, inverse, bias)));
}

const E2M1 = [16]f32{ 0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6 };

const E4M3: [256]f32 = blk: {
    @setEvalBranchQuota(100_000);
    var t: [256]f32 = undefined;
    for (&t, 0..) |*v, b| {
        const e: i32 = @intCast((b >> 3) & 15);
        const m: f32 = @floatFromInt(b & 7);
        const mag = if (e == 0) m / 8.0 * std.math.pow(f32, 2, -6) else (1 + m / 8.0) * std.math.pow(f32, 2, @as(f32, @floatFromInt(e - 7)));
        v.* = if (b & 0x80 != 0) -mag else mag;
    }
    break :blk t;
};

/// One NVFP4 row: e2m1 codes low nibble first, an e4m3 scale per 16, times the table's global scale.
fn dequantNvfp4Row(codes: []const u8, scales: []const u8, global: f32, out: []f32) void {
    for (0..out.len / 16) |g| {
        const sc = E4M3[scales[g]] * global;
        for (codes[g * 8 ..][0..8], 0..) |b, j| {
            out[g * 16 + 2 * j] = E2M1[b & 15] * sc;
            out[g * 16 + 2 * j + 1] = E2M1[b >> 4] * sc;
        }
    }
}

/// Persistent gather workers. Every row's three regions are one SSD read on
/// the cold 32 GB table (~100 us), 48 per token: serial mmap faults were ~5 ms
/// of every decode step, 16 fault threads ~0.7 ms, and more threads got SLOWER
/// (faults on one mapping serialize on the VM map lock), so workers `pread`
/// instead (dequantizing inline on prefill-width dispatches). Workers wake on a generation
/// bump and count themselves down; the caller spins (the job is ~100 us).
const PrefetchPool = struct {
    const N = 48;
    const MAX_ROWS = 64;
    const ROW_BUF = 512;
    /// The warmer only publishes this flag; measured state belongs to the inference thread.
    warm_finished: std.atomic.Value(bool) = .init(false),
    prefer_pool: bool = false,
    calib: Calibration = .{},
    /// Re-measures of a POOLED warm verdict so far, and prefill-width gathers to the next (0 = none due).
    rechecks: u8 = 0,
    recheck_in: u32 = 0,
    /// Highest `kv_len / min_kv` boundary already calibrated on this run (0 = below first boundary).
    kv_calib_step: u64 = 0,
    mu: std.Io.Mutex = .init,
    cv: std.Io.Condition = .init,
    gen: u64 = 0,
    quit: bool = false,
    table: ?*const NgramTable = null,
    rows: []const i64 = &.{},
    out: ?[]f32 = null,
    bufs: [MAX_ROWS][ROW_BUF]u8 = undefined,
    pending: std.atomic.Value(u32) = .init(0),
    failed: std.atomic.Value(u32) = .init(0),
    /// Fan-out rounds issued; the engagement counter the prefill test reads.
    runs: std.atomic.Value(u64) = .init(0),
    threads: [N]std.Thread = undefined,

    fn recordCalibration(self: *PrefetchPool, result: Calibration) void {
        self.calib = result;
        self.prefer_pool = plePrefillPrefetchArm(result.serial_ns, result.pool_ns);
        // A warm pool win can be a snapshot of a page cache still refilling the table; a serial win stands.
        const again = result.phase != .load and self.prefer_pool and self.rechecks < PLE_RECHECKS;
        self.recheck_in = if (again) @as(u32, PLE_RECHECK_FIRST) << @intCast(2 * self.rechecks) else 0;
    }

    /// Counts prefill-width gathers down to the next re-measure; true when it is due.
    fn recheckDue(self: *PrefetchPool, rows: usize) bool {
        if (self.recheck_in == 0 or rows < PREFILL_SAY_MIN_ROWS) return false;
        self.recheck_in -= 1;
        if (self.recheck_in != 0) return false;
        self.rechecks += 1;
        return true;
    }

    fn create() !*PrefetchPool {
        const a = std.heap.page_allocator;
        const p = try a.create(PrefetchPool);
        p.* = .{};
        var started: usize = 0;
        errdefer {
            p.shutdown(started);
            a.destroy(p);
        }
        for (0..N) |i| {
            // Past std's 256 KiB thread-local signal stack: glibc carves static TLS out of the thread's stack.
            p.threads[i] = try std.Thread.spawn(.{ .stack_size = 1024 * 1024 }, worker, .{ p, i });
            started += 1;
        }
        return p;
    }

    fn destroy(self: *PrefetchPool) void {
        self.shutdown(N);
        std.heap.page_allocator.destroy(self);
    }

    fn shutdown(self: *PrefetchPool, started: usize) void {
        const io = std.Io.Threaded.global_single_threaded.io();
        self.mu.lockUncancelable(io);
        self.quit = true;
        self.cv.broadcast(io);
        self.mu.unlock(io);
        for (self.threads[0..started]) |t| t.join();
    }

    /// Fan `(row, part)` preads into `bufs` (`out == null`) or whole-row pread + dequant into `out`.
    fn run(self: *PrefetchPool, table: *const NgramTable, rows: []const i64, out: ?[]f32) bool {
        _ = self.runs.fetchAdd(1, .monotonic);
        const io = std.Io.Threaded.global_single_threaded.io();
        self.mu.lockUncancelable(io);
        self.table = table;
        self.rows = rows;
        self.out = out;
        self.failed.store(0, .release);
        self.pending.store(N, .release);
        self.gen += 1;
        self.cv.broadcast(io);
        self.mu.unlock(io);
        while (self.pending.load(.acquire) != 0) std.atomic.spinLoopHint();
        return self.failed.load(.acquire) == 0;
    }

    fn worker(self: *PrefetchPool, idx: usize) void {
        const io = std.Io.Threaded.global_single_threaded.io();
        var seen: u64 = 0;
        while (true) {
            self.mu.lockUncancelable(io);
            while (self.gen == seen and !self.quit) self.cv.wait(io, &self.mu) catch {};
            if (self.quit) {
                self.mu.unlock(io);
                return;
            }
            seen = self.gen;
            const table = self.table.?;
            const rows = self.rows;
            const out_opt = self.out;
            self.mu.unlock(io);
            const parts = embedded_ple.partCount(table.fmt);
            if (out_opt) |out| {
                var row_buf: [ROW_BUF]u8 = undefined;
                const wl: usize = table.partLen(0);
                const sl: usize = table.partLen(1);
                const dim: usize = table.dim;
                var i = idx;
                while (i < rows.len) : (i += N) {
                    const r: u64 = @intCast(rows[i]);
                    var ok = true;
                    for (0..parts) |part| {
                        if (!table.preadSite(r, part, &row_buf)) {
                            ok = false;
                            break;
                        }
                    }
                    if (!ok) {
                        _ = self.failed.fetchAdd(1, .acq_rel);
                        continue;
                    }
                    table.dequantRow(row_buf[0..wl], row_buf[wl .. wl + sl], row_buf[wl + sl .. wl + 2 * sl], out[i * dim ..][0..dim]);
                }
            } else {
                var i = idx;
                while (i < rows.len * parts) : (i += N) {
                    if (!table.preadSite(@intCast(rows[i / parts]), i % parts, &self.bufs[i / parts])) _ = self.failed.fetchAdd(1, .acq_rel);
                }
            }
            _ = self.pending.fetchSub(1, .acq_rel);
        }
    }
};

/// One-shot engagement lines per arm; both arms say something.
/// Narrowest gather that is a genuine prefill chunk rather than a warmup forward.
pub const PREFILL_SAY_MIN_ROWS: usize = 1024;

/// [arm][bucket]: arm 0/1 = serial/pooled, bucket 0/1 = warmup/prefill width.
pub var ple_prefill_arm_said: [2][2]std.atomic.Value(bool) =
    .{ .{ .init(false), .init(false) }, .{ .init(false), .init(false) } };

fn notePrefillGatherArm(pooled: bool, rows: usize, prefer_pool: bool) void {
    const arm: usize = if (pooled) 1 else 0;
    const bucket: usize = if (rows >= PREFILL_SAY_MIN_ROWS) 1 else 0;
    if (ple_prefill_arm_said[arm][bucket].swap(true, .monotonic)) return;
    const width: []const u8 = if (bucket == 1) "prefill width" else "warmup width";
    const why: []const u8 = if (plePrefillPrefetchMode() != .kv_gated) "test override" else if (prefer_pool) "pool measured faster" else "KV gate";
    if (pooled) {
        log.info("[qwen4] PLE prefill gather: POOLED ({s}: {d} rows, 1 dispatch; {s})\n", .{ width, rows, why });
    } else {
        log.info("[qwen4] PLE prefill gather: SERIAL mmap walk ({s}: {d} rows; {s}, threshold {d})\n", .{ width, rows, why, plePrefillPrefetchMinKv() });
    }
}

/// Test seams for the prefill gate below.
pub var ple_prefill_prefetch_override: ?bool = null;
pub var ple_prefill_min_kv_override: ?u64 = null;

/// Long KV can evict a table that was resident at load. Past this threshold, re-measure
/// SERIAL vs POOLED every `PLE_KV_RECHECK_STEP` tokens so mid-band eviction is caught promptly.
pub const PREFILL_PREFETCH_MIN_KV: u64 = 262144;
pub const PLE_KV_RECHECK_STEP: u64 = 65_536;

pub fn pleKvRecheckStep(kv_len: u64, min_kv: u64) u64 {
    if (min_kv == 0 or kv_len < min_kv) return 0;
    return 1 + (kv_len - min_kv) / PLE_KV_RECHECK_STEP;
}

pub const PrefillPrefetchMode = enum { off, kv_gated, on };

const PLE_CALIBRATION_ROWS = 128;
const PLE_CALIBRATION_TRIALS = 5;
const PLE_CALIBRATION_STRIPES = 64;
/// Prefill-width gathers before a POOLED warm verdict's first re-measure; each later one waits 4x longer.
const PLE_RECHECK_FIRST = 16;
const PLE_RECHECKS = 6;
const CalibrationPhase = enum { load, warmed, recheck };
const Calibration = struct { serial_ns: u64 = 0, pool_ns: u64 = 0, phase: CalibrationPhase = .load };

fn medianNs(samples: []u64) u64 {
    std.mem.sort(u64, samples, {}, std.sort.asc(u64));
    return samples[samples.len / 2];
}

/// Fresh rows per phase and trial, so no trial reads pages an earlier one faulted in. Each arm owns every other
/// stripe: both span the whole file on disjoint rows, since a front-to-back warm can leave one end less cached.
fn calibrationRows(rows: u64, serial_rows: []i64, pool_rows: []i64, phase: CalibrationPhase, trial: usize) void {
    const stripe = @max(1, rows / (2 * PLE_CALIBRATION_STRIPES));
    const span = rows / (2 * stripe) * stripe;
    const base: u64 = switch (phase) {
        .load => SPLITMIX_GAMMA,
        .warmed => SPLITMIX_M1,
        .recheck => SPLITMIX_M2,
    };
    var seed: u64 = base +% @as(u64, trial) *% SPLITMIX_M2;
    for ([_][]i64{ serial_rows, pool_rows }, 0..) |arm_rows, arm| {
        for (arm_rows) |*r| {
            const k = splitmix64(seed) % span;
            r.* = @intCast((2 * (k / stripe) + @as(u64, arm)) * stripe + k % stripe);
            seed +%= SPLITMIX_GAMMA;
        }
    }
}

/// Require a win greater than 20%; ties, noise and unreadable timers retain serial.
pub fn plePrefillPrefetchArm(serial_ns: u64, pool_ns: u64) bool {
    if (serial_ns == 0 or pool_ns == 0) return false;
    return @as(u128, pool_ns) * 100 < @as(u128, serial_ns) * 80;
}

pub fn plePrefillPrefetchWanted(mode: PrefillPrefetchMode, kv_len: u64, min_kv: u64, prefer_pool: bool, kv_calibrated: bool) bool {
    return switch (mode) {
        .off => false,
        .on => true,
        .kv_gated => prefer_pool or (!kv_calibrated and kv_len >= min_kv),
    };
}

fn plePrefillPrefetchMinKv() u64 {
    return ple_prefill_min_kv_override orelse PREFILL_PREFETCH_MIN_KV;
}

fn plePrefillPrefetchMode() PrefillPrefetchMode {
    const v = ple_prefill_prefetch_override orelse return .kv_gated;
    return if (v) .on else .off;
}

fn plePrefillPrefetchEnabled(kv_len: u64, prefer_pool: bool, kv_calibrated: bool) bool {
    return plePrefillPrefetchWanted(plePrefillPrefetchMode(), kv_len, plePrefillPrefetchMinKv(), prefer_pool, kv_calibrated);
}

pub fn bf16ToF32(u: u16) f32 {
    return @bitCast(@as(u32, u) << 16);
}

pub fn f16ToF32(u: u16) f32 {
    return @as(f32, @as(f16, @bitCast(u)));
}

/// Round-to-nearest-even f32 -> bf16 bits, the PLE rows' upload format.
pub fn bf16Rne(v: f32) u16 {
    const u: u32 = @bitCast(v);
    return @intCast((u +% 0x7FFF +% ((u >> 16) & 1)) >> 16);
}

// ── tests ──

const testing = std.testing;

test "ngram hash reproduces the reference multipliers, primes and offsets" {
    const h = try NgramHash.init(248320, 3, 8, 20_000_000, 128, 1234, 0, 248044);
    try testing.expectEqual(@as(i64, 23703573157769), h.multipliers[0]);
    try testing.expectEqual(@as(i64, 20109073645365), h.multipliers[1]);
    try testing.expectEqual(@as(i64, 8052911324071), h.multipliers[2]);
    try testing.expectEqual(@as(i64, 20000003), h.vocab[0]);
    try testing.expectEqual(@as(i64, 20000171), h.vocab[15]);
    try testing.expectEqual(@as(i64, 300001275), h.offsets[15]);
    try testing.expectEqual(@as(u64, 320001536), h.total_rows);
}

test "ngram table rows fit from every row the hash reaches (a per-head pack) up to the padded total" {
    const h = try NgramHash.init(248320, 3, 8, 20_000_000, 128, 1234, 0, 248044);
    const reach: u64 = 300001275 + 20000171;
    for ([_]struct { rows: u64, fits: bool }{
        .{ .rows = reach, .fits = true },
        .{ .rows = h.total_rows, .fits = true },
        .{ .rows = reach - 1, .fits = false },
        .{ .rows = h.total_rows + 1, .fits = false },
    }) |c| try testing.expectEqual(c.fits, h.fitsTableRows(c.rows));
}

test "ngram row ids match the reference on an eos-split history" {
    // Reference (modeling_qwen4_exp.py, run in python): history
    // [eos, eos | 5, 7, eos, 9, 11]; shifts reset across the eos.
    const h = try NgramHash.init(248320, 3, 8, 20_000_000, 128, 1234, 0, 248044);
    const prev = [_]u32{ 248044, 248044 };
    const ids = [_]u32{ 5, 7, 248044, 9, 11 };
    var out: [5 * 16]i64 = undefined;
    h.rowIds(&prev, &ids, &out);
    const want = [5][16]i64{
        .{ 15389869, 39778609, 55713969, 62213332, 88817728, 118483999, 133731511, 155458159, 179763390, 197956758, 205378969, 220499474, 242466248, 265658744, 293662119, 315720898 },
        .{ 12441580, 26378836, 53347667, 75104214, 99467174, 114254887, 126436461, 156012011, 169119442, 187827161, 214803956, 239809754, 242938905, 266427765, 294337448, 314484167 },
        .{ 10204458, 27984170, 41283776, 68842151, 85621153, 118821647, 129504214, 158727320, 176298516, 181690702, 206665473, 238343128, 252151767, 267018740, 285543023, 319927855 },
        .{ 18043673, 37626835, 51159316, 78294604, 94015356, 106720349, 136526052, 144330141, 176817901, 186368539, 203707490, 230017629, 247662678, 266533413, 293096193, 307951937 },
        .{ 10041117, 28960672, 48420531, 71664411, 83016360, 106800418, 122476460, 150044571, 163654473, 184259024, 206781966, 224776026, 248853488, 273290488, 294849492, 303242927 },
    };
    for (want, 0..) |row, t| {
        for (row, 0..) |v, i| try testing.expectEqual(v, out[t * 16 + i]);
    }
}

test "ngram table row dequant follows the MLX affine nibble layout" {
    // Two rows, dim 32, 4-bit, one group: word k packs elements 8k..8k+7,
    // element i at nibble i % 8.
    var buf: [8 + 512 + 2 * 16 + 2 * 2 + 2 * 2]u8 = undefined;
    const header = "{\"__metadata__\":{\"bits\":\"4\",\"group_size\":\"32\"},\"weight\":{\"dtype\":\"U32\",\"shape\":[2,4],\"data_offsets\":[0,32]},\"scales\":{\"dtype\":\"BF16\",\"shape\":[2,1],\"data_offsets\":[32,36]},\"biases\":{\"dtype\":\"BF16\",\"shape\":[2,1],\"data_offsets\":[36,40]}}";
    var hdr: [512]u8 = @splat(' ');
    @memcpy(hdr[0..header.len], header);
    std.mem.writeInt(u64, buf[0..8], 512, .little);
    @memcpy(buf[8..520], &hdr);
    const data = buf[520..];
    // row 0: elements 0..31 = i % 16; row 1: all 3
    var i: u32 = 0;
    while (i < 4) : (i += 1) {
        var w: u32 = 0;
        var j: u32 = 0;
        while (j < 8) : (j += 1) w |= ((i * 8 + j) % 16) << @intCast(j * 4);
        std.mem.writeInt(u32, data[i * 4 ..][0..4], w, .little);
        std.mem.writeInt(u32, data[16 + i * 4 ..][0..4], 0x33333333, .little);
    }
    // scales: row0 = 0.5 (bf16 0x3F00), row1 = 2.0 (0x4000); biases: row0 = 1.0 (0x3F80), row1 = -1 (0xBF80)
    std.mem.writeInt(u16, data[32..34], 0x3F00, .little);
    std.mem.writeInt(u16, data[34..36], 0x4000, .little);
    std.mem.writeInt(u16, data[36..38], 0x3F80, .little);
    std.mem.writeInt(u16, data[38..40], 0xBF80, .little);
    const aligned = try std.heap.page_allocator.alignedAlloc(u8, .fromByteUnits(std.heap.page_size_min), buf.len);
    defer std.heap.page_allocator.free(aligned);
    @memcpy(aligned, &buf);
    const t = try NgramTable.parse(aligned, aligned[8..520], 520);
    try testing.expectEqual(@as(u32, 32), t.dim);
    var out: [32]f32 = undefined;
    t.row(0, &out);
    try testing.expectEqual(@as(f32, 1.0), out[0]);
    try testing.expectEqual(@as(f32, 0.5 * 7 + 1.0), out[7]);
    try testing.expectEqual(@as(f32, 0.5 * 15 + 1.0), out[31]);
    t.row(1, &out);
    try testing.expectEqual(@as(f32, 5.0), out[13]);
}

test "ngram table row dequant reads the dense mx.quantize packing at every width" {
    // mx.quantize packs element i at bit offset i*bits of the little-endian
    // u32 stream (wcols = dim*bits/32); at 3/5/6 bits elements straddle words.
    // dim 32, one group, q[i] = i % 4, scale 1, bias 0 ⇒ out[i] == i % 4.
    inline for ([_]u32{ 2, 3, 4, 5, 6, 8 }) |bits| {
        const wcols = 32 * bits / 32;
        var packed_words: [8]u32 = @splat(0);
        var i: u32 = 0;
        while (i < 32) : (i += 1) {
            const off = i * bits;
            const q: u64 = i % 4;
            const w = off / 32;
            packed_words[w] |= @truncate(q << @intCast(off % 32));
            if (off % 32 + bits > 32) packed_words[w + 1] |= @truncate(q >> @intCast(32 - off % 32));
        }
        var hbuf: [256]u8 = undefined;
        const header = try std.fmt.bufPrint(&hbuf, "{{\"__metadata__\":{{\"bits\":\"{d}\",\"group_size\":\"32\"}},\"weight\":{{\"dtype\":\"U32\",\"shape\":[1,{d}],\"data_offsets\":[0,{d}]}},\"scales\":{{\"dtype\":\"BF16\",\"shape\":[1,1],\"data_offsets\":[{d},{d}]}},\"biases\":{{\"dtype\":\"BF16\",\"shape\":[1,1],\"data_offsets\":[{d},{d}]}}}}", .{ bits, wcols, wcols * 4, wcols * 4, wcols * 4 + 2, wcols * 4 + 2, wcols * 4 + 4 });
        const total = 8 + 256 + wcols * 4 + 4;
        const buf = try std.heap.page_allocator.alignedAlloc(u8, .fromByteUnits(std.heap.page_size_min), total);
        defer std.heap.page_allocator.free(buf);
        @memset(buf, ' ');
        std.mem.writeInt(u64, buf[0..8], 256, .little);
        @memcpy(buf[8 .. 8 + header.len], header);
        const data = buf[264..];
        for (0..wcols) |w| std.mem.writeInt(u32, data[w * 4 ..][0..4], packed_words[w], .little);
        std.mem.writeInt(u16, data[wcols * 4 ..][0..2], 0x3F80, .little);
        std.mem.writeInt(u16, data[wcols * 4 + 2 ..][0..2], 0, .little);
        const t = try NgramTable.parse(buf, buf[8..264], 264);
        var out: [32]f32 = undefined;
        t.row(0, &out);
        for (out, 0..) |v, k| try testing.expectEqual(@as(f32, @floatFromInt(k % 4)), v);
    }
}

test "ngram affine CPU gather preserves the bits across quantization groups" {
    for ([_]u32{ 2, 3, 4, 5, 6, 8 }) |bits| {
        for ([_]u32{ 12, 32, 64, 128 }) |group_size| {
            const dim = group_size * 8;
            const weight_bytes = dim * bits / 8;
            var map: [1024 + 32]u8 align(std.heap.page_size_min) = @splat(0);
            const scales = [8]u16{ 0x3e91, 0xbe5b, 0x0001, 0x8000, 0x7f7f, 0x3f80, 0x0080, 0x0000 };
            const biases = [8]u16{ 0xbdb1, 0x3eab, 0x8001, 0x8000, 0x3e10, 0x8000, 0x3f00, 0x8000 };
            for (scales, biases, 0..) |sc, bi, group| {
                std.mem.writeInt(u16, map[weight_bytes + group * 2 ..][0..2], sc, .little);
                std.mem.writeInt(u16, map[weight_bytes + 16 + group * 2 ..][0..2], bi, .little);
            }
            const table: NgramTable = .{
                .map = map[0 .. weight_bytes + 32],
                .rows = 1,
                .dim = dim,
                .bits = bits,
                .group_size = group_size,
                .w_off = 0,
                .s_off = weight_bytes,
                .b_off = weight_bytes + 16,
                .wcols = weight_bytes / 4,
                .scols = 8,
            };
            var expected: [1024]f32 = undefined;
            for (expected[0..dim], 0..) |*value, i| {
                const q = (i * 37 + i / 8 * 11) & ((@as(usize, 1) << @intCast(bits)) - 1);
                for (0..bits) |bit| {
                    const offset = i * bits + bit;
                    map[offset / 8] |= @as(u8, @intCast((q >> @intCast(bit)) & 1)) << @intCast(offset % 8);
                }
                const group = i / group_size;
                value.* = @as(f32, @floatFromInt(q)) * bf16ToF32(scales[group]) + bf16ToF32(biases[group]);
            }
            var actual: [1024]f32 = undefined;
            table.gather(&.{0}, actual[0..dim], 0);
            try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(expected[0..dim]), std.mem.sliceAsBytes(actual[0..dim]));
        }
    }
}

test "ngram affine SIMD refuses scale columns that do not match the row width" {
    const words: [64]u8 = @splat(0);
    const scales: [16]u8 = @splat(0);
    const biases: [16]u8 = @splat(0);
    var out: [32]f32 = undefined;
    // 32 values at 4 bits is one group; the metadata here carries two.
    try testing.expect(!dequantAffineGroups(4, false, 32, &words, &scales, &biases, 1.0, &out));
}

test "ngram affine SIMD defers nonfinite metadata to scalar dequantization" {
    const words: [16]u8 = @splat(0);
    const bias = [2]u8{ 0xe2, 0x7f };
    var out: [32]f32 = undefined;
    for ([_][2]u8{ .{ 0xc1, 0x7f }, .{ 0, 0x7f }, .{ 0x80, 0x3f } }) |scale| {
        try testing.expect(!dequantAffineGroups(4, false, 32, &words, &scale, &bias, 1.0, &out));
    }
}

test "ngram table raw BF16 rows do not depend on quantization group size" {
    for ([_][]const u8{ "0", "1", "32", "1024" }) |group_size| {
        var header_buf: [512]u8 = undefined;
        const header = try std.fmt.bufPrint(
            &header_buf,
            "{{\"__metadata__\":{{\"format\":\"mlx-serve-ngram\",\"bits\":\"16\",\"group_size\":\"{s}\"}}," ++
                "\"weight\":{{\"dtype\":\"BF16\",\"shape\":[2,2],\"data_offsets\":[0,8]}}}}",
            .{group_size},
        );
        const buf = try ngramTestImage(header, 8);
        defer std.heap.page_allocator.free(buf);
        const values = [_]u16{ 0x3F80, 0xC000, 0x3F00, 0x4040 };
        for (values, 0..) |value, i| std.mem.writeInt(u16, buf[520 + i * 2 ..][0..2], value, .little);
        const table = try NgramTable.parse(buf, buf[8..520], 520);
        var row: [2]f32 = undefined;
        table.row(0, &row);
        try testing.expectEqualSlices(f32, &.{ 1.0, -2.0 }, &row);
        table.row(1, &row);
        try testing.expectEqualSlices(f32, &.{ 0.5, 3.0 }, &row);
    }
}

test "ngram table raw bf16 rows copy out converted without scales" {
    // bits 16: `weight` BF16 [2,4], no scales/biases keys at all.
    const header = "{\"__metadata__\":{\"format\":\"mlx-serve-ngram\",\"bits\":\"16\",\"group_size\":\"32\"},\"weight\":{\"dtype\":\"BF16\",\"shape\":[2,4],\"data_offsets\":[0,16]}}";
    const total = 8 + 256 + 16;
    const buf = try std.heap.page_allocator.alignedAlloc(u8, .fromByteUnits(std.heap.page_size_min), total);
    defer std.heap.page_allocator.free(buf);
    @memset(buf, ' ');
    std.mem.writeInt(u64, buf[0..8], 256, .little);
    @memcpy(buf[8 .. 8 + header.len], header);
    const data = buf[264..];
    const vals = [_]u16{ 0x3F80, 0xC000, 0x4000, 0x0000, 0xBF80, 0x3F00, 0xC040, 0x4040 };
    for (vals, 0..) |v, k| std.mem.writeInt(u16, data[k * 2 ..][0..2], v, .little);
    const t = try NgramTable.parse(buf, buf[8..264], 264);
    try testing.expectEqual(@as(u32, 16), t.bits);
    try testing.expectEqual(@as(u64, 2), t.rows);
    try testing.expectEqual(@as(u32, 4), t.dim);
    var out: [4]f32 = undefined;
    t.row(0, &out);
    try testing.expectEqualSlices(f32, &[_]f32{ 1.0, -2.0, 2.0, 0.0 }, &out);
    t.row(1, &out);
    try testing.expectEqualSlices(f32, &[_]f32{ -1.0, 0.5, -3.0, 3.0 }, &out);
}

test "embedded PLE rows carry the pack's global weight scale" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var gathered: [2][32]f32 = undefined;
    inline for (.{ embedded_ple.FixtureVariant.scale_unit, embedded_ple.FixtureVariant.scale_nonunit }, 0..) |variant, i| {
        var td = std.testing.tmpDir(.{});
        defer td.cleanup();
        try embedded_ple.writeFixture(&td, variant);
        var path_buf: [std.fs.max_path_bytes]u8 = undefined;
        const path_len = try td.dir.realPath(io, &path_buf);
        var table = try NgramTable.openEmbedded(path_buf[0..path_len], .{ .rows = 6, .dim = 32, .shards = 3 });
        defer table.close();
        table.row(5, &gathered[i]);
    }
    for (gathered[0], gathered[1]) |unit, doubled| try std.testing.expectEqual(unit * 2, doubled);
}

test "embedded PLE reads a ModelOpt NVFP4 table in a subdirectory" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = std.testing.tmpDir(.{});
    defer td.cleanup();
    try embedded_ple.writeNvfp4Fixture(&td);
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path_len = try td.dir.realPath(io, &path_buf);
    var table = try NgramTable.openEmbedded(path_buf[0..path_len], .{ .rows = 3, .dim = 32, .shards = 2 });
    defer table.close();
    const e2m1 = [_]f32{ 0.5, 1.0, 1.5 };
    var rows: [3][32]f32 = undefined;
    for (0..3) |r| {
        table.row(r, &rows[r]);
        for (rows[r], 0..) |v, i| try std.testing.expectEqual(e2m1[r] * @as(f32, if (i < 16) 1.0 else 2.0) * 0.5, v);
    }
    var gathered: [3 * 32]f32 = undefined;
    table.gather(&.{ 2, 0, 1 }, &gathered, 0);
    try std.testing.expectEqualSlices(f32, &rows[2], gathered[0..32]);
    try std.testing.expectEqualSlices(f32, &rows[1], gathered[64..96]);
    if (table.pool) |p| {
        var pooled: [3 * 32]f32 = undefined;
        try std.testing.expect(table.gatherPooled(p, &.{ 2, 0, 1 }, &pooled));
        try std.testing.expectEqualSlices(f32, &gathered, &pooled);
    }
}

test "embedded PLE refuses an NVFP4 table whose group is not 16" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = std.testing.tmpDir(.{});
    defer td.cleanup();
    try embedded_ple.writeNvfp4FixtureGroups(&td, true);
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path_len = try td.dir.realPath(io, &path_buf);
    try std.testing.expectError(error.EmbeddedPleGeometry, embedded_ple.openEmbedded(path_buf[0..path_len], .{ .rows = 3, .dim = 32, .shards = 2 }));
}

test "embedded PLE reads dense BF16 shards (weights only) under Qwen's, mlx-vlm's and mlx-lm's names" {
    const io = std.Io.Threaded.global_single_threaded.io();
    // Two equal-slice shards, or two heads: the fixture's shards hold 2 and 1 rows.
    var spec: embedded_ple.EmbeddedSpec = .{ .rows = 3, .dim = 4, .shards = 2, .n_heads = 2 };
    spec.head_rows[0..2].* = .{ 2, 1 };
    inline for (.{
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_",
        "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.",
        "model.layers.1.ple.ple_embedding.ngram_embedding.",
    }) |names| {
        var td = std.testing.tmpDir(.{});
        defer td.cleanup();
        try embedded_ple.writeBf16Fixture(&td, names);
        var path_buf: [std.fs.max_path_bytes]u8 = undefined;
        const path_len = try td.dir.realPath(io, &path_buf);
        var table = try NgramTable.openEmbedded(path_buf[0..path_len], spec);
        defer table.close();
        try std.testing.expectEqual(embedded_ple.Format.bf16, table.fmt);
        try std.testing.expectEqual(@as(u64, 24), table.embeddedPayloadBytes());
        var out: [4]f32 = undefined;
        for (0..3) |r| {
            table.row(r, &out);
            const v: f32 = @floatFromInt(r + 1);
            try std.testing.expectEqualSlices(f32, &.{ v, -v, 0.5, 2 }, &out);
        }
        var gathered: [8]f32 = undefined;
        table.gather(&.{ 2, 0 }, &gathered, 0);
        try std.testing.expectEqualSlices(f32, &.{ 3, -3, 0.5, 2, 1, -1, 0.5, 2 }, &gathered);
    }
    // A dense table beside a global weight_scale stays refused: its rows would be read unscaled.
    var scaled = std.testing.tmpDir(.{});
    defer scaled.cleanup();
    const p = "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.";
    try embedded_ple.writeBf16Fixture(&scaled, p ++ "shards.");
    try scaled.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = "{\"weight_map\":{\"" ++ p ++ "shards.0.weight\":\"a.safetensors\",\"" ++ p ++ "shards.1.weight\":\"b.safetensors\",\"" ++ p ++ "weight_scale\":\"a.safetensors\"}}" });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path_len = try scaled.dir.realPath(io, &path_buf);
    try std.testing.expectError(error.EmbeddedPleMissing, NgramTable.openEmbedded(path_buf[0..path_len], spec));
}

test "embedded PLE dequantizes an F8_E4M3 row with the pack's weight scale" {
    const io = std.Io.Threaded.global_single_threaded.io();
    {
        var td = std.testing.tmpDir(.{});
        defer td.cleanup();
        try embedded_ple.writeFp8Fixture(&td, false);
        var path_buf: [std.fs.max_path_bytes]u8 = undefined;
        const path_len = try td.dir.realPath(io, &path_buf);
        var table = try NgramTable.openEmbedded(path_buf[0..path_len], .{ .rows = 3, .dim = 4, .shards = 2 });
        defer table.close();
        try std.testing.expectEqual(embedded_ple.Format.fp8, table.fmt);
        var out: [4]f32 = undefined;
        table.row(0, &out);
        try std.testing.expectEqualSlices(f32, &.{ 0.5, -0.5, 0.25, 1 }, &out);
        table.row(1, &out);
        try std.testing.expectEqualSlices(f32, &.{ 1.5, 0.125, -0.25, 2 }, &out);
        table.row(2, &out);
        try std.testing.expectEqualSlices(f32, &.{ 0.375, 0.75, -1, 4 }, &out);
        var gathered: [8]f32 = undefined;
        table.gather(&.{ 2, 0 }, &gathered, 0);
        try std.testing.expectEqualSlices(f32, &.{ 0.375, 0.75, -1, 4, 0.5, -0.5, 0.25, 1 }, &gathered);
    }
    {
        var td = std.testing.tmpDir(.{});
        defer td.cleanup();
        try embedded_ple.writeFp8Fixture(&td, true);
        var path_buf: [std.fs.max_path_bytes]u8 = undefined;
        const path_len = try td.dir.realPath(io, &path_buf);
        var table = try NgramTable.openEmbedded(path_buf[0..path_len], .{ .rows = 3, .dim = 4, .shards = 2 });
        defer table.close();
        var out: [4]f32 = undefined;
        table.row(0, &out);
        try std.testing.expect(std.math.isNan(out[0]));
    }
}

test "embedded PLE reads the affine width off the shard geometry" {
    const io = std.Io.Threaded.global_single_threaded.io();
    const spec: EmbeddedSpec = .{ .rows = 2, .dim = 32, .shards = 1 };
    for ([_]u32{ 2, 3, 4, 5, 6, 8 }) |bits| {
        var td = std.testing.tmpDir(.{});
        defer td.cleanup();
        try embedded_ple.writeAffineFixture(&td, bits);
        var path_buf: [std.fs.max_path_bytes]u8 = undefined;
        const path_len = try td.dir.realPath(io, &path_buf);
        var table = try NgramTable.openEmbedded(path_buf[0..path_len], spec);
        defer table.close();
        try std.testing.expectEqual(bits, table.bits);
        var out: [32]f32 = undefined;
        table.row(1, &out);
        for (out) |v| try std.testing.expectEqual(@as(f32, @floatFromInt((@as(u32, 1) << @intCast(bits)) - 1)), v);
    }
    var td = std.testing.tmpDir(.{});
    defer td.cleanup();
    try embedded_ple.writeAffineFixture(&td, 7);
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path_len = try td.dir.realPath(io, &path_buf);
    try std.testing.expectError(error.EmbeddedPleGeometry, embedded_ple.openEmbedded(path_buf[0..path_len], spec));
}

test "embedded PLE rows and gathers match the merged table" {
    var td = std.testing.tmpDir(.{});
    defer td.cleanup();
    try embedded_ple.writeFixture(&td, .valid);
    const io = std.Io.Threaded.global_single_threaded.io();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path_len = try td.dir.realPath(io, &path_buf);
    var embedded = try NgramTable.openEmbedded(path_buf[0..path_len], .{ .rows = 6, .dim = 32, .shards = 3 });
    defer embedded.close();
    try std.testing.expectEqual(@as(u64, 120), embedded.embeddedPayloadBytes());

    const header = "{\"__metadata__\":{\"format\":\"mlx-serve-ngram\",\"bits\":\"4\",\"group_size\":\"32\"}," ++
        "\"weight\":{\"dtype\":\"U32\",\"shape\":[6,4],\"data_offsets\":[0,96]}," ++
        "\"scales\":{\"dtype\":\"BF16\",\"shape\":[6,1],\"data_offsets\":[96,108]}," ++
        "\"biases\":{\"dtype\":\"BF16\",\"shape\":[6,1],\"data_offsets\":[108,120]}}";
    const flat_buf = try std.testing.allocator.alignedAlloc(u8, .fromByteUnits(std.heap.page_size_min), 8 + 512 + 120);
    defer std.testing.allocator.free(flat_buf);
    std.mem.writeInt(u64, flat_buf[0..8], 512, .little);
    @memset(flat_buf[8..520], ' ');
    @memcpy(flat_buf[8 .. 8 + header.len], header);
    for (0..6) |r| {
        const parts = embedded.embedded.?.rowParts(r);
        @memcpy(flat_buf[520 + r * 16 ..][0..16], parts.weight);
        @memcpy(flat_buf[520 + 96 + r * 2 ..][0..2], parts.scales);
        @memcpy(flat_buf[520 + 108 + r * 2 ..][0..2], parts.biases);
    }
    const flat = try NgramTable.parse(flat_buf, flat_buf[8..520], 520);
    const ids = [_]i64{ 5, 1, 2, 0, 3, 5, 4 };
    var want: [ids.len * 32]f32 = undefined;
    var serial: [ids.len * 32]f32 = undefined;
    var pooled: [ids.len * 32]f32 = undefined;
    flat.gather(&ids, &want, 0);
    {
        const pool = embedded.pool;
        embedded.pool = null;
        defer embedded.pool = pool;
        embedded.gather(&ids, &serial, 0);
    }
    try std.testing.expectEqualSlices(f32, &want, &serial);
    try std.testing.expectEqual(@as(f32, 5), want[0]);
    if (embedded.pool != null) {
        embedded.gather(&ids, &pooled, 0);
        try std.testing.expectEqualSlices(f32, &want, &pooled);
    }
}

/// Module-owned state for one loaded qwen4_exp model: the n-gram hash and
/// the mmapped table. Non-null on `Trunk.qwen4` ⇒ the arch is served
/// serially with speculation off (`ownsModuleDecodeState`), which is what
/// the per-request PLE/indexer state in `SSMCacheEntry.aux_state` needs
/// until the snapshot machinery carries it.
pub const Qwen4State = struct {
    hash: NgramHash,
    /// Null without a PLE layer (dense Qwen4): only a PLE layer's forward reads it.
    table: ?NgramTable,
    /// The table as one no-copy GPU buffer; null = the host gather serves every forward.
    gpu: ?ple_gpu.Table = null,

    pub fn deinit(self: *Qwen4State) void {
        if (self.table) |*t| t.close();
        if (self.gpu) |g| g.release();
        self.gpu = null;
    }
};

test "ngram prefill prefetch is KV-GATED: uncalibrated long KV pools, calibrated long KV trusts measurement" {
    const min = PREFILL_PREFETCH_MIN_KV;
    try testing.expect(!plePrefillPrefetchWanted(.kv_gated, 0, min, false, false));
    for ([_]u64{ 4096, 8192, 16_384, 65_536, 131_072, 262_143 }) |kv| {
        try testing.expect(!plePrefillPrefetchWanted(.kv_gated, kv, min, false, false));
    }
    // Uncalibrated long KV falls back to POOLED safely; once calibrated at that KV step, trusts prefer_pool.
    try testing.expect(plePrefillPrefetchWanted(.kv_gated, min, min, false, false));
    try testing.expect(plePrefillPrefetchWanted(.kv_gated, 355_000, min, false, false));
    try testing.expect(!plePrefillPrefetchWanted(.kv_gated, min, min, false, true));
    try testing.expect(!plePrefillPrefetchWanted(.kv_gated, 1_000_000, min, false, true));
    try testing.expect(plePrefillPrefetchWanted(.kv_gated, 1_000_000, min, true, true));
    try testing.expect(plePrefillPrefetchWanted(.kv_gated, 8192, 4096, false, false));
    try testing.expect(!plePrefillPrefetchWanted(.kv_gated, 8192, 131_072, false, false));
    try testing.expect(!plePrefillPrefetchWanted(.off, 1_000_000, min, false, false));
    try testing.expect(plePrefillPrefetchWanted(.on, 0, min, false, false));
}

test "ngram prefill calibration: margin, invalid timers and explicit overrides" {
    try testing.expect(plePrefillPrefetchArm(1000, 799));
    for ([_]u64{ 0, 800, 900, 1000, 2000 }) |pool_ns| {
        try testing.expect(!plePrefillPrefetchArm(1000, pool_ns));
    }
    try testing.expect(!plePrefillPrefetchArm(0, 1000));
    try testing.expect(!plePrefillPrefetchArm(std.math.maxInt(u64), std.math.maxInt(u64)));
    try testing.expect(plePrefillPrefetchWanted(.kv_gated, 0, PREFILL_PREFETCH_MIN_KV, true, false));
    try testing.expect(!plePrefillPrefetchWanted(.off, 1_000_000, 0, true, false));
    try testing.expect(plePrefillPrefetchWanted(.on, 0, PREFILL_PREFETCH_MIN_KV, false, false));
}

test "ngram prefill calibration: warm measurements replace the cold policy" {
    var pool: PrefetchPool = .{};
    pool.recordCalibration(.{ .serial_ns = 1000, .pool_ns = 100, .phase = .load });
    try testing.expect(pool.prefer_pool);
    pool.recordCalibration(.{ .serial_ns = 100, .pool_ns = 1000, .phase = .warmed });
    try testing.expect(!pool.prefer_pool);
    pool.recordCalibration(.{ .serial_ns = 1000, .pool_ns = 100, .phase = .warmed });
    try testing.expect(pool.prefer_pool);
}

test "ngram prefill calibration: one slow sample does not pick the arm" {
    // A warm table's serial walk sampled 3.8 ms once, against ~0.5 ms on every other trial.
    var serial = [_]u64{ 3_820_000, 480_000, 500_000, 470_000, 490_000 };
    var pool = [_]u64{ 540_000, 550_000, 530_000, 560_000, 545_000 };
    try testing.expect(!plePrefillPrefetchArm(medianNs(&serial), medianNs(&pool)));
    // A cold table: the pool wins on every trial but one.
    var cold_serial = [_]u64{ 31_000_000, 2_000_000, 29_000_000, 33_000_000, 30_000_000 };
    var cold_pool = [_]u64{ 2_100_000, 2_200_000, 9_000_000, 2_000_000, 2_300_000 };
    try testing.expect(plePrefillPrefetchArm(medianNs(&cold_serial), medianNs(&cold_pool)));
}

test "ngram prefill calibration: both arms sample the whole table, on disjoint rows" {
    for ([_]u64{ 256, 257, 320_000_000 }) |rows| {
        var serial_rows: [PLE_CALIBRATION_ROWS]i64 = undefined;
        var pool_rows: [PLE_CALIBRATION_ROWS]i64 = undefined;
        calibrationRows(rows, &serial_rows, &pool_rows, .load, 0);
        const load_rows = serial_rows;
        for ([_]CalibrationPhase{ .load, .warmed, .recheck }) |phase| {
            for (0..PLE_CALIBRATION_TRIALS * (PLE_RECHECKS + 1)) |trial| {
                calibrationRows(rows, &serial_rows, &pool_rows, phase, trial);
                var low = [2]usize{ 0, 0 };
                for (serial_rows) |r| {
                    try testing.expect(r >= 0 and r < rows);
                    try testing.expect(std.mem.indexOfScalar(i64, &pool_rows, r) == null);
                    if (r < rows / 2) low[0] += 1;
                }
                for (pool_rows) |r| {
                    try testing.expect(r >= 0 and r < rows);
                    if (r < rows / 2) low[1] += 1;
                }
                // A warm read front to back caches one end of the table better: each arm samples both.
                for (low) |n| try testing.expect(n >= PLE_CALIBRATION_ROWS / 4 and n <= PLE_CALIBRATION_ROWS * 3 / 4);
            }
        }
        try testing.expect(!std.mem.eql(i64, &load_rows, &serial_rows));
        calibrationRows(rows, &serial_rows, &pool_rows, .load, 1);
        if (rows > 1 << 20) try testing.expect(!std.mem.eql(i64, &load_rows, &serial_rows));
        var recheck_rows: [PLE_CALIBRATION_ROWS]i64 = undefined;
        calibrationRows(rows, &recheck_rows, &pool_rows, .recheck, PLE_CALIBRATION_TRIALS);
        calibrationRows(rows, &serial_rows, &pool_rows, .recheck, 2 * PLE_CALIBRATION_TRIALS);
        if (rows > 1 << 20) try testing.expect(!std.mem.eql(i64, &recheck_rows, &serial_rows));
    }
}

test "ngram prefill calibration: a POOLED warm verdict is re-measured, a SERIAL one stands" {
    const wide = PREFILL_SAY_MIN_ROWS;
    const cold_serial: Calibration = .{ .serial_ns = 11_340_000, .pool_ns = 490_000, .phase = .warmed };
    // The load verdict precedes the warm: only a warm verdict schedules re-measures.
    var pool: PrefetchPool = .{};
    pool.recordCalibration(.{ .serial_ns = 10_380_000, .pool_ns = 1_050_000, .phase = .load });
    try testing.expect(pool.prefer_pool);
    for (0..4 * PLE_RECHECK_FIRST) |_| try testing.expect(!pool.recheckDue(wide));
    // Every 4x more prefill-width gathers, a bounded number of times; warmup and verify widths never count.
    pool.recordCalibration(cold_serial);
    var gap: usize = PLE_RECHECK_FIRST;
    for (0..PLE_RECHECKS) |_| {
        for (0..gap - 1) |_| {
            try testing.expect(!pool.recheckDue(wide - 1));
            try testing.expect(!pool.recheckDue(wide));
        }
        try testing.expect(pool.recheckDue(4544));
        pool.recordCalibration(.{ .serial_ns = cold_serial.serial_ns, .pool_ns = cold_serial.pool_ns, .phase = .recheck });
        try testing.expect(pool.prefer_pool);
        gap *= 4;
    }
    for (0..2 * gap) |_| try testing.expect(!pool.recheckDue(wide));

    // A re-measure that reads SERIAL settles the boot.
    var settled: PrefetchPool = .{};
    settled.recordCalibration(cold_serial);
    for (0..PLE_RECHECK_FIRST - 1) |_| try testing.expect(!settled.recheckDue(wide));
    try testing.expect(settled.recheckDue(wide));
    settled.recordCalibration(.{ .serial_ns = 360_000, .pool_ns = 570_000, .phase = .recheck });
    try testing.expect(!settled.prefer_pool);
    for (0..1 << 16) |_| try testing.expect(!settled.recheckDue(wide));

    var serial: PrefetchPool = .{};
    serial.recordCalibration(.{ .serial_ns = 420_000, .pool_ns = 570_000, .phase = .warmed });
    try testing.expect(!serial.prefer_pool);
    for (0..1 << 16) |_| try testing.expect(!serial.recheckDue(wide));
}

/// A split GGUF whose second shard holds an IQ4_NL n-gram table (`rows` x `dim`, random payload, finite scales) behind
/// another tensor, so the table sits at a nonzero offset: `table_at` is its byte offset in `shard`.
pub const GgufTable = struct {
    td: std.testing.TmpDir,
    shard: std.ArrayList(u8),
    table_at: usize,
    table: NgramTable,

    pub fn deinit(self: *GgufTable) void {
        self.table.close();
        self.shard.deinit(testing.allocator);
        self.td.cleanup();
    }
};

pub fn writeGgufTable(rows: u64, dim: u64, seed: u64) !GgufTable {
    const quants = gguf.quants;
    const W = struct {
        b: std.ArrayList(u8) = .empty,
        fn num(w: *@This(), v: anytype) !void {
            try w.b.appendSlice(testing.allocator, std.mem.asBytes(&v));
        }
        fn str(w: *@This(), s: []const u8) !void {
            try w.num(@as(u64, s.len));
            try w.b.appendSlice(testing.allocator, s);
        }
        fn head(w: *@This(), tensors: u64, no: u16) !void {
            try w.b.appendSlice(testing.allocator, "GGUF");
            try w.num(@as(u32, 3));
            try w.num(tensors);
            try w.num(@as(u64, 2));
            for ([_][]const u8{ "split.no", "split.count" }, [_]u16{ no, 2 }) |k, v| {
                try w.str(k);
                try w.num(@as(u32, 2));
                try w.num(v);
            }
        }
        fn tensor(w: *@This(), name: []const u8, d0: u64, d1: u64, ty: u32, off: u64) !void {
            try w.str(name);
            try w.num(@as(u32, 2));
            try w.num(d0);
            try w.num(d1);
            try w.num(ty);
            try w.num(off);
        }
    };
    var s1: W = .{};
    defer s1.b.deinit(testing.allocator);
    try s1.head(0, 0);
    var s2: W = .{};
    errdefer s2.b.deinit(testing.allocator);
    try s2.head(2, 1);
    // Another tensor first, so the table sits at a nonzero offset of its shard.
    try s2.tensor("x.weight", 32, 1, @backingInt(quants.GgmlType.q8_0), 0);
    try s2.tensor(gguf.arch.qwen4exp.table_name, dim, rows, @backingInt(quants.GgmlType.iq4_nl), 64);
    while (s2.b.items.len % 32 != 0) try s2.b.append(testing.allocator, 0);
    try s2.b.appendNTimes(testing.allocator, 0, 64);
    const table_at = s2.b.items.len;
    var prng = std.Random.DefaultPrng.init(seed);
    for (0..rows * dim / 32) |blk| {
        var block: [18]u8 = undefined;
        prng.random().bytes(&block);
        const d: f16 = @floatCast(0.01 * @as(f32, @floatFromInt(blk % 7 + 1)));
        @memcpy(block[0..2], std.mem.asBytes(&d));
        try s2.b.appendSlice(testing.allocator, &block);
    }

    var td = std.testing.tmpDir(.{});
    errdefer td.cleanup();
    const io = std.Io.Threaded.global_single_threaded.io();
    try td.dir.writeFile(io, .{ .sub_path = "t-00001-of-00002.gguf", .data = s1.b.items });
    try td.dir.writeFile(io, .{ .sub_path = "t-00002-of-00002.gguf", .data = s2.b.items });
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const root_len = try td.dir.realPath(io, &pbuf);
    var full: [std.fs.max_path_bytes]u8 = undefined;
    const path = try std.fmt.bufPrint(&full, "{s}/t-00001-of-00002.gguf", .{pbuf[0..root_len]});

    warm_override = false;
    defer warm_override = null;
    return .{ .td = td, .shard = s2.b, .table_at = table_at, .table = try NgramTable.open(path) };
}

test "ngram table: a split GGUF's IQ4_NL table reads in place from the shard that holds it" {
    const quants = gguf.quants;
    const ROWS: u64 = 300;
    const DIM: u64 = 64;
    const RB: usize = DIM / 32 * 18;
    var fx = try writeGgufTable(ROWS, DIM, 0x1a4);
    defer fx.deinit();
    const t = &fx.table;
    try testing.expectEqual(embedded_ple.Format.ggml, t.fmt);
    try testing.expectEqual(ROWS, t.rows);
    try testing.expectEqual(@as(u32, DIM), t.dim);
    var want: [DIM]f32 = undefined;
    var got: [DIM]f32 = undefined;
    const ids = [_]i64{ 0, 299, 17, 150 };
    for (ids) |r| {
        const at = fx.table_at + @as(usize, @intCast(r)) * RB;
        try quants.dequantize(.iq4_nl, fx.shard.items[at..][0..RB], &want);
        t.row(@intCast(r), &got);
        try testing.expectEqualSlices(f32, &want, &got);
    }
    // The reader pool's preads land on the same bytes as the mmap walk.
    const p = t.pool orelse return error.SkipZigTest;
    var serial: [ids.len * DIM]f32 = undefined;
    var pooled: [ids.len * DIM]f32 = undefined;
    t.gatherSerial(&ids, &serial);
    try testing.expect(t.gatherPooled(p, &ids, &pooled));
    try testing.expectEqualSlices(f32, &serial, &pooled);
}

test "ngram prefill gather: 4096 rows through the pool equal the direct mmap read" {
    // 4-bit, group 32, dim 32 -> wcols 4 u32, scols 1. 4096 rows = 1 pool dispatch.
    const ROWS: usize = 4096;
    const HDR: usize = 512;
    const W: usize = ROWS * 16;
    const SB: usize = ROWS * 2;
    const buf = try testing.allocator.alloc(u8, 8 + HDR + W + 2 * SB);
    defer testing.allocator.free(buf);
    const header = "{\"__metadata__\":{\"bits\":\"4\",\"group_size\":\"32\"}," ++
        "\"weight\":{\"dtype\":\"U32\",\"shape\":[4096,4],\"data_offsets\":[0,65536]}," ++
        "\"scales\":{\"dtype\":\"BF16\",\"shape\":[4096,1],\"data_offsets\":[65536,73728]}," ++
        "\"biases\":{\"dtype\":\"BF16\",\"shape\":[4096,1],\"data_offsets\":[73728,81920]}}";
    std.mem.writeInt(u64, buf[0..8], HDR, .little);
    @memset(buf[8 .. 8 + HDR], ' ');
    @memcpy(buf[8..][0..header.len], header);
    for (buf[8 + HDR ..], 0..) |*b, i| b.* = @truncate(i *% 31 +% 7);

    var td = std.testing.tmpDir(.{});
    defer td.cleanup();
    const io = std.Io.Threaded.global_single_threaded.io();
    try td.dir.writeFile(io, .{ .sub_path = "ngram_table.bin", .data = buf });
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const root_len = try td.dir.realPath(io, &pbuf);
    var full: [std.fs.max_path_bytes]u8 = undefined;
    const path = try std.fmt.bufPrint(&full, "{s}/ngram_table.bin", .{pbuf[0..root_len]});

    warm_override = false; // the warm thread would race the fd for no benefit
    defer warm_override = null;
    var t = try NgramTable.open(path);
    defer t.close();
    const pool = t.pool orelse return error.SkipZigTest;
    try testing.expectEqual(@as(u32, 32), t.dim);

    // Calibration runs every trial through the actual mmap and pool, then leaves row values unchanged.
    t.calibrateArm();
    try testing.expectEqual(@as(u64, PLE_CALIBRATION_TRIALS), pool.runs.load(.monotonic));
    try testing.expect(pool.calib.serial_ns > 0 and pool.calib.pool_ns > 0);
    try testing.expectEqual(plePrefillPrefetchArm(pool.calib.serial_ns, pool.calib.pool_ns), pool.prefer_pool);
    pool.prefer_pool = false;

    const ids = try testing.allocator.alloc(i64, ROWS);
    defer testing.allocator.free(ids);
    for (ids, 0..) |*r, i| r.* = @intCast((i *% 1237) % ROWS);
    const ref = try testing.allocator.alloc(f32, ROWS * t.dim);
    defer testing.allocator.free(ref);
    const got = try testing.allocator.alloc(f32, ROWS * t.dim);
    defer testing.allocator.free(got);

    ple_prefill_arm_said[0][0].store(false, .monotonic);
    ple_prefill_arm_said[0][1].store(false, .monotonic);
    ple_prefill_arm_said[1][0].store(false, .monotonic);
    ple_prefill_arm_said[1][1].store(false, .monotonic);
    const said = struct {
        fn f(arm: usize, bucket: usize) bool {
            return ple_prefill_arm_said[arm][bucket].load(.monotonic);
        }
    }.f;

    // Below the kv gate: serial mmap walk, no pool round.
    ple_prefill_min_kv_override = 65_536;
    defer ple_prefill_min_kv_override = null;
    const before = pool.runs.load(.monotonic);
    t.gather(ids, ref, 8192);
    try testing.expectEqual(before, pool.runs.load(.monotonic));
    try testing.expect(said(0, 1));
    try testing.expect(!said(0, 0));
    try testing.expect(!said(1, 1) and !said(1, 0));

    // Past the threshold: crossing `min_kv` triggers calibration, and advancing another
    // `PLE_KV_RECHECK_STEP` (64K) inside the band re-measures even after a SERIAL verdict.
    t.gather(ids, got, 65_536);
    const cal_rounds: u64 = PLE_CALIBRATION_TRIALS;
    try testing.expectEqual(@as(u64, 1), pool.kv_calib_step);
    const expected_after_kv1 = before + cal_rounds + if (pool.prefer_pool) @as(u64, 1) else 0;
    try testing.expectEqual(expected_after_kv1, pool.runs.load(.monotonic));
    try testing.expectEqualSlices(f32, ref, got);

    pool.prefer_pool = false;
    const before_kv2 = pool.runs.load(.monotonic);
    t.gather(ids, got, 65_536 + PLE_KV_RECHECK_STEP);
    try testing.expectEqual(@as(u64, 2), pool.kv_calib_step);
    const expected_after_kv2 = before_kv2 + cal_rounds + if (pool.prefer_pool) @as(u64, 1) else 0;
    try testing.expectEqual(expected_after_kv2, pool.runs.load(.monotonic));
    try testing.expectEqualSlices(f32, ref, got);

    // If calibration chose POOLED (or when prefer_pool is true), subsequent gathers at that KV step pool.
    pool.prefer_pool = true;
    const pooled_before = pool.runs.load(.monotonic);
    t.gather(ids, got, 65_536 + PLE_KV_RECHECK_STEP);
    try testing.expectEqual(pooled_before + 1, pool.runs.load(.monotonic));
    try testing.expect(said(1, 1));
    try testing.expect(!said(1, 0));
    try testing.expectEqualSlices(f32, ref, got);

    // A measured pool win must engage below the KV gate without changing any row.
    const calibrated_before = pool.runs.load(.monotonic);
    t.gather(ids, got, 8192);
    try testing.expectEqual(calibrated_before + 1, pool.runs.load(.monotonic));
    try testing.expectEqualSlices(f32, ref, got);

    ple_prefill_prefetch_override = false;
    defer ple_prefill_prefetch_override = null;
    const forced_off = pool.runs.load(.monotonic);
    t.gather(ids, got, 1_000_000);
    try testing.expectEqual(forced_off, pool.runs.load(.monotonic));
    try testing.expectEqualSlices(f32, ref, got);
    ple_prefill_prefetch_override = true;
    t.gather(ids, got, 0);
    try testing.expectEqual(forced_off + 1, pool.runs.load(.monotonic));
    try testing.expectEqualSlices(f32, ref, got);

    // A wide-but-short gather (> MAX_ROWS, < PREFILL_SAY_MIN_ROWS) reports the warmup bucket.
    // Boundary check: 0 rows -> 0 dispatches, 64 rows -> 1 part-parallel dispatch, 65 rows -> 1 row-parallel dispatch.
    const b0 = pool.runs.load(.monotonic);
    try testing.expect(t.gatherPooled(pool, ids[0..0], got[0..0]));
    try testing.expectEqual(b0, pool.runs.load(.monotonic));
    try testing.expect(t.gatherPooled(pool, ids[0..PrefetchPool.MAX_ROWS], got[0 .. PrefetchPool.MAX_ROWS * t.dim]));
    try testing.expectEqual(b0 + 1, pool.runs.load(.monotonic));
    try testing.expectEqualSlices(f32, ref[0 .. PrefetchPool.MAX_ROWS * t.dim], got[0 .. PrefetchPool.MAX_ROWS * t.dim]);
    try testing.expect(t.gatherPooled(pool, ids[0 .. PrefetchPool.MAX_ROWS + 1], got[0 .. (PrefetchPool.MAX_ROWS + 1) * t.dim]));
    try testing.expectEqual(b0 + 2, pool.runs.load(.monotonic));
    try testing.expectEqualSlices(f32, ref[0 .. (PrefetchPool.MAX_ROWS + 1) * t.dim], got[0 .. (PrefetchPool.MAX_ROWS + 1) * t.dim]);
    const warm = ids[0..128];
    const w_out = try testing.allocator.alloc(f32, warm.len * t.dim);
    defer testing.allocator.free(w_out);
    t.gather(warm, w_out, 0); // forced on: the warmup forward runs at kv 0
    try testing.expect(said(1, 0));
    try testing.expectEqualSlices(f32, got[0 .. warm.len * t.dim], w_out);

    const serial_warm_before = said(0, 0);
    const dec = ids[0..16];
    const d_ref = try testing.allocator.alloc(f32, dec.len * t.dim);
    defer testing.allocator.free(d_ref);
    const d_got = try testing.allocator.alloc(f32, dec.len * t.dim);
    defer testing.allocator.free(d_got);
    ple_prefill_prefetch_override = false;
    const dec_before = pool.runs.load(.monotonic);
    t.gather(dec, d_ref, 1_000_000);
    try testing.expectEqual(dec_before + 1, pool.runs.load(.monotonic)); // still pooled
    ple_prefill_prefetch_override = true;
    t.gather(dec, d_got, 0);
    try testing.expectEqualSlices(f32, d_ref, d_got);
    try testing.expectEqual(serial_warm_before, said(0, 0));

    // Warming must publish a refresh without borrowing the inference thread's reader pool.
    ple_prefill_prefetch_override = null;
    const phase_before_warm = pool.calib.phase;
    warm_override = true;
    const before_warm = pool.runs.load(.monotonic);
    t.startWarm();
    (t.warm_thread orelse return error.WarmThreadMissing).join();
    t.warm_thread = null;
    try testing.expectEqual(before_warm, pool.runs.load(.monotonic));
    try testing.expect(pool.warm_finished.load(.acquire));
    try testing.expectEqual(phase_before_warm, pool.calib.phase);

    // Decode and explicit overrides leave refresh pending; automatic prefill consumes it once.
    t.gather(dec, d_got, 0);
    try testing.expect(pool.warm_finished.load(.acquire));
    ple_prefill_prefetch_override = false;
    t.gather(ids, got, 0);
    try testing.expect(pool.warm_finished.load(.acquire));
    ple_prefill_prefetch_override = null;
    t.gather(ids, got, 0);
    try testing.expect(!pool.warm_finished.load(.acquire));
    try testing.expectEqual(CalibrationPhase.warmed, pool.calib.phase);
    try testing.expectEqualSlices(f32, ref, got);
    const after_refresh = pool.runs.load(.monotonic);
    t.gather(ids, got, 0);
    try testing.expectEqual(after_refresh + @as(u64, if (pool.prefer_pool) 1 else 0), pool.runs.load(.monotonic));

    // A POOLED warm verdict re-measures through both real arms at its 16th prefill gather; overrides never count.
    pool.recordCalibration(.{ .serial_ns = 11_340_000, .pool_ns = 490_000, .phase = .warmed });
    ple_prefill_prefetch_override = true;
    for (0..PLE_RECHECK_FIRST) |_| t.gather(ids, got, 0);
    ple_prefill_prefetch_override = null;
    t.gather(dec, d_got, 0);
    t.gather(warm, w_out, 0);
    for (0..PLE_RECHECK_FIRST - 1) |_| {
        const r0 = pool.runs.load(.monotonic);
        t.gather(ids, got, 0);
        try testing.expectEqual(r0 + 1, pool.runs.load(.monotonic));
    }
    try testing.expectEqual(CalibrationPhase.warmed, pool.calib.phase);
    const before_recheck = pool.runs.load(.monotonic);
    t.gather(ids, got, 0);
    try testing.expectEqual(CalibrationPhase.recheck, pool.calib.phase);
    const calibration_runs: u64 = PLE_CALIBRATION_TRIALS;
    try testing.expectEqual(before_recheck + calibration_runs + @as(u64, if (pool.prefer_pool) 1 else 0), pool.runs.load(.monotonic));
    try testing.expectEqualSlices(f32, ref, got);
}

test "ngram table warm: touches the whole file in the background; close() joins mid-warm" {
    // The 4-bit fixture from the nibble-layout test, written to a real file
    // so open()'s kept fd serves the warm preads.
    var buf: [8 + 512 + 2 * 16 + 2 * 2 + 2 * 2]u8 = undefined;
    const header = "{\"__metadata__\":{\"bits\":\"4\",\"group_size\":\"32\"},\"weight\":{\"dtype\":\"U32\",\"shape\":[2,4],\"data_offsets\":[0,32]},\"scales\":{\"dtype\":\"BF16\",\"shape\":[2,1],\"data_offsets\":[32,36]},\"biases\":{\"dtype\":\"BF16\",\"shape\":[2,1],\"data_offsets\":[36,40]}}";
    var hdr: [512]u8 = @splat(' ');
    @memcpy(hdr[0..header.len], header);
    std.mem.writeInt(u64, buf[0..8], 512, .little);
    @memcpy(buf[8..520], &hdr);
    @memset(buf[520..], 0x33);
    var td = std.testing.tmpDir(.{});
    defer td.cleanup();
    const io = std.Io.Threaded.global_single_threaded.io();
    try td.dir.writeFile(io, .{ .sub_path = "ngram_table.bin", .data = &buf });
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const root_len = try td.dir.realPath(io, &pbuf);
    var full: [std.fs.max_path_bytes]u8 = undefined;
    const path = try std.fmt.bufPrint(&full, "{s}/ngram_table.bin", .{pbuf[0..root_len]});

    warm_override = true;
    defer warm_override = null;
    const owed = startup_work.pending();
    var t = try NgramTable.open(path);
    t.startWarm();
    try testing.expect(t.warm_thread != null);
    var spins: u32 = 0;
    while (t.warm_bytes.load(.acquire) < buf.len) : (spins += 1) {
        if (spins > 10_000) return error.WarmNeverFinished;
        var ts: std.c.timespec = .{ .sec = 0, .nsec = 1_000_000 };
        _ = std.c.nanosleep(&ts, null);
    }
    try testing.expectEqual(@as(u64, buf.len), t.warm_bytes.load(.acquire));
    // The pass just read every byte, so the page cache holds the whole file; `/props` sees it
    // through the published sample, and close() takes the number away with the table.
    try testing.expectEqual(@as(u64, buf.len), t.residentBytes());
    while (warmBytes().live_resident_bytes.load(.acquire) != buf.len) : (spins += 1) {
        if (spins > 20_000) return error.ResidentNeverSampled;
        var ts: std.c.timespec = .{ .sec = 0, .nsec = 1_000_000 };
        _ = std.c.nanosleep(&ts, null);
    }
    t.close();
    try testing.expectEqual(@as(u64, 0), warmBytes().live_resident_bytes.load(.acquire));
    try testing.expect(warmBytes().table == null);

    // close() during the warm joins instead of racing the fd/munmap.
    var t2 = try NgramTable.open(path);
    t2.startWarm();
    t2.close();
    // The warm holds `/health` at warming only while it runs, cut short or not.
    try testing.expectEqual(owed, startup_work.pending());

    // An embedded pack warms every shard part through its own file.
    var etd = std.testing.tmpDir(.{});
    defer etd.cleanup();
    try embedded_ple.writeFixture(&etd, .valid);
    const elen = try etd.dir.realPath(io, &pbuf);
    var te = try NgramTable.openEmbedded(pbuf[0..elen], .{ .rows = 6, .dim = 32, .shards = 3 });
    te.startWarm();
    (te.warm_thread orelse return error.WarmThreadMissing).join();
    te.warm_thread = null;
    try testing.expectEqual(te.embeddedPayloadBytes(), te.warm_bytes.load(.acquire));
    te.close();

    // Kill switch: no thread.
    warm_override = false;
    var t3 = try NgramTable.open(path);
    t3.startWarm();
    try testing.expect(t3.warm_thread == null);
    t3.close();
}

/// A whole `ngram_table.bin` image in one page-aligned buffer. Caller frees with the page allocator.
fn ngramTestImage(header: []const u8, data_bytes: usize) ![]align(std.heap.page_size_min) u8 {
    const hlen: usize = 512;
    std.debug.assert(header.len <= hlen);
    const buf = try std.heap.page_allocator.alignedAlloc(u8, .fromByteUnits(std.heap.page_size_min), 8 + hlen + data_bytes);
    @memset(buf, ' ');
    std.mem.writeInt(u64, buf[0..8], hlen, .little);
    @memcpy(buf[8 .. 8 + header.len], header);
    @memset(buf[8 + hlen ..], 0);
    return buf;
}

fn ngramTestParse(header: []const u8, data_bytes: usize) !NgramTable {
    const buf = try ngramTestImage(header, data_bytes);
    return NgramTable.parse(buf, buf[8..520], 520);
}

/// rows 4, dim 64, 4-bit, group 32 => wcols 8, scols 2; w 128 B, s/b 16 B each.
const NGRAM_GOOD_HEADER =
    "{\"__metadata__\":{\"format\":\"mlx-serve-ngram\",\"bits\":\"4\",\"group_size\":\"32\"}," ++
    "\"weight\":{\"dtype\":\"U32\",\"shape\":[4,8],\"data_offsets\":[0,128]}," ++
    "\"scales\":{\"dtype\":\"BF16\",\"shape\":[4,2],\"data_offsets\":[128,144]}," ++
    "\"biases\":{\"dtype\":\"BF16\",\"shape\":[4,2],\"data_offsets\":[144,160]}}";
const NGRAM_GOOD_BYTES = 160;

/// A trellis table image: `rows` rows of a scale word and `stream` bytes each, at K `k` and `dim` symbols.
fn trellisTestTable(comptime k: u32, comptime dim: u32, rows: []const struct { scale: u16, stream: []const u8 }) !NgramTable {
    const cols = 1 + dim * k / 16;
    var hb: [384]u8 = undefined;
    const header = try std.fmt.bufPrint(&hb, "{{\"__metadata__\":{{\"format\":\"exl3_ngram_trellis\",\"K\":\"{d}\",\"row_dim\":\"{d}\",\"codebook\":\"mul1\"}},\"t.ple_embedding.trellis\":{{\"dtype\":\"I16\",\"shape\":[{d},{d}],\"data_offsets\":[0,{d}]}}}}", .{ k, dim, rows.len, cols, rows.len * cols * 2 });
    const buf = try ngramTestImage(header, rows.len * cols * 2);
    for (rows, 0..) |r, i| {
        const at = buf[520 + i * cols * 2 ..];
        std.mem.writeInt(u16, at[0..2], r.scale, .little);
        @memcpy(at[2..][0 .. dim * k / 8], r.stream);
    }
    return NgramTable.parse(buf, buf[8..520], 520);
}

fn mul1Value(state: u32) f32 {
    return mul1(@truncate(state));
}

test "ngram trellis table: each value is MUL1 of the ring's stacked symbols times the row scale, plus its head's bias" {
    // K 8: a symbol per byte, state i = s[i] | s[i-1] << 8 around the ring.
    const s8 = [16]u8{ 3, 250, 17, 0, 99, 128, 7, 64, 200, 1, 33, 90, 255, 12, 5, 77 };
    const s8b = [16]u8{ 9, 8, 7, 6, 5, 4, 3, 2, 1, 0, 11, 22, 33, 44, 55, 66 };
    var t = try trellisTestTable(8, 16, &.{ .{ .scale = 0x3C00, .stream = &s8 }, .{ .scale = 0x4000, .stream = &s8b } });
    defer std.heap.page_allocator.free(@constCast(t.map));
    try testing.expectEqual(embedded_ple.Format.trellis, t.fmt);
    try testing.expectEqual(@as(u64, 2), t.rows);
    var row: [16]f32 = undefined;
    t.row(0, &row);
    for (row, 0..) |v, i| try testing.expectEqual(mul1Value(@as(u32, s8[i]) | @as(u32, s8[(i + 15) % 16]) << 8), v);
    // Rows [1, 0] of two heads: the second gathered row takes head 1's bias.
    var bias: [32]f32 = undefined;
    for (&bias, 0..) |*b, i| b.* = @floatFromInt(i);
    try t.setHeadBias(&bias, 2);
    defer std.heap.page_allocator.free(t.head_bias.?);
    var out: [32]f32 = undefined;
    t.gather(&.{ 1, 0 }, &out, 0);
    for (0..16) |i| {
        try testing.expectEqual(mul1Value(@as(u32, s8b[i]) | @as(u32, s8b[(i + 15) % 16]) << 8) * 2.0 + bias[i], out[i]);
        try testing.expectEqual(row[i] + bias[16 + i], out[16 + i]);
    }
    try testing.expectError(error.NgramTableMismatch, t.setHeadBias(bias[0..16], 2));
}

test "ngram trellis table: K 2 stacks eight symbols, across bytes and around the ring" {
    const stream = [2]u8{ 0b11_10_01_00, 0b00_01_11_10 };
    const t = try trellisTestTable(2, 8, &.{.{ .scale = 0x3C00, .stream = &stream }});
    defer std.heap.page_allocator.free(@constCast(t.map));
    const syms = [8]u32{ 0, 1, 2, 3, 2, 3, 1, 0 };
    var row: [8]f32 = undefined;
    t.row(0, &row);
    for (row, 0..) |v, i| {
        var state: u32 = 0;
        for (0..8) |j| state |= syms[(i + 8 - j) % 8] << @intCast(2 * j);
        try testing.expectEqual(mul1Value(state), v);
    }
}

test "ngram trellis table: another codebook, a K past 8 or a row its shape cannot hold is a named error" {
    const bad = [_][]const u8{
        "{\"__metadata__\":{\"format\":\"exl3_ngram_trellis\",\"K\":\"8\",\"row_dim\":\"16\",\"codebook\":\"mcg\"},\"t.trellis\":{\"dtype\":\"I16\",\"shape\":[1,9],\"data_offsets\":[0,18]}}",
        "{\"__metadata__\":{\"format\":\"exl3_ngram_trellis\",\"K\":\"8\",\"row_dim\":\"16\"},\"t.trellis\":{\"dtype\":\"I16\",\"shape\":[1,8],\"data_offsets\":[0,16]}}",
        "{\"__metadata__\":{\"format\":\"exl3_ngram_trellis\",\"K\":\"8\",\"row_dim\":\"16\"},\"t.weight\":{\"dtype\":\"I16\",\"shape\":[1,9],\"data_offsets\":[0,18]}}",
    };
    for (bad) |h| try testing.expectError(error.NgramTableHeader, ngramTestParse(h, 18));
    try testing.expectError(error.NgramTableBits, ngramTestParse("{\"__metadata__\":{\"format\":\"exl3_ngram_trellis\",\"K\":\"9\",\"row_dim\":\"16\"},\"t.trellis\":{\"dtype\":\"I16\",\"shape\":[1,10],\"data_offsets\":[0,20]}}", 20));
}

test "ngram table header: a missing or wrong-typed field is a named error, never a trap" {
    const t = try ngramTestParse(NGRAM_GOOD_HEADER, NGRAM_GOOD_BYTES);
    try testing.expectEqual(@as(u64, 4), t.rows);
    try testing.expectEqual(@as(u32, 64), t.dim);
    try testing.expectEqual(@as(u32, 4), t.bits);
    std.heap.page_allocator.free(@constCast(t.map));

    try testing.expectError(error.NgramTableHeader, ngramTestParse(
        "{\"weight\":{\"dtype\":\"U32\",\"shape\":[4,8],\"data_offsets\":[0,128]}}",
        NGRAM_GOOD_BYTES,
    ));
    try testing.expectError(error.NgramTableHeader, ngramTestParse(
        "{\"__metadata__\":{\"group_size\":\"32\"}," ++
            "\"weight\":{\"dtype\":\"U32\",\"shape\":[4,8],\"data_offsets\":[0,128]}," ++
            "\"scales\":{\"dtype\":\"BF16\",\"shape\":[4,2],\"data_offsets\":[128,144]}," ++
            "\"biases\":{\"dtype\":\"BF16\",\"shape\":[4,2],\"data_offsets\":[144,160]}}",
        NGRAM_GOOD_BYTES,
    ));
    try testing.expectError(error.NgramTableHeader, ngramTestParse(
        "{\"__metadata__\":{\"bits\":4,\"group_size\":\"32\"}," ++
            "\"weight\":{\"dtype\":\"U32\",\"shape\":[4,8],\"data_offsets\":[0,128]}," ++
            "\"scales\":{\"dtype\":\"BF16\",\"shape\":[4,2],\"data_offsets\":[128,144]}," ++
            "\"biases\":{\"dtype\":\"BF16\",\"shape\":[4,2],\"data_offsets\":[144,160]}}",
        NGRAM_GOOD_BYTES,
    ));
    try testing.expectError(error.NgramTableHeader, ngramTestParse(
        "{\"__metadata__\":{\"bits\":\"4\",\"group_size\":\"32\"}," ++
            "\"weight\":{\"dtype\":\"U32\",\"shape\":[4],\"data_offsets\":[0,128]}," ++
            "\"scales\":{\"dtype\":\"BF16\",\"shape\":[4,2],\"data_offsets\":[128,144]}," ++
            "\"biases\":{\"dtype\":\"BF16\",\"shape\":[4,2],\"data_offsets\":[144,160]}}",
        NGRAM_GOOD_BYTES,
    ));
    try testing.expectError(error.NgramTableHeader, ngramTestParse(
        "{\"__metadata__\":{\"bits\":\"4\",\"group_size\":\"32\"}," ++
            "\"weight\":{\"dtype\":\"F32\",\"shape\":[4,8],\"data_offsets\":[0,128]}," ++
            "\"scales\":{\"dtype\":\"BF16\",\"shape\":[4,2],\"data_offsets\":[128,144]}," ++
            "\"biases\":{\"dtype\":\"BF16\",\"shape\":[4,2],\"data_offsets\":[144,160]}}",
        NGRAM_GOOD_BYTES,
    ));
    try testing.expectError(error.NgramTableHeader, ngramTestParse(
        "{\"__metadata__\":{\"format\":\"pt\",\"bits\":\"4\",\"group_size\":\"32\"}," ++
            "\"weight\":{\"dtype\":\"U32\",\"shape\":[4,8],\"data_offsets\":[0,128]}," ++
            "\"scales\":{\"dtype\":\"BF16\",\"shape\":[4,2],\"data_offsets\":[128,144]}," ++
            "\"biases\":{\"dtype\":\"BF16\",\"shape\":[4,2],\"data_offsets\":[144,160]}}",
        NGRAM_GOOD_BYTES,
    ));
}

test "ngram table header: bits must be a width mx.quantize actually ships" {
    try testing.expectError(error.NgramTableBits, ngramTestParse(
        "{\"__metadata__\":{\"bits\":\"32\",\"group_size\":\"32\"}," ++
            "\"weight\":{\"dtype\":\"U32\",\"shape\":[4,64],\"data_offsets\":[0,1024]}," ++
            "\"scales\":{\"dtype\":\"BF16\",\"shape\":[4,2],\"data_offsets\":[1024,1040]}," ++
            "\"biases\":{\"dtype\":\"BF16\",\"shape\":[4,2],\"data_offsets\":[1040,1056]}}",
        1056,
    ));
    try testing.expectError(error.NgramTableBits, ngramTestParse(
        "{\"__metadata__\":{\"bits\":\"7\",\"group_size\":\"32\"}," ++
            "\"weight\":{\"dtype\":\"U32\",\"shape\":[4,14],\"data_offsets\":[0,224]}," ++
            "\"scales\":{\"dtype\":\"BF16\",\"shape\":[4,2],\"data_offsets\":[224,240]}," ++
            "\"biases\":{\"dtype\":\"BF16\",\"shape\":[4,2],\"data_offsets\":[240,256]}}",
        256,
    ));
    try testing.expectError(error.NgramTableBits, ngramTestParse(
        "{\"__metadata__\":{\"bits\":\"4\",\"group_size\":\"0\"}," ++
            "\"weight\":{\"dtype\":\"U32\",\"shape\":[4,8],\"data_offsets\":[0,128]}," ++
            "\"scales\":{\"dtype\":\"BF16\",\"shape\":[4,2],\"data_offsets\":[128,144]}," ++
            "\"biases\":{\"dtype\":\"BF16\",\"shape\":[4,2],\"data_offsets\":[144,160]}}",
        160,
    ));
}

test "ngram table header: every region is bounded, sized by its own shape and disjoint" {
    // Weight region too small for rows x wcols x 4.
    try testing.expectError(error.NgramTableRegion, ngramTestParse(
        "{\"__metadata__\":{\"bits\":\"4\",\"group_size\":\"32\"}," ++
            "\"weight\":{\"dtype\":\"U32\",\"shape\":[4,8],\"data_offsets\":[0,64]}," ++
            "\"scales\":{\"dtype\":\"BF16\",\"shape\":[4,2],\"data_offsets\":[128,144]}," ++
            "\"biases\":{\"dtype\":\"BF16\",\"shape\":[4,2],\"data_offsets\":[144,160]}}",
        NGRAM_GOOD_BYTES,
    ));
    // Scales overlapping the weights.
    try testing.expectError(error.NgramTableRegion, ngramTestParse(
        "{\"__metadata__\":{\"bits\":\"4\",\"group_size\":\"32\"}," ++
            "\"weight\":{\"dtype\":\"U32\",\"shape\":[4,8],\"data_offsets\":[0,128]}," ++
            "\"scales\":{\"dtype\":\"BF16\",\"shape\":[4,2],\"data_offsets\":[120,136]}," ++
            "\"biases\":{\"dtype\":\"BF16\",\"shape\":[4,2],\"data_offsets\":[144,160]}}",
        NGRAM_GOOD_BYTES,
    ));
    try testing.expectError(error.NgramTableRegion, ngramTestParse(
        "{\"__metadata__\":{\"bits\":\"4\",\"group_size\":\"32\"}," ++
            "\"weight\":{\"dtype\":\"U32\",\"shape\":[0,8],\"data_offsets\":[0,0]}," ++
            "\"scales\":{\"dtype\":\"BF16\",\"shape\":[0,2],\"data_offsets\":[0,0]}," ++
            "\"biases\":{\"dtype\":\"BF16\",\"shape\":[0,2],\"data_offsets\":[0,0]}}",
        NGRAM_GOOD_BYTES,
    ));
    try testing.expectError(error.NgramTableRegion, ngramTestParse(
        "{\"__metadata__\":{\"bits\":\"4\",\"group_size\":\"32\"}," ++
            "\"weight\":{\"dtype\":\"U32\",\"shape\":[4,8],\"data_offsets\":[0,128]}," ++
            "\"scales\":{\"dtype\":\"BF16\",\"shape\":[2,2],\"data_offsets\":[128,136]}," ++
            "\"biases\":{\"dtype\":\"BF16\",\"shape\":[4,2],\"data_offsets\":[144,160]}}",
        NGRAM_GOOD_BYTES,
    ));
    try testing.expectError(error.NgramTableTruncated, ngramTestParse(
        "{\"__metadata__\":{\"bits\":\"4\",\"group_size\":\"32\"}," ++
            "\"weight\":{\"dtype\":\"U32\",\"shape\":[4,8],\"data_offsets\":[0,128]}," ++
            "\"scales\":{\"dtype\":\"BF16\",\"shape\":[4,2],\"data_offsets\":[128,144]}," ++
            "\"biases\":{\"dtype\":\"BF16\",\"shape\":[4,2],\"data_offsets\":[400,416]}}",
        NGRAM_GOOD_BYTES,
    ));
}

test "NgramHash.init refuses a config past its fixed arrays instead of asserting" {
    try testing.expectError(error.InvalidQwen4NgramSize, NgramHash.init(248320, 9, 8, 20_000_000, 128, 1234, 0, 248044));
    try testing.expectError(error.InvalidQwen4NgramSize, NgramHash.init(248320, 1, 8, 20_000_000, 128, 1234, 0, 248044));
    try testing.expectError(error.InvalidQwen4NgramHeads, NgramHash.init(248320, 5, 16, 20_000_000, 128, 1234, 0, 248044));
    try testing.expectError(error.InvalidQwen4NgramHeads, NgramHash.init(248320, 3, 0, 20_000_000, 128, 1234, 0, 248044));
    try testing.expectError(error.InvalidQwen4NgramVocab, NgramHash.init(248320, 3, 8, 20_000_000, 0, 1234, 0, 248044));
    const wide = try NgramHash.init(248320, 5, 8, 20_000_000, 128, 1234, 0, 248044);
    try testing.expectEqual(@as(u32, 32), wide.n_heads);
}

test "WarmProgress emits on the byte step, on the silence timeout, and never twice for one step" {
    const GB: u64 = 1 << 30;
    const S: u64 = 1_000_000_000;
    var p: WarmProgress = .{};
    // Nothing before the first step, however long it takes... except that a
    // long silence is itself worth a line.
    try testing.expect(!p.should(1 * GB, 1 * S));
    try testing.expect(!p.should(2 * GB, 9 * S));
    try testing.expect(p.should(3 * GB, 10 * S)); // silence timeout
    try testing.expect(!p.should(4 * GB, 11 * S)); // clock restarted by that line
    // Crossing the byte step emits once, and the step advances past it.
    try testing.expect(p.should(WARM_LOG_BYTES, 12 * S));
    try testing.expect(!p.should(WARM_LOG_BYTES, 13 * S));
    try testing.expect(!p.should(WARM_LOG_BYTES + 1, 13 * S));
    // A jump of several steps still emits exactly once and does not backlog.
    try testing.expect(p.should(WARM_LOG_BYTES * 4, 14 * S));
    try testing.expect(!p.should(WARM_LOG_BYTES * 4 + 1, 15 * S));
    try testing.expect(p.should(WARM_LOG_BYTES * 5, 16 * S));
}

test "NgramTable.parse and dequantRow support F16 affine scales/biases and reject mixed BF16/F16" {
    // 1 row, dim=16, 4-bit (2 u32 words = 8 bytes), group_size=8 (2 groups -> 4 bytes each for scales/biases).
    var buf: [16]u8 align(std.heap.page_size_min) = undefined;
    // Group 0 codes: 0..7; Group 1 codes: 8..15.
    std.mem.writeInt(u32, buf[0..4], 0x76543210, .little);
    std.mem.writeInt(u32, buf[4..8], 0xFEDCBA98, .little);
    const s0: f16 = 0.25;
    const s1: f16 = -0.125;
    const b0: f16 = 1.5;
    const b1: f16 = -0.5;
    std.mem.writeInt(u16, buf[8..10], @bitCast(s0), .little);
    std.mem.writeInt(u16, buf[10..12], @bitCast(s1), .little);
    std.mem.writeInt(u16, buf[12..14], @bitCast(b0), .little);
    std.mem.writeInt(u16, buf[14..16], @bitCast(b1), .little);

    const header_f16 =
        "{\"__metadata__\":{\"format\":\"mlx-serve-ngram\",\"bits\":\"4\",\"group_size\":\"8\"}," ++
        "\"weight\":{\"dtype\":\"U32\",\"shape\":[1,2],\"data_offsets\":[0,8]}," ++
        "\"scales\":{\"dtype\":\"F16\",\"shape\":[1,2],\"data_offsets\":[8,12]}," ++
        "\"biases\":{\"dtype\":\"F16\",\"shape\":[1,2],\"data_offsets\":[12,16]}}";
    const t = try NgramTable.parse(&buf, header_f16, 0);
    try testing.expect(t.scale_f16);
    var out: [16]f32 = undefined;
    t.row(0, &out);
    for (0..8) |i| {
        try testing.expectEqual(@as(f32, @floatFromInt(i)) * @as(f32, s0) + @as(f32, b0), out[i]);
    }
    for (0..8) |i| {
        try testing.expectEqual(@as(f32, @floatFromInt(i + 8)) * @as(f32, s1) + @as(f32, b1), out[8 + i]);
    }

    // Mixed F16 scales + BF16 biases must be rejected.
    const header_mixed =
        "{\"__metadata__\":{\"format\":\"mlx-serve-ngram\",\"bits\":\"4\",\"group_size\":\"8\"}," ++
        "\"weight\":{\"dtype\":\"U32\",\"shape\":[1,2],\"data_offsets\":[0,8]}," ++
        "\"scales\":{\"dtype\":\"F16\",\"shape\":[1,2],\"data_offsets\":[8,12]}," ++
        "\"biases\":{\"dtype\":\"BF16\",\"shape\":[1,2],\"data_offsets\":[12,16]}}";
    try testing.expectError(error.NgramTableHeader, NgramTable.parse(&buf, header_mixed, 0));
}
